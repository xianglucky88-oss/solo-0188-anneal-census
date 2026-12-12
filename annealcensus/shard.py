"""Shard deployments that reproduce the centralized census exactly.

The batch is partitioned by particle identity, not by draw order.  Two pieces
of each leg are inherently global and are therefore computed once over the
whole batch before any shard mutates:

1. the centered evidence increment / log normalizer after reweighting;
2. the conditional ESS fraction, the resampling decision and the parent indices
   over the globally normalized weights.

Mutation itself is per particle and identity-addressed
(:mod:`annealcensus.per_particle`).  A stable particle identity array runs
through every resampling, so the local arrays inside a shard draw the exact
same accept/reject sequence as the centralized batch.  The split therefore
returns the same states, weights, evidence and reports as one centralized run
on the same declared model.
"""
from dataclasses import dataclass
from math import fsum, log

from .census import CensusResult, LegRecord, build_report
from .ess import conditional_fraction, effective
from .mobile_kernel import mobile_mutate
from .per_particle import resample_stream
from .population import Population
from .quantile import quantile_draw
from .resample import parent_indices
from .weights import global_normalizer, reweight_global


@dataclass(frozen=True)
class Shard:
    shard_id: int
    indices: tuple

    def __post_init__(self):
        if type(self.shard_id) is not int or self.shard_id < 0:
            raise ValueError('shard id must be a nonnegative integer')
        indices = tuple(int(i) for i in self.indices)
        if any(i < 0 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError('shard indices must be distinct nonnegative integers')
        object.__setattr__(self, 'indices', indices)


def make_shards(count, shard_count):
    """Contiguous identity ranges covering particles ``0..count-1``."""
    if type(count) is not int or count < 1:
        raise ValueError('particle count must be positive')
    if type(shard_count) is not int or not 1 <= shard_count <= count:
        raise ValueError('shard count must be between one and the particle count')
    bounds = [round(k * count / shard_count) for k in range(shard_count + 1)]
    return tuple(Shard(k, tuple(range(bounds[k], bounds[k + 1]))) for k in range(shard_count))


def initial_shard(target, shard, count, seed, roles):
    """Initial shard population, weights normalized over the whole batch."""
    states = tuple(quantile_draw(target.prior, particle_id, count, seed)
                   for particle_id in shard.indices)
    global_weight = -log(count)
    population = Population(states, shard.indices, (global_weight,) * len(states))
    return population, tuple(shard.indices)


def global_reweight(populations, target, delta):
    """Batch centered normalizer, score peak and per-shard reweighted weights."""
    all_weights = tuple(weight for population in populations for weight in population.log_weights)
    all_scores = tuple(target.potential.score(state) for population in populations
                       for state in population.states)
    peak = max(all_scores)
    normalizer = global_normalizer(all_weights, all_scores, delta, peak)
    weighted = []
    for population in populations:
        scores = tuple(target.potential.score(state) for state in population.states)
        weights = reweight_global(population.log_weights, scores, delta, normalizer, peak)
        weighted.append(Population(population.states, population.ancestors, weights))
    return normalizer, weighted, peak


def merge_population(shards, populations, total, identity_lists=None):
    """Reassemble the centralized population ordered by global particle id."""
    states, ancestors, log_weights = [None] * total, [None] * total, [None] * total
    merged_identities = [None] * total if identity_lists is not None else None
    for shard_index, (shard, population) in enumerate(zip(shards, populations)):
        for local, global_id in enumerate(shard.indices):
            states[global_id] = population.states[local]
            ancestors[global_id] = population.ancestors[local]
            log_weights[global_id] = population.log_weights[local]
            if identity_lists is not None:
                merged_identities[global_id] = identity_lists[shard_index][local]
    population = Population(tuple(states), tuple(ancestors), tuple(log_weights))
    if identity_lists is None:
        return population
    return population, tuple(merged_identities)


def run_shard_leg(target, config, shard, population, identities, global_pool,
                  global_identities, lower, upper, grid_index, qualified, leg, seed,
                  centered_increment, fraction, ess, resampled, global_parents,
                  global_count):
    """Apply the batch decision to one shard and then mutate it locally."""
    if resampled:
        local_parents = tuple(global_parents[i] for i in shard.indices)
        states = tuple(global_pool.states[parent] for parent in local_parents)
        ancestors = tuple(global_pool.ancestors[parent] for parent in local_parents)
        identities = tuple(global_identities[parent] for parent in local_parents)
        # Resampling normalizes over the whole batch, not per shard.
        population = Population(states, ancestors, (-log(global_count),) * len(local_parents))
    moved, accepted, proposed = mobile_mutate(
        target, config.roles, population, upper, config.proposal, config.sweeps, seed, leg,
        identities=identities)
    record = LegRecord(leg, lower, upper, grid_index, qualified, centered_increment,
                       fraction, ess, resampled, proposed, accepted)
    return moved, record, identities


def run_sharded(target, config, shard_count, *, seed=0):
    """Mirror :func:`run_census` using independent shard workers."""
    shards = make_shards(config.particles, shard_count)
    initialized = [initial_shard(target, shard, config.particles, seed, config.roles)
                   for shard in shards]
    populations = [item[0] for item in initialized]
    identity_lists = [item[1] for item in initialized]
    temperature, legs, reports = 0.0, [], []
    reason = 'paused'
    while reason == 'paused':
        if len(legs) >= config.max_legs:
            reason = 'leg_limit'
            break
        full, full_identities = merge_population(
            shards, populations, config.particles, identity_lists)
        scores = tuple(target.potential.score(state) for state in full.states)
        following, grid_index, qualified = config.grid.select(
            temperature, full.log_weights, scores)
        if grid_index < 0:
            reason = 'stagnant'
            break
        delta = following - temperature
        fraction = conditional_fraction(full.log_weights, scores, delta)
        normalizer, weighted, peak = global_reweight(populations, target, delta)
        # Match reweight's evidence increment: centered normalizer plus the
        # common delta*peak scale that centering removed.
        centered_increment = normalizer + delta * peak
        global_pool, _ = merge_population(
            shards, weighted, config.particles, identity_lists)
        ess = effective(global_pool.log_weights)
        resampled = ess < config.resample_below * config.particles
        global_parents = None
        if resampled:
            stream = resample_stream(seed, len(legs))
            global_parents = tuple(parent_indices(global_pool.log_weights, stream,
                                                  config.resampling))
        next_populations, next_identities, records = [], [], []
        for shard, population, identities in zip(shards, weighted, identity_lists):
            moved, record, new_identities = run_shard_leg(
                target, config, shard, population, identities, global_pool, full_identities,
                temperature, following, grid_index, qualified, len(legs), seed,
                centered_increment, fraction, ess, resampled, global_parents,
                config.particles)
            next_populations.append(moved)
            next_identities.append(new_identities)
            records.append(record)
        populations = next_populations
        identity_lists = next_identities
        # The bookkeeping receipt describes the whole batch, so aggregate the
        # per-shard proposal and acceptance counts; all other fields are global
        # quantities identical across shards.
        first = records[0]
        batch_record = LegRecord(
            first.leg, first.lower, first.upper, first.grid_index, first.qualified,
            first.log_increment, first.conditional_fraction,
            first.effective_after_weighting, first.resampled,
            fsum(record.proposed for record in records),
            fsum(record.accepted for record in records))
        legs.append(batch_record)
        temperature = following
        if following >= 1.0 - 1e-15:
            reason = 'target'
        full, _ = merge_population(shards, populations, config.particles, identity_lists)
        evidence = fsum(item.log_increment for item in legs)
        reports.append(build_report(target, config, full, temperature, grid_index, evidence))
    full, _ = merge_population(shards, populations, config.particles, identity_lists)
    return CensusResult(temperature, full, tuple(legs), tuple(reports), reason)
