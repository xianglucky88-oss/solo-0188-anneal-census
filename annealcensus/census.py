"""Census annealing over a fixed candidate-temperature grid.

This engine is the distributed-facing companion of :mod:`annealcensus.session`.
It adds four things on top of the same SMC mechanics:

* a caller-declared split between mobile and held (report-only) bits;
* farthest-qualified selection on an explicit candidate temperature grid;
* per-temperature evidence plus batch and per-particle full-model reports;
* deterministic, particle-identity-addressed randomness so shard and station
  deployments reproduce the centralized population exactly.

The engine keeps every bit of every particle in the in-memory population and
checkpoints.  External handoff records (see :mod:`annealcensus.handoff`) pack
only the mobile values, because held values never change under the move rule.
"""
from dataclasses import dataclass
from math import fsum

from .conditional import conditional_report
from .ess import conditional_fraction, effective
from .grid import TemperatureGrid
from .marginal import summary
from .mobile_kernel import mobile_mutate
from .per_particle import resample_stream
from .quantile import quantile_population
from .resample import parent_indices
from .role import BitRoles
from .weights import reweight, uniform


@dataclass(frozen=True)
class CensusConfig:
    grid: TemperatureGrid
    roles: BitRoles
    particles: int = 256
    sweeps: int = 2
    resample_below: float = 0.55
    resampling: str = 'systematic'
    proposal: object = None
    max_legs: int = 1000

    def __post_init__(self):
        if not isinstance(self.grid, TemperatureGrid):
            raise ValueError('grid must be a TemperatureGrid')
        if not isinstance(self.roles, BitRoles):
            raise ValueError('roles must be a BitRoles declaration')
        if type(self.particles) is not int or not 1 <= self.particles <= 100000:
            raise ValueError('unsupported particle count')
        if type(self.sweeps) is not int or self.sweeps < 0:
            raise ValueError('invalid mutation sweep count')
        if not 0 <= self.resample_below <= 1:
            raise ValueError('resample threshold must be in [0, 1]')
        if self.resampling not in ('systematic', 'stratified'):
            raise ValueError('invalid resampling method')
        if type(self.max_legs) is not int or self.max_legs < 1:
            raise ValueError('max_legs must be a positive integer')
        if self.proposal is None:
            from .proposal import Proposal
            object.__setattr__(self, 'proposal', Proposal())


@dataclass(frozen=True)
class LegRecord:
    leg: int
    lower: float
    upper: float
    grid_index: int
    qualified: bool
    log_increment: float
    conditional_fraction: float
    effective_after_weighting: float
    resampled: bool
    proposed: int
    accepted: int


@dataclass(frozen=True)
class TemperatureReport:
    temperature: float
    grid_index: int
    log_evidence: float
    batch: dict
    particles: tuple


@dataclass(frozen=True)
class CensusResult:
    temperature: float
    population: object
    legs: tuple
    reports: tuple
    reason: str

    @property
    def log_evidence(self):
        return fsum(record.log_increment for record in self.legs)

    @property
    def complete(self):
        return self.reason == 'target'


def _scores(target, population):
    return tuple(target.potential.score(state) for state in population.states)


def run_leg(target, config, population, lower, upper, grid_index, qualified, leg, seed,
            identities=None, resampled=None, parent_map=None, normalizer=None, peak=None):
    """Execute one atomic temperature leg and return ``(population, record, identities)``.

    ``identities`` carries the stable particle identity bound to each array
    position and survives resampling.  The centralized path derives the ESS,
    resampling decision and parent map itself; a sharded deployment passes the
    decision and parents computed once over the whole batch (plus the batch
    centered normalizer and peak) so every shard applies exactly the
    centralized transition.
    """
    if identities is None:
        identities = tuple(range(len(population.states)))
    identities = tuple(identities)
    scores = _scores(target, population)
    delta = upper - lower
    fraction = conditional_fraction(population.log_weights, scores, delta)
    if normalizer is None:
        weights, increment = reweight(population.log_weights, scores, delta)
    else:
        from .weights import reweight_global
        weights = reweight_global(population.log_weights, scores, delta, normalizer, peak)
        increment = normalizer
    ess = effective(weights)
    if resampled is None:
        resampled = ess < config.resample_below * len(weights)
    weighted = type(population)(population.states, population.ancestors, weights)
    if resampled:
        if parent_map is None:
            stream = resample_stream(seed, leg)
            parent_map = tuple(parent_indices(weights, stream, config.resampling))
        states = tuple(weighted.states[i] for i in parent_map)
        ancestors = tuple(weighted.ancestors[i] for i in parent_map)
        identities = tuple(identities[i] for i in parent_map)
        weighted = type(population)(states, ancestors, uniform(len(parent_map)))
    moved, accepted, proposed = mobile_mutate(
        target, config.roles, weighted, upper, config.proposal, config.sweeps, seed, leg,
        identities=identities)
    record = LegRecord(leg, lower, upper, grid_index, qualified, increment, fraction,
                       ess, resampled, proposed, accepted)
    return moved, record, identities


def build_report(target, config, population, temperature, grid_index, log_evidence):
    batch = summary(population.states, population.log_weights, target.width)
    particles = tuple(
        conditional_report(target, config.roles, config.roles.mobile_of(state), temperature)
        for state in population.states)
    return TemperatureReport(temperature, grid_index, log_evidence, batch, particles)


def run_census(target, config, *, seed=0):
    """Run the full batch from zero temperature along the candidate grid."""
    if not isinstance(config, CensusConfig):
        raise ValueError('config must be a CensusConfig')
    population = quantile_population(target, config.particles, seed, config.roles)
    identities = tuple(range(config.particles))
    temperature, legs, reports = 0.0, [], []
    reason = 'paused'
    while reason == 'paused':
        if len(legs) >= config.max_legs:
            reason = 'leg_limit'
            break
        scores = _scores(target, population)
        following, grid_index, qualified = config.grid.select(
            temperature, population.log_weights, scores)
        if grid_index < 0:
            reason = 'stagnant'
            break
        population, record, identities = run_leg(
            target, config, population, temperature, following, grid_index,
            qualified, len(legs), seed, identities=identities)
        legs.append(record)
        temperature = following
        if following >= 1.0 - 1e-15:
            reason = 'target'
        evidence = fsum(item.log_increment for item in legs)
        reports.append(build_report(target, config, population, temperature, grid_index, evidence))
    return CensusResult(temperature, population, tuple(legs), tuple(reports), reason)
