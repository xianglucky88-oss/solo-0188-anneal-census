"""Validate restored particles, budget receipts and the supported RNG state."""
from math import isfinite
from random import Random

from .verify import verify
from .weights import uniform


def finite(value):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError('checkpoint requires finite numbers')
    return value


def restore_random(encoded):
    if not isinstance(encoded, list) or len(encoded) != 3 or type(encoded[0]) is not int or encoded[0] != 3:
        raise ValueError('invalid checkpoint random state version')
    version, internal, gaussian = encoded
    if (not isinstance(internal, list) or len(internal) != 625 or
            any(type(part) is not int or not 0 <= part < 2**32 for part in internal[:-1]) or
            type(internal[-1]) is not int or not 0 <= internal[-1] <= 624 or not any(internal[:-1])):
        raise ValueError('invalid checkpoint random state vector')
    random = Random(0)
    random.setstate((version, tuple(internal), None if gaussian is None else finite(gaussian)))
    return random


def _validate_population(population, config, target):
    if len(population.states) != config.particles or any(
            type(state) is not int or not 0 <= state < 1 << target.width for state in population.states):
        raise ValueError('checkpoint contains invalid particle states')
    if any(type(parent) is not int or not 0 <= parent < config.particles for parent in population.ancestors):
        raise ValueError('checkpoint contains invalid ancestor IDs')
    for weight in population.log_weights:
        finite(weight)
        if weight > 1e-10:
            raise ValueError('checkpoint contains positive log weights')


def _validate_pending(session):
    stage, config = session._pending, session._config
    if stage is None:
        return
    target = session._target
    if stage.lower != session._temperature or not stage.lower < stage.upper <= 1:
        raise ValueError('pending stage has inconsistent temperatures')
    planned = config.particles * config.sweeps
    if stage.planned != planned or not 0 < stage.attempted <= planned:
        raise ValueError('pending stage has an invalid mutation cursor')
    if not 0 <= stage.accepted <= stage.attempted:
        raise ValueError('pending stage has an invalid acceptance count')
    for value in (stage.lower, stage.upper, stage.increment, stage.fraction, stage.ess):
        finite(value)
    if not 0 <= stage.fraction <= 1 + 1e-10:
        raise ValueError('pending stage has an invalid conditional fraction')
    if stage.resampled != (stage.ess < config.resample_below * config.particles):
        raise ValueError('pending stage resampling flag is inconsistent')
    _validate_population(stage.start_population, config, target)
    if stage.cursor.complete:
        raise ValueError('pending stage cursor must be suspended mid-block')
    if stage.cursor.position != stage.attempted or stage.cursor.accepted != stage.accepted:
        raise ValueError('pending stage cursor disagrees with its accounting view')
    # Money already spent on the unfinished stage still counts against the run.
    if session._proposed + stage.attempted > config.budget.proposals:
        raise ValueError('pending stage exceeds the proposal budget')


def _validate_relays(session):
    config = session._config
    relays, usage = session._relays, session._usage
    if not relays:
        # Version 1 checkpoints predate relay accounting and carry no ledger.
        if usage:
            raise ValueError('usage ledger without relay receipts')
        return
    if [relay.relay_id for relay in relays] != list(range(len(relays))):
        raise ValueError('relay identities must be contiguous')
    if [entry.relay_id for entry in usage] != list(range(len(usage))) or len(usage) != len(relays):
        raise ValueError('usage ledger must match relay identities')
    previous_index, previous_completed, previous_next = -1, -1, None
    for relay, entry in zip(relays, usage, strict=True):
        if (relay.allowance != entry.allowance or relay.proposed != entry.proposed
                or relay.accepted != entry.accepted):
            raise ValueError('usage record disagrees with its relay')
        if relay.proposed > relay.allowance or relay.accepted > relay.proposed:
            raise ValueError('relay overspent its allowance')
        if entry.completed_stage_index < previous_index or entry.completed_cumulative < previous_completed:
            raise ValueError('usage cumulative counters must be monotone')
        # While the same stage stays open, its cumulative attempts only advance.
        if (entry.completed_stage_index == previous_index and previous_next is not None
                and entry.next_stage_cumulative < previous_next):
            raise ValueError('next-stage attempts cannot be redone')
        previous_index, previous_completed, previous_next = (
            entry.completed_stage_index, entry.completed_cumulative, entry.next_stage_cumulative)
    # Actual attempts, never allowances, are bounded by the whole-run budget.
    spent = sum(relay.proposed for relay in relays)
    if spent > config.budget.proposals:
        raise ValueError('relay attempts exceed the whole-run budget')
    if spent != session.proposals_used:
        raise ValueError('relay attempts do not reconcile with the stage ledger')
    if usage:
        last = usage[-1]
        if (last.completed_stage_index != len(session._records)
                or last.completed_cumulative != session._proposed
                or last.next_stage_cumulative !=
                (session._pending.attempted if session._pending is not None else 0)):
            raise ValueError('latest usage record does not match the session cut point')
    accepted = sum(relay.accepted for relay in relays)
    if session._pending is None:
        if accepted != sum(stage.accepted for stage in session._records):
            raise ValueError('relay acceptances do not reconcile with the stage ledger')
    else:
        known = sum(stage.accepted for stage in session._records) + session._pending.accepted
        if accepted != known:
            raise ValueError('relay acceptances do not reconcile with the pending stage')


def validate_result(session):
    target, config, result = session._target, session._config, session.result
    population, stages = result.population, result.stages
    _validate_population(population, config, target)
    for record in stages:
        for value in (record.lower, record.upper, record.log_increment, record.conditional_fraction,
                      record.effective_after_weighting):
            finite(value)
        if (not 0 <= record.conditional_fraction <= 1 + 1e-10 or
                type(record.resampled) is not bool or
                record.resampled != (record.effective_after_weighting < config.resample_below * config.particles) or
                any(type(n) is not int for n in (record.proposed, record.accepted, record.distinct_ancestors))):
            raise ValueError('checkpoint contains an invalid stage receipt')
    if not stages and (population.ancestors != tuple(range(config.particles)) or
                       population.log_weights != uniform(config.particles)):
        raise ValueError('checkpoint initial population has invalid weights or ancestry')
    if not verify(result, config):
        raise ValueError('checkpoint stage history is inconsistent')
    _validate_pending(session)
    _validate_relays(session)
    if session._pending is not None:
        # A suspended stage never publishes a new stop reason or temperature.
        if result.reason != 'paused':
            raise ValueError('a suspended stage must remain paused')
        return
    stop = session._stop()
    if result.reason == 'temperature_resolution' and stop == 'paused':
        scores = tuple(target.potential.score(state) for state in population.states)
        next_temperature = config.schedule.next(result.temperature, population.log_weights, scores)
        if next_temperature <= result.temperature:
            return
    if result.reason != stop and not (result.reason == 'paused' and not stages):
        raise ValueError('checkpoint stop reason is inconsistent')
