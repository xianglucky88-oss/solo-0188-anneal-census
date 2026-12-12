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


def validate_result(session):
    target, config, result = session._target, session._config, session.result
    population, stages = result.population, result.stages
    if len(population.states) != config.particles or any(
            type(state) is not int or not 0 <= state < 1 << target.width for state in population.states):
        raise ValueError('checkpoint contains invalid particle states')
    if any(type(parent) is not int or not 0 <= parent < config.particles for parent in population.ancestors):
        raise ValueError('checkpoint contains invalid ancestor IDs')
    for weight in population.log_weights:
        finite(weight)
        if weight > 1e-10:
            raise ValueError('checkpoint contains positive log weights')
    for record in stages:
        for value in (record.lower, record.upper, record.log_increment, record.conditional_fraction,
                      record.effective_after_weighting):
            finite(value)
        if (not 0 <= record.conditional_fraction <= 1 + 1e-10 or
                type(record.resampled) is not bool or
                record.resampled != (record.effective_after_weighting < config.resample_below * config.particles) or
                any(type(n) is not int or n < 0 for n in (record.proposed, record.accepted,
                                                          record.distinct_ancestors, record.stayed,
                                                          record.unoffered, record.self_targeted)) or
                0 > record.stayed or record.unoffered > record.proposed or
                record.self_targeted > record.proposed):
            raise ValueError('checkpoint contains an invalid stage receipt')
        for move in record.directions:
            if (type(move.source) is not int or type(move.destination) is not int or
                    not 0 <= move.source < 1 << target.width or
                    not 0 <= move.destination < 1 << target.width or
                    any(type(n) is not int for n in (move.attempted, move.accepted)) or
                    not 0 <= move.accepted <= move.attempted):
                raise ValueError('checkpoint contains an invalid direction receipt')
    if not stages and (population.ancestors != tuple(range(config.particles)) or
                       population.log_weights != uniform(config.particles)):
        raise ValueError('checkpoint initial population has invalid weights or ancestry')
    if not verify(result, config):
        raise ValueError('checkpoint stage history is inconsistent')
    stop = session._stop()
    if result.reason == 'temperature_resolution' and stop == 'paused':
        scores = tuple(target.potential.score(state) for state in population.states)
        next_temperature = config.schedule.next(result.temperature, population.log_weights, scores)
        if next_temperature <= result.temperature:
            return
    if result.reason != stop and not (result.reason == 'paused' and not stages):
        raise ValueError('checkpoint stop reason is inconsistent')
