"""Perform one atomic power update, optional resampling and kernel sweep."""
from .batch import (BATCH_METHOD_ALIASES, batch_resample, build_trace)
from .ess import conditional_fraction, effective
from .kernel import mutate
from .ledger import Stage
from .population import Population
from .resample import resample
from .weights import reweight


def advance(target, population, lower, upper, scores, config, random, *, seq=0):
    stage_id = f'stage-{seq:04d}' if seq else ''
    fraction = conditional_fraction(population.log_weights, scores, upper - lower)
    weights, increment = reweight(population.log_weights, scores, upper - lower)
    weighted = Population(population.states, population.ancestors, weights,
                           population.identities)
    ess = effective(weights)
    resampled = ess < config.resample_below * len(weights)
    draw = None
    after_resample = weighted
    method = 'none'
    if resampled:
        if config.resampling in BATCH_METHOD_ALIASES:
            after_resample, draw = batch_resample(
                weighted, random, stage_id=stage_id, seq=seq)
            method = draw.method
        else:
            after_resample, _parents = resample(weighted, random, config.resampling)
            method = config.resampling
    moved, accepted = mutate(target, after_resample, upper, config.proposal,
                             config.sweeps, random)
    trace = build_trace(stage_id, seq, method, weighted, after_resample, moved, draw)
    record = Stage(lower, upper, increment, fraction, ess, resampled,
                   config.sweeps * len(weights), accepted, len(set(moved.ancestors)),
                   seq=seq, stage_id=stage_id, trace=trace)
    return moved, record
