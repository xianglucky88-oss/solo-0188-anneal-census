"""Perform one atomic power update, optional resampling and kernel sweep."""
from .ess import conditional_fraction, effective
from .kernel import mutate
from .ledger import Stage
from .population import Population
from .resample import resample
from .weights import reweight


def advance(target, population, lower, upper, scores, config, random):
    fraction = conditional_fraction(population.log_weights, scores, upper - lower)
    weights, increment = reweight(population.log_weights, scores, upper - lower)
    corrected = Population(population.states, population.ancestors, weights)
    ess = effective(weights)
    resampled = ess < config.resample_below * len(weights)
    if resampled:
        corrected, _ = resample(corrected, random, config.resampling)
    moved, accepted = mutate(target, corrected, upper, config.proposal, config.sweeps, random,
                             domain=target.domain)
    record = Stage(lower, upper, increment, fraction, ess, resampled, config.sweeps * len(weights),
                   accepted, len(set(moved.ancestors)))
    return moved, record
