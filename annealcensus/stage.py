"""Perform one atomic power update, optional resampling and kernel sweep."""
from .ess import conditional_fraction, effective
from .kernel import mutate
from .ledger import Stage
from .population import Population
from .resample import resample
from .weights import relative_increment, reweight


def advance(target, population, lower, upper, scores, config, random):
    delta = upper - lower
    fraction = conditional_fraction(population.log_weights, scores, delta)
    weights, local_increment = relative_increment(population.log_weights, scores, delta)
    # Keep the absolute increment in ordinary numeric form for the published ledger.
    log_increment = local_increment + delta * target.potential.offset
    corrected = Population(population.states, population.ancestors, weights)
    ess = effective(weights)
    resampled = ess < config.resample_below * len(weights)
    if resampled:
        corrected, _ = resample(corrected, random, config.resampling)
    moved, accepted = mutate(target, corrected, upper, config.proposal, config.sweeps, random)
    record = Stage(lower, upper, log_increment, fraction, ess, resampled, config.sweeps * len(weights),
                   accepted, len(set(moved.ancestors)), local_increment)
    return moved, record
