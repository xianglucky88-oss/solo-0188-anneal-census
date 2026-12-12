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
    moved, directions, stayed, unoffered, self_targeted = mutate(
        target, corrected, upper, config.proposal, config.sweeps, random)
    record = Stage(lower, upper, increment, fraction, ess, resampled, config.sweeps * len(weights),
                   sum(entry[3] for entry in directions), len(set(moved.ancestors)),
                   directions=directions, stayed=stayed, unoffered=unoffered,
                   self_targeted=self_targeted)
    return moved, record
