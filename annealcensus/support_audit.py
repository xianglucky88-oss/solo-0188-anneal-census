"""Exact mode reporting and a quantitative particle mode-coverage receipt."""
from math import log
from .bits import states
from .logs import logsumexp


def audit(target, population, temperature, cutoff=0.02):
    if not 0 < cutoff <= 1:
        raise ValueError('cutoff must be in (0, 1]')
    support = states(target.width)
    masses = [target.local_log_density(state, temperature) for state in support]
    normalizer = logsumexp(masses)
    observed = set(population.states)
    return tuple(state for state in support if state not in observed and masses[state] - normalizer >= log(cutoff))
