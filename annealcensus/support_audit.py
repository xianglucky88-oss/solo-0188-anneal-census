"""Exact mode reporting and a quantitative particle mode-coverage receipt.

Only legal states are considered.  The receipt reports the exact posterior
mass of legal states that no particle occupies, so a missed legal mode is
measured on the same restricted target the particles approximate.
"""
from math import exp, fsum, log

from .logs import logsumexp


def audit(target, population, temperature, cutoff=0.02):
    if not 0 < cutoff <= 1:
        raise ValueError('cutoff must be in (0, 1]')
    support = tuple(target.states()) if hasattr(target, 'states') else range(1 << target.width)
    masses = {state: target.log_density(state, temperature) for state in support}
    normalizer = logsumexp(masses.values())
    observed = set(population.states)
    missed = tuple(state for state in support
                   if state not in observed and masses[state] - normalizer >= log(cutoff))
    return missed


def coverage(target, population, temperature):
    """Posterior mass on legal states with no particle at this temperature."""
    support = tuple(target.states()) if hasattr(target, 'states') else range(1 << target.width)
    masses = {state: target.log_density(state, temperature) for state in support}
    normalizer = logsumexp(masses.values())
    observed = set(population.states)
    return fsum(exp(masses[state] - normalizer) for state in support if state not in observed)
