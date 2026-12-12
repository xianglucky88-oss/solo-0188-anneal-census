"""Estimate hard-region mass while retaining the posterior conditioning domain."""
from math import fsum

from .weights import linear


def mass(population, predicate):
    """Posterior mass of the particles whose state satisfies ``predicate``.

    The predicate is evaluated on the particle states, which already live in
    the legal domain, so no mass is lost to illegal states.
    """
    return fsum(w for s, w in zip(population.states, linear(population.log_weights)) if predicate(s))


def legal_mass(population, domain):
    """Fraction of posterior mass sitting on states of ``domain``."""
    return mass(population, domain.contains)
