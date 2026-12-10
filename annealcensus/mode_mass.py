"""Estimate hard-region mass while retaining the posterior conditioning domain."""
from math import fsum
from .weights import linear


def mass(population, predicate):
    return fsum(w for s, w in zip(population.states, linear(population.log_weights)) if predicate(s))
