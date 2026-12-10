"""Exact thermodynamic score moments for small finite targets."""
from math import fsum
from .bits import states
from .weights import linear


def moments(target, temperature):
    support = states(target.width)
    weights = linear(tuple(target.log_density(s, temperature) for s in support))
    scores = tuple(target.potential.score(s) for s in support)
    first = fsum(w*s for w,s in zip(weights, scores))
    variance = fsum(w*(s-first)**2 for w,s in zip(weights, scores))
    return first, variance
