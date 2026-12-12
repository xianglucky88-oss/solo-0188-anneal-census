"""Exact thermodynamic score moments for small finite targets."""
from math import fsum
from .bits import states
from .logs import logsumexp
from .weights import linear


def moments(target, temperature):
    support = states(target.width)
    local = tuple(target.local_log_density(s, temperature) for s in support)
    weights = linear(tuple(value - logsumexp(local) for value in local))
    # The constant shifts the mean but not the spread; taking it out first keeps
    # the variance resolved at the state scale.
    scores = tuple(target.potential.relative(s) for s in support)
    first = fsum(w*s for w,s in zip(weights, scores))
    variance = fsum(w*(s-first)**2 for w,s in zip(weights, scores))
    return target.potential.offset + first, variance
