"""Stable log-space reductions for normalized and unnormalized masses."""
from math import exp, fsum, log


def logsumexp(values):
    values = tuple(values)
    peak = max(values, default=float('-inf'))
    if peak == float('-inf'):
        return peak
    return peak + log(fsum(exp(value - peak) for value in values))
