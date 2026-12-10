"""Combine repeated evidence estimates in linear, rather than logarithmic, units."""
from math import exp, fsum, log, sqrt


def combine(log_evidence):
    values = tuple(log_evidence)
    if not values:
        raise ValueError('at least one evidence estimate required')
    top = max(values)
    relative = tuple(exp(value - top) for value in values)
    mean = fsum(relative) / len(relative)
    error = None
    if len(relative) > 1:
        variance = fsum((value - mean)**2 for value in relative) / (len(relative) - 1)
        error = sqrt(variance / len(relative)) / mean
    return top + log(mean), error
