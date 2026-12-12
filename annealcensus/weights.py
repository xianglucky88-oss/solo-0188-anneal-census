"""Maintain normalized log weights and publish a distinct evidence increment."""
from math import exp, log
from .logs import logsumexp


def uniform(size):
    if type(size) is not int or size < 1:
        raise ValueError('positive number of weights required')
    return (-log(size),) * size


def reweight(log_weights, scores, delta):
    peak = max(scores)
    combined = tuple(w + delta * (score - peak) for w, score in zip(log_weights, scores, strict=True))
    normalization = logsumexp(combined)
    return tuple(w - normalization for w in combined), delta * peak + normalization


def relative_increment(log_weights, relative_scores, delta):
    """Reweight against state-dependent energy alone and publish its increment.

    The common constant of the potential is omitted, so the increment stays at
    the magnitude of the state differences instead of inheriting a large offset.
    """
    peak = max(relative_scores)
    combined = tuple(w + delta * (score - peak) for w, score in zip(log_weights, relative_scores, strict=True))
    normalization = logsumexp(combined)
    return tuple(w - normalization for w in combined), delta * peak + normalization


def linear(log_weights):
    normalizer = logsumexp(log_weights)
    return tuple(exp(w - normalizer) for w in log_weights)
