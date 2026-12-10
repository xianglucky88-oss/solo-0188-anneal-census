"""Effective sample size and monotone incremental weight degeneracy."""
from math import exp
from .logs import logsumexp


def effective(log_weights):
    normalization = logsumexp(log_weights)
    return min(len(log_weights), exp(2 * normalization - logsumexp(2*w for w in log_weights)))


def conditional_fraction(log_weights, scores, delta):
    # Center the incremental scores before doubling to limit cancellation.
    peak = max(scores)
    increments = tuple(delta * (score - peak) for score in scores)
    normal = logsumexp(log_weights)
    numerator = logsumexp(w + a for w, a in zip(log_weights, increments, strict=True))
    denominator = logsumexp(w + 2*a for w, a in zip(log_weights, increments, strict=True))
    return min(1.0, exp(2*numerator - denominator - normal))
