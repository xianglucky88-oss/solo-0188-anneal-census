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


def linear(log_weights):
    normalizer = logsumexp(log_weights)
    return tuple(exp(w - normalizer) for w in log_weights)


def reweight_global(log_weights, scores, delta, centered_normalizer, peak):
    """Reweight a shard against the batch centered normalizer.

    ``centered_normalizer`` is ``logsumexp_i(w_i + d(s_i - peak))`` computed
    over the whole batch with the common batch ``peak`` removed, matching the
    normalizer returned by :func:`reweight`.  Every shard must pass that same
    batch peak so the normalized weights equal the centralized ones.
    """
    return tuple(w + delta * (score - peak) - centered_normalizer
                 for w, score in zip(log_weights, scores, strict=True))


def global_normalizer(log_weights, scores, delta, peak):
    """Centered log normalizer over one full batch (peak term omitted)."""
    return logsumexp(tuple(w + delta * (score - peak)
                           for w, score in zip(log_weights, scores, strict=True)))
