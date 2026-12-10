"""Enumerate the finite reference target for independent posterior validation."""
from .bits import states
from .logs import logsumexp
from .marginal import summary


def exact(target, temperature=1.0):
    support = states(target.width)
    log_weights = tuple(target.log_density(state, temperature) for state in support)
    value = logsumexp(log_weights)
    return value, summary(support, log_weights, target.width)
