"""Enumerate the finite reference target for independent posterior validation.

Only legal states are enumerated.  ``temperature=0`` is the original prior
conditioned on the legal domain, so the reference normalizer at zero is the
domain's prior mass rather than one.  The evidence chain published by the
annealer is measured against exactly that reference.
"""
from .bits import states
from .logs import logsumexp
from .marginal import summary


def exact(target, temperature=1.0):
    support = tuple(target.states()) if hasattr(target, 'states') else states(target.width)
    if not support:
        raise ValueError('exact reference requires a nonempty legal domain')
    log_weights = tuple(target.log_density(state, temperature) for state in support)
    value = logsumexp(log_weights)
    return value, summary(support, log_weights, target.width)
