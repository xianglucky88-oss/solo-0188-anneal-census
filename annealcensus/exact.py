"""Enumerate the finite reference target for independent posterior validation."""
from math import exp, expm1
from .bits import check_state, states
from .logs import logsumexp
from .marginal import summary


def local_normalizer(target, temperature=1.0):
    """Log normalizer without the constant energy, computed at the state scale."""
    return logsumexp(tuple(target.local_log_density(state, temperature) for state in states(target.width)))


def exact(target, temperature=1.0):
    support = states(target.width)
    local = tuple(target.local_log_density(state, temperature) for state in support)
    # The constant energy is the same for every state, so it factors out of the
    # normalizer and is added back once at the full absolute magnitude.
    normalization = logsumexp(local)
    value = normalization + temperature * target.potential.offset
    log_weights = tuple(entry - normalization for entry in local)
    return value, summary(support, log_weights, target.width)


def posterior(target, temperature=1.0):
    """Enumerate the normalized reference posterior in ordinary numeric form."""
    _, measured = exact(target, temperature)
    return measured


def posterior_mass(target, state, temperature=1.0):
    """Exact posterior mass of one selected state."""
    check_state(state, target.width)
    log_mass = target.local_log_density(state, temperature) - local_normalizer(target, temperature)
    return exp(log_mass)


def posterior_difference(target, left, right, temperature=1.0):
    """Exact posterior mass of ``left`` minus that of ``right``.

    The log ratio of the two masses is formed from the state-dependent
    densities so the large constant cancels first, and ``expm1`` keeps the
    relative resolution of a tiny difference at the mass scale.
    """
    check_state(left, target.width)
    check_state(right, target.width)
    normalizer = local_normalizer(target, temperature)
    log_ratio = target.local_log_density_difference(left, right, temperature)
    base = target.local_log_density(right, temperature) - normalizer
    return exp(base) * expm1(log_ratio)
