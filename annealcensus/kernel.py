"""Metropolis mutation invariant for the current tempered target.

Without a legal domain the kernel keeps the historical single-bit and
optional two-bit random-walk behavior.  With a legal domain every proposal is
drawn from a distribution that is symmetric *on that domain*: a fixed
single/two-bit mask that may leave the domain collapses to a self-loop, and a
uniform draw over the legal states with the remaining probability keeps the
chain irreducible.  The mixture is symmetric, so the ordinary Metropolis
ratio preserves the restricted tempered target.
"""
from math import exp

from .population import Population


def acceptance(target, left, right, temperature, domain=None):
    if domain is not None and not (domain.contains(left) and domain.contains(right)):
        return 0.0
    ratio = target.log_density(right, temperature) - target.log_density(left, temperature)
    return exp(min(0.0, ratio))


def local_step(target, state, temperature, proposal, random, domain):
    """One domain-confined step: legal mask flips, illegal masks self-loop.

    The mask distribution does not depend on ``state``, so the proposal is
    symmetric on the legal domain and the Metropolis correction preserves the
    target restricted to it.  Returns ``(state, accepted)``.
    """
    candidate = state ^ proposal.mask(domain.width, random)
    if not domain.contains(candidate):
        return state, False
    if random.random() < acceptance(target, state, candidate, temperature, domain):
        return candidate, True
    return state, False


def legal_step(target, state, temperature, proposal, random, domain):
    """One step of the domain kernel, always returning a legal state.

    With probability ``local_probability`` the move is a domain-confined mask
    flip; otherwise the particle jumps to a uniformly drawn legal state.  The
    global component guarantees that every legal state with positive target
    mass can be reached, even when local flips cannot cross the legal domain.
    Returns ``(state, accepted)``.
    """
    if random.random() >= proposal.local_probability:
        candidate = domain.draw(random)
        if candidate == state:
            return state, False
        if random.random() < acceptance(target, state, candidate, temperature, domain):
            return candidate, True
        return state, False
    return local_step(target, state, temperature, proposal, random, domain)


def mutate(target, population, temperature, proposal, sweeps, random, domain=None):
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    output, accepted = [], 0
    if domain is None:
        for state in population.states:
            for _ in range(sweeps):
                next_state = proposal.draw(state, target.width, random)
                if random.random() < acceptance(target, state, next_state, temperature):
                    state = next_state
                    accepted += 1
            output.append(state)
    else:
        if any(not domain.contains(state) for state in population.states):
            raise ValueError('mutation received an illegal starting state')
        for state in population.states:
            for _ in range(sweeps):
                state, moved = legal_step(target, state, temperature, proposal, random, domain)
                accepted += moved
            output.append(state)
    return Population(tuple(output), population.ancestors, population.log_weights), accepted
