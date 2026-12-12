"""Metropolis moves restricted to the mobile bits.

The proposal flips one (or, with probability ``pair_probability``, two) mobile
variables drawn uniformly.  Restricting the symmetric neighborhood preserves
the invariant full-model tempered distribution, hence the held-bit marginal of
the original model at every temperature.  Randomness is addressed by particle
identity and leg through :mod:`annealcensus.per_particle`, so a shard executes
exactly the same accept/reject chain as the centralized batch.
"""
from math import exp
from .per_particle import particle_stream
from .population import Population
from .role import BitRoles


def _draw_mobile(proposal, roles, mobile_packed, stream):
    mobile = roles.mobile
    first = stream.randrange(len(mobile))
    mask = 1 << first
    if len(mobile) > 1 and proposal.pair_probability and stream.random() < proposal.pair_probability:
        second = stream.randrange(len(mobile) - 1)
        mask |= 1 << (second + (second >= first))
    return mobile_packed ^ mask


def mobile_acceptance(target, roles, state, next_mobile_packed, temperature):
    proposal_state = roles.with_mobile(state, next_mobile_packed)
    ratio = target.log_density(proposal_state, temperature) - target.log_density(state, temperature)
    return exp(min(0.0, ratio)), proposal_state


def mobile_mutate(target, roles, population, temperature, proposal, sweeps, seed, leg,
                  identities=None):
    """Sweep particles using an identity-addressed random stream.

    ``identities`` gives the stable particle identity bound to each array
    position.  When omitted it defaults to the array position.  A deployment
    that reorders or resamples particles passes the identity each particle
    carried before that operation, so every move draws the same accept/reject
    sequence it would have drawn in the centralized batch.
    """
    if not isinstance(roles, BitRoles):
        raise ValueError('roles must be a BitRoles declaration')
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    if identities is None:
        identities = tuple(range(len(population.states)))
    identities = tuple(identities)
    if len(identities) != len(population.states):
        raise ValueError('identities must align with the particle array')
    output, accepted, proposed = [], 0, 0
    for position, state in enumerate(population.states):
        stream = particle_stream(seed, identities[position], leg)
        mobile_packed = roles.mobile_of(state)
        for _ in range(sweeps):
            candidate = _draw_mobile(proposal, roles, mobile_packed, stream)
            proposed += 1
            probability, proposal_state = mobile_acceptance(target, roles, state, candidate, temperature)
            if stream.random() < probability:
                mobile_packed, state = candidate, proposal_state
                accepted += 1
        output.append(state)
    return Population(tuple(output), population.ancestors, population.log_weights), accepted, proposed
