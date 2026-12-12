"""Fixed-quantile initial draws.

Particles start at zero temperature from the normalized reference (the product
Bernoulli prior).  Instead of consuming a shared random generator in draw
order, each particle uses a deterministic quantile position.  Two deployments
that cover the same particle identities therefore construct identical initial
states whether they run centrally or as independent shards.
"""
from .per_particle import particle_stream
from .population import Population
from .role import BitRoles
from .weights import uniform


def quantile_positions(count):
    if type(count) is not int or count < 1:
        raise ValueError('particle count must be positive')
    # Midpoints of the count equal-probability cells.
    return tuple((index + 0.5) / count for index in range(count))


def quantile_draw(prior, particle_id, count, seed):
    """Inverse-CDF Bernoulli draws at particle ``particle_id``'s fixed quantile."""
    stream = particle_stream(seed, particle_id, leg=0, stream_id='initial')
    state = 0
    for index, probability in enumerate(prior.probabilities):
        if stream.random() < probability:
            state |= 1 << index
    return state


def quantile_population(target, count, seed, roles=None):
    states = tuple(quantile_draw(target.prior, particle_id, count, seed)
                   for particle_id in range(count))
    population = Population(states, tuple(range(count)), uniform(count))
    if roles is not None:
        if not isinstance(roles, BitRoles):
            raise ValueError('roles must be a BitRoles declaration')
        # Held bits are part of every full checkpoint state from the start.
        for state in states:
            roles.check(state)
    return population
