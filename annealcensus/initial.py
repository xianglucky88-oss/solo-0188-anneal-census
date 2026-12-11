"""Start particles from the normalized reference with unique lineage IDs."""
from .population import Population
from .weights import uniform


def initialize(target, particles, random):
    weights = uniform(particles)
    states = tuple(target.prior.draw(random) for _ in range(particles))
    identities = tuple(f'founder-{index:06d}' for index in range(particles))
    return Population(states, tuple(range(particles)), weights, identities)
