"""Start particles from the normalized reference with unique lineage IDs."""
from .population import Population
from .weights import uniform


def initialize(target, particles, random):
    weights = uniform(particles)
    return Population(tuple(target.prior.draw(random) for _ in range(particles)), tuple(range(particles)), weights)
