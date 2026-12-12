"""Start particles from the prior restricted to the legal domain.

Initialization uses exactly one caller-supplied quantile per particle.  The
device therefore offers exactly ``particles`` initialization opportunities
regardless of how small the legal domain's prior mass is.  The relative share
of each legal state under the original prior decides the quantile buckets, and
the starting weights are normalized *within* the domain, so the evidence chain
starts from the conditional prior rather than the unrestricted prior.
"""
from .domain import DomainSampler, check_nonempty
from .population import Population
from .weights import uniform


def initialize(target, particles, random):
    weights = uniform(particles)
    if target.domain is None:
        return Population(tuple(target.prior.draw(random) for _ in range(particles)),
                          tuple(range(particles)), weights)
    check_nonempty(target.domain)
    sampler = DomainSampler(target.domain, target.prior)
    states = tuple(sampler.state_at_quantile(random.random()) for _ in range(particles))
    return Population(states, tuple(range(particles)), weights)


def initialize_from(target, quantiles, domain=None):
    """Build a domain-local initial population from caller-supplied quantiles.

    Used by the stationing workflow: a calling device may draw the device
    quantiles once and hand the same values to every station, so the merged
    result matches centralized execution on the same legal domain.  Quantiles
    are consumed in the given order, one per particle.
    """
    if domain is None:
        domain = target.domain
    if domain is None:
        raise ValueError('domain-local initialization requires a legal domain')
    values = tuple(quantiles)
    if not values:
        raise ValueError('at least one initialization quantile required')
    check_nonempty(domain)
    sampler = DomainSampler(domain, target.prior)
    states = tuple(sampler.state_at_quantile(value) for value in values)
    return Population(states, tuple(range(len(states))), uniform(len(states)))
