"""Power-posterior targets with a normalized reference at zero temperature.

A target may carry a caller-defined legal domain.  States outside that domain
have zero density at every temperature, so exact enumeration, the Metropolis
kernel and the particle ledger all share one definition of legality.
"""
from dataclasses import dataclass

from .domain import TINY_MASS, Domain, resolve


@dataclass(frozen=True, init=False)
class Target:
    prior: object
    potential: object
    domain: object

    def __init__(self, prior, potential, domain=None, *, legal=None, legal_states=None):
        if domain is not None and (legal is not None or legal_states is not None):
            raise ValueError('pass a legal rule, a legal state set, or a domain, not several')
        if prior.width != len(potential.unary):
            raise ValueError('prior and potential have different dimensions')
        if legal is not None:
            domain = Domain.build(prior.width, legal)
        elif legal_states is not None:
            domain = resolve(prior.width, domain=legal_states)
        elif domain is not None:
            domain = resolve(prior.width, domain=domain)
        if domain is not None:
            if not isinstance(domain, Domain):
                raise ValueError('target domain must be a Domain')
            if domain.width != prior.width:
                raise ValueError('legal domain and target have different dimensions')
        object.__setattr__(self, 'prior', prior)
        object.__setattr__(self, 'potential', potential)
        object.__setattr__(self, 'domain', domain)

    @classmethod
    def restricted(cls, prior, potential, legal):
        """Build a target whose legal states are chosen by a caller predicate."""
        return cls(prior, potential, legal=legal)

    @property
    def width(self):
        return self.prior.width

    @property
    def unrestricted(self):
        return self.domain is None or self.domain.complete

    def status(self, tiny_mass=TINY_MASS):
        """Classify the run domain: unrestricted, restricted, tiny or empty."""
        if self.domain is None:
            return 'unrestricted'
        return self.domain.status(self.prior, tiny_mass)

    def legal(self, state):
        """Whether ``state`` belongs to the run's legal domain."""
        if type(state) is not int or not 0 <= state < 1 << self.width:
            return False
        return self.domain is None or self.domain.contains(state)

    def log_density(self, state, temperature):
        if not 0 <= temperature <= 1:
            raise ValueError('temperature must be in [0, 1]')
        if self.domain is not None and not self.domain.contains(state):
            return float('-inf')
        return self.prior.log_mass(state) + temperature * self.potential.score(state)

    def log_reference(self, state):
        """Log reference density: legal states weighted by the original prior."""
        if self.domain is not None and not self.domain.contains(state):
            return float('-inf')
        return self.prior.log_mass(state)

    def log_domain_mass(self):
        """Log prior mass of the legal domain under the original prior."""
        if self.domain is None:
            return 0.0
        return self.domain.log_mass(self.prior)

    def domain_report(self, tiny_mass=TINY_MASS):
        """State count, prior mass and status of the legal domain."""
        if self.domain is None:
            return {'states': 1 << self.width, 'log_mass': 0.0, 'mass': 1.0, 'status': 'unrestricted'}
        return self.domain.report(self.prior, tiny_mass)

    def states(self):
        """Enumerated legal states, in increasing integer order."""
        if self.domain is None:
            return range(1 << self.width)
        return self.domain.states
