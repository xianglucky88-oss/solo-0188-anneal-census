"""Immutable particles with initial ancestor identities and normalized weights."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Population:
    states: tuple
    ancestors: tuple
    log_weights: tuple
    identities: tuple = ()

    def __post_init__(self):
        states, ancestors, log_weights = tuple(self.states), tuple(self.ancestors), tuple(self.log_weights)
        identities = tuple(str(identity) for identity in self.identities)
        if not states or len(states) != len(ancestors) or len(states) != len(log_weights):
            raise ValueError('particle arrays must be nonempty and aligned')
        if identities and len(identities) != len(states):
            raise ValueError('particle identities must align with the particle arrays')
        if len(set(identities)) != len(identities):
            raise ValueError('particle identities must be unique within a population')
        object.__setattr__(self, 'states', states)
        object.__setattr__(self, 'ancestors', ancestors)
        object.__setattr__(self, 'log_weights', log_weights)
        object.__setattr__(self, 'identities', identities)
