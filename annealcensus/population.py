"""Immutable particles with initial ancestor identities and normalized weights."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Population:
    states: tuple
    ancestors: tuple
    log_weights: tuple

    def __post_init__(self):
        states, ancestors, log_weights = tuple(self.states), tuple(self.ancestors), tuple(self.log_weights)
        if not states or len(states) != len(ancestors) or len(states) != len(log_weights):
            raise ValueError('particle arrays must be nonempty and aligned')
        object.__setattr__(self, 'states', states)
        object.__setattr__(self, 'ancestors', ancestors)
        object.__setattr__(self, 'log_weights', log_weights)
