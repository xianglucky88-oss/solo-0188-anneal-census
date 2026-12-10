"""Power-posterior targets with a normalized reference at zero temperature."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    prior: object
    potential: object

    def __post_init__(self):
        if self.prior.width != len(self.potential.unary):
            raise ValueError('prior and potential have different dimensions')

    @property
    def width(self):
        return self.prior.width

    def log_density(self, state, temperature):
        if not 0 <= temperature <= 1:
            raise ValueError('temperature must be in [0, 1]')
        return self.prior.log_mass(state) + temperature * self.potential.score(state)
