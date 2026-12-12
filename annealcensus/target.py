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

    def local_log_density(self, state, temperature):
        """Unnormalized log density with the constant energy kept out of the float."""
        if not 0 <= temperature <= 1:
            raise ValueError('temperature must be in [0, 1]')
        return self.prior.log_mass(state) + temperature * self.potential.relative(state)

    def log_density(self, state, temperature):
        """Absolute unnormalized log density in ordinary numeric form."""
        return self.local_log_density(state, temperature) + temperature * self.potential.offset

    def local_log_density_difference(self, left, right, temperature):
        """Exact log-density difference; the large constant cancels before subtraction."""
        if not 0 <= temperature <= 1:
            raise ValueError('temperature must be in [0, 1]')
        return (temperature * self.potential.difference(left, right) +
                (self.prior.log_mass(left) - self.prior.log_mass(right)))

    def potential_difference(self, left, right):
        """State-dependent potential difference, independent of the constant term."""
        return self.potential.difference(left, right)

    def posterior_difference(self, left, right, temperature=1.0):
        """Exact enumerable posterior mass difference between two selected states."""
        from .exact import posterior_difference
        return posterior_difference(self, left, right, temperature)
