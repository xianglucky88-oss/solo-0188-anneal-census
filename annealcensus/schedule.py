"""Choose a temperature increase from conditional ESS via monotone bisection."""
from dataclasses import dataclass
from .ess import conditional_fraction


@dataclass(frozen=True)
class Schedule:
    fraction: float = 0.8
    resolution: float = 1e-10

    def __post_init__(self):
        if not 0 < self.fraction < 1 or not 1e-14 <= self.resolution <= .1:
            raise ValueError('invalid temperature schedule')

    def next(self, temperature, weights, scores):
        if not 0 <= temperature <= 1:
            raise ValueError('invalid starting temperature')
        remaining = 1 - temperature
        if conditional_fraction(weights, scores, remaining) >= self.fraction:
            return 1.0
        low, high = 0.0, remaining
        while high - low > self.resolution:
            middle = (low + high) / 2
            if conditional_fraction(weights, scores, middle) >= self.fraction:
                low = middle
            else:
                high = middle
        return temperature + low
