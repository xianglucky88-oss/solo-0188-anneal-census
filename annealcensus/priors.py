"""Product Bernoulli priors with exact support and independent sampling."""
from dataclasses import dataclass
from math import log, log1p, fsum
from .bits import check_state


@dataclass(frozen=True)
class Prior:
    probabilities: tuple

    def __post_init__(self):
        values = tuple(float(x) for x in self.probabilities)
        if not 1 <= len(values) <= 16 or not all(0 < x < 1 for x in values):
            raise ValueError('one to sixteen full-support Bernoulli probabilities required')
        object.__setattr__(self, 'probabilities', values)

    @property
    def width(self):
        return len(self.probabilities)

    def log_mass(self, state):
        check_state(state, self.width)
        return fsum(log(p) if state & (1 << i) else log1p(-p) for i, p in enumerate(self.probabilities))

    def draw(self, random):
        return sum(1 << i for i, p in enumerate(self.probabilities) if random.random() < p)
