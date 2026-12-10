"""Single-bit and optional two-bit symmetric neighborhood proposals."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Proposal:
    pair_probability: float = 0.0

    def __post_init__(self):
        if not 0 <= self.pair_probability < 1:
            raise ValueError('single-bit moves must remain possible')

    def draw(self, state, width, random):
        first = random.randrange(width)
        mask = 1 << first
        if width > 1 and self.pair_probability and random.random() < self.pair_probability:
            second = random.randrange(width - 1)
            mask |= 1 << (second + (second >= first))
        return state ^ mask
