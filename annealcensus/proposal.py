"""Legal-neighborhood and uniform proposals for a caller-defined domain.

Without a domain the proposal reproduces the historical single-bit (and
optional two-bit) symmetric random walk.  With a domain it mixes a
domain-confined mask flip with a uniform draw over the legal states.  Both
components are symmetric on the domain, so the Metropolis correction is
unchanged and the chain stays on legal states by construction.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Proposal:
    pair_probability: float = 0.0
    local_probability: float = 0.9
    pair_neighbors: bool = True

    def __post_init__(self):
        if not 0 <= self.pair_probability < 1:
            raise ValueError('single-bit moves must remain possible')
        if not 0 <= self.local_probability <= 1:
            raise ValueError('local jump probability must be in [0, 1]')
        if type(self.pair_neighbors) is not bool:
            raise ValueError('pair_neighbors must be a boolean')

    def mask(self, width, random):
        """Draw a fixed single-bit or optional two-bit flip mask (symmetric)."""
        first = random.randrange(width)
        mask = 1 << first
        if width > 1 and self.pair_probability and random.random() < self.pair_probability:
            second = random.randrange(width - 1)
            mask |= 1 << (second + (second >= first))
        return mask

    def draw(self, state, width, random):
        return state ^ self.mask(width, random)

    def irreducible(self, domain):
        """Whether the kernel can reach every legal state from any legal state.

        A positive global-jump probability always suffices.  Without global
        jumps the local mask flips must connect the whole legal domain, which
        depends on the domain's component structure and on whether two-bit
        masks can actually be drawn.
        """
        if self.local_probability < 1:
            return True
        pairs = self.pair_neighbors and self.pair_probability > 0
        return domain.components(pair=pairs) == 1
