"""Binary energy with distinct pair factors and bounded finite coefficients."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, fsum
from .bits import active, check_state


@dataclass(frozen=True)
class Potential:
    unary: tuple
    pairs: tuple = ()
    offset: float = 0.0

    def __post_init__(self):
        unary = tuple(map(float, self.unary))
        if not 1 <= len(unary) <= 16:
            raise ValueError('invalid energy dimension')
        pairs = {}
        for left, right, coefficient in self.pairs:
            if any(type(x) is not int for x in (left, right)) or not 0 <= left < right < len(unary):
                raise ValueError('pair must be in increasing variable order')
            if (left, right) in pairs:
                raise ValueError('duplicate pair factor')
            pairs[left, right] = float(coefficient)
        offset = float(self.offset)
        if any(not isfinite(x) or abs(x) > 1e8 for x in (offset, *unary, *pairs.values())):
            raise ValueError('energy coefficient outside supported range')
        object.__setattr__(self, 'unary', unary)
        object.__setattr__(self, 'pairs', tuple((i, j, v) for (i, j), v in sorted(pairs.items())))
        object.__setattr__(self, 'offset', offset)

    def score(self, state):
        check_state(state, len(self.unary))
        return self.offset + self.relative(state)

    def relative(self, state):
        """State-dependent energy without the constant, evaluated at state scale."""
        check_state(state, len(self.unary))
        return fsum(self.unary[i] for i in active(state)) + fsum(
            coefficient for i, j, coefficient in self.pairs if state & (1 << i) and state & (1 << j))

    def difference(self, left, right):
        """Exact ``score(left) - score(right)`` with the constant canceling first.

        Each coefficient is differenced in exact rational form per active bit,
        so a small gap between two states stays exact even next to a large
        constant or large shared terms.
        """
        check_state(left, len(self.unary))
        check_state(right, len(self.unary))

        def exact_relative(state):
            total = Fraction(0)
            for i in active(state):
                total += Fraction(self.unary[i])
            for i, j, coefficient in self.pairs:
                if state & (1 << i) and state & (1 << j):
                    total += Fraction(coefficient)
            return total

        return float(exact_relative(left) - exact_relative(right))
