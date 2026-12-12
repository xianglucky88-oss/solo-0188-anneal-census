"""Single-bit, two-bit and caller-declared proposals on the finite support."""
from dataclasses import dataclass
from math import isclose, isfinite


@dataclass(frozen=True, init=False)
class Proposal:
    """A proposal on the finite support.

    Without a declared table this is the original symmetric rule: choose one
    bit uniformly and optionally flip a second uniformly chosen bit.  A caller
    that needs state- and temperature-dependent directions can instead declare
    the complete transition probabilities (keyword ``transitions``, ``table``
    or ``probabilities``):

    * a callable ``f(state, width, temperature) -> row``, or
    * a mapping ``{state: row}`` / ``{(state, temperature): row}``, or
    * a sequence indexed by state whose entries are rows.

    A row is either ``{target_state: probability}`` or a sequence of
    ``1 << width`` probabilities indexed by target state.  Every row must be
    nonnegative and sum to one; these are the probabilities actually used by
    the kernel, never silently renormalized.
    """

    pair_probability: float = 0.0
    transitions: object = None

    def __init__(self, pair_probability=0.0, transitions=None, *, table=None, probabilities=None):
        declared = [value for value in (transitions, table, probabilities) if value is not None]
        if len(declared) > 1:
            raise ValueError('declare the proposal transition probabilities once')
        if declared:
            value = declared[0]
        elif not isinstance(pair_probability, (int, float)):
            value, pair_probability = pair_probability, 0.0
        else:
            value = None
        object.__setattr__(self, 'pair_probability', pair_probability)
        object.__setattr__(self, 'transitions', value)
        self.__post_init__()

    def __post_init__(self):
        if not 0 <= self.pair_probability < 1:
            raise ValueError('single-bit moves must remain possible')
        declared = self.transitions
        if declared is not None and self.pair_probability:
            raise ValueError('declare transitions or pair_probability, not both')
        if declared is not None and not callable(declared) and not hasattr(declared, '__getitem__'):
            raise ValueError('declared transitions must be callable or indexable')
        if isinstance(declared, (str, bytes)):
            raise ValueError('declared transitions must be callable or indexable')

    @classmethod
    def from_table(cls, table, pair_probability=0.0):
        """Build a proposal from a caller-declared transition table."""
        return cls(pair_probability=pair_probability, table=table)

    def _row(self, state, width, temperature):
        declared = self.transitions
        if callable(declared):
            row = declared(state, width, temperature)
        else:
            try:
                if isinstance(declared, dict) and (state, temperature) in declared:
                    row = declared[state, temperature]
                else:
                    row = declared[state]
            except (KeyError, IndexError) as error:
                raise ValueError('missing declared proposal probabilities for a state') from error
        if callable(row):
            row = row(width, temperature)
        if isinstance(row, dict):
            items = row.items()
        else:
            entries = tuple(row)
            if entries and all(isinstance(entry, tuple) and len(entry) == 2 for entry in entries):
                items = entries
            else:
                if len(entries) != 1 << width:
                    raise ValueError('declared proposal row must cover the finite support')
                items = ((target, probability) for target, probability in enumerate(entries) if probability)
        table = {}
        for target, probability in items:
            if type(target) is not int or not 0 <= target < (1 << width):
                raise ValueError('declared proposal target is outside the finite support')
            if (type(probability) not in (int, float) or not isfinite(probability) or probability < 0):
                raise ValueError('declared proposal probabilities must be finite and nonnegative')
            if probability:
                if target in table:
                    raise ValueError('duplicate declared proposal target')
                table[target] = float(probability)
        if not isclose(sum(table.values()), 1.0, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError('declared proposal probabilities must sum to one')
        return table

    def probabilities(self, state, width, temperature=1.0):
        """Return the nonzero transition probabilities out of ``state``."""
        if type(width) is not int or width < 1:
            raise ValueError('invalid proposal width')
        if type(state) is not int or not 0 <= state < (1 << width):
            raise ValueError('proposal state is outside the finite support')
        if self.transitions is not None:
            return self._row(state, width, temperature)
        return self._symmetric(state, width)

    def probability(self, state, target, width, temperature=1.0):
        """Return the probability actually used for the move ``state -> target``."""
        if self.transitions is None:
            if type(state) is not int or not 0 <= state < (1 << width) or type(width) is not int or width < 1:
                raise ValueError('proposal state or width is outside the finite support')
            return self._symmetric_probability(state, target, width)
        return self.probabilities(state, width, temperature).get(target, 0.0)

    def _symmetric_probability(self, state, target, width):
        if type(target) is not int or not 0 <= target < (1 << width):
            return 0.0
        if width == 1:
            return 1.0 if target == state ^ 1 else 0.0
        bits = (state ^ target).bit_count()
        if bits == 1:
            return (1 - self.pair_probability) / width
        if bits == 2:
            return 2 * self.pair_probability / (width * (width - 1))
        return 0.0

    def _symmetric(self, state, width):
        if width == 1:
            return {state ^ 1: 1.0}
        single = (1 - self.pair_probability) / width
        moves = {state ^ (1 << bit): single for bit in range(width)} if single else {}
        if self.pair_probability:
            pair = 2 * self.pair_probability / (width * (width - 1))
            for first in range(width):
                for second in range(first + 1, width):
                    target = state ^ (1 << first) ^ (1 << second)
                    moves[target] = moves.get(target, 0.0) + pair
        return moves

    def draw(self, state, width, random, temperature=1.0):
        """Draw one target state using the caller's random source."""
        if self.transitions is None:
            first = random.randrange(width)
            mask = 1 << first
            if width > 1 and self.pair_probability and random.random() < self.pair_probability:
                second = random.randrange(width - 1)
                mask |= 1 << (second + (second >= first))
            return state ^ mask
        target, _ = self._sample(state, width, temperature, random)
        return target

    def _sample(self, state, width, temperature, random):
        table = self.probabilities(state, width, temperature)
        threshold = random.random()
        cumulative, last = 0.0, None
        for target, probability in table.items():
            cumulative += probability
            last = (target, probability)
            if threshold < cumulative:
                return target, probability
        if last is None:
            raise ValueError('declared proposal has no positive probability')
        return last

    def step(self, state, width, temperature, random):
        """Draw a target and report the forward probability actually used."""
        if self.transitions is None:
            target = self.draw(state, width, random, temperature)
            return target, self.probability(state, target, width, temperature)
        return self._sample(state, width, temperature, random)
