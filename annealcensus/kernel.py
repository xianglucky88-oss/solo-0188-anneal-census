"""Metropolis mutation invariant for the current tempered target."""
from math import exp
from .population import Population


def acceptance(target, left, right, temperature):
    ratio = target.log_density(right, temperature) - target.log_density(left, temperature)
    return exp(min(0.0, ratio))


class MutationCursor:
    """Position inside one kernel sweep block, resumable after any proposal.

    The flat proposal position follows ``for particle; for sweep`` order, so a
    cursor driven to completion draws from the generator in exactly the same
    sequence as :func:`mutate`. No proposal is ever drawn twice because the
    cursor only moves forward and stores each accepted state inline.
    """

    def __init__(self, target, population, temperature, proposal, sweeps, random):
        if type(sweeps) is not int or sweeps < 0:
            raise ValueError('invalid mutation sweep count')
        self._target = target
        self._population = population
        self._temperature = temperature
        self._proposal = proposal
        self._sweeps = sweeps
        self._random = random
        self._states = list(population.states)
        self._accepted = 0
        self._position = 0

    @classmethod
    def resume(cls, target, population, temperature, proposal, sweeps, random, states, accepted, position):
        """Rebuild a cursor without drawing from the generator."""
        cursor = cls(target, population, temperature, proposal, sweeps, random)
        if (len(states) != len(population.states) or
                not 0 <= position <= len(population.states) * sweeps or
                not 0 <= accepted <= position):
            raise ValueError('invalid mutation cursor position')
        cursor._states = list(states)
        cursor._accepted = accepted
        cursor._position = position
        return cursor

    @property
    def planned(self):
        return len(self._population.states) * self._sweeps

    @property
    def position(self):
        return self._position

    @property
    def accepted(self):
        return self._accepted

    @property
    def complete(self):
        return self._position >= self.planned

    def step(self):
        """Attempt exactly one proposal."""
        if self.complete:
            raise ValueError('mutation block already complete')
        particle, _ = divmod(self._position, self._sweeps)
        state = self._states[particle]
        next_state = self._proposal.draw(state, self._target.width, self._random)
        if self._random.random() < acceptance(self._target, state, next_state, self._temperature):
            self._states[particle] = next_state
            self._accepted += 1
        self._position += 1

    def drive(self, allowance):
        """Attempt proposals until the allowance is spent or the block ends.

        ``allowance=None`` means no per-relay cap. Returns whether the block
        completed; the number actually drawn never exceeds the allowance.
        """
        if allowance is not None and (type(allowance) is not int or allowance < 0):
            raise ValueError('proposal allowance must be a nonnegative integer or None')
        while not self.complete and (allowance is None or allowance > 0):
            self.step()
            if allowance is not None:
                allowance -= 1
        return self.complete

    def finish(self):
        if not self.complete:
            raise ValueError('mutation block is not complete')
        return (Population(tuple(self._states), self._population.ancestors,
                           self._population.log_weights), self._accepted)

    def snapshot(self):
        """Mutable cursor state plus the exact generator position."""
        return (tuple(self._states), self._accepted, self._position, self._random.getstate())

    def restore(self, snapshot):
        states, accepted, position, random_state = snapshot
        self._states = list(states)
        self._accepted = accepted
        self._position = position
        self._random.setstate(random_state)


def mutate(target, population, temperature, proposal, sweeps, random):
    cursor = MutationCursor(target, population, temperature, proposal, sweeps, random)
    cursor.drive(None)
    return cursor.finish()
