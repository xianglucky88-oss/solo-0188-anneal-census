"""Caller-declared bit roles.

A small set of *held* (report-only) variables is never touched by a move
deployment.  The remaining *mobile* bits carry every transition.  Full
checkpoints keep every bit for every particle; external handoff records pack
only the mobile values because held values never change and can be recovered
from the local held bank.
"""
from dataclasses import dataclass
from .bits import check_state


@dataclass(frozen=True)
class BitRoles:
    width: int
    held: tuple

    def __init__(self, width, held=()):
        if type(width) is not int or not 1 <= width <= 16:
            raise ValueError('width must be between one and sixteen')
        held = tuple(held)
        if any(type(i) is not int or not 0 <= i < width for i in held):
            raise ValueError('held index outside the declared model')
        if len(set(held)) != len(held):
            raise ValueError('held indices must be distinct')
        if len(held) >= width:
            raise ValueError('at least one mobile variable is required for a move deployment')
        object.__setattr__(self, 'width', width)
        object.__setattr__(self, 'held', tuple(sorted(held)))

    @property
    def mobile(self):
        return tuple(i for i in range(self.width) if i not in set(self.held))

    @property
    def mobile_mask(self):
        return sum(1 << i for i in self.mobile)

    @property
    def held_mask(self):
        return sum(1 << i for i in self.held)

    def check(self, state):
        check_state(state, self.width)
        return state

    def mobile_of(self, state):
        """Compact mobile value: mobile bit k is stored at compact position k."""
        self.check(state)
        packed = 0
        for position, index in enumerate(self.mobile):
            if state & (1 << index):
                packed |= 1 << position
        return packed

    def held_of(self, state):
        self.check(state)
        packed = 0
        for position, index in enumerate(self.held):
            if state & (1 << index):
                packed |= 1 << position
        return packed

    def combine(self, mobile_packed, held_packed):
        """Rebuild a full state from compact mobile and held representations."""
        state = 0
        for position, index in enumerate(self.mobile):
            if mobile_packed & (1 << position):
                state |= 1 << index
        for position, index in enumerate(self.held):
            if held_packed & (1 << position):
                state |= 1 << index
        self.check(state)
        return state

    def with_mobile(self, state, mobile_packed):
        """Replace only the mobile bits of a full state, keeping held bits."""
        return self.combine(mobile_packed, self.held_of(state))
