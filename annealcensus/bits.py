"""Enumerate the finite support and extract active variable indices."""


def states(width):
    return range(1 << width)


def active(state):
    while state:
        bit = state & -state
        yield bit.bit_length() - 1
        state ^= bit


def check_state(state, width):
    if type(state) is not int or not 0 <= state < (1 << width):
        raise ValueError('state is outside the finite support')
    return state
