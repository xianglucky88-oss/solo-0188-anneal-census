"""Independent exact decomposition by one selected binary feature."""
from .bits import states
from .logs import logsumexp


def split(target, feature, temperature=1):
    if type(feature) is not int or not 0 <= feature < target.width:
        raise ValueError('feature outside target')
    sides = [[], []]
    for state in states(target.width):
        sides[(state >> feature) & 1].append(target.log_density(state, temperature))
    return tuple(logsumexp(side) for side in sides)
