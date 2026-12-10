"""Posterior bit, pair and cardinality measurements from weighted states."""
from math import fsum
from .bits import active, check_state
from .weights import linear


def summary(states, log_weights, width):
    weights = linear(log_weights)
    bits = [[] for _ in range(width)]
    count = [[] for _ in range(width + 1)]
    pairs = {(i, j): [] for i in range(width) for j in range(i + 1, width)}
    for state, weight in zip(states, weights, strict=True):
        selected = tuple(active(check_state(state, width)))
        count[len(selected)].append(weight)
        for j, bit in enumerate(selected):
            bits[bit].append(weight)
            for other in selected[j+1:]:
                pairs[bit, other].append(weight)
    return {'bits': tuple(map(fsum, bits)), 'count': tuple(map(fsum, count)),
            'pairs': {index: fsum(items) for index, items in pairs.items()}}
