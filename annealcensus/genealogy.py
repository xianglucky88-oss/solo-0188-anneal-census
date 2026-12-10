"""Describe lineage collapse independently from present particle diversity."""
from collections import Counter
from math import fsum
from .weights import linear


def lineage(population):
    counts = Counter(population.ancestors)
    masses = dict.fromkeys(counts, 0.0)
    for ancestor, mass in zip(population.ancestors, linear(population.log_weights)):
        masses[ancestor] += mass
    return {'ancestors': len(counts), 'distinct_states': len(set(population.states)),
            'largest_family': max(counts.values()),
            'effective_families': 1 / fsum(m*m for m in masses.values())}
