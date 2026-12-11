"""Systematic and stratified resampling in source-particle order.

The order-independent batch engine (stable identities, canonical grouping and
replayable controlled rounding) lives in :mod:`annealcensus.batch` and is
re-exported here for the resampling module's public surface.
"""
from .batch import BATCH_METHOD_ALIASES, batch_resample, draw_batch, replay_draw
from .population import Population
from .weights import linear, uniform


def parent_indices(log_weights, random, method='systematic'):
    probabilities = linear(log_weights)
    count = len(probabilities)
    if method == 'systematic':
        offset = random.random()
        offsets = (offset for _ in probabilities)
    elif method == 'stratified':
        offsets = (random.random() for _ in probabilities)
    else:
        raise ValueError('unknown resampling method')
    index, cumulative = 0, probabilities[0]
    for i, offset in enumerate(offsets):
        position = (i + offset) / count
        while index < count - 1 and position >= cumulative:
            index += 1
            cumulative += probabilities[index]
        yield index


def resample(population, random, method='systematic'):
    parents = tuple(parent_indices(population.log_weights, random, method))
    if population.identities:
        # A fresh unique token per output slot keeps repeated copies of the
        # same source (and therefore particles inside one initial lineage)
        # distinguishable while preserving the source identity in the token.
        identities = tuple(f'{population.identities[parent]}~copy{slot:06d}'
                           for slot, parent in enumerate(parents))
    else:
        identities = tuple(f'particle-{slot:06d}' for slot in range(len(parents)))
    return Population(tuple(population.states[i] for i in parents),
                      tuple(population.ancestors[i] for i in parents),
                      uniform(len(parents)), identities), parents


__all__ = ['parent_indices', 'resample', 'batch_resample', 'draw_batch',
           'replay_draw', 'BATCH_METHOD_ALIASES']
