"""Systematic and stratified resampling in source-particle order."""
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
    return Population(tuple(population.states[i] for i in parents),
                      tuple(population.ancestors[i] for i in parents), uniform(len(parents))), parents
