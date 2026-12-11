"""Metropolis mutation invariant for the current tempered target."""
from math import exp
from .population import Population


def acceptance(target, left, right, temperature):
    ratio = target.log_density(right, temperature) - target.log_density(left, temperature)
    return exp(min(0.0, ratio))


def mutate(target, population, temperature, proposal, sweeps, random):
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    output, accepted = [], 0
    for state in population.states:
        for _ in range(sweeps):
            next_state = proposal.draw(state, target.width, random)
            if random.random() < acceptance(target, state, next_state, temperature):
                state = next_state
                accepted += 1
        output.append(state)
    return Population(tuple(output), population.ancestors, population.log_weights,
                      population.identities), accepted
