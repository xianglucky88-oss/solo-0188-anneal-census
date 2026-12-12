"""Metropolis-Hastings mutation invariant for the current tempered target.

The correction uses the proposal's declared chances in both directions.  A
proposal that declares nothing is treated as symmetric, so ``q`` cancels
exactly and the original Metropolis rule is recovered bit-for-bit.
"""
from math import exp
from .bits import check_state
from .population import Population
from .proposal import chance, log_chance, sample


def _log_ratio(target, left, right, temperature):
    return target.log_density(right, temperature) - target.log_density(left, temperature)


def _log_correction(proposal, left, right, width, temperature, memo):
    """Log Hastings ratio ``q(left | right) / q(right | left)``."""
    reverse = log_chance(proposal, right, left, width, temperature, memo)
    if reverse == float('-inf'):
        return float('-inf')
    forward = log_chance(proposal, left, right, width, temperature, memo)
    return reverse - forward


def log_acceptance(target, left, right, proposal=None, temperature=0.0, memo=None):
    """Log acceptance chance for the directed move ``left -> right``."""
    score = _log_ratio(target, left, right, temperature)
    score += _log_correction(proposal, left, right, target.width, temperature, memo)
    return min(0.0, score)


def acceptance(target, left, right, temperature, proposal=None, memo=None):
    """Acceptance chance for the directed move ``left -> right``.

    ``proposal`` defaults to the symmetric neighborhood proposal, matching the
    three-argument signature of earlier releases.
    """
    return exp(log_acceptance(target, left, right, proposal, temperature, memo))


def mutate(target, population, temperature, proposal, sweeps, random):
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    output, records, stayed, unoffered, self_targeted = [], {}, 0, 0, 0
    memo = {}
    for state in population.states:
        check_state(state, target.width)
        for _ in range(sweeps):
            next_state = sample(proposal, state, target.width, temperature, random, memo)
            if next_state is None:
                # The proposal offered no destination: the attempt stays put.
                unoffered += 1
                stayed += 1
                continue
            score = _log_ratio(target, state, next_state, temperature) + _log_correction(
                proposal, state, next_state, target.width, temperature, memo)
            accepts = random.random() < exp(min(0.0, score))
            if next_state == state:
                # A self-targeted attempt leaves the particle where it is; it is
                # recorded as a stay, not as a directed completion.
                self_targeted += 1
                stayed += 1
                continue
            key = (state, next_state)
            counts = records.get(key)
            if counts is None:
                records[key] = counts = [0, 0]
            counts[0] += 1
            if accepts:
                counts[1] += 1
                state = next_state
            else:
                stayed += 1
        output.append(state)
    directions = tuple((source, destination, counts[0], counts[1])
                       for (source, destination), counts in sorted(records.items()))
    moved = Population(tuple(output), population.ancestors, population.log_weights)
    return moved, directions, stayed, unoffered, self_targeted
