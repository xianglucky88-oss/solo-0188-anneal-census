"""Metropolis mutation invariant for the current tempered target."""
from math import exp, log
from .population import Population


def acceptance(target, left, right, temperature, proposal=None):
    """Metropolis-Hastings acceptance, including the proposal flow ratio.

    ``proposal`` is optional for compatibility with the original symmetric
    proposals, for which the forward and reverse probabilities cancel.  When a
    caller declares asymmetric or temperature-dependent probabilities, pass the
    same proposal used to draw the move so the reverse probability is applied.
    """
    ratio = target.log_density(right, temperature) - target.log_density(left, temperature)
    if proposal is not None:
        forward = proposal.probability(left, right, target.width, temperature)
        reverse = proposal.probability(right, left, target.width, temperature)
        if forward <= 0 or reverse <= 0:
            ratio = float('-inf')
        else:
            ratio += log(reverse) - log(forward)
    return exp(min(0.0, ratio))


def mutate(target, population, temperature, proposal, sweeps, random, moves=None):
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    output, accepted = [], 0
    declared = hasattr(proposal, 'step') and hasattr(proposal, 'probability')
    for state in population.states:
        for _ in range(sweeps):
            if declared:
                next_state, forward = proposal.step(state, target.width, temperature, random)
                if next_state == state or forward <= 0:
                    continue
                move = acceptance(target, state, next_state, temperature, proposal)
            else:
                # Backwards-compatible duck-typed proposal exposing only draw().
                next_state = proposal.draw(state, target.width, random)
                move = acceptance(target, state, next_state, temperature)
            if random.random() < move:
                if moves is not None:
                    moves[state, next_state] = moves.get((state, next_state), 0) + 1
                state = next_state
                accepted += 1
        output.append(state)
    return Population(tuple(output), population.ancestors, population.log_weights), accepted
