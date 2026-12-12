"""Exact proposal-flow checks, one-step mass receipts and move counts."""
from collections import Counter
from math import isclose
from .bits import check_state, states
from .kernel import acceptance, mutate
from .proposal import Proposal
from .weights import linear


def verify_flow(target, left, right, temperature, proposal=None):
    """Check the reversible flow on one ordered pair using the proposed rule.

    Both directions are weighted by the probabilities actually used by the
    proposal, so an asymmetric neighbourhood is checked as declared instead of
    being implicitly treated as symmetric.
    """
    proposal = Proposal() if proposal is None else proposal
    mass_left, mass_right = linear((target.log_density(left, temperature),
                                    target.log_density(right, temperature)))
    forward = proposal.probability(left, right, target.width, temperature)
    reverse = proposal.probability(right, left, target.width, temperature)
    return isclose(mass_left * forward * acceptance(target, left, right, temperature, proposal),
                   mass_right * reverse * acceptance(target, right, left, temperature, proposal),
                   rel_tol=1e-10, abs_tol=1e-15)


def flow_audit(target, temperature, proposal=None):
    """Exact one-step movement of the target mass over the whole support.

    Returns the exact target mass, the flow carried by every proposed edge, the
    destination mass after one Metropolis step and the worst stationary error.
    A correct kernel leaves ``destination`` equal to ``mass``.
    """
    proposal = Proposal() if proposal is None else proposal
    support = tuple(states(target.width))
    mass = dict(zip(support, linear(tuple(target.log_density(state, temperature)
                                          for state in support))))
    flow, destination = {}, dict.fromkeys(support, 0.0)
    for source in support:
        for target_state, probability in proposal.probabilities(source, target.width, temperature).items():
            carried = mass[source] * probability
            moved = carried * acceptance(target, source, target_state, temperature, proposal)
            flow[source, target_state] = flow.get((source, target_state), 0.0) + moved
            destination[target_state] += moved
            destination[source] += carried - moved
    return {'temperature': temperature, 'mass': mass, 'flow': flow, 'destination': destination,
            'stationary_error': max(abs(destination[state] - mass[state]) for state in support)}


def reachable(target, temperature, proposal=None, start=0):
    """States reachable from ``start`` under the kernel's positive-probability edges.

    An edge counts only when the proposal can take it and the Metropolis
    acceptance is strictly positive, so a declared one-way edge that can never
    be accepted does not make its target reachable.
    """
    if isinstance(start, int):
        starts = {check_state(start, target.width)}
    else:
        starts = {check_state(state, target.width) for state in start}
    proposal = Proposal() if proposal is None else proposal
    seen, frontier = set(starts), list(starts)
    while frontier:
        source = frontier.pop()
        for target_state, probability in proposal.probabilities(source, target.width, temperature).items():
            if (probability > 0 and target_state not in seen and
                    acceptance(target, source, target_state, temperature, proposal) > 0):
                seen.add(target_state)
                frontier.append(target_state)
    return frozenset(seen)


def count_moves(target, temperature, proposal, population, sweeps, random):
    """Run one fixed-temperature sweep and count the moves actually taken.

    Only accepted transitions are tallied in ``transitions``; ``proposed`` is
    the number of mutation attempts, matching the stage ledger.
    """
    transitions = {}
    moved, accepted = mutate(target, population, temperature, proposal, sweeps, random, transitions)
    return moved, {'proposed': sweeps * len(population.states), 'accepted': accepted,
                   'transitions': dict(transitions)}


def audit_moves(target, temperature, proposal=None, result=None, start=0):
    """Combine the exact one-step receipt with the counts of an actual run.

    ``result`` is the run whose population and stage ledgers are reported; it
    should correspond to the supplied fixed ``temperature``.  ``moves`` reports
    the attempts and acceptances of the stage that ended at that temperature
    together with the run totals and the observed state occupancy.  ``start``
    is the state (or states) from which that chain began.  Target states of
    positive mass that the sample has not visited are separated into
    ``unvisited`` (reachable from the start through positive proposal edges)
    and ``unreachable`` (no positive-probability path from the start).
    """
    proposal = Proposal() if proposal is None else proposal
    receipt = flow_audit(target, temperature, proposal)
    support = tuple(states(target.width))
    positive = {state for state in support if receipt['mass'][state] > 0}
    reached = reachable(target, temperature, proposal, start)
    visited = set(result.population.states) if result is not None else set()
    moves = None
    if result is not None:
        fixed = [stage for stage in result.stages if stage.upper == temperature]
        if not fixed and result.stages and isclose(result.temperature, temperature, abs_tol=1e-12):
            fixed = list(result.stages[-1:])
        moves = {'proposed': sum(stage.proposed for stage in fixed),
                 'accepted': sum(stage.accepted for stage in fixed),
                 'run_proposed': sum(stage.proposed for stage in result.stages),
                 'run_accepted': sum(stage.accepted for stage in result.stages),
                 'observed': dict(Counter(result.population.states))}
    return {**receipt, 'moves': moves,
            'reachable': tuple(sorted(reached)),
            'visited': tuple(sorted(visited)),
            'unvisited': tuple(sorted((positive & reached) - visited)),
            'unreachable': tuple(sorted(positive - reached))}
