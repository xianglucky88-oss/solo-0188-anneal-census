"""Classify target states from one start under the actual declared move rules.

Given a starting state, a reachability receipt separates the states a run has
actually visited from the states the declared move rules can never reach.  A
state absent from the particles is reported as ``unvisited`` when the directed
proposal graph can still reach it, and as ``unreachable`` when it cannot -- for
example because the only move leading to it is one-way, or because it carries
zero target mass and no declared opportunity ever offers it.
"""
from math import isinf
from .bits import check_state, states
from .proposal import described, destinations


def _positive_mass(target, state, temperature):
    return not isinf(target.log_density(state, temperature))


def graph(proposal, width, temperature=0.0, target=None):
    """Directed adjacency from every source state under ``proposal``.

    Self-targeted moves are not edges.  With ``target`` supplied, a destination
    carrying zero target mass is not treated as a landing point.
    """
    edges = {}
    for source in states(width):
        edges[source] = tuple(
            destination for destination in destinations(proposal, source, width, temperature)
            if destination != source and
            (target is None or _positive_mass(target, destination, temperature)))
    return edges


def reachable(proposal, start, width, temperature=0.0, target=None):
    """Every state reachable from ``start`` along directed proposal moves."""
    check_state(start, width)
    edges = graph(proposal, width, temperature, target)
    seen, pending = {start}, [start]
    while pending:
        source = pending.pop()
        for destination in edges[source]:
            if destination not in seen:
                seen.add(destination)
                pending.append(destination)
    return seen


def receipt(target, result, *, start=None, visited=None, temperature=None):
    """Classify every target state from ``start`` for the run that produced ``result``.

    ``visited`` defaults to the states present in the result's particles and
    ``start`` to the first particle state.  ``temperature`` defaults to the
    temperature the result reached.  The receipt records all three so it is
    clear which run configuration it covers.

    Returns a mapping with

    ``start``        the starting state the classification assumed;
    ``temperature``  the temperature the declared move rules were read at;
    ``proposal``     the declared direction description;
    ``covers``       the run configuration the receipt describes;
    ``visited``      states observed by the run and reachable from ``start``;
    ``unreachable``  states no directed move can reach from ``start``;
    ``unvisited``    states reachable in principle but absent from the particles;
    ``classify(state)`` a helper returning exactly one of those three labels.
    """
    width = target.width
    degree = result.temperature if temperature is None else temperature
    if not 0 <= degree <= 1:
        raise ValueError('temperature must be in [0, 1]')
    proposal = getattr(result, 'proposal', None)
    if start is None:
        if not result.population.states:
            raise ValueError('a starting state is required for an empty population')
        start = result.population.states[0]
    check_state(start, width)
    observed = set(result.population.states if visited is None else visited)
    observed.add(start)
    reach = reachable(proposal, start, width, degree, target)
    reach.add(start)
    domain = set(states(width))
    unreachable = frozenset(domain - reach)
    visited_states = frozenset(observed & reach)
    unvisited = frozenset(reach - observed)
    configuration = getattr(result, 'config', None)
    covers = {'proposal': described(proposal), 'temperature': degree, 'state_width': width,
              'start': start}
    if configuration is not None:
        covers['particles'] = configuration.particles
        covers['sweeps'] = configuration.sweeps
        covers['resample_below'] = configuration.resample_below
        covers['resampling'] = configuration.resampling

    def classify(state):
        check_state(state, width)
        if state in unreachable:
            return 'unreachable'
        if state in observed:
            return 'visited'
        return 'unvisited'

    return {'start': start, 'temperature': degree, 'covers': covers,
            'proposal': covers['proposal'], 'visited': visited_states,
            'unreachable': unreachable, 'unvisited': unvisited, 'classify': classify}
