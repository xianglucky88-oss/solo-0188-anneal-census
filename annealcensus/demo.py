"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose
import sys
from . import Config, Potential, Prior, Target, anneal, AnnealSession, decode_checkpoint, encode_checkpoint
from .benchmark import compare
from .budget import Budget
from .detailed_balance import verify_flow
from .exact import exact
from .genealogy import lineage
from .mode_mass import mass
from .partition import split
from .proposal import Directions, Proposal
from .reachability import receipt
from .replicas import repeat
from .sensitivity import moments
from .statistics import accounting
from .support_audit import audit
from .verify import verify
from .schedule import Schedule


def target():
    return Target(Prior((.35, .5, .55, .6)), Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def run(name):
    model = target()
    if name == 'anneal':
        config = Config(particles=1000, proposal=Proposal(.2))
        result = anneal(model, config, seed=17)
        errors = compare(model, result)
        assert result.complete and verify(result, config) and abs(errors['log_evidence_error']) < .25
        assert errors['max_bit_error'] < .10
        print(errors, accounting(result))
    elif name == 'constant':
        model = Target(model.prior, Potential((0,0,0,0), offset=47))
        result = anneal(model)
        assert result.complete and len(result.stages) == 1 and isclose(result.log_evidence, 47)
        print(result.stages)
    elif name == 'budgets':
        config = Config(budget=Budget(stages=8, proposals=0))
        result = anneal(model, config)
        assert result.reason == 'proposal_limit' and not result.stages and verify(result, config)
        config = Config(budget=Budget(stages=1))
        result = anneal(model, config)
        assert result.reason == 'stage_limit' and 0 < result.temperature < 1 and verify(result, config)
        print(result.reason, compare(model, result))
    elif name == 'lineages':
        config = Config(resample_below=.99, resampling='stratified')
        result = anneal(model, config, seed=2)
        stats = lineage(result.population)
        assert result.complete and stats['ancestors'] < config.particles and verify(result, config)
        print(stats, mass(result.population, lambda state: state & 2), audit(model, result.population, 1))
    elif name == 'replicas':
        result = repeat(model, Config(particles=300), 5, seed=14)
        expected, _ = exact(model)
        assert abs(result.combined[0]-expected) < .3 and result.combined[1] > 0
        print(result.combined)
    elif name == 'balance':
        actual, posterior = exact(model)
        pieces = split(model, 2)
        assert isclose(exp(pieces[1]-actual), posterior['bits'][2])
        assert verify_flow(model, 0, 2, .7)
        assert moments(model, 1)[1] >= 0
        print(pieces, moments(model, 1))
    elif name == 'checkpoint':
        model = Target(Prior((.2, .6)), Potential((9, -12)))
        controls = Config(particles=40, schedule=Schedule(.98))
        session = AnnealSession(model, controls, seed=13)
        assert session.advance(1).reason == 'paused'
        resumed = decode_checkpoint(model, controls, encode_checkpoint(session))
        assert resumed.advance() == anneal(model, controls, seed=13)
        print(resumed.result.reason, len(resumed.result.stages))
    elif name == 'directions':
        # Asymmetric but reversible opportunities: the two directions of every
        # edge are offered with different weights.
        def skewed(source, width, temperature):
            offers = {}
            for bit in range(width):
                destination = source ^ (1 << bit)
                offers[destination] = 3.0 if not (source >> bit) & 1 else 1.0
            return offers
        model = target()
        controls = Config(particles=1000, proposal=Directions(skewed))
        result = anneal(model, controls, seed=6)
        assert result.complete and verify(result, controls)
        errors = compare(model, result)
        assert abs(errors['log_evidence_error']) < .25 and errors['max_bit_error'] < .10
        # Directed receipts are conserved; each offer appears in both directions.
        for stage in result.stages:
            assert sum(move.attempted for move in stage.directions) + stage.unoffered == stage.proposed
            assert stage.stayed + stage.accepted == stage.proposed
        for source, destination in result.directions:
            assert (destination, source) in result.directions
        flow = verify_flow(model, 0, 1, .7, controls.proposal, config=controls)
        assert flow.reversible and flow.balanced and flow
        assert flow.covers['proposal']['kind'] == 'declared-directions'
        assert flow.covers['particles'] == controls.particles
        # A one-way edge is reported as such, and the unreachable sink stays
        # distinguishable from a state the run simply has not visited yet.
        flat = Target(Prior((.5, .5)), Potential((0.0, 0.0)))

        def one_way(source, width, temperature):
            return {0: {1: 1.0}, 1: {2: 1.0}}.get(source, {})
        edges = Directions(one_way)
        one = verify_flow(flat, 0, 1, 1.0, edges)
        assert not one.reversible and one.one_way == (0, 1)
        ring = anneal(flat, Config(particles=200, proposal=edges), seed=2)
        here = receipt(flat, ring, start=0)
        assert here['classify'](0) == 'visited'
        assert here['classify'](3) == 'unreachable'
        assert here['classify'](2) in ('unvisited', 'visited')
        print(accounting(result), errors)
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
