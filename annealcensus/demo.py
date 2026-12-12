"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose
import sys
from . import Config, Potential, Prior, Target, anneal, AnnealSession, decode_checkpoint, encode_checkpoint
from .benchmark import compare
from .budget import Budget
from .census import Census, Request
from .detailed_balance import verify_flow
from .exact import exact
from .genealogy import lineage
from .mode_mass import mass
from .partition import split
from .proposal import Proposal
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
    elif name == 'census':
        first = Target(Prior((.4, .7)), Potential((1.0, -.2), ((0, 1, .8),)))
        second = Target(Prior((.3, .6, .5)), Potential((-.5, 1.5, .7), ((0, 2, 1.2), (1, 2, -.6))))
        requests = tuple(Request(model, min(model.potential.score(state) for state in range(1 << model.width)),
                                max(model.potential.score(state) for state in range(1 << model.width)))
                         for model in (first, second))
        controls = Config(particles=120, budget=Budget(stages=40, proposals=10**9))
        batch = Census(requests, 10**7, (0.35, 0.35), confidence=.9, seed=4)
        tables = ((.25, .5, .75, 1.0), (.1, .5, 1.0))
        snapshot, delivered = batch.publish(), []
        while not snapshot.done:
            plans = batch.round(controls, tables=tables)
            if not plans:
                break
            reports = [plan.run() for plan in plans]
            delivered.extend(reports)
            for report in reversed(reports):
                snapshot = batch.submit(report)
        truth = tuple(exact(model)[0] for model in (first, second))
        assert snapshot.done and snapshot.reason == 'precision'
        assert all(estimate.half_width <= .35 and estimate.low <= value <= estimate.high
                   for estimate, value in zip(snapshot.estimates, map(exp, truth)))
        # Repeated delivery of a completed trial keeps the published estimates.
        assert batch.submit(delivered[-1]) == snapshot
        print(snapshot.reason, snapshot.spent, [(estimate.trials, round(estimate.mean, 2))
                                                for estimate in snapshot.estimates])
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
