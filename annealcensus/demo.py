"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose
import sys
from . import Config, Potential, Prior, Target, anneal, AnnealSession, decode_checkpoint, encode_checkpoint
from .benchmark import compare, evidence_error
from .budget import Budget
from .detailed_balance import verify_flow
from .exact import exact, posterior_difference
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
    elif name == 'precision':
        # The one-bit probes keep the absolute log evidence, but every small
        # difference is queried at the state scale so a 1e8 constant cannot
        # swallow a 1e-9 potential gap.
        for offset in (0.0, 1e8):
            probe = Target(Prior((.5,)), Potential((1e-9,), offset=offset))
            assert abs(probe.potential_difference(1, 0) - 1e-9) <= 1e-12
            assert abs(posterior_difference(probe, 1, 0) - 5e-10) <= 1e-12
            single = anneal(probe, Config(particles=1, sweeps=0), seed=0)
            assert single.population.states == (1,)
            # Absolute log evidence stays an ordinary number near the constant.
            assert abs(single.log_evidence - exact(probe)[0]) <= 1e-9
            deviation = evidence_error(probe, single, tolerance=1e-9)
            assert deviation['precision'] == 'local'
            assert abs(deviation['log_evidence_error'] - 5e-10) <= 1e-12
            assert deviation['within_tolerance'] is True
        print('precision ok')
    elif name == 'budgets':
        config = Config(budget=Budget(stages=8, proposals=0))
        result = anneal(model, config)
        assert result.reason == 'proposal_limit' and not result.stages and verify(result, config)
        config = Config(budget=Budget(stages=1))
        result = anneal(model, config)
        assert result.reason == 'stage_limit' and 0 < result.temperature < 1 and verify(result, config)
        deviation = evidence_error(model, result, tolerance=.5)
        assert deviation['temperature'] == result.temperature and deviation['within_tolerance'] is True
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
        paused = session.result
        resumed = decode_checkpoint(model, controls, encode_checkpoint(session))
        assert resumed.result == paused
        assert resumed.evidence_error() == session.evidence_error()
        assert resumed.advance() == anneal(model, controls, seed=13)
        print(resumed.result.reason, len(resumed.result.stages))
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
