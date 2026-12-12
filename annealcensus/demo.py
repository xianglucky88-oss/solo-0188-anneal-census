"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose
import sys
from . import Config, Potential, Prior, Target, anneal, AnnealSession, decode_checkpoint, encode_checkpoint
from .benchmark import compare
from .budget import Budget
from .detailed_balance import verify_flow
from .domain import EmptyDomainError
from .exact import exact
from .genealogy import lineage
from .mode_mass import mass
from .partition import split
from .proposal import Proposal
from .randomness import stream
from .replicas import repeat
from .sensitivity import moments
from .station import central_batch, initial_tasks, settled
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
    elif name == 'domain':
        # Equality-constrained legal domain with negligible unrestricted prior mass.
        model = Target(Prior((.1, .1, .1, .1, .1, .1)),
                       Potential((0, 5, 1, 0, 0, 2)),
                       legal=lambda state: state.bit_count() % 2 == 0)
        config = Config(particles=600)
        result = anneal(model, config, seed=23)
        expected, _ = exact(model, 1.0)
        assert result.complete and verify(result, config, model)
        assert result.domain_status == 'restricted'
        assert abs(result.log_evidence - expected) < .2
        assert all(model.legal(state) for state in result.population.states)
        assert all(all(model.legal(state) for state in d.population.states) for d in result.deliveries)
        assert result.deliveries[-1].population == result.population
        print(result.domain, result.log_evidence, result.log_domain_mass, len(result.deliveries))
    elif name == 'stations':
        model = Target(Prior((.3, .5, .7, .2)), Potential((1, -2, .5, 1), ((0, 2, 1.5),)),
                       legal=lambda state: state.bit_count() >= 2)
        controls = Config(particles=120)
        rng = stream(31, 'stationing')
        quantiles = {identity: rng.random() for identity in range(controls.particles)}
        tasks = initial_tasks(model.domain, model.prior, quantiles)

        def condition(identity):
            return stream(31, f'move/{identity}')

        central, central_accepted = central_batch(model, model.domain, tasks, .7, controls.proposal,
                                                  controls.sweeps, condition)
        for count in (1, 2, 3):
            stationed, accepted = settled(model, model.domain, tasks, .7, controls.proposal,
                                          controls.sweeps, condition, count)
            assert stationed == central and accepted == central_accepted
            assert [task.identity for task in stationed.tasks] == list(range(controls.particles))
        print(central.tasks[0], central_accepted)
    elif name == 'tiny':
        # A legal domain whose unrestricted prior mass is astronomically small.
        model = Target(Prior((.001,) * 8), Potential((0.5, 0, 0, 0, 0, 0, 0, 0)),
                       legal=lambda state: state == 0b11111111)
        result = anneal(model, Config(particles=64), seed=5)
        expected, _ = exact(model, 1.0)
        assert result.domain_status == 'tiny' and abs(result.log_evidence - expected) < 1e-9
        assert set(result.population.states) == {0b11111111}
        empty = Target(model.prior, model.potential, legal=lambda state: False)
        assert empty.status() == 'empty'
        try:
            anneal(empty, Config(particles=8), seed=1)
        except EmptyDomainError:
            pass
        else:
            raise AssertionError('an empty legal domain must be rejected before initialization')
        print(result.domain_status, result.log_domain_mass, result.log_evidence)
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
