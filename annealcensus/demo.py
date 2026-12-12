"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose
import sys
from . import (BitRoles, CensusConfig, CensusSession, Config, Potential, Prior, Target,
               TemperatureGrid, Tolerances, anneal, AnnealSession, decode_checkpoint,
               decode_handoff, encode_checkpoint, encode_handoff, check_run,
               make_handoff, make_shards, run_census, run_sharded, restore_states,
               held_bits_unchanged, model_fingerprint, roles_fingerprint)
from .benchmark import compare
from .budget import Budget
from .detailed_balance import verify_flow
from .exact import exact
from .genealogy import lineage
from .mode_mass import mass
from .partition import split
from .proposal import Proposal
from .quantile import quantile_population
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
        model = Target(Prior((.3, .5, .55, .6, .4)),
                       Potential((-1, 3, -2, 2, 1), ((0, 2, 4), (1, 3, 2))))
        roles = BitRoles(5, held=(3, 4))
        grid = TemperatureGrid(tuple(round(.1 * k, 12) for k in range(1, 11)), fraction=.8)
        controls = CensusConfig(grid=grid, roles=roles, particles=200, sweeps=2)
        central = run_census(model, controls, seed=17)
        # Split stations into shards: the delivered run must be bit-identical.
        for shard_count in (1, 4):
            sharded_run = run_sharded(model, controls, shard_count, seed=17)
            assert sharded_run.population.states == central.population.states
            assert sharded_run.population.log_weights == central.population.log_weights
            assert sharded_run.legs == central.legs and sharded_run.reports == central.reports
        # Held report-only bits never move along any lineage.
        initial = quantile_population(model, controls.particles, 17, roles)
        preservation = held_bits_unchanged(
            roles, initial.states, central.population.states, central.population.ancestors)
        assert preservation['preserved']
        # External handoff packs only mobile bits; held bits come from the bank.
        fingerprints = (model_fingerprint(model), roles_fingerprint(roles))
        ids = make_shards(controls.particles, 4)[0].indices
        handoff = make_handoff(fingerprints, roles, central.temperature,
                               len(central.legs) - 1, central.legs[-1].grid_index,
                               central.population, ids)
        restored = decode_handoff(encode_handoff(handoff), roles, fingerprints)
        assert restore_states(roles, restored) == tuple(central.population.states[i] for i in ids)
        # Every delivered temperature is checked against the exact full model.
        verdict = check_run(model, central,
                            Tolerances(evidence=.5, weight=1e-9, probability=.2), 'target')
        assert central.complete and verdict['passed'] and verdict['stop']['reason'] == 'target'
        # A resumed run from a partial checkpoint reproduces the whole run.
        session = CensusSession(model, controls, seed=17)
        session.advance(max_legs=2)
        from .census_checkpoint import encode_census_checkpoint, decode_census_checkpoint
        payload = encode_census_checkpoint(model, controls, session.result,
                                           session.identities, 17)
        partial, seed, identities = decode_census_checkpoint(payload, model, controls)
        resumed = CensusSession.from_checkpoint(model, controls, partial, identities, seed).advance()
        assert resumed.population.states == central.population.states
        assert resumed.legs == central.legs and resumed.reports == central.reports
        print({'legs': len(central.legs), 'temperatures': [round(r.temperature, 2) for r in central.reports],
               'log_evidence': round(central.log_evidence, 4), 'handoff_mobile_bits': len(roles.mobile),
               'checks': len(verdict['temperatures'])})
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
