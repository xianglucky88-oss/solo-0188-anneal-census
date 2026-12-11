"""Reproducible offline particle workflows with exact finite-state references."""
from math import exp, isclose, log
import json
import sys
import tempfile
import os
from . import Config, Potential, Prior, Target, anneal, batch_anneal, AnnealSession, decode_checkpoint, encode_checkpoint
from .batch import (ReplayUnavailable, batch_resample, find_stage,
                    replay_stage, replay_statuses, verify_draw)
from .benchmark import compare
from .budget import Budget
from .checkpoint import _canonical, _digest, load_checkpoint, save_checkpoint
from .detailed_balance import verify_flow
from .exact import exact
from .genealogy import lineage
from .mode_mass import mass
from .partition import split
from .population import Population
from .proposal import Proposal
from .replicas import repeat
from .sensitivity import moments
from .statistics import accounting
from .support_audit import audit
from .verify import verify
from .schedule import Schedule


def target():
    return Target(Prior((.35, .5, .55, .6)), Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def batch_model():
    return Target(Prior((.35, .5, .55, .6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def _population_from_sources(sources, order):
    ordered = [sources[i] for i in order]
    return Population(tuple(source.state for source in ordered),
                      tuple(source.lineage for source in ordered),
                      tuple(log(source.weight) for source in ordered),
                      tuple(source.identity for source in ordered))


def run_batch():
    """Order-independent batch resampling: margins, replay, three points, checkpoint."""
    import random as _random
    model = batch_model()
    config = Config(particles=120, resample_below=.99, resampling='batch', sweeps=1)
    result = batch_anneal(model, config, seed=21)
    assert result.complete and verify(result, config)
    batch_stages = [stage for stage in result.stages if stage.trace and stage.trace.draw]
    assert batch_stages, 'expected at least one batch resampling stage'
    stage = batch_stages[0]
    draw = stage.trace.draw
    checks = verify_draw(draw)
    assert checks['all'], checks
    assert replay_stage(stage).matches

    # Three time-point shares are recorded and internally consistent.
    weighted, resampled, moved = stage.trace.weighted, stage.trace.resampled, stage.trace.moved
    assert abs(sum(share for _, share in weighted.state_shares) - 1) < 1e-9
    assert abs(sum(share for _, share in resampled.state_shares) - 1) < 1e-9
    assert abs(sum(share for _, share in moved.state_shares) - 1) < 1e-9
    resampled_state_counts = dict(resampled.state_counts)
    resampled_cell_counts = {(state, lineage): count
                             for state, lineage, count in resampled.cell_counts}
    assert all(resampled_state_counts.get(quota.key, 0) == quota.count
               for quota in draw.state_quotas)
    assert all(resampled_cell_counts.get((quota.state, quota.lineage), 0) == quota.count
               for quota in draw.cells)
    assert moved.particles == config.particles

    # Shard reordering with the same recorded condition must not change sources.
    sources = list(draw.sources)
    for seed in (12345, 98765):
        order = list(range(len(sources)))
        _random.Random(seed).shuffle(order)
        shuffled = _population_from_sources(sources, order)
        _reordered, redraw = batch_resample(shuffled, condition=draw.condition,
                                            stage_id=draw.stage_id, seq=draw.seq)
        assert redraw.parents == draw.parents
        assert redraw.output_identities == draw.output_identities
        assert tuple(_reordered.states) == tuple(o.state for o in draw.offspring)

    # Checkpoint handoff: pre-save complete records stay replayable by stage id,
    # and resuming equals a fresh continuous batch run.
    session = AnnealSession(model, config, seed=21)
    session.advance(3)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'batch-checkpoint.bin')
        save_checkpoint(session, path)
        restored = load_checkpoint(model, config, path)
        assert all(status['replayable'] and status['matches']
                   for status in replay_statuses(restored.result))
        pre_save = find_stage(restored.result, 'stage-0002')
        assert replay_stage(pre_save).matches
        continued = restored.advance()
        assert continued == batch_anneal(model, config, seed=21)

        # An old-schema checkpoint (no seq/stage_id/trace/identities) still loads;
        # its historical stages are explicitly marked non-replayable.
        envelope = json.loads(encode_checkpoint(session))
        legacy_body = envelope['body']
        legacy_body['population'].pop('identities', None)
        for record in legacy_body['records']:
            record.pop('seq', None)
            record.pop('stage_id', None)
            record.pop('trace', None)
        legacy_payload = _canonical({'body': legacy_body, 'checksum': _digest(legacy_body)})
        legacy = decode_checkpoint(model, config, legacy_payload)
        statuses = replay_statuses(legacy.result)
        assert len(statuses) == 3 and all(s['status'] == 'legacy_checkpoint'
                                          and not s['replayable'] for s in statuses)
        try:
            replay_stage(legacy.result.stages[0])
        except ReplayUnavailable:
            pass
        else:
            raise AssertionError('legacy stage must not be replayable')
        legacy_continued = legacy.advance()
        assert legacy_continued.complete and verify(legacy_continued, config)

    summary = {'stages': len(result.stages), 'batch_stages': len(batch_stages),
               'stage_id': stage.stage_id, 'condition': draw.condition,
               'draw_checks': checks, 'order_invariant': True,
               'checkpoint_resume_equal': True, 'legacy_marked': True,
               'evidence': result.log_evidence}
    print(summary)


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
    elif name == 'batch':
        run_batch()
    else:
        raise ValueError(name)


if __name__ == '__main__':
    run(sys.argv[1])
