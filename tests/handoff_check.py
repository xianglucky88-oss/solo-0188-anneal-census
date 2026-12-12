"""Verification for mid-stage relay handoffs.

Run from the repository root with: python3 tests/handoff_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from annealcensus import (AnnealSession, Config, Potential, Prior,
                          Target, decode_checkpoint, encode_checkpoint,
                          load_checkpoint, save_checkpoint)
from annealcensus.budget import Budget
from annealcensus.proposal import Proposal
from annealcensus.schedule import Schedule
from annealcensus.statistics import accounting
from annealcensus.verify import verify


def model(seed_target=False):
    return Target(Prior((.35, .5, .55, .6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def continuous(config, seed):
    return AnnealSession(model(), config, seed=seed).advance()


def test_mid_stage_equivalence():
    config = Config(particles=40, sweeps=3, schedule=Schedule(.98))
    seed = 13
    reference = continuous(config, seed)
    planned = config.particles * config.sweeps

    session = AnnealSession(model(), config, seed=seed)
    # Allowance chosen to land strictly inside the first stage.
    session.advance(max_proposals=7)
    assert session.pending is not None
    assert session.pending.attempted == 7 and session.pending.planned == planned
    # Published result still refers to temperature zero with no stage receipts.
    assert session.result.temperature == 0.0 and session.result.stages == ()
    assert session.result.log_evidence == 0.0

    restored = decode_checkpoint(model(), config, encode_checkpoint(session))
    assert restored.pending.attempted == 7
    final = restored.advance()
    assert final == reference
    assert verify(final, config)
    print('mid-stage equivalence OK')


def test_many_handoffs_equivalence():
    config = Config(particles=25, sweeps=4, resample_below=.99, resampling='stratified',
                    proposal=Proposal(.3))
    seed = 71
    reference = continuous(config, seed)
    session = AnnealSession(model(), config, seed=seed)
    step = 1
    relay_count = 0
    while session._reason == 'paused':
        session.advance(max_proposals=step)
        relay_count += 1
        encoded = encode_checkpoint(session)
        session = decode_checkpoint(model(), config, encoded)
        step = (step % 13) + 1
        if relay_count > 100000:
            raise AssertionError('run did not terminate')
    assert session.result == reference
    assert relay_count > 2, 'expected several handoffs'
    assert verify(session.result, config)
    print(f'many handoffs equivalence OK ({relay_count} relays)')


def test_proposal_bounds_and_no_replay():
    config = Config(particles=12, sweeps=2)
    planned = config.particles * config.sweeps
    session = AnnealSession(model(), config, seed=5)
    session.advance(max_proposals=10)
    first_usage = session.usage(0)
    assert first_usage.allowance == 10 and first_usage.proposed == 10
    assert 0 <= first_usage.accepted <= 10
    assert first_usage.next_stage_cumulative == 10

    restored = decode_checkpoint(model(), config, encode_checkpoint(session))
    restored.advance(max_proposals=3)
    # The second relay only drew fresh proposals; the first ten are not redone.
    assert restored.usage(0).proposed == 10
    assert restored.usage(1).proposed == 3
    assert restored.pending.attempted == 13
    assert sum(r.proposed for r in restored.relays) == restored.proposals_used

    # Per-relay cap never exceeded even when the remaining block is smaller.
    restored.advance(max_proposals=100000)
    for relay in restored.relays:
        assert relay.proposed <= relay.allowance
    assert restored.result == continuous(config, 5)
    print('proposal bounds and no-replay OK')


def test_whole_round_budget_cutoff():
    # Budget chosen so the first complete stage (20 proposals) exhausts it.
    budget = Budget(stages=100, proposals=20)
    config = Config(particles=10, sweeps=2, budget=budget)
    session = AnnealSession(model(), config, seed=9)
    session.advance(max_proposals=15)
    assert session.pending.attempted == 15
    session = decode_checkpoint(model(), config, encode_checkpoint(session))
    session.advance(max_proposals=15)  # five finish stage one; room is now zero
    assert len(session.result.stages) == 1 and session.pending is None
    # Remaining whole-round room cannot cover another full stage: a further
    # relay still reports the original whole-round budget stop, drawing nothing.
    zero = decode_checkpoint(model(), config, encode_checkpoint(session))
    result = zero.advance(max_proposals=10)
    assert result.reason == 'proposal_limit'
    last = zero.relays[-1]
    assert last.allowance == 0 and last.proposed == 0 and zero.pending is None
    assert result == continuous(config, 9)
    assert sum(r.proposed for r in zero.relays) == 20
    # And an explicit zero-allowance call behaves identically.
    again = decode_checkpoint(model(), config, encode_checkpoint(zero))
    assert again.advance(max_proposals=0).reason == 'proposal_limit'
    assert again.relays[-1].proposed == 0
    print('whole-round budget cutoff OK')


def test_zero_allowance_inside_particle():
    config = Config(particles=8, sweeps=2)
    session = AnnealSession(model(), config, seed=3)
    session.advance(max_proposals=5)
    assert session.pending.attempted == 5
    zero = decode_checkpoint(model(), config, encode_checkpoint(session))
    result = zero.advance(max_proposals=0)
    assert zero.pending.attempted == 5  # position is determinate and unchanged
    assert zero.usage(1).proposed == 0 and zero.usage(1).allowance == 0
    final = zero.advance()
    assert final == continuous(config, 3)
    print('zero allowance inside particle OK')


def test_exactly_finish_stage_boundary():
    config = Config(particles=6, sweeps=2)  # 12 proposals per stage
    session = AnnealSession(model(), config, seed=11)
    session.advance(max_proposals=12)
    assert session.pending is None
    assert len(session.result.stages) == 1
    record = session.result.stages[0]
    usage = session.usage(0)
    assert usage.proposed == 12 and usage.accepted == record.accepted
    assert usage.next_stage_cumulative == 0
    assert usage.completed_cumulative == 12
    continued = decode_checkpoint(model(), config, encode_checkpoint(session))
    continued.advance()
    assert continued.result == continuous(config, 11)
    print('exact stage boundary OK')


def test_usage_stability_and_cutpoints():
    config = Config(particles=10, sweeps=2)
    session = AnnealSession(model(), config, seed=21)
    session.advance(max_proposals=7)
    snapshot_first = session.usage(0)
    session = decode_checkpoint(model(), config, encode_checkpoint(session))
    session.advance(max_proposals=8)
    session = decode_checkpoint(model(), config, encode_checkpoint(session))
    session.advance()
    # Earlier usage records remain queryable and unchanged after later relays.
    assert session.usage(0) == snapshot_first
    total = sum(u.proposed for u in session.usage())
    assert total == sum(s.proposed for s in session.result.stages)
    assert total == session.proposals_used
    for entry in session.usage():
        assert 0 <= entry.accepted <= entry.proposed <= entry.allowance
    print('usage stability and cut points OK')


def test_full_stage_checkpoint_v1_still_matches():
    config = Config(particles=40, schedule=Schedule(.98))
    seed = 13
    session = AnnealSession(model(), config, seed=seed)
    session.advance(1)
    payload_v1 = _downgrade_to_v1(encode_checkpoint(session))
    resumed = decode_checkpoint(model(), config, payload_v1)
    assert resumed.advance() == continuous(config, seed)
    print('legacy v1 checkpoint OK')


def _downgrade_to_v1(encoded):
    import json
    envelope = json.loads(encoded)
    body = envelope['body']
    for key in ('pending', 'relays', 'usage'):
        body.pop(key, None)
    body['version'] = 1
    from annealcensus.checkpoint import _digest
    envelope['checksum'] = _digest(body)
    return json.dumps(envelope, separators=(',', ':')).encode('ascii')


def test_roundtrip_file_and_stats():
    config = Config(particles=9, sweeps=2)
    session = AnnealSession(model(), config, seed=4)
    session.advance(max_proposals=4)
    path = Path('/tmp/handoff-checkpoint.json')
    save_checkpoint(session, path)
    restored = load_checkpoint(model(), config, path)
    stats = accounting(restored.result, restored)
    assert stats['pending_proposals'] == 4 and stats['proposals_used'] == 4
    assert stats['proposals'] == 0  # nothing published yet
    restored.advance()
    assert restored.result == continuous(config, 4)
    print('file roundtrip and separate pending stats OK')


def test_same_model_seed_config_identity():
    config = Config(particles=10)
    session = AnnealSession(model(), config, seed=6)
    session.advance(max_proposals=3)
    encoded = encode_checkpoint(session)
    other_config = Config(particles=11)
    try:
        decode_checkpoint(model(), other_config, encoded)
    except ValueError:
        pass
    else:
        raise AssertionError('configuration mismatch must be rejected')
    other_model = Target(Prior((.2, .2, .2, .2)), Potential((1, 1, 1, 1)))
    try:
        decode_checkpoint(other_model, config, encoded)
    except ValueError:
        pass
    else:
        raise AssertionError('target mismatch must be rejected')
    print('identity binding OK')


def test_failed_relay_restores_position():
    config = Config(particles=8, sweeps=2)
    session = AnnealSession(model(), config, seed=8)
    session.advance(max_proposals=3)
    before = encode_checkpoint(session)
    # Swap in a potential whose score raises; the failed relay must not publish.
    target = session._target
    original_potential = target.potential

    class BrokenPotential:
        def score(self, state):
            raise RuntimeError('boom')

    object.__setattr__(target, 'potential', BrokenPotential())
    try:
        session.advance(max_proposals=5)
    except RuntimeError:
        pass
    else:
        raise AssertionError('error must propagate')
    object.__setattr__(target, 'potential', original_potential)
    assert len(session.relays) == 1  # failed relay was rolled back
    assert encode_checkpoint(session) == before
    session = decode_checkpoint(model(), config, before)
    session.advance()
    assert session.result == continuous(config, 8)
    print('failed relay rollback OK')


def test_published_reader_view():
    config = Config(particles=14, sweeps=2)
    planned = config.particles * config.sweeps
    session = AnnealSession(model(), config, seed=33)
    session.advance(max_proposals=planned + 5)  # complete stage one, start stage two
    assert len(session.result.stages) >= 1
    mid_temperature = session.result.temperature
    mid_evidence = session.result.log_evidence
    # Another process takes over mid-stage; readers keep the last completed view.
    session = decode_checkpoint(model(), config, encode_checkpoint(session))
    assert session.pending.attempted == 5
    session.advance(max_proposals=1)
    assert session.result.temperature == mid_temperature
    assert session.result.log_evidence == mid_evidence
    assert session.pending is not None
    session.advance()
    assert session.result == continuous(config, 33)
    print('reader view stays at last completed temperature OK')


if __name__ == '__main__':
    test_mid_stage_equivalence()
    test_many_handoffs_equivalence()
    test_proposal_bounds_and_no_replay()
    test_whole_round_budget_cutoff()
    test_zero_allowance_inside_particle()
    test_exactly_finish_stage_boundary()
    test_usage_stability_and_cutpoints()
    test_full_stage_checkpoint_v1_still_matches()
    test_roundtrip_file_and_stats()
    test_same_model_seed_config_identity()
    test_failed_relay_restores_position()
    test_published_reader_view()
    print('\nall handoff checks passed')
