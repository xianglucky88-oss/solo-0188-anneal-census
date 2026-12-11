"""Behavioral tests for the order-independent batch resampling feature.

Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import json
import math
import os
import random
import sys
import tempfile
import unittest
from collections import Counter
from math import floor, log

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annealcensus import (Config, Potential, Prior, Target, AnnealSession,
                          batch_anneal, batch_resample, decode_checkpoint,
                          encode_checkpoint, load_checkpoint, save_checkpoint)
from annealcensus.batch import (ReplayUnavailable, classify_stage, draw_batch,
                                find_stage, replay_draw, replay_result,
                                replay_stage, replay_statuses, share_snapshot,
                                verify_draw)
from annealcensus.checkpoint import _canonical, _digest
from annealcensus.population import Population
from annealcensus.verify import verify


def model():
    return Target(Prior((0.35, 0.5, 0.55, 0.6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def labelled_population(n, states, lineages, rng, *, weights=None):
    state_values = [rng.randrange(states) for _ in range(n)]
    lineage_values = [rng.randrange(lineages) for _ in range(n)]
    if weights is None:
        log_weights = tuple(-rng.random() * 3 for _ in range(n))
    else:
        log_weights = tuple(weights)
    identities = tuple(f'particle-{index:05d}' for index in range(n))
    return Population(tuple(state_values), tuple(lineage_values),
                      tuple(log_weights), identities)


def assert_margins(testcase, draw):
    state_counts = Counter(record.state for record in draw.offspring)
    lineage_counts = Counter(record.lineage for record in draw.offspring)
    for quota in draw.state_quotas:
        actual = state_counts[quota.key]
        testcase.assertIn(actual, (floor(quota.expected), floor(quota.expected) + 1),
                          msg=f'state {quota.key} count {actual} outside '
                              f'floor/ceil of {quota.expected}')
        testcase.assertEqual(actual, quota.count)
    for quota in draw.lineage_quotas:
        actual = lineage_counts[quota.key]
        testcase.assertIn(actual, (floor(quota.expected), floor(quota.expected) + 1),
                          msg=f'lineage {quota.key} count {actual} outside '
                              f'floor/ceil of {quota.expected}')
        testcase.assertEqual(actual, quota.count)
    cell_counts = Counter((r.state, r.lineage) for r in draw.offspring)
    for quota in draw.cells:
        testcase.assertEqual(cell_counts[(quota.state, quota.lineage)], quota.count)


class TestAllocationContract(unittest.TestCase):
    def test_floor_ceil_margins_on_random_batches(self):
        rng = random.Random(20240611)
        for case in range(12):
            n = rng.randint(8, 60)
            states = rng.randint(1, 4)
            lineages = rng.randint(1, 6)
            population = labelled_population(n, states, lineages, rng)
            for condition in (0.01, 0.27, 0.53, 0.91, rng.random()):
                _population, draw = batch_resample(
                    population, condition=condition, stage_id=f'stage-{case:04d}', seq=case + 1)
                self.assertEqual(draw.particles, n)
                self.assertEqual(len(draw.offspring), n)
                self.assertTrue(verify_draw(draw)['all'], msg=verify_draw(draw))
                assert_margins(self, draw)

    def test_cross_cell_quota_is_weight_times_particles(self):
        rng = random.Random(7)
        population = labelled_population(40, 3, 5, rng)
        _population, draw = batch_resample(population, condition=0.42)
        self.assertTrue(verify_draw(draw)['cell_expectations'])
        source_mass = {}
        for source in draw.sources:
            key = (source.state, source.lineage)
            source_mass[key] = source_mass.get(key, 0.0) + source.weight
        for quota in draw.cells:
            self.assertAlmostEqual(quota.expected,
                                    draw.particles * source_mass[(quota.state, quota.lineage)],
                                    delta=1e-9)

    def test_cell_counts_are_unbiased_over_conditions(self):
        rng = random.Random(99)
        population = labelled_population(36, 3, 4, rng)
        expected = {quota.key: quota.expected for quota in
                    batch_resample(population, condition=0.5)[1].cells}
        accumulator = Counter()
        trials = 240
        for trial in range(trials):
            _population, draw = batch_resample(
                population, condition=(trial + 0.5) / trials)
            for quota in draw.cells:
                accumulator[quota.key] += quota.count
        for key, quota_expected in expected.items():
            mean = accumulator[key] / trials
            self.assertLess(abs(mean - quota_expected), 0.25,
                            msg=f'cell {key}: mean {mean} vs expected {quota_expected}')

    def test_integer_quotas_are_condition_independent(self):
        n = 12
        states = (0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2)
        lineages = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5)
        population = Population(states, lineages,
                                tuple(-log(n) for _ in range(n)),
                                tuple(f'p{i}' for i in range(n)))
        signatures = set()
        for condition in (0.0, 0.13, 0.5, 0.87, 0.999):
            _population, draw = batch_resample(population, condition=condition)
            assert_margins(self, draw)
            signatures.add(tuple(quota.count for quota in draw.cells))
        self.assertEqual(signatures, {tuple(quota.count for quota in
                                             batch_resample(population, condition=0.5)[1].cells)})

    def test_single_particle_and_single_group(self):
        population = Population((5,), (2,), (-0.0,), ('only',))
        new_population, draw = batch_resample(population, condition=0.5)
        self.assertEqual(new_population.states, (5,))
        self.assertEqual(new_population.ancestors, (2,))
        self.assertEqual(draw.parents, ('only',))
        self.assertTrue(verify_draw(draw)['all'])

        population = Population((3,) * 10, (7,) * 10, tuple(-0.7 for _ in range(10)),
                                tuple(f'q{i}' for i in range(10)))
        _population, draw = batch_resample(population, condition=0.2)
        self.assertTrue(all(record.state == 3 and record.lineage == 7
                            for record in draw.offspring))
        self.assertEqual(len(set(draw.output_identities)), 10)


class TestOrderIndependence(unittest.TestCase):
    def test_shuffled_shard_order_same_sources(self):
        rng = random.Random(4242)
        population = labelled_population(48, 3, 6, rng)
        _reference, reference = batch_resample(population, condition=0.618,
                                               stage_id='stage-0001', seq=1)
        original_sources = list(reference.sources)
        for shuffle_seed in (1, 2, 3):
            order = list(range(len(original_sources)))
            random.Random(shuffle_seed).shuffle(order)
            ordered_sources = [original_sources[i] for i in order]
            shuffled = Population(
                tuple(source.state for source in ordered_sources),
                tuple(source.lineage for source in ordered_sources),
                tuple(math.log(source.weight) for source in ordered_sources),
                tuple(source.identity for source in ordered_sources))
            shuffled_population, redraw = batch_resample(
                shuffled, condition=reference.condition,
                stage_id=reference.stage_id, seq=reference.seq)
            self.assertEqual(redraw.parents, reference.parents)
            self.assertEqual(redraw.output_identities, reference.output_identities)
            self.assertEqual(tuple(shuffled_population.states),
                             tuple(record.state for record in reference.offspring))
            self.assertEqual(tuple(shuffled_population.ancestors),
                             tuple(record.lineage for record in reference.offspring))
            self.assertEqual(shuffled_population.identities, reference.output_identities)

    def test_draw_batch_accepts_reordered_source_records(self):
        rng = random.Random(5)
        population = labelled_population(30, 2, 4, rng)
        _population, draw = batch_resample(population, condition=0.3)
        sources = list(draw.sources)
        shuffled_sources = sources[:]
        random.Random(11).shuffle(shuffled_sources)
        again = draw_batch(shuffled_sources, draw.particles, draw.condition,
                           stage_id=draw.stage_id, seq=draw.seq)
        self.assertEqual(again.parents, draw.parents)
        self.assertEqual(again.offspring, draw.offspring)


class TestStableIdentities(unittest.TestCase):
    def test_offspring_identities_unique_and_provenanced(self):
        rng = random.Random(123)
        population = labelled_population(60, 4, 8, rng)
        _population, draw = batch_resample(population, condition=0.7)
        self.assertEqual(len(draw.output_identities), len(set(draw.output_identities)))
        source_ids = {source.identity for source in draw.sources}
        for slot, record in enumerate(draw.offspring):
            self.assertIn(record.source, source_ids)
            self.assertEqual(record.identity, draw.output_identities[slot])
        # Several offspring share an initial lineage but keep distinct ids.
        lineage_family = Counter(record.lineage for record in draw.offspring)
        shared_lineage = next(a for a, count in lineage_family.items() if count > 1)
        family_ids = [record.identity for record in draw.offspring
                      if record.lineage == shared_lineage]
        self.assertEqual(len(family_ids), len(set(family_ids)))

    def test_population_rejects_duplicate_identities(self):
        with self.assertRaises(ValueError):
            Population((0, 1), (0, 1), (-1.0, -1.0), ('same', 'same'))


class TestReplayAndShares(unittest.TestCase):
    def test_replay_draw_is_exact(self):
        population = labelled_population(40, 3, 5, random.Random(8))
        _population, draw = batch_resample(population, condition=0.44)
        report = replay_draw(draw)
        self.assertTrue(report.matches, msg=report.reason)
        reproduced = report.draw
        self.assertEqual(reproduced.parents, draw.parents)
        self.assertEqual(reproduced.offspring, draw.offspring)

    def test_share_snapshot_known_values(self):
        snapshot = share_snapshot(
            'weighted', (0, 0, 1), (0, 0, 1),
            (-log(3),) * 3)  # equal log weights -> equal normalized masses
        # Equal log weights over 3 particles -> each weight 1/3.
        self.assertAlmostEqual(sum(share for _, share in snapshot.state_shares), 1.0, places=12)
        state_table = dict(snapshot.state_shares)
        self.assertAlmostEqual(state_table[0], 2 / 3, places=12)
        self.assertAlmostEqual(state_table[1], 1 / 3, places=12)
        cell_table = {(s, a): share for s, a, share in snapshot.cell_shares}
        self.assertAlmostEqual(cell_table[(0, 0)], 2 / 3, places=12)
        self.assertAlmostEqual(cell_table[(1, 1)], 1 / 3, places=12)

    def test_stage_trace_three_points_and_replay(self):
        config = Config(particles=60, resample_below=0.99, resampling='batch', sweeps=1)
        session = AnnealSession(model(), config, seed=31)
        result = session.advance(2)
        batch_stages = [stage for stage in result.stages if stage.trace and stage.trace.draw]
        self.assertTrue(batch_stages)
        for stage in batch_stages:
            trace = stage.trace
            self.assertEqual(trace.weighted.point, 'weighted')
            self.assertEqual(trace.resampled.point, 'resampled')
            self.assertEqual(trace.moved.point, 'moved')
            for snapshot in (trace.weighted, trace.resampled, trace.moved):
                self.assertAlmostEqual(sum(share for _, share in snapshot.state_shares),
                                       1.0, places=9)
                self.assertEqual(snapshot.particles, config.particles)
            report = replay_stage(stage)
            self.assertTrue(report.matches)
        reports = replay_result(result)
        self.assertTrue(all(report.matches for report in reports if report.replayable))
        statuses = replay_statuses(result)
        self.assertTrue(all(status['replayable'] and status['matches'] for status in statuses))


class TestAnnealIntegration(unittest.TestCase):
    def test_batch_anneal_completes_and_is_deterministic(self):
        config = Config(particles=80, resample_below=0.99, resampling='batch', sweeps=1)
        first = batch_anneal(model(), config, seed=21)
        second = batch_anneal(model(), config, seed=21)
        self.assertEqual(first, second)
        self.assertTrue(first.complete)
        self.assertTrue(verify(first, config))
        self.assertTrue(any(stage.trace and stage.trace.draw for stage in first.stages))
        self.assertTrue(all(replay_stage(stage).matches
                            for stage in first.stages if stage.trace and stage.trace.draw))

    def test_config_aliases_and_validation(self):
        for alias in ('batch', 'census', 'batch-census', 'order-independent'):
            config = Config(particles=24, resample_below=0.99, resampling=alias, sweeps=0)
            result = batch_anneal(model(), config, seed=3)
            self.assertTrue(result.complete and verify(result, config))
            self.assertTrue(all(stage.trace.method == 'batch-census-v1'
                                for stage in result.stages if stage.resampled))
        with self.assertRaises(ValueError):
            Config(resampling='multinomial')


class TestCheckpointHandover(unittest.TestCase):
    def setUp(self):
        self.config = Config(particles=80, resample_below=0.99, resampling='batch', sweeps=1)
        self.target = model()

    def test_save_load_continue_equals_continuous(self):
        session = AnnealSession(self.target, self.config, seed=21)
        session.advance(2)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'batch.ckpt')
            save_checkpoint(session, path)
            restored = load_checkpoint(self.target, self.config, path)
            for stage_id in ('stage-0001', 'stage-0002'):
                stage = find_stage(restored.result, stage_id)
                self.assertTrue(replay_stage(stage).matches)
            continued = restored.advance()
        continuous = batch_anneal(self.target, self.config, seed=21)
        self.assertEqual(continued, continuous)
        self.assertTrue(verify(continued, self.config))

    def test_encode_decode_bytes_roundtrip(self):
        session = AnnealSession(self.target, self.config, seed=5)
        session.advance(1)
        encoded = encode_checkpoint(session)
        restored = decode_checkpoint(self.target, self.config, encoded)
        self.assertEqual(restored.result, session.result)
        self.assertTrue(all(replay_stage(stage).matches
                            for stage in restored.result.stages if stage.trace.draw))

    def test_legacy_checkpoint_readable_and_marked_unreplayable(self):
        session = AnnealSession(self.target, self.config, seed=11)
        session.advance(2)
        envelope = json.loads(encode_checkpoint(session))
        body = envelope['body']
        # Simulate a checkpoint written by the pre-batch version: old population
        # schema and the original eight Stage fields only.
        body['population'].pop('identities', None)
        for record in body['records']:
            record.pop('seq', None)
            record.pop('stage_id', None)
            record.pop('trace', None)
        legacy_payload = _canonical({'body': body, 'checksum': _digest(body)})
        legacy = decode_checkpoint(self.target, self.config, legacy_payload)
        self.assertEqual(len(legacy.result.stages), 2)
        statuses = replay_statuses(legacy.result)
        self.assertEqual([status['status'] for status in statuses],
                         ['legacy_checkpoint', 'legacy_checkpoint'])
        self.assertTrue(all(not status['replayable'] for status in statuses))
        with self.assertRaises(ReplayUnavailable):
            replay_stage(legacy.result.stages[0])
        report = classify_stage(legacy.result.stages[0])
        self.assertFalse(report.replayable)
        # The previous normal result remains readable and the run can continue.
        continued = legacy.advance()
        self.assertTrue(continued.complete)
        self.assertTrue(verify(continued, self.config))
        # New stages after the legacy ledger carry full replayable receipts.
        self.assertTrue(any(stage.trace and stage.trace.draw for stage in continued.stages))

    def test_corrupt_checksum_rejected(self):
        session = AnnealSession(self.target, self.config, seed=1)
        session.advance(1)
        envelope = json.loads(encode_checkpoint(session))
        envelope['checksum'] = '0' * 64
        with self.assertRaises(ValueError):
            decode_checkpoint(self.target, self.config,
                               _canonical(envelope))


if __name__ == '__main__':
    unittest.main(verbosity=2)
