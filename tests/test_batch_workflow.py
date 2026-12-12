"""Tests for ordered multi-batch annealing, durable redelivery and audits."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from annealcensus import (
    AcceptanceTolerances,
    BatchConflictError,
    BatchService,
    Config,
    FileBatchStore,
    MemoryBatchStore,
    ObservationBatch,
    ObservationItem,
    Prior,
    Potential,
    RunDeclaration,
    Target,
    compare_run_records,
    run_batches,
)
from annealcensus.batch_audit import exact_audit_summary, verify_batch_record
from annealcensus.budget import Budget
from annealcensus.proposal import Proposal
from annealcensus.schedule import Schedule


def make_model(width: int = 3) -> Target:
    probs = tuple(0.3 + 0.08 * i for i in range(width))
    unary = tuple(0.4 * (i - 1) for i in range(width))
    pairs = tuple((i, i + 1, 0.35) for i in range(width - 1))
    return Target(Prior(probs), Potential(unary, pairs))


def make_batches() -> tuple[ObservationBatch, ...]:
    width = 3
    size = 1 << width
    first = tuple(0.2 * (state - 3) for state in range(size))
    second_a = tuple(-0.15 * state for state in range(size))
    second_b = tuple(0.5 if state & 1 else -0.25 for state in range(size))
    return (
        ObservationBatch(
            "batch-1",
            (ObservationItem("item-1-a", first, station="station-a"),),
        ),
        ObservationBatch(
            "batch-2",
            (
                ObservationItem("item-2-a", second_a, station="station-b"),
                ObservationItem("item-2-b", second_b, station="station-c"),
            ),
        ),
    )


def make_declaration(root_run: str = "acceptance", *, exact: bool = True,
                     stages: int = 80, proposals: int = 200000,
                     particles: int = 48, seed: int = 20261211) -> RunDeclaration:
    return RunDeclaration(
        run_id=root_run,
        seed=seed,
        batch_order=("batch-1", "batch-2"),
        rng_label="anneal",
        exact_check=exact,
        config=Config(
            particles=particles,
            sweeps=1,
            resample_below=0.55,
            resampling="systematic",
            schedule=Schedule(fraction=0.88, resolution=1e-9),
            proposal=Proposal(pair_probability=0.15),
            budget=Budget(stages=stages, proposals=proposals),
        ),
    )


class MultiBatchTests(unittest.TestCase):
    def test_central_station_recovery_trajectories_are_identical(self) -> None:
        model = make_model()
        batches = make_batches()
        declaration = make_declaration()
        central = run_batches(model, batches, declaration)
        self.assertTrue(central.complete, central.reason)
        self.assertEqual([d.batch_id for d in central.batches], ["batch-1", "batch-2"])
        verification = verify_batch_record(model, central, batches)
        self.assertTrue(verification["ok"], verification)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "stations"
            service = BatchService(model, declaration, FileBatchStore(root))
            service.register_batch(batches[0].plan())
            service.register_batch(batches[1].plan())

            # Contributions arrive from different stations and out of order.
            receipt = service.submit_item("batch-2", batches[1].items[1])
            self.assertEqual(receipt.status, "waiting")
            receipt = service.submit_item("batch-2", batches[1].items[0])
            # batch-2 is complete but must wait for batch-1's effective order.
            self.assertEqual(receipt.status, "waiting")
            self.assertEqual(receipt.missing, ())
            self.assertIn("batch-1", receipt.message)
            self.assertEqual(service.published_batches(), ())

            receipt = service.submit_item("batch-1", batches[0].items[0])
            self.assertEqual(receipt.status, "published")
            self.assertEqual([d.batch_id for d in service.published_batches()],
                             ["batch-1", "batch-2"])

            station_record = service.build_record()
            report = compare_run_records(
                central, station_record,
                AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                     weights=0.0, posterior=0.0),
                width=model.width,
            )
            self.assertTrue(report.ok, report.mismatches)
            self.assertEqual(len(report.checks), len(central.all_stages))

            # A new process/service instance reads published batches by ID and
            # a whole-batch resend returns the original immutable delivery.
            recovered = BatchService(model, declaration, FileBatchStore(root))
            for batch in batches:
                receipt = recovered.submit_batch(batch)
                self.assertEqual(receipt.status, "redelivered")
                self.assertEqual(receipt.delivery.content_hash, batch.content_hash)
                self.assertEqual(recovered.read_batch(batch.batch_id), receipt.delivery)
            recovered_record = recovered.build_record()
            report = compare_run_records(
                central, recovered_record,
                AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                     weights=0.0, posterior=0.0),
                width=model.width,
            )
            self.assertTrue(report.ok, report.mismatches)

            # The durable files are independently readable after object reload.
            self.assertEqual(
                recovered.read_batch("batch-1").population.states,
                central.get_batch("batch-1").population.states,
            )

    def test_published_item_conflict_is_reported_and_result_retained(self) -> None:
        model = make_model(width=2)
        batches = make_batches()
        # The helper tables have eight entries; replace with width-two tables.
        batches = (
            ObservationBatch("batch-1", (ObservationItem("item-1-a", (0.0, -0.2, -0.4, 1.2)),)),
            ObservationBatch("batch-2", (
                ObservationItem("item-2-a", (0.1, -0.1, 0.2, 0.8)),
                ObservationItem("item-2-b", (0.0, 0.3, -0.2, 0.5)),
            )),
        )
        declaration = make_declaration(particles=32)
        central = run_batches(model, batches, declaration)

        with tempfile.TemporaryDirectory() as temporary:
            service = BatchService(model, declaration, MemoryBatchStore())
            self.assertEqual(service.run_central(batches).reason, "all_batches_complete")
            original = service.read_batch("batch-1")
            original_evidence = original.cumulative_log_evidence
            original_population = original.population

            conflicting = ObservationItem("item-1-a", (0.9, -0.2, -0.4, 1.2))
            receipt = service.submit_item("batch-1", conflicting)
            self.assertEqual(receipt.status, "conflict")
            self.assertIsNotNone(receipt.conflict)
            self.assertEqual(receipt.conflict.phase, "published")
            self.assertEqual(receipt.conflict.action, "retain_published_result")
            self.assertEqual(receipt.delivery, original)

            retained = service.read_batch("batch-1")
            self.assertEqual(retained.cumulative_log_evidence, original_evidence)
            self.assertEqual(retained.population.states, original_population.states)
            self.assertEqual(retained.population.ancestors, original_population.ancestors)

            with self.assertRaises(BatchConflictError):
                service.submit_item("batch-1", conflicting, raise_on_conflict=True)

            # Resending the same conflicting whole batch also reports, never changes.
            bad_batch = ObservationBatch("batch-1", (conflicting,))
            receipt = service.submit_batch(bad_batch)
            self.assertEqual(receipt.status, "conflict")
            self.assertEqual(service.read_batch("batch-1").content_hash, batches[0].content_hash)
            self.assertEqual(central.get_batch("batch-1").cumulative_log_evidence,
                             retained.cumulative_log_evidence)

    def test_unconfirmed_conflict_pauses_batch_and_keeps_previous_publication(self) -> None:
        model = make_model(width=2)
        first = ObservationBatch("batch-1", (ObservationItem("a", (0.0, 0.0, 0.0, 1.0)),))
        second = ObservationBatch("batch-2", (
            ObservationItem("b1", (0.0, 1.0, 0.0, 0.0)),
            ObservationItem("b2", (1.0, 0.0, 0.0, 0.0)),
        ))
        declaration = RunDeclaration(
            run_id="conflict", seed=4, batch_order=("batch-1", "batch-2"),
            config=Config(particles=24, sweeps=1,
                          schedule=Schedule(fraction=0.9),
                          budget=Budget(stages=30, proposals=100000)),
        )
        with tempfile.TemporaryDirectory() as temporary:
            service = BatchService(model, declaration, FileBatchStore(Path(temporary) / "store"))
            self.assertEqual(service.submit_batch(first).status, "published")
            service.register_batch(second.plan())
            self.assertEqual(service.submit_item("batch-2", second.items[0]).status, "waiting")

            bad = ObservationItem("b1", (0.0, 2.0, 0.0, 0.0))
            receipt = service.submit_item("batch-2", bad)
            self.assertEqual(receipt.status, "paused")
            self.assertEqual(receipt.conflict.phase, "unconfirmed")
            self.assertEqual(receipt.conflict.action, "pause_batch")
            self.assertEqual(receipt.previous.segment_id, "batch-1")
            self.assertIsNone(service.store.get_delivery("batch-2"))
            self.assertEqual([d.batch_id for d in service.published_batches()], ["batch-1"])

            # A whole-batch resend after the pause only returns the conflict state.
            receipt = service.submit_batch(second)
            self.assertEqual(receipt.status, "conflicted_paused")
            self.assertIsNotNone(service.conflict("batch-2"))
            self.assertIsNotNone(service.read_batch("batch-1"))

    def test_budget_cutoff_publishes_only_completed_batches_and_keeps_progress(self) -> None:
        model = make_model(width=2)
        batch = ObservationBatch("batch-1", (ObservationItem("a", (0.0, -0.4, 0.2, 1.1)),))
        declaration = RunDeclaration(
            run_id="budget", seed=9, batch_order=("batch-1",),
            config=Config(particles=32, sweeps=1,
                          schedule=Schedule(fraction=0.95, resolution=1e-10),
                          budget=Budget(stages=2, proposals=100000)),
        )
        record = run_batches(model, [batch], declaration)
        self.assertFalse(record.complete)
        self.assertEqual(record.reason, "stage_limit")
        self.assertIsNotNone(record.base)
        self.assertEqual(record.batches, ())
        self.assertIsNotNone(record.progress)
        self.assertEqual(len(record.progress.stages), 1)
        self.assertEqual(record.progress.reason, "stage_limit")
        self.assertGreater(record.progress.temperature, 0.0)

        from annealcensus.batch_audit import logical_budget_accounting
        accounting = logical_budget_accounting(record)
        self.assertEqual(accounting["completed_temperature_steps"], 2)
        self.assertEqual(accounting["proposals"], 64)
        self.assertEqual(accounting["published_observation_batches"], 0)
        self.assertLessEqual(accounting["completed_temperature_steps"],
                             accounting["declared_stage_budget"])

        service = BatchService(model, declaration, MemoryBatchStore())
        receipt = service.submit_batch(batch)
        self.assertEqual(receipt.status, "partial")
        self.assertEqual(receipt.progress.reason, "stage_limit")
        self.assertEqual(service.published_batches(), ())
        self.assertEqual([d.segment_id for d in service.committed_segments()], ["__base__"])
        progress = service.progress("batch-1")
        self.assertIsNotNone(progress)
        self.assertEqual(len(progress.stages), 1)
        # Proposal accounting is the exact cost of the delivered completed step.
        self.assertEqual(progress.stages[0].stage.proposed, 32)

    def test_exact_finite_references_cover_every_completed_temperature(self) -> None:
        model = make_model(width=2)
        batches = (
            ObservationBatch("b1", (ObservationItem("i", (0.0, -0.3, 0.4, 1.2)),)),
        )
        declaration = RunDeclaration(
            run_id="exact", seed=31, batch_order=("b1",), exact_check=True,
            config=Config(particles=160, sweeps=2,
                          proposal=Proposal(0.1),
                          schedule=Schedule(fraction=0.9, resolution=1e-9),
                          budget=Budget(stages=40, proposals=1000000)),
        )
        record = run_batches(model, batches, declaration)
        self.assertTrue(record.complete)
        expected_stage_count = len(record.all_stages)
        rows = exact_audit_summary(record)
        self.assertEqual(len(rows), expected_stage_count)
        self.assertTrue(all(row["particle_estimate"] for row in rows))
        self.assertTrue(all(0.0 <= row["total_variation"] <= 1.0 for row in rows))

        final = record.get_batch("b1").exact
        self.assertIsNotNone(final)
        # Independently enumerate the same composite density at batch endpoint.
        from annealcensus.logs import logsumexp
        width = 2
        locked = tuple(model.potential.score(state) for state in range(4))
        active = batches[0].score_table(width)
        log_densities = tuple(
            model.prior.log_mass(state) + locked[state] + active[state]
            for state in range(4)
        )
        exact_z = logsumexp(log_densities)
        self.assertAlmostEqual(final.exact_log_evidence, exact_z, places=12)
        self.assertAlmostEqual(sum(final.exact_state_mass), 1.0, places=12)
        # The estimator bias is reported as its own field, not hidden in outputs.
        self.assertAlmostEqual(
            final.evidence_bias,
            final.particle_cumulative_log_evidence - final.exact_log_evidence,
            places=12,
        )

    def test_run_record_json_roundtrip(self) -> None:
        from annealcensus.trajectory_codec import load_run_record, write_run_record

        model = make_model(width=2)
        batches = (
            ObservationBatch("batch-1", (ObservationItem("item-1-a", (0.0, -0.2, -0.4, 1.2)),)),
        )
        declaration = RunDeclaration(
            run_id="acceptance", seed=20261211, batch_order=("batch-1",),
            exact_check=False,
            config=Config(particles=24, sweeps=1,
                          schedule=Schedule(fraction=0.88, resolution=1e-9),
                          proposal=Proposal(0.15),
                          budget=Budget(stages=80, proposals=200000)),
        )
        record = run_batches(model, batches, declaration)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "record.json"
            write_run_record(path, record)
            loaded = load_run_record(path)
            report = compare_run_records(
                record, loaded,
                AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                     weights=0.0, posterior=0.0),
                width=2,
            )
            self.assertTrue(report.ok, report.mismatches)

    def test_cross_process_recovery_returns_same_published_trajectory(self) -> None:
        model = make_model()
        batches = make_batches()
        declaration = make_declaration()
        central = run_batches(model, batches, declaration)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "cross-process"
            producer = BatchService.open_file(model, declaration, str(root))
            producer.run_central(list(batches))

            code = """
import os, sys
from pathlib import Path
from annealcensus import BatchService, RunDeclaration, Config, Target, Prior, Potential, ObservationBatch, ObservationItem
from annealcensus.schedule import Schedule
from annealcensus.budget import Budget
from annealcensus.proposal import Proposal
root = Path(os.environ['BATCH_TEST_ROOT'])
# Reconstruct the same declaration and model in the new process.
decl = RunDeclaration(run_id='acceptance', seed=20261211, batch_order=('batch-1','batch-2'), exact_check=True,
    config=Config(particles=48, sweeps=1, schedule=Schedule(fraction=.88,resolution=1e-9),
                  proposal=Proposal(.15), budget=Budget(stages=80, proposals=200000)))
model = Target(Prior(tuple(.3 + .08*i for i in range(3))), Potential((-.4,0.,.4), ((0,1,.35),(1,2,.35))))
b1 = ObservationBatch('batch-1', (ObservationItem('item-1-a', tuple(.2*(s-3) for s in range(8))),))
b2 = ObservationBatch('batch-2', (
    ObservationItem('item-2-a', tuple(-.15*s for s in range(8))),
    ObservationItem('item-2-b', tuple(.5 if s&1 else -.25 for s in range(8)))))
svc = BatchService.open_file(model, decl, str(root))
for b in (b1,b2):
    r = svc.submit_batch(b)
    assert r.status == 'redelivered', (b.batch_id, r.status, r.conflict)
rec = svc.build_record()
assert rec.complete, rec.reason
print('CROSS_PROCESS_OK', rec.cumulative_log_evidence, [d.segment_id for d in rec.batches])
"""
            env = dict(os.environ)
            env["BATCH_TEST_ROOT"] = str(root)
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                text=True,
                capture_output=True,
                timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("CROSS_PROCESS_OK", result.stdout)
            cross_line = next(line for line in result.stdout.splitlines() if line.startswith("CROSS_PROCESS_OK"))
            evidence = float(cross_line.split()[1])
            self.assertAlmostEqual(evidence, central.cumulative_log_evidence, places=12)

            # Parent-process reload after the child also matches exactly.
            recovered = BatchService(model, declaration, FileBatchStore(root)).build_record()
            report = compare_run_records(
                central, recovered,
                AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                     weights=0.0, posterior=0.0),
                width=model.width,
            )
            self.assertTrue(report.ok, report.mismatches)


if __name__ == "__main__":
    unittest.main(verbosity=2)
