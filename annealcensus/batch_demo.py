"""Runnable end-to-end demonstration of ordered multi-batch annealing."""
from __future__ import annotations

import tempfile
from pathlib import Path

from .batch_audit import AcceptanceTolerances, compare_run_records, exact_audit_summary
from .batch_engine import run_batches
from .batch_service import BatchService
from .declaration import declaration_for_batches
from .observations import ObservationBatch, ObservationItem
from .potentials import Potential
from .priors import Prior
from .config import Config
from .proposal import Proposal
from .schedule import Schedule
from .target import Target


def demo_model() -> Target:
    return Target(
        Prior((0.32, 0.47, 0.61)),
        Potential((-0.8, 0.35, -0.2), ((0, 1, 0.55), (1, 2, -0.4))),
    )


def demo_batches() -> tuple[ObservationBatch, ...]:
    size = 8
    return (
        ObservationBatch(
            "batch-1",
            (ObservationItem("likelihood-1", tuple(0.25 * (state - 3) for state in range(size)),
                             station="station-a"),),
        ),
        ObservationBatch(
            "batch-2",
            (
                ObservationItem("likelihood-2a", tuple(-0.12 * state for state in range(size)),
                                 station="station-b"),
                ObservationItem("likelihood-2b", tuple(0.6 if state & 1 else -0.3 for state in range(size)),
                                 station="station-c"),
            ),
        ),
    )


def run_demo() -> int:
    model = demo_model()
    batches = demo_batches()
    declaration = declaration_for_batches(
        "anneal-census-multi-batch-demo",
        batches,
        Config(
            particles=96,
            sweeps=1,
            resample_below=0.55,
            schedule=Schedule(fraction=0.9, resolution=1e-9),
            proposal=Proposal(pair_probability=0.15),
        ),
        seed=20261211,
        exact_check=True,
    )

    central = run_batches(model, batches, declaration, exact_check=True)
    print(
        f"central: reason={central.reason} temperature={central.temperature:.12f} "
        f"log_evidence={central.cumulative_log_evidence:.12f} "
        f"stages={len(central.all_stages)} proposals={central.total_proposals}"
    )
    for delivery in [central.base, *central.batches]:
        assert delivery is not None
        bias = delivery.exact.evidence_bias if delivery.exact is not None else 0.0
        tv = delivery.exact.total_variation if delivery.exact is not None else 0.0
        print(
            f"  {delivery.segment_id:9s} order={delivery.order:2d} "
            f"batch_evidence_change={delivery.log_evidence_increment:+.10f} "
            f"cumulative={delivery.cumulative_log_evidence:+.10f} "
            f"stages={len(delivery.stages)} proposed={delivery.proposed} "
            f"ancestors={len(set(delivery.population.ancestors))} "
            f"exact_evidence_bias={bias:+.6f} state_tv={tv:.6f}"
        )

    with tempfile.TemporaryDirectory(prefix="anneal-batch-demo-") as temporary:
        root = Path(temporary) / "station-store"
        station = BatchService.open_file(model, declaration, str(root))
        station.register_batch(batches[0].plan())
        station.register_batch(batches[1].plan())

        # Different stations deliver contributions; batch-2 arrives first but
        # cannot start before declaration order batch-1 is complete.
        assert station.submit_item("batch-2", batches[1].items[1]).status == "waiting"
        assert station.submit_item("batch-2", batches[1].items[0]).status == "waiting"
        first = station.submit_item("batch-1", batches[0].items[0])
        assert first.status == "published", first.message
        station_record = station.build_record()

        report = compare_run_records(
            central,
            station_record,
            AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                 weights=0.0, posterior=0.0),
            width=model.width,
        )
        assert report.ok, report.mismatches
        print(f"station trajectory: exact match across {len(report.checks)} completed temperatures")

        # A new process-like service instance reads publications and accepts
        # whole-batch redelivery without changing evidence or posterior.
        recovered = BatchService.open_file(model, declaration, str(root))
        before = recovered.read_batch("batch-1").cumulative_log_evidence
        for batch in batches:
            receipt = recovered.submit_batch(batch)
            assert receipt.status == "redelivered", receipt.status
        after = recovered.read_batch("batch-1").cumulative_log_evidence
        assert before == after
        recovered_report = compare_run_records(
            central, recovered.build_record(),
            AcceptanceTolerances(temperature=0.0, evidence=0.0, batch_evidence=0.0,
                                 weights=0.0, posterior=0.0),
            width=model.width,
        )
        assert recovered_report.ok, recovered_report.mismatches
        print("cross-instance read-back and whole-batch resend: original results returned")

        conflicting = ObservationItem(
            batches[0].items[0].item_id,
            tuple(value + 0.75 for value in batches[0].items[0].log_likelihood),
        )
        conflict_receipt = recovered.submit_item("batch-1", conflicting)
        assert conflict_receipt.status == "conflict"
        assert conflict_receipt.conflict is not None
        assert conflict_receipt.conflict.phase == "published"
        assert recovered.read_batch("batch-1").content_hash == batches[0].content_hash
        print(
            "published conflict: reported and original batch retained "
            f"({conflict_receipt.conflict.item_id})"
        )

    rows = exact_audit_summary(central)
    print(f"finite-state audit rows: {len(rows)}; every row carries an independent particle bias")
    print("multi-batch demo OK")
    return 0


def main() -> None:
    raise SystemExit(run_demo())


if __name__ == "__main__":
    main()
