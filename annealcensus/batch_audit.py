"""Deterministic trajectory comparison and caller-toleranced acceptance checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .batch_engine import BatchEngine
from .declaration import ordered_batches
from .ledger import Result
from .observations import ExactTemperatureReference, posterior_snapshot
from .trajectory import BatchRunRecord, SegmentDelivery
from .verify import verify
from .weights import linear


@dataclass(frozen=True)
class AcceptanceTolerances:
    """Absolute error limits supplied by the caller before the run."""

    temperature: float = 1e-12
    evidence: float = 1e-8
    batch_evidence: float = 1e-8
    weights: float = 1e-10
    posterior: float = 1e-10
    rng: bool = True

    def __post_init__(self) -> None:
        for name in ("temperature", "evidence", "batch_evidence", "weights", "posterior"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"tolerance {name} must be a nonnegative number")
        if type(self.rng) is not bool:
            raise ValueError("rng must be boolean")

    @classmethod
    def from_mapping(cls, values: dict[str, float] | None) -> "AcceptanceTolerances":
        if values is None:
            return cls()
        return cls(**values)


@dataclass(frozen=True)
class TemperatureCheck:
    segment_id: str
    batch_id: str | None
    stage_index: int
    temperature_error: float
    stop_state_matches: bool
    proposed_expected: int
    proposed_actual: int
    proposed_matches: bool
    accepted_matches: bool
    states_exact: bool
    ancestors_exact: bool
    weights_max_abs_error: float
    cumulative_evidence_error: float
    posterior_max_abs_error: float
    rng_boundary_matches: bool | None


@dataclass(frozen=True)
class AcceptanceReport:
    ok: bool
    checks: tuple[TemperatureCheck, ...]
    mismatches: tuple[dict[str, Any], ...] = ()
    max_abs_errors: dict[str, float] = field(default_factory=dict)

    def raise_if_failed(self) -> None:
        if not self.ok:
            details = "\n".join(
                f"{item.get('path')}: {item.get('detail')}" for item in self.mismatches[:20]
            )
            raise AssertionError(f"batch trajectory acceptance failed:\n{details}")


def _max_abs_sequence(expected: Sequence[float], actual: Sequence[float]) -> float:
    if len(expected) != len(actual):
        return float("inf")
    return max((abs(float(a) - float(e)) for e, a in zip(expected, actual, strict=True)), default=0.0)


def _posterior_max_error(expected_population: Any, actual_population: Any, width: int) -> float:
    expected = posterior_snapshot(expected_population, width)
    actual = posterior_snapshot(actual_population, width)
    return max(
        _max_abs_sequence(expected.bits, actual.bits),
        _max_abs_sequence(expected.count, actual.count),
        max(abs(pair_e[2] - pair_a[2])
            for pair_e, pair_a in zip(expected.pairs, actual.pairs, strict=True))
        if expected.pairs else 0.0,
    )


def _rng_equal(expected: list[Any], actual: list[Any]) -> bool:
    return list(expected) == list(actual)


def compare_segments(
    expected: SegmentDelivery,
    actual: SegmentDelivery,
    tolerances: AcceptanceTolerances,
    mismatches: list[dict[str, Any]],
    checks: list[TemperatureCheck],
    max_errors: dict[str, float],
    *,
    width: int,
    stop_state: str = "target",
) -> None:
    prefix = f"segment:{expected.segment_id}"
    if expected.kind != actual.kind or expected.order != actual.order or expected.batch_id != actual.batch_id:
        mismatches.append({"path": prefix, "detail": "segment identity/order differs"})

    batch_error = abs(expected.log_evidence_increment - actual.log_evidence_increment)
    cumulative_error = abs(expected.cumulative_log_evidence - actual.cumulative_log_evidence)
    max_errors["batch_evidence"] = max(max_errors.get("batch_evidence", 0.0), batch_error)
    max_errors["cumulative_evidence"] = max(max_errors.get("cumulative_evidence", 0.0), cumulative_error)
    if batch_error > tolerances.batch_evidence:
        mismatches.append({"path": f"{prefix}:batch_evidence", "detail": batch_error})
    if cumulative_error > tolerances.evidence:
        mismatches.append({"path": f"{prefix}:cumulative_evidence", "detail": cumulative_error})

    if tolerances.rng and not _rng_equal(expected.rng_state, actual.rng_state):
        mismatches.append({"path": f"{prefix}:rng_state", "detail": "RNG boundary differs"})

    if len(expected.stages) != len(actual.stages):
        mismatches.append({
            "path": f"{prefix}:stages",
            "detail": f"stage count {len(expected.stages)} != {len(actual.stages)}",
        })

    for index, (expected_stage, actual_stage) in enumerate(zip(expected.stages, actual.stages, strict=False)):
        path = f"{prefix}:stage:{index}"
        temperature_error = abs(expected_stage.stage.upper - actual_stage.stage.upper)
        max_errors["temperature"] = max(max_errors.get("temperature", 0.0), temperature_error)
        if temperature_error > tolerances.temperature:
            mismatches.append({"path": f"{path}:temperature", "detail": temperature_error})

        for field_name in ("lower", "upper", "proposed", "accepted", "resampled",
                          "distinct_ancestors", "resampled"):
            expected_value = getattr(expected_stage.stage, field_name)
            actual_value = getattr(actual_stage.stage, field_name)
            if expected_value != actual_value:
                # Floating schedule/accounting fields are covered by temperature
                # and evidence tolerances; integer/count fields must be exact.
                if field_name in {"proposed", "accepted", "distinct_ancestors", "resampled"}:
                    mismatches.append({"path": f"{path}:{field_name}", "detail": (expected_value, actual_value)})

        states_exact = expected_stage.population.states == actual_stage.population.states
        ancestors_exact = expected_stage.population.ancestors == actual_stage.population.ancestors
        if not states_exact:
            mismatches.append({"path": f"{path}:particle_states", "detail": "state order/values differ"})
        if not ancestors_exact:
            mismatches.append({"path": f"{path}:ancestors", "detail": "lineage order/IDs differ"})

        weights_error = _max_abs_sequence(
            linear(expected_stage.population.log_weights),
            linear(actual_stage.population.log_weights),
        )
        max_errors["weights"] = max(max_errors.get("weights", 0.0), weights_error)
        if weights_error > tolerances.weights:
            mismatches.append({"path": f"{path}:weights", "detail": weights_error})

        cumulative_stage_error = abs(
            expected_stage.cumulative_log_evidence_after
            - actual_stage.cumulative_log_evidence_after
        )
        max_errors["stage_cumulative_evidence"] = max(
            max_errors.get("stage_cumulative_evidence", 0.0), cumulative_stage_error
        )
        if cumulative_stage_error > tolerances.evidence:
            mismatches.append({"path": f"{path}:cumulative_evidence", "detail": cumulative_stage_error})

        posterior_error = _posterior_max_error(
            expected_stage.population, actual_stage.population, width
        )
        max_errors["posterior"] = max(max_errors.get("posterior", 0.0), posterior_error)
        if posterior_error > tolerances.posterior:
            mismatches.append({"path": f"{path}:posterior", "detail": posterior_error})

        checks.append(
            TemperatureCheck(
                segment_id=expected.segment_id,
                batch_id=expected.batch_id,
                stage_index=index,
                temperature_error=temperature_error,
                stop_state_matches=True,
                proposed_expected=expected_stage.stage.proposed,
                proposed_actual=actual_stage.stage.proposed,
                proposed_matches=expected_stage.stage.proposed == actual_stage.stage.proposed,
                accepted_matches=expected_stage.stage.accepted == actual_stage.stage.accepted,
                states_exact=states_exact,
                ancestors_exact=ancestors_exact,
                weights_max_abs_error=weights_error,
                cumulative_evidence_error=cumulative_stage_error,
                posterior_max_abs_error=posterior_error,
                rng_boundary_matches=_rng_equal(expected.rng_state, actual.rng_state) if index == len(expected.stages) - 1 else None,
            )
        )

    final_posterior_error = _max_abs_sequence(
        expected.posterior.bits if expected.posterior else (),
        actual.posterior.bits if actual.posterior else (),
    )
    if expected.posterior is not None and actual.posterior is not None:
        final_posterior_error = max(
            final_posterior_error,
            _max_abs_sequence(expected.posterior.count, actual.posterior.count),
            max(abs(e[2] - a[2]) for e, a in zip(expected.posterior.pairs, actual.posterior.pairs, strict=True))
            if expected.posterior.pairs else 0.0,
        )
    max_errors["final_posterior"] = max(max_errors.get("final_posterior", 0.0), final_posterior_error)
    if final_posterior_error > tolerances.posterior:
        mismatches.append({"path": f"{prefix}:posterior", "detail": final_posterior_error})


def compare_run_records(
    expected: BatchRunRecord,
    actual: BatchRunRecord,
    tolerances: AcceptanceTolerances | dict[str, float] | None = None,
    *,
    width: int | None = None,
) -> AcceptanceReport:
    tol = tolerances if isinstance(tolerances, AcceptanceTolerances) else AcceptanceTolerances.from_mapping(tolerances)
    mismatches: list[dict[str, Any]] = []
    checks: list[TemperatureCheck] = []
    max_errors: dict[str, float] = {}

    if width is None:
        for segment in ([expected.base] if expected.base is not None else []) + list(expected.batches):
            if segment.posterior is not None:
                width = len(segment.posterior.bits)
                break
        if width is None:
            raise ValueError("width must be supplied when records contain no posterior snapshots")

    if expected.declaration_digest != actual.declaration_digest:
        mismatches.append({"path": "declaration_digest", "detail": (expected.declaration_digest, actual.declaration_digest)})
    if expected.model_fingerprint != actual.model_fingerprint:
        mismatches.append({"path": "model_fingerprint", "detail": (expected.model_fingerprint, actual.model_fingerprint)})
    if expected.complete != actual.complete or expected.reason != actual.reason:
        mismatches.append({"path": "run_stop", "detail": (expected.complete, expected.reason, actual.complete, actual.reason)})

    initial_states = expected.initial_population.states == actual.initial_population.states
    initial_ancestors = expected.initial_population.ancestors == actual.initial_population.ancestors
    initial_weights = _max_abs_sequence(
        linear(expected.initial_population.log_weights),
        linear(actual.initial_population.log_weights),
    )
    max_errors["initial_weights"] = initial_weights
    if not initial_states:
        mismatches.append({"path": "initial_population.states", "detail": "initial particle order/state differs"})
    if not initial_ancestors:
        mismatches.append({"path": "initial_population.ancestors", "detail": "initial lineage order differs"})
    if initial_weights > tol.weights:
        mismatches.append({"path": "initial_population.weights", "detail": initial_weights})
    if expected.initial_rng_state != actual.initial_rng_state:
        mismatches.append({"path": "initial_rng_state", "detail": "initial random boundary differs"})

    expected_segments = []
    if expected.base is not None:
        expected_segments.append(expected.base)
    expected_segments.extend(expected.batches)
    actual_by_id = {segment.segment_id: segment for segment in (
        ( [actual.base] if actual.base is not None else []) + list(actual.batches)
    )}
    for expected_segment in expected_segments:
        actual_segment = actual_by_id.get(expected_segment.segment_id)
        if actual_segment is None:
            mismatches.append({"path": f"segment:{expected_segment.segment_id}", "detail": "missing actual delivery"})
            continue
        compare_segments(
            expected_segment, actual_segment, tol, mismatches, checks, max_errors,
            width=width,
        )

    return AcceptanceReport(
        ok=not mismatches,
        checks=tuple(checks),
        mismatches=tuple(mismatches),
        max_abs_errors=dict(sorted(max_errors.items())),
    )


def logical_budget_accounting(record: BatchRunRecord) -> dict[str, int]:
    """
    Reconcile the declared whole-run budget against delivered logical steps.

    Published segments and a currently queryable unfinished progress segment are
    counted once from their stage receipts; redelivery and recovery recomputation
    do not add duplicate published work.
    """
    stages = record.all_stages
    return {
        "completed_temperature_steps": len(stages),
        "proposals": sum(stage_record.stage.proposed for stage_record in stages),
        "accepted": sum(stage_record.stage.accepted for stage_record in stages),
        "resamplings": sum(1 for item in stages if item.stage.resampled),
        "published_observation_batches": len(record.batches),
        "published_segments": len(record.batches) + (1 if record.base is not None else 0),
        "declared_stage_budget": record.declaration.config.budget.stages,
        "declared_proposal_budget": record.declaration.config.budget.proposals,
    }


def exact_audit_summary(record: BatchRunRecord) -> tuple[dict[str, Any], ...]:
    """Flatten finite-state audit rows and explicitly retain estimator bias."""
    rows: list[dict[str, Any]] = []
    segments = ([record.base] if record.base is not None else []) + list(record.batches)
    for delivery in segments:
        for audit in delivery.audits:
            rows.append(_audit_row(delivery.segment_id, audit))
    if record.progress is not None:
        for audit in record.progress.audits:
            rows.append(_audit_row(record.progress.segment_id, audit))
    return tuple(rows)


def _audit_row(segment_id: str, audit: ExactTemperatureReference) -> dict[str, Any]:
    return {
        "segment_id": segment_id,
        "batch_id": audit.batch_id,
        "stage_index": audit.stage_index,
        "global_index": audit.global_index,
        "temperature": audit.temperature,
        "exact_log_evidence": audit.exact_log_evidence,
        "particle_cumulative_log_evidence": audit.particle_cumulative_log_evidence,
        "evidence_bias": audit.evidence_bias,
        "max_state_abs_error": audit.max_state_abs_error,
        "total_variation": audit.total_variation,
        "max_bit_error": audit.max_bit_error,
        "estimator": audit.estimator,
        "particle_estimate": audit.particle_estimate,
    }


def verify_batch_record(model: Any, record: BatchRunRecord, batches: Any = None) -> dict[str, Any]:
    """
    Re-check the public declaration binding, initial state and segment ledgers.

    This is a local verification helper for a caller that has the same model and
    batch list.  It does not replace the independent acceptance record.
    """
    declaration = record.declaration
    checks: dict[str, Any] = {
        "declaration_digest": record.declaration_digest == declaration.declaration_digest(),
    }

    if batches is not None:
        ordered = ordered_batches(declaration, batches)
        checks["model_fingerprint"] = (
            record.model_fingerprint == declaration.fingerprint(model, ordered)
        )
    else:
        checks["model_fingerprint"] = (
            record.model_fingerprint == declaration.fingerprint(model, record.batches)
        )

    fresh = BatchEngine.fresh(model, declaration)
    checks["initial_states"] = record.initial_population.states == fresh.initial_population.states
    checks["initial_ancestors"] = (
        record.initial_population.ancestors == fresh.initial_population.ancestors
    )
    checks["initial_weights"] = (
        record.initial_population.log_weights == fresh.initial_population.log_weights
    )
    checks["initial_rng_boundary"] = record.initial_rng_state == fresh.initial_rng_state

    segment_verification: list[dict[str, Any]] = []
    segments = ([record.base] if record.base is not None else []) + list(record.batches)
    for delivery in segments:
        result = Result(
            delivery.temperature,
            delivery.population,
            tuple(stage.stage for stage in delivery.stages),
            "target",
        )
        segment_verification.append({
            "segment_id": delivery.segment_id,
            "valid": verify(result, declaration.config),
            "rng_boundary_present": bool(delivery.rng_state),
        })

    if record.progress is not None and record.progress.stages:
        progress = record.progress
        partial_result = Result(
            progress.temperature,
            progress.population,
            tuple(stage.stage for stage in progress.stages),
            progress.reason,
        )
        segment_verification.append({
            "segment_id": progress.segment_id,
            "valid": verify(partial_result, declaration.config),
            "rng_boundary_present": False,
        })

    expected_order = list(declaration.batch_order)
    actual_order = [delivery.batch_id for delivery in record.batches]
    checks["batch_order"] = actual_order == expected_order if expected_order else True
    checks["segment_ledgers"] = all(item["valid"] for item in segment_verification)
    accounting = logical_budget_accounting(record)
    checks["stage_budget"] = (
        accounting["completed_temperature_steps"] <= declaration.config.budget.stages
    )
    checks["proposal_budget"] = (
        accounting["proposals"] <= declaration.config.budget.proposals
    )
    checks["ok"] = all(bool(value) for key, value in checks.items() if key != "ok")
    return {"ok": checks["ok"], "checks": checks, "segments": segment_verification,
            "accounting": accounting}
