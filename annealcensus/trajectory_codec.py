"""Decode persisted batch trajectory objects back into typed dataclasses."""
from __future__ import annotations

from typing import Any

from .batch_codec import read_json, write_json
from .budget import Budget
from .config import Config
from .ledger import Stage
from .observations import ExactTemperatureReference, PosteriorSnapshot
from .population import Population
from .proposal import Proposal
from .schedule import Schedule
from .trajectory import BatchProgress, BatchRunRecord, BatchStageRecord, ConflictReport, SegmentDelivery


def _stage(value: dict[str, Any]) -> Stage:
    return Stage(**value)


def _posterior(value: dict[str, Any] | None) -> PosteriorSnapshot | None:
    if value is None:
        return None
    return PosteriorSnapshot(
        bits=tuple(value["bits"]),
        count=tuple(value["count"]),
        pairs=tuple((int(pair[0]), int(pair[1]), float(pair[2])) for pair in value["pairs"]),
        state_mass=tuple(value["state_mass"]),
    )


def _exact(value: dict[str, Any] | None) -> ExactTemperatureReference | None:
    if value is None:
        return None
    return ExactTemperatureReference(**value)


def stage_record_from_dict(value: dict[str, Any]) -> BatchStageRecord:
    return BatchStageRecord(
        global_index=int(value["global_index"]),
        scope=str(value["scope"]),
        segment_id=str(value["segment_id"]),
        batch_id=value.get("batch_id"),
        stage_index=int(value["stage_index"]),
        stage=_stage(value["stage"]),
        population=Population(**value["population"]),
        cumulative_log_evidence_after=float(value["cumulative_log_evidence_after"]),
    )


def delivery_from_dict(body: dict[str, Any]) -> SegmentDelivery:
    return SegmentDelivery(
        segment_id=str(body["segment_id"]),
        kind=str(body["kind"]),
        order=int(body["order"]),
        batch_id=body.get("batch_id"),
        stages=tuple(stage_record_from_dict(item) for item in body["stages"]),
        log_evidence_increment=float(body["log_evidence_increment"]),
        cumulative_log_evidence=float(body["cumulative_log_evidence"]),
        population=Population(**body["population"]),
        weights=tuple(float(x) for x in body["weights"]),
        posterior=_posterior(body.get("posterior")),
        exact=_exact(body.get("exact")),
        audits=tuple(_exact(item) for item in body.get("audits", ())),
        item_hashes=tuple((str(pair[0]), str(pair[1])) for pair in body.get("item_hashes", ())),
        content_hash=body.get("content_hash"),
        rng_state=list(body["rng_state"]),
        total_stages=int(body["total_stages"]),
        total_proposals=int(body["total_proposals"]),
    )


def conflict_from_dict(body: dict[str, Any]) -> ConflictReport:
    return ConflictReport(**body)


def progress_from_dict(body: dict[str, Any]) -> BatchProgress:
    conflict = body.get("conflict")
    return BatchProgress(
        segment_id=str(body["segment_id"]),
        scope=str(body["scope"]),
        batch_id=body.get("batch_id"),
        order=int(body["order"]),
        status=str(body["status"]),
        manifest=tuple(body["manifest"]),
        received_item_ids=tuple(body["received_item_ids"]),
        missing_items=tuple(body["missing_items"]),
        stages=tuple(stage_record_from_dict(item) for item in body["stages"]),
        temperature=float(body["temperature"]),
        population=Population(**body["population"]) if body.get("population") else None,
        weights=tuple(float(x) for x in body.get("weights", ())),
        evidence_change_so_far=float(body["evidence_change_so_far"]),
        cumulative_log_evidence_so_far=float(body["cumulative_log_evidence_so_far"]),
        reason=str(body["reason"]),
        audits=tuple(_exact(item) for item in body.get("audits", ())),
        conflict=conflict_from_dict(conflict) if conflict else None,
    )


def declaration_from_dict(body: dict[str, Any]):
    config_body = body["config"]
    config = Config(
        particles=int(config_body["particles"]),
        sweeps=int(config_body["sweeps"]),
        resample_below=float(config_body["resample_below"]),
        resampling=str(config_body["resampling"]),
        schedule=Schedule(**config_body["schedule"]),
        proposal=Proposal(**config_body["proposal"]),
        budget=Budget(**config_body["budget"]),
    )
    from .declaration import RunDeclaration

    return RunDeclaration(
        run_id=str(body["run_id"]),
        seed=int(body["seed"]),
        config=config,
        batch_order=tuple(body.get("batch_order", ())),
        rng_label=str(body.get("rng_label", "anneal")),
        exact_check=bool(body.get("exact_check", False)),
        schema_version=int(body.get("schema_version", 1)),
    )


def record_from_dict(body: dict[str, Any]) -> BatchRunRecord:
    progress = body.get("progress")
    return BatchRunRecord(
        declaration=declaration_from_dict(body["declaration"]),
        declaration_digest=str(body["declaration_digest"]),
        model_fingerprint=str(body["model_fingerprint"]),
        initial_population=Population(**body["initial_population"]),
        initial_rng_state=list(body["initial_rng_state"]),
        base=delivery_from_dict(body["base"]) if body.get("base") else None,
        batches=tuple(delivery_from_dict(item) for item in body.get("batches", ())),
        progress=progress_from_dict(progress) if progress else None,
        reason=str(body["reason"]),
        complete=bool(body["complete"]),
        temperature=float(body["temperature"]),
        total_stages=int(body["total_stages"]),
        total_proposals=int(body["total_proposals"]),
        cumulative_log_evidence=float(body["cumulative_log_evidence"]),
    )


def write_run_record(path: str, record: BatchRunRecord) -> None:
    write_json(path, record)


def load_run_record(path: str):
    return record_from_dict(read_json(path))
