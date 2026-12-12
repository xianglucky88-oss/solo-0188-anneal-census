"""Published batch trajectories and unfinished-batch progress records."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .ledger import Stage
from .observations import ExactTemperatureReference, PosteriorSnapshot
from .population import Population


@dataclass(frozen=True)
class BatchStageRecord:
    """One committed temperature step with its global logical sequence."""

    global_index: int
    scope: str
    segment_id: str
    batch_id: Optional[str]
    stage_index: int
    stage: Stage
    population: Population
    cumulative_log_evidence_after: float


@dataclass(frozen=True)
class SegmentDelivery:
    """
    Immutable delivery for the base annealing segment or one observation batch.

    Observation batches use ``kind='batch'``; the model's original potential
    is optionally annealed as ``kind='base'`` before batch one.
    """

    segment_id: str
    kind: str
    order: int
    batch_id: Optional[str]
    stages: tuple[BatchStageRecord, ...]
    log_evidence_increment: float
    cumulative_log_evidence: float
    population: Population
    weights: tuple[float, ...]
    posterior: Optional[PosteriorSnapshot]
    exact: Optional[ExactTemperatureReference]
    audits: tuple[ExactTemperatureReference, ...]
    item_hashes: tuple[tuple[str, str], ...]
    content_hash: Optional[str]
    rng_state: list[Any]
    total_stages: int
    total_proposals: int

    @property
    def batch(self) -> bool:
        return self.kind == "batch"

    @property
    def temperature(self) -> float:
        return self.stages[-1].stage.upper if self.stages else 0.0

    @property
    def proposed(self) -> int:
        return sum(record.stage.proposed for record in self.stages)

    @property
    def accepted(self) -> int:
        return sum(record.stage.accepted for record in self.stages)

    @property
    def resamplings(self) -> int:
        return sum(1 for record in self.stages if record.stage.resampled)


# Public domain name used by callers that think in observation batches.
BatchDelivery = SegmentDelivery


@dataclass(frozen=True)
class ConflictReport:
    """A stable, serializable conflict between fixed item identity and content."""

    run_id: str
    batch_id: str
    item_id: str
    existing_content_hash: str
    incoming_content_hash: str
    phase: str
    action: str
    retained_batch_id: Optional[str]
    message: str


@dataclass(frozen=True)
class BatchProgress:
    """Queryable progress for an unfinished batch; never a published result."""

    segment_id: str
    scope: str
    batch_id: Optional[str]
    order: int
    status: str
    manifest: tuple[str, ...]
    received_item_ids: tuple[str, ...]
    missing_items: tuple[str, ...]
    stages: tuple[BatchStageRecord, ...]
    temperature: float
    population: Optional[Population]
    weights: tuple[float, ...]
    evidence_change_so_far: float
    cumulative_log_evidence_so_far: float
    reason: str
    audits: tuple[ExactTemperatureReference, ...] = ()
    conflict: Optional[ConflictReport] = None


@dataclass(frozen=True)
class BatchRunRecord:
    """Complete logical result of one declaration and ordered batch list."""

    declaration: Any
    declaration_digest: str
    model_fingerprint: str
    initial_population: Population
    initial_rng_state: list[Any]
    base: Optional[SegmentDelivery]
    batches: tuple[SegmentDelivery, ...]
    progress: Optional[BatchProgress]
    reason: str
    complete: bool
    temperature: float
    total_stages: int
    total_proposals: int
    cumulative_log_evidence: float

    @property
    def delivered_batches(self) -> tuple[SegmentDelivery, ...]:
        return self.batches

    @property
    def all_stages(self) -> tuple[BatchStageRecord, ...]:
        stages: list[BatchStageRecord] = []
        if self.base is not None:
            stages.extend(self.base.stages)
        for delivery in self.batches:
            stages.extend(delivery.stages)
        if self.progress is not None:
            stages.extend(self.progress.stages)
        return tuple(stages)

    def get_batch(self, batch_id: str) -> SegmentDelivery:
        for delivery in self.batches:
            if delivery.batch_id == batch_id:
                return delivery
        raise KeyError(batch_id)
