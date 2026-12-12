"""Deterministic segment engine for ordered multi-batch annealing."""
from __future__ import annotations

from math import fsum
from typing import Any, Callable, Optional

from .batch_codec import rng_from_json, rng_to_json
from .declaration import RunDeclaration, ordered_batches
from .initial import initialize
from .observations import (
    CompositeTemperedTarget,
    ExactTemperatureReference,
    ObservationBatch,
    build_exact_reference,
    posterior_snapshot,
)
from .randomness import stream
from .stage import advance
from .trajectory import (
    BatchProgress,
    BatchRunRecord,
    BatchStageRecord,
    SegmentDelivery,
)
from .weights import linear

ZERO_SCORES: tuple[float, ...] = ()


class BatchEngine:
    """
    Drive base and observation segments with one shared RNG and budget.

    A segment is one local temperature path from zero to one.  The first
    segment anneals the model's own potential; every later segment anneals one
    complete observation batch while locking all earlier effects at full
    coefficient.
    """

    def __init__(
        self,
        model: Any,
        declaration: RunDeclaration,
        random: Any,
        initial_population: Any,
        initial_rng_state: list[Any],
        *,
        population: Optional[Any] = None,
        total_stages: int = 0,
        total_proposals: int = 0,
        evidence_parts: Optional[list[float]] = None,
        committed: tuple[SegmentDelivery, ...] = (),
    ) -> None:
        self.model = model
        self.declaration = declaration
        self.config = declaration.config
        self.width = model.width
        self.random = random
        self.initial_population = initial_population
        self.initial_rng_state = initial_rng_state
        self.population = initial_population if population is None else population
        self.total_stages = total_stages
        self.total_proposals = total_proposals
        self.evidence_parts = list(evidence_parts or [])
        self.committed = tuple(committed)
        size = 1 << self.width
        self.prior_log_mass = tuple(model.prior.log_mass(state) for state in range(size))
        self.base_scores = tuple(model.potential.score(state) for state in range(size))

    @classmethod
    def fresh(cls, model: Any, declaration: RunDeclaration) -> "BatchEngine":
        random = stream(declaration.seed, declaration.rng_label)
        initial_population = initialize(model, declaration.config.particles, random)
        return cls(
            model,
            declaration,
            random,
            initial_population,
            rng_to_json(random.getstate()),
            population=initial_population,
        )

    @classmethod
    def restored(
        cls,
        model: Any,
        declaration: RunDeclaration,
        committed: tuple[SegmentDelivery, ...],
    ) -> "BatchEngine":
        if not committed:
            return cls.fresh(model, declaration)
        initial_random = stream(declaration.seed, declaration.rng_label)
        initial_population = initialize(model, declaration.config.particles, initial_random)
        initial_rng_state = rng_to_json(initial_random.getstate())
        boundary = committed[-1]
        random = rng_from_json(boundary.rng_state)
        evidence_parts = [
            record.stage.log_increment
            for delivery in committed
            for record in delivery.stages
        ]
        return cls(
            model,
            declaration,
            random,
            initial_population,
            initial_rng_state,
            population=boundary.population,
            total_stages=boundary.total_stages,
            total_proposals=boundary.total_proposals,
            evidence_parts=evidence_parts,
            committed=committed,
        )

    def cumulative_evidence(self) -> float:
        return fsum(self.evidence_parts) if self.evidence_parts else 0.0

    def _stop_reason(self, temperature: float) -> str:
        budget = self.config.budget
        if temperature == 1.0:
            return "target"
        if self.total_stages >= budget.stages:
            return "stage_limit"
        next_cost = self.config.particles * self.config.sweeps
        if self.total_proposals + next_cost > budget.proposals:
            return "proposal_limit"
        return "paused"

    def _run_segment(
        self,
        *,
        scope: str,
        segment_id: str,
        order: int,
        batch: Optional[ObservationBatch],
        locked_scores: tuple[float, ...],
        active_scores: tuple[float, ...],
        exact_check: bool,
        manifest: tuple[str, ...] = (),
        received_item_ids: tuple[str, ...] = (),
    ) -> SegmentDelivery | BatchProgress:
        target = CompositeTemperedTarget(
            self.width, self.model.prior, locked_scores, active_scores
        )
        segment_records: list[BatchStageRecord] = []
        audits: list[ExactTemperatureReference] = []
        temperature = 0.0
        reason = "paused"

        while True:
            reason = self._stop_reason(temperature)
            if reason != "paused":
                break

            scores = tuple(active_scores[state] for state in self.population.states)
            following = self.config.schedule.next(
                temperature, self.population.log_weights, scores
            )
            if following <= temperature:
                reason = "temperature_resolution"
                break

            before_rng = self.random.getstate()
            try:
                population, stage = advance(
                    target,
                    self.population,
                    temperature,
                    following,
                    scores,
                    self.config,
                    self.random,
                )
            except Exception:
                self.random.setstate(before_rng)
                raise

            self.evidence_parts.append(stage.log_increment)
            cumulative_after = fsum(self.evidence_parts)
            record = BatchStageRecord(
                global_index=self.total_stages,
                scope=scope,
                segment_id=segment_id,
                batch_id=batch.batch_id if batch is not None else None,
                stage_index=len(segment_records),
                stage=stage,
                population=population,
                cumulative_log_evidence_after=cumulative_after,
            )
            segment_records.append(record)

            if exact_check:
                audits.append(
                    build_exact_reference(
                        scope=scope,
                        batch_id=batch.batch_id if batch is not None else None,
                        stage_index=record.stage_index,
                        global_index=record.global_index,
                        temperature=stage.upper,
                        width=self.width,
                        prior_log_mass=self.prior_log_mass,
                        locked_scores=locked_scores,
                        active_scores=active_scores,
                        population=population,
                        particle_cumulative_log_evidence=cumulative_after,
                    )
                )

            self.population = population
            temperature = stage.upper
            self.total_stages += 1
            self.total_proposals += stage.proposed

            if temperature == 1.0:
                reason = "target"
                break

        change = fsum(record.stage.log_increment for record in segment_records)
        cumulative = self.cumulative_evidence()
        weights = linear(self.population.log_weights)

        if reason != "target" or temperature < 1.0:
            return BatchProgress(
                segment_id=segment_id,
                scope=scope,
                batch_id=batch.batch_id if batch is not None else None,
                order=order,
                status="partial",
                manifest=manifest,
                received_item_ids=received_item_ids,
                missing_items=tuple(item_id for item_id in manifest
                                    if item_id not in set(received_item_ids)),
                stages=tuple(segment_records),
                temperature=temperature,
                population=self.population,
                weights=weights,
                evidence_change_so_far=change,
                cumulative_log_evidence_so_far=cumulative,
                reason=reason,
                audits=tuple(audits),
            )

        posterior = posterior_snapshot(self.population, self.width)
        delivery = SegmentDelivery(
            segment_id=segment_id,
            kind=scope,
            order=order,
            batch_id=batch.batch_id if batch is not None else None,
            stages=tuple(segment_records),
            log_evidence_increment=change,
            cumulative_log_evidence=cumulative,
            population=self.population,
            weights=weights,
            posterior=posterior,
            exact=audits[-1] if audits else None,
            audits=tuple(audits),
            item_hashes=batch.item_hashes if batch is not None else (),
            content_hash=batch.content_hash if batch is not None else None,
            rng_state=rng_to_json(self.random.getstate()),
            total_stages=self.total_stages,
            total_proposals=self.total_proposals,
        )
        return delivery

    def run_base(self, *, exact_check: bool | None = None) -> SegmentDelivery | BatchProgress:
        check = self.declaration.exact_check if exact_check is None else exact_check
        return self._run_segment(
            scope="base",
            segment_id="__base__",
            order=-1,
            batch=None,
            locked_scores=(0.0,) * (1 << self.width),
            active_scores=self.base_scores,
            exact_check=check,
        )

    def run_batch(
        self,
        batch: ObservationBatch,
        locked_scores: tuple[float, ...],
        *,
        order: int,
        active_scores: tuple[float, ...] | None = None,
        exact_check: bool | None = None,
    ) -> SegmentDelivery | BatchProgress:
        check = self.declaration.exact_check if exact_check is None else exact_check
        table = active_scores if active_scores is not None else batch.score_table(self.width)
        return self._run_segment(
            scope="batch",
            segment_id=batch.batch_id,
            order=order,
            batch=batch,
            locked_scores=locked_scores,
            active_scores=table,
            exact_check=check,
            manifest=batch.manifest,
            received_item_ids=batch.manifest,
        )

    def run_all(
        self,
        batches: Any,
        *,
        exact_check: bool | None = None,
        on_delivery: Optional[Callable[[SegmentDelivery], None]] = None,
    ) -> BatchRunRecord:
        ordered = ordered_batches(self.declaration, batches)
        check = self.declaration.exact_check if exact_check is None else exact_check
        declaration_digest = self.declaration.declaration_digest()
        model_fingerprint = self.declaration.fingerprint(self.model, ordered)

        base_result = self.run_base(exact_check=check)
        if isinstance(base_result, BatchProgress):
            return BatchRunRecord(
                declaration=self.declaration,
                declaration_digest=declaration_digest,
                model_fingerprint=model_fingerprint,
                initial_population=self.initial_population,
                initial_rng_state=self.initial_rng_state,
                base=None,
                batches=(),
                progress=base_result,
                reason=base_result.reason,
                complete=False,
                temperature=base_result.temperature,
                total_stages=self.total_stages,
                total_proposals=self.total_proposals,
                cumulative_log_evidence=self.cumulative_evidence(),
            )
        base = base_result
        self.committed = (*self.committed, base)
        if on_delivery is not None:
            on_delivery(base)

        locked = self.base_scores
        deliveries: list[SegmentDelivery] = []
        for order, batch in enumerate(ordered):
            active = batch.score_table(self.width)
            result = self.run_batch(
                batch,
                locked,
                order=order,
                active_scores=active,
                exact_check=check,
            )
            if isinstance(result, BatchProgress):
                return BatchRunRecord(
                    declaration=self.declaration,
                    declaration_digest=declaration_digest,
                    model_fingerprint=model_fingerprint,
                    initial_population=self.initial_population,
                    initial_rng_state=self.initial_rng_state,
                    base=base,
                    batches=tuple(deliveries),
                    progress=result,
                    reason=result.reason,
                    complete=False,
                    temperature=result.temperature,
                    total_stages=self.total_stages,
                    total_proposals=self.total_proposals,
                    cumulative_log_evidence=self.cumulative_evidence(),
                )
            delivery = result
            deliveries.append(delivery)
            self.committed = (*self.committed, delivery)
            if on_delivery is not None:
                on_delivery(delivery)
            locked = tuple(locked[state] + active[state] for state in range(1 << self.width))

        return BatchRunRecord(
            declaration=self.declaration,
            declaration_digest=declaration_digest,
            model_fingerprint=model_fingerprint,
            initial_population=self.initial_population,
            initial_rng_state=self.initial_rng_state,
            base=base,
            batches=tuple(deliveries),
            progress=None,
            reason="all_batches_complete",
            complete=True,
            temperature=1.0,
            total_stages=self.total_stages,
            total_proposals=self.total_proposals,
            cumulative_log_evidence=self.cumulative_evidence(),
        )


def run_batches(
    model: Any,
    batches: Any,
    declaration: RunDeclaration,
    *,
    exact_check: bool | None = None,
    on_delivery: Optional[Callable[[SegmentDelivery], None]] = None,
) -> BatchRunRecord:
    """Run the complete ordered batch sequence through one deterministic engine."""
    engine = BatchEngine.fresh(model, declaration)
    return engine.run_all(batches, exact_check=exact_check, on_delivery=on_delivery)
