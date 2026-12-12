"""Station-facing batch ingestion, idempotent publication and recovery."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

from .batch_codec import jsonable
from .batch_engine import BatchEngine, run_batches
from .batch_store import FileBatchStore, MemoryBatchStore, Store
from .declaration import RunDeclaration, ordered_batches
from .observations import BatchPlan, ObservationBatch, ObservationItem
from .trajectory import BatchProgress, BatchRunRecord, ConflictReport, SegmentDelivery
from .trajectory_codec import progress_from_dict


class BatchConflictError(RuntimeError):
    """Raised when a fixed item identity receives different content."""

    def __init__(self, report: ConflictReport, existing: SegmentDelivery | None = None):
        self.report = report
        self.existing = existing
        super().__init__(report.message)


@dataclass(frozen=True)
class SubmissionReceipt:
    status: str
    batch_id: str
    item_id: Optional[str] = None
    message: str = ""
    delivery: Optional[SegmentDelivery] = None
    previous: Optional[SegmentDelivery] = None
    conflict: Optional[ConflictReport] = None
    missing: tuple[str, ...] = ()
    progress: Optional[BatchProgress] = None


class BatchService:
    """
    Coordinate distributed item arrivals against a durable batch store.

    Publication is the commit point.  Re-sending an identical item or whole
    batch after publication returns the original :class:`SegmentDelivery`.
    Conflicting content after publication is reported while the published
    result remains untouched; a conflict before publication pauses that batch.
    """

    def __init__(self, model: Any, declaration: RunDeclaration, store: Store):
        self.model = model
        self.declaration = declaration
        self.store = store
        self.width = model.width
        self._base_scores = tuple(model.potential.score(state) for state in range(1 << self.width))
        self._progress: dict[str, BatchProgress] = {}
        self._drain_blocked_batch_id: str | None = None
        self._drain_reason: str = ""
        self._ensure_meta()

    @classmethod
    def open_file(cls, model: Any, declaration: RunDeclaration, root: str) -> "BatchService":
        return cls(model, declaration, FileBatchStore(root))

    def _ensure_meta(self) -> None:
        meta = self.store.load_meta()
        digest = self.declaration.declaration_digest()
        fingerprint = self.declaration.fingerprint(self.model)
        if meta is None:
            self.store.save_meta(
                {
                    "run_id": self.declaration.run_id,
                    "declaration": self.declaration.to_dict(),
                    "declaration_digest": digest,
                    "model_fingerprint": fingerprint,
                    "model": jsonable(self.model),
                }
            )
            return
        if meta.get("declaration_digest") != digest or meta.get("model_fingerprint") != fingerprint:
            raise ValueError("batch store is bound to a different model or run declaration")

    # ---------- read-back ----------

    def read_batch(self, batch_id: str) -> SegmentDelivery:
        delivery = self.store.get_delivery(batch_id)
        if delivery is None:
            raise KeyError(batch_id)
        return delivery

    def get_batch(self, batch_id: str) -> SegmentDelivery:
        return self.read_batch(batch_id)

    def published_batches(self) -> tuple[SegmentDelivery, ...]:
        return self.store.list_published_batches()

    def committed_segments(self) -> tuple[SegmentDelivery, ...]:
        return self.store.list_committed()

    def latest_published(self) -> SegmentDelivery | None:
        committed = self.store.list_committed()
        return committed[-1] if committed else None

    def conflict(self, batch_id: str) -> ConflictReport | None:
        return self.store.load_conflict(batch_id)

    def progress(self, batch_id: str) -> BatchProgress | None:
        if batch_id in self._progress:
            progress = self._progress[batch_id]
        else:
            raw = self.store.load_progress(batch_id)
            if raw is None:
                progress = None
            else:
                progress = progress_from_dict(raw)
                self._progress[batch_id] = progress
        conflict = self.store.load_conflict(batch_id)
        if conflict is not None:
            if progress is None:
                return None
            if progress.conflict != conflict or progress.status != "conflicted":
                progress = replace(progress, status="conflicted", conflict=conflict)
                self._progress[batch_id] = progress
        return progress

    def build_record(self) -> BatchRunRecord:
        committed = self.store.list_committed()
        base = next((delivery for delivery in committed if delivery.kind == "base"), None)
        batches = tuple(
            sorted(
                (delivery for delivery in committed if delivery.kind == "batch"),
                key=lambda delivery: delivery.order,
            )
        )
        fresh = BatchEngine.fresh(self.model, self.declaration)
        published_ids = {delivery.batch_id for delivery in batches}
        conflicts = {
            bid for bid in self.declaration.batch_order if self.store.load_conflict(bid) is not None
        }
        missing = [bid for bid in self.declaration.batch_order if bid not in published_ids]
        complete = not missing and not conflicts
        active_progress: BatchProgress | None = None
        if missing:
            active_progress = self.progress(missing[0])
        latest = committed[-1] if committed else None
        temperature = 0.0
        if batches:
            temperature = batches[-1].temperature
        elif base is not None:
            temperature = base.temperature
        return BatchRunRecord(
            declaration=self.declaration,
            declaration_digest=self.declaration.declaration_digest(),
            model_fingerprint=self.declaration.fingerprint(self.model, batches),
            initial_population=fresh.initial_population,
            initial_rng_state=fresh.initial_rng_state,
            base=base,
            batches=batches,
            progress=active_progress,
            reason="all_batches_complete" if complete else "recovered_incomplete",
            complete=complete,
            temperature=temperature,
            total_stages=latest.total_stages if latest else 0,
            total_proposals=latest.total_proposals if latest else 0,
            cumulative_log_evidence=latest.cumulative_log_evidence if latest else 0.0,
        )

    # ---------- ingestion ----------

    def register_batch(self, plan: BatchPlan) -> None:
        if self.declaration.batch_order and plan.batch_id not in self.declaration.batch_order:
            raise ValueError(f"batch {plan.batch_id} is absent from the declaration order")
        existing = self.store.load_plan(plan.batch_id)
        if existing is not None and existing != plan:
            raise ValueError(f"batch manifest mismatch for {plan.batch_id}")
        self.store.save_plan(plan)

    def _previous(self, batch_id: str) -> SegmentDelivery | None:
        committed = self.store.list_committed()
        if not committed:
            return None
        # If this batch is itself published, callers use that delivery directly.
        return committed[-1]

    def _make_conflict(
        self,
        batch_id: str,
        item_id: str,
        existing_hash: str,
        incoming_hash: str,
        phase: str,
        action: str,
        message: str,
    ) -> ConflictReport:
        previous = self._previous(batch_id)
        report = ConflictReport(
            run_id=self.declaration.run_id,
            batch_id=batch_id,
            item_id=item_id,
            existing_content_hash=existing_hash,
            incoming_content_hash=incoming_hash,
            phase=phase,
            action=action,
            retained_batch_id=previous.segment_id if previous is not None else None,
            message=message,
        )
        self.store.save_conflict(report)
        return report

    def _conflict_receipt(
        self,
        batch_id: str,
        report: ConflictReport,
        *,
        item_id: str | None,
        published: SegmentDelivery | None,
        raise_on_conflict: bool,
    ) -> SubmissionReceipt:
        previous = published if published is not None else self._previous(batch_id)
        status = "conflict" if report.phase == "published" else "paused"
        receipt = SubmissionReceipt(
            status=status,
            batch_id=batch_id,
            item_id=item_id,
            message=report.message,
            delivery=published,
            previous=previous,
            conflict=report,
        )
        if raise_on_conflict:
            raise BatchConflictError(report, published or previous)
        return receipt

    def submit_item(
        self,
        batch_id: str,
        item: ObservationItem,
        *,
        raise_on_conflict: bool = False,
    ) -> SubmissionReceipt:
        if self.declaration.batch_order and batch_id not in self.declaration.batch_order:
            raise ValueError(f"batch {batch_id} is absent from the declaration order")

        published = self.store.get_delivery(batch_id)
        if published is not None:
            hashes = dict(published.item_hashes)
            if item.item_id in hashes:
                if hashes[item.item_id] == item.content_hash:
                    return SubmissionReceipt(
                        status="duplicate_published",
                        batch_id=batch_id,
                        item_id=item.item_id,
                        message="identical item already part of the published batch",
                        delivery=published,
                    )
                report = self._make_conflict(
                    batch_id,
                    item.item_id,
                    hashes[item.item_id],
                    item.content_hash,
                    phase="published",
                    action="retain_published_result",
                    message="published item identity received different content; published result retained",
                )
                return self._conflict_receipt(
                    batch_id, report, item_id=item.item_id, published=published,
                    raise_on_conflict=raise_on_conflict,
                )
            report = self._make_conflict(
                batch_id,
                item.item_id,
                published.content_hash or "published-manifest",
                item.content_hash,
                phase="published",
                action="retain_published_result",
                message="unknown item identity arrived after batch publication",
            )
            return self._conflict_receipt(
                batch_id, report, item_id=item.item_id, published=published,
                raise_on_conflict=raise_on_conflict,
            )

        existing_conflict = self.store.load_conflict(batch_id)
        if existing_conflict is not None:
            return SubmissionReceipt(
                status="conflicted_paused",
                batch_id=batch_id,
                item_id=item.item_id,
                message="batch is paused because an earlier content conflict was recorded",
                conflict=existing_conflict,
                previous=self._previous(batch_id),
            )

        plan = self.store.load_plan(batch_id)
        if plan is None:
            raise ValueError(f"register the fixed manifest for batch {batch_id} before submitting items")
        if item.item_id not in plan.item_ids:
            report = self._make_conflict(
                batch_id,
                item.item_id,
                "manifest",
                item.content_hash,
                phase="unconfirmed",
                action="pause_batch",
                message="item is not in the fixed batch manifest; batch paused",
            )
            return self._conflict_receipt(
                batch_id, report, item_id=item.item_id, published=None,
                raise_on_conflict=raise_on_conflict,
            )

        old = self.store.get_batch_item(batch_id, item.item_id)
        if old is not None and old.content_hash != item.content_hash:
            report = self._make_conflict(
                batch_id,
                item.item_id,
                old.content_hash,
                item.content_hash,
                phase="unconfirmed",
                action="pause_batch",
                message="same unconfirmed item identity received different content; batch paused",
            )
            return self._conflict_receipt(
                batch_id, report, item_id=item.item_id, published=None,
                raise_on_conflict=raise_on_conflict,
            )
        if old is None:
            self.store.put_batch_item(batch_id, item)

        return self._settle(batch_id, item.item_id)

    def submit_batch(
        self,
        batch: ObservationBatch,
        *,
        raise_on_conflict: bool = False,
    ) -> SubmissionReceipt:
        batch_id = batch.batch_id
        if self.declaration.batch_order and batch_id not in self.declaration.batch_order:
            raise ValueError(f"batch {batch_id} is absent from the declaration order")

        published = self.store.get_delivery(batch_id)
        if published is not None:
            if published.content_hash == batch.content_hash and published.item_hashes == batch.item_hashes:
                return SubmissionReceipt(
                    status="redelivered",
                    batch_id=batch_id,
                    message="identical published batch redelivered; returning original result",
                    delivery=published,
                )
            hashes = dict(published.item_hashes)
            for item in batch.items:
                if item.item_id in hashes and hashes[item.item_id] != item.content_hash:
                    report = self._make_conflict(
                        batch_id,
                        item.item_id,
                        hashes[item.item_id],
                        item.content_hash,
                        phase="published",
                        action="retain_published_result",
                        message="redelivered batch contains different content for a published item",
                    )
                    return self._conflict_receipt(
                        batch_id, report, item_id=item.item_id, published=published,
                        raise_on_conflict=raise_on_conflict,
                    )
            report = self._make_conflict(
                batch_id,
                "<batch-manifest>",
                published.content_hash or "",
                batch.content_hash,
                phase="published",
                action="retain_published_result",
                message="redelivered batch manifest differs from the published batch",
            )
            return self._conflict_receipt(
                batch_id, report, item_id=None, published=published,
                raise_on_conflict=raise_on_conflict,
            )

        existing_conflict = self.store.load_conflict(batch_id)
        if existing_conflict is not None:
            return SubmissionReceipt(
                status="conflicted_paused",
                batch_id=batch_id,
                conflict=existing_conflict,
                previous=self._previous(batch_id),
                message="batch is paused because a content conflict was recorded",
            )

        plan = batch.plan()
        existing_plan = self.store.load_plan(batch_id)
        if existing_plan is not None and existing_plan != plan:
            report = self._make_conflict(
                batch_id,
                "<batch-manifest>",
                existing_plan.content_hash,
                plan.content_hash,
                phase="unconfirmed",
                action="pause_batch",
                message="batch manifest differs from the fixed input list; batch paused",
            )
            return self._conflict_receipt(
                batch_id, report, item_id=None, published=None,
                raise_on_conflict=raise_on_conflict,
            )
        self.register_batch(plan)

        for item in batch.items:
            old = self.store.get_batch_item(batch_id, item.item_id)
            if old is not None and old.content_hash != item.content_hash:
                report = self._make_conflict(
                    batch_id,
                    item.item_id,
                    old.content_hash,
                    item.content_hash,
                    phase="unconfirmed",
                    action="pause_batch",
                    message="same unconfirmed item identity received different content; batch paused",
                )
                return self._conflict_receipt(
                    batch_id, report, item_id=item.item_id, published=None,
                    raise_on_conflict=raise_on_conflict,
                )
            if old is None:
                self.store.put_batch_item(batch_id, item)

        return self._settle(batch_id, None)

    # ---------- execution ----------

    def _waiting_progress(
        self,
        plan: BatchPlan,
        received: tuple[str, ...],
        missing: tuple[str, ...],
    ) -> BatchProgress:
        previous = self._previous(plan.batch_id)
        return BatchProgress(
            segment_id=plan.batch_id,
            scope="batch",
            batch_id=plan.batch_id,
            order=self.declaration.batch_order.index(plan.batch_id)
            if plan.batch_id in self.declaration.batch_order else 0,
            status="waiting_items",
            manifest=plan.item_ids,
            received_item_ids=received,
            missing_items=missing,
            stages=(),
            temperature=0.0,
            population=None,
            weights=(),
            evidence_change_so_far=0.0,
            cumulative_log_evidence_so_far=previous.cumulative_log_evidence if previous else 0.0,
            reason="waiting_for_manifest",
        )

    def _settle(self, batch_id: str, item_id: str | None) -> SubmissionReceipt:
        plan = self.store.load_plan(batch_id)
        if plan is None:
            raise ValueError(f"missing manifest for batch {batch_id}")
        items = tuple(self.store.get_batch_item(batch_id, item_identity)
                      for item_identity in plan.item_ids)
        if any(item is None for item in items):
            received = tuple(
                item_identity for item_identity in plan.item_ids
                if self.store.get_batch_item(batch_id, item_identity) is not None
            )
            missing = tuple(item_identity for item_identity in plan.item_ids
                            if item_identity not in received)
            progress = self._waiting_progress(plan, received, missing)
            self._progress[batch_id] = progress
            self.store.save_progress(progress)
            return SubmissionReceipt(
                status="waiting", batch_id=batch_id, item_id=item_id,
                missing=missing, progress=progress,
                message="not all manifest items have arrived",
            )

        self._progress.pop(batch_id, None)
        self.store.delete_progress(batch_id)
        self._drain_blocked_batch_id = None
        self._drain_reason = ""
        self.drain_ready()
        return self._receipt_after(batch_id, item_id)

    def _receipt_after(self, batch_id: str, item_id: str | None) -> SubmissionReceipt:
        delivery = self.store.get_delivery(batch_id)
        conflict = self.store.load_conflict(batch_id)
        if delivery is not None:
            return SubmissionReceipt(
                status="published", batch_id=batch_id, item_id=item_id,
                delivery=delivery,
                previous=self._previous(batch_id),
                message="batch completed and published",
            )
        if conflict is not None:
            return SubmissionReceipt(
                status="paused", batch_id=batch_id, item_id=item_id,
                conflict=conflict, previous=self._previous(batch_id),
                message="batch paused by conflict",
            )
        progress = self._progress.get(batch_id)
        if progress is None:
            raw = self.store.load_progress(batch_id)
            progress = progress_from_dict(raw) if raw is not None else None
            if progress is not None:
                self._progress[batch_id] = progress
        if progress is not None:
            receipt_status = "waiting" if progress.status == "waiting_items" else "partial"
            return SubmissionReceipt(
                status=receipt_status, batch_id=batch_id, item_id=item_id,
                progress=progress, missing=progress.missing_items,
                message=progress.reason,
            )
        blocked_id = self._drain_blocked_batch_id
        if blocked_id is not None and blocked_id != batch_id:
            blocker_conflict = self.store.load_conflict(blocked_id)
            return SubmissionReceipt(
                status="waiting", batch_id=batch_id, item_id=item_id,
                conflict=blocker_conflict, previous=self._previous(batch_id),
                message=(
                    f"batch {batch_id} is complete but waits for order predecessor "
                    f"{blocked_id} ({self._drain_reason})"
                ),
            )
        plan = self.store.load_plan(batch_id)
        return SubmissionReceipt(
            status="waiting", batch_id=batch_id, item_id=item_id,
            missing=plan.item_ids if plan is not None else (),
            message="batch has not started",
        )

    def _reconstruct_locked(self, committed: tuple[SegmentDelivery, ...]) -> tuple[float, ...]:
        locked = list(self._base_scores)
        for delivery in committed:
            if delivery.kind != "batch" or delivery.batch_id is None:
                continue
            plan = self.store.load_plan(delivery.batch_id)
            if plan is None:
                raise ValueError(f"cannot reconstruct batch inputs for {delivery.batch_id}")
            items = []
            for item_id in plan.item_ids:
                item = self.store.get_batch_item(delivery.batch_id, item_id)
                if item is None:
                    raise ValueError(f"persisted item missing during recovery: {item_id}")
                items.append(item)
            table = ObservationBatch(delivery.batch_id, tuple(items)).score_table(self.width)
            locked = [current + added for current, added in zip(locked, table, strict=True)]
        return tuple(locked)

    def drain_ready(self) -> tuple[SegmentDelivery, ...]:
        """Run every registered, complete, in-order batch that is ready."""
        newly_published: list[SegmentDelivery] = []
        engine: BatchEngine | None = None
        locked: tuple[float, ...] = ()
        self._drain_blocked_batch_id = None
        self._drain_reason = ""

        for order, batch_id in enumerate(self.declaration.batch_order):
            if self.store.get_delivery(batch_id) is not None:
                continue
            if self.store.load_conflict(batch_id) is not None:
                # A conflict blocks this batch and all later order positions.
                self._drain_blocked_batch_id = batch_id
                self._drain_reason = "conflict"
                break
            plan = self.store.load_plan(batch_id)
            if plan is None:
                # Earlier fixed manifest has not been registered yet.
                self._drain_blocked_batch_id = batch_id
                self._drain_reason = "missing_manifest"
                break
            items = tuple(self.store.get_batch_item(batch_id, item_id)
                          for item_id in plan.item_ids)
            if any(item is None for item in items):
                # Wait for this earlier batch; do not jump to a later batch.
                received = tuple(
                    item_id for item_id in plan.item_ids
                    if self.store.get_batch_item(batch_id, item_id) is not None
                )
                missing = tuple(item_id for item_id in plan.item_ids if item_id not in received)
                progress = self._waiting_progress(plan, received, missing)
                self._progress[batch_id] = progress
                self.store.save_progress(progress)
                self._drain_blocked_batch_id = batch_id
                self._drain_reason = "waiting_for_manifest"
                break
            batch = ObservationBatch(batch_id, tuple(items))

            if engine is None:
                committed = self.store.list_committed()
                if committed:
                    engine = BatchEngine.restored(self.model, self.declaration, committed)
                    locked = self._reconstruct_locked(committed)
                else:
                    engine = BatchEngine.fresh(self.model, self.declaration)
                    base = engine.run_base(exact_check=self.declaration.exact_check)
                    if isinstance(base, BatchProgress):
                        self._progress["__base__"] = base
                        self.store.save_progress(base)
                        self._drain_blocked_batch_id = "__base__"
                        self._drain_reason = base.reason
                        return tuple(newly_published)
                    self.store.publish(base)
                    newly_published.append(base)
                    locked = engine.base_scores

            result = engine.run_batch(
                batch,
                locked,
                order=order,
                exact_check=self.declaration.exact_check,
            )
            if isinstance(result, BatchProgress):
                self._progress[batch_id] = result
                self.store.save_progress(result)
                self._drain_blocked_batch_id = batch_id
                self._drain_reason = result.reason
                return tuple(newly_published)

            self.store.publish(result)
            newly_published.append(result)
            table = batch.score_table(self.width)
            locked = tuple(current + added for current, added in zip(locked, table, strict=True))

        return tuple(newly_published)

    def run_central(self, batches: list[ObservationBatch] | tuple[ObservationBatch, ...]) -> BatchRunRecord:
        """Run all batches through one engine while durably publishing each."""
        ordered = ordered_batches(self.declaration, batches)
        for batch in ordered:
            self.register_batch(batch.plan())
            for item in batch.items:
                self.store.put_batch_item(batch.batch_id, item)
        return run_batches(
            self.model,
            ordered,
            self.declaration,
            exact_check=self.declaration.exact_check,
            on_delivery=self.store.publish,
        )
