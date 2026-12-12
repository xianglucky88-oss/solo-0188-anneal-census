"""Durable and in-memory stores for batch inputs, conflicts and publications."""
from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

from .batch_codec import (
    jsonable,
    read_json,
    read_json_envelope,
    write_json,
    write_json_envelope,
)
from .observations import BatchPlan, ObservationItem
from .trajectory import ConflictReport, SegmentDelivery
from .trajectory_codec import conflict_from_dict, delivery_from_dict


def safe_name(identity: str) -> str:
    return quote(identity, safe="")


class MemoryBatchStore:
    """Process-local store used by the pure centralized entry and tests."""

    def __init__(self) -> None:
        self.meta: dict[str, Any] | None = None
        self.plans: dict[str, BatchPlan] = {}
        self.items: dict[str, dict[str, ObservationItem]] = {}
        self.conflicts: dict[str, ConflictReport] = {}
        self.progress: dict[str, dict[str, Any]] = {}
        self.deliveries: dict[str, SegmentDelivery] = {}
        self.committed: list[str] = []

    def save_meta(self, meta: dict[str, Any]) -> None:
        self.meta = jsonable(meta)

    def load_meta(self) -> dict[str, Any] | None:
        return self.meta

    def save_plan(self, plan: BatchPlan) -> None:
        self.plans[plan.batch_id] = plan

    def load_plan(self, batch_id: str) -> BatchPlan | None:
        return self.plans.get(batch_id)

    def put_batch_item(self, batch_id: str, item: ObservationItem) -> None:
        self.items.setdefault(batch_id, {})[item.item_id] = item

    def get_batch_item(self, batch_id: str, item_id: str) -> ObservationItem | None:
        return self.items.get(batch_id, {}).get(item_id)

    def list_batch_items(self, batch_id: str) -> tuple[ObservationItem, ...]:
        return tuple(self.items.get(batch_id, {}).values())

    def save_conflict(self, report: ConflictReport) -> None:
        self.conflicts[report.batch_id] = report

    def load_conflict(self, batch_id: str) -> ConflictReport | None:
        return self.conflicts.get(batch_id)

    def save_progress(self, progress: Any) -> None:
        self.progress[progress.segment_id] = jsonable(progress)

    def delete_progress(self, batch_id: str) -> None:
        self.progress.pop(batch_id, None)

    def load_progress(self, batch_id: str) -> dict[str, Any] | None:
        return self.progress.get(batch_id)

    def publish(self, delivery: SegmentDelivery) -> None:
        self.deliveries[delivery.segment_id] = delivery
        if delivery.segment_id not in self.committed:
            self.committed.append(delivery.segment_id)

    def get_delivery(self, segment_id: str) -> SegmentDelivery | None:
        return self.deliveries.get(segment_id)

    def list_committed(self) -> tuple[SegmentDelivery, ...]:
        return tuple(self.deliveries[segment_id] for segment_id in self.committed
                     if segment_id in self.deliveries)

    def list_published_batches(self) -> tuple[SegmentDelivery, ...]:
        return tuple(delivery for delivery in self.list_committed() if delivery.kind == "batch")


class FileBatchStore:
    """
    Atomic JSON-backed store surviving process replacement.

    Published segment envelopes are checksummed.  Input items and conflict
    reports are persisted before a batch is allowed to start.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.meta_path = self.root / "run-meta.json"
        self.plans_dir = self.root / "plans"
        self.items_dir = self.root / "items"
        self.published_dir = self.root / "published"
        self.conflicts_dir = self.root / "conflicts"
        self.progress_dir = self.root / "progress"
        self.ledger_path = self.root / "committed.json"
        for directory in (
            self.root,
            self.plans_dir,
            self.items_dir,
            self.published_dir,
            self.conflicts_dir,
            self.progress_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _lock(self) -> Iterator[None]:
        lock_path = self.root / "store.lock"
        with open(lock_path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def save_meta(self, meta: dict[str, Any]) -> None:
        write_json(self.meta_path, jsonable(meta))

    def load_meta(self) -> dict[str, Any] | None:
        if not self.meta_path.exists():
            return None
        return read_json(self.meta_path)

    def save_plan(self, plan: BatchPlan) -> None:
        write_json_envelope(self.plans_dir / f"{safe_name(plan.batch_id)}.json", plan)

    def load_plan(self, batch_id: str) -> BatchPlan | None:
        path = self.plans_dir / f"{safe_name(batch_id)}.json"
        if not path.exists():
            return None
        return BatchPlan(**read_json_envelope(path))

    def put_batch_item(self, batch_id: str, item: ObservationItem) -> None:
        directory = self.items_dir / safe_name(batch_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{safe_name(item.item_id)}.json"
        write_json_envelope(path, item)

    def get_batch_item(self, batch_id: str, item_id: str) -> ObservationItem | None:
        path = self.items_dir / safe_name(batch_id) / f"{safe_name(item_id)}.json"
        if not path.exists():
            return None
        return ObservationItem(**read_json_envelope(path))

    def list_batch_items(self, batch_id: str) -> tuple[ObservationItem, ...]:
        directory = self.items_dir / safe_name(batch_id)
        if not directory.exists():
            return ()
        items = []
        for path in sorted(directory.glob("*.json")):
            items.append(ObservationItem(**read_json_envelope(path)))
        return tuple(items)

    def save_conflict(self, report: ConflictReport) -> None:
        write_json_envelope(
            self.conflicts_dir / f"{safe_name(report.batch_id)}.json", report
        )

    def load_conflict(self, batch_id: str) -> ConflictReport | None:
        path = self.conflicts_dir / f"{safe_name(batch_id)}.json"
        if not path.exists():
            return None
        return conflict_from_dict(read_json_envelope(path))

    def save_progress(self, progress: Any) -> None:
        write_json_envelope(
            self.progress_dir / f"{safe_name(progress.segment_id)}.json", progress
        )

    def load_progress(self, batch_id: str) -> dict[str, Any] | None:
        path = self.progress_dir / f"{safe_name(batch_id)}.json"
        if not path.exists():
            return None
        return read_json_envelope(path)

    def delete_progress(self, batch_id: str) -> None:
        path = self.progress_dir / f"{safe_name(batch_id)}.json"
        path.unlink(missing_ok=True)

    def _read_ledger(self) -> list[str]:
        if not self.ledger_path.exists():
            return []
        value = read_json(self.ledger_path)
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError("invalid committed ledger")
        return value

    def publish(self, delivery: SegmentDelivery) -> None:
        with self._lock():
            path = self.published_dir / f"{safe_name(delivery.segment_id)}.json"
            write_json_envelope(path, delivery)
            ledger = self._read_ledger()
            if delivery.segment_id not in ledger:
                ledger.append(delivery.segment_id)
                write_json(self.ledger_path, ledger)

    def get_delivery(self, segment_id: str) -> SegmentDelivery | None:
        path = self.published_dir / f"{safe_name(segment_id)}.json"
        if not path.exists():
            return None
        return delivery_from_dict(read_json_envelope(path))

    def list_committed(self) -> tuple[SegmentDelivery, ...]:
        deliveries = []
        for segment_id in self._read_ledger():
            delivery = self.get_delivery(segment_id)
            if delivery is None:
                raise ValueError(f"committed segment missing publication: {segment_id}")
            deliveries.append(delivery)
        return tuple(deliveries)

    def list_published_batches(self) -> tuple[SegmentDelivery, ...]:
        return tuple(delivery for delivery in self.list_committed() if delivery.kind == "batch")


Store = MemoryBatchStore | FileBatchStore
