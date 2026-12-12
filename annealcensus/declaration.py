"""Immutable run declarations and stable identity fingerprints."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from .batch_codec import digest, jsonable
from .config import Config
from .observations import ObservationBatch


@dataclass(frozen=True)
class RunDeclaration:
    """
    Public contract for one logical multi-batch inference run.

    The declaration fixes the run identity, seed/RNG label, particle count,
    conditional-ESS schedule, resampling rule, proposal/mutation rule, shared
    stage/proposal budget and the effective batch order.  Model and batch
    content are bound separately by :meth:`fingerprint`.
    """

    run_id: str
    seed: int = 0
    config: Config = field(default_factory=Config)
    batch_order: tuple[str, ...] = ()
    rng_label: str = "anneal"
    exact_check: bool = False
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("run_id must be a nonempty string")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if not isinstance(self.config, Config):
            raise ValueError("config must be a Config instance")
        if not isinstance(self.rng_label, str) or not self.rng_label:
            raise ValueError("rng_label must be a nonempty string")
        order = tuple(self.batch_order)
        if any(not isinstance(batch_id, str) or not batch_id for batch_id in order):
            raise ValueError("batch order contains an invalid batch identity")
        if len(set(order)) != len(order):
            raise ValueError("batch order contains duplicate batch identities")
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported run declaration schema")
        if type(self.exact_check) is not bool:
            raise ValueError("exact_check must be a boolean")
        object.__setattr__(self, "batch_order", order)

    def with_batch_order(self, order: Iterable[str]) -> "RunDeclaration":
        return replace(self, batch_order=tuple(order))

    def to_dict(self) -> dict[str, Any]:
        return jsonable(self)

    def declaration_digest(self) -> str:
        return digest(("anneal-census-run-declaration-v1", self.to_dict()))

    def fingerprint(
        self,
        model: Any,
        batches: Iterable[ObservationBatch] | Mapping[str, ObservationBatch] | None = None,
    ) -> str:
        if batches is None:
            batch_bodies: list[dict[str, Any]] = []
        elif isinstance(batches, Mapping):
            batch_bodies = [
                {
                    "batch_id": batch.batch_id,
                    "content_hash": batch.content_hash,
                    "item_hashes": list(batch.item_hashes),
                }
                for _, batch in sorted(batches.items())
            ]
        else:
            batch_bodies = [
                {
                    "batch_id": batch.batch_id,
                    "content_hash": batch.content_hash,
                    "item_hashes": list(batch.item_hashes),
                }
                for batch in batches
            ]
        return digest(
            (
                "anneal-census-run-fingerprint-v1",
                self.to_dict(),
                jsonable(model),
                batch_bodies,
            )
        )


def ordered_batches(
    declaration: RunDeclaration,
    batches: Iterable[ObservationBatch] | Mapping[str, ObservationBatch],
) -> tuple[ObservationBatch, ...]:
    """Return batches in the declaration's effective order."""
    if isinstance(batches, Mapping):
        by_id = dict(batches)
    else:
        by_id = {}
        for batch in batches:
            if batch.batch_id in by_id:
                raise ValueError(f"duplicate batch in batch list: {batch.batch_id}")
            by_id[batch.batch_id] = batch

    order = declaration.batch_order or tuple(by_id)
    if len(order) != len(set(order)):
        raise ValueError("declaration batch order has duplicates")
    missing = [batch_id for batch_id in order if batch_id not in by_id]
    if missing:
        raise ValueError(f"declaration orders batches absent from batch list: {missing}")
    extra = sorted(set(by_id) - set(order))
    if declaration.batch_order and extra:
        raise ValueError(f"batch list contains batches absent from declaration order: {extra}")
    return tuple(by_id[batch_id] for batch_id in order)


def declaration_for_batches(
    run_id: str,
    batches: Iterable[ObservationBatch],
    config: Config | None = None,
    *,
    seed: int = 0,
    rng_label: str = "anneal",
    exact_check: bool = False,
) -> RunDeclaration:
    sequence = tuple(batches)
    return RunDeclaration(
        run_id=run_id,
        seed=seed,
        config=config or Config(),
        batch_order=tuple(batch.batch_id for batch in sequence),
        rng_label=rng_label,
        exact_check=exact_check,
    )
