"""Observation batches, composable tempered targets and finite-state audits."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite
from typing import Any, Mapping

from .bits import active, check_state
from .logs import logsumexp
from .population import Population
from .weights import linear
from .batch_codec import digest


def _finite_table(values: Any, width: int, name: str) -> tuple[float, ...]:
    try:
        table = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric state-indexed table") from error
    expected = 1 << width
    if len(table) != expected:
        raise ValueError(f"{name} must contain exactly {expected} state log-likelihoods")
    if any(not isfinite(value) for value in table):
        raise ValueError(f"{name} contains a non-finite log-likelihood")
    return table


@dataclass(frozen=True)
class ObservationItem:
    """One immutable likelihood contribution indexed by binary state mask."""

    item_id: str
    log_likelihood: tuple[float, ...]
    station: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("observation item id must be a nonempty string")
        table = tuple(float(value) for value in self.log_likelihood)
        if len(table) not in {1 << width for width in range(1, 17)}:
            raise ValueError("log-likelihood table length must match one to sixteen bits")
        if any(not isfinite(value) for value in table):
            raise ValueError("log-likelihood values must be finite")
        object.__setattr__(self, "log_likelihood", table)
        if self.station is not None and (not isinstance(self.station, str) or not self.station):
            raise ValueError("station must be a nonempty string or None")

    @property
    def width(self) -> int:
        return len(self.log_likelihood).bit_length() - 1

    @property
    def content_hash(self) -> str:
        return digest(("anneal-census-observation-item-v1", self.item_id, self.log_likelihood))


@dataclass(frozen=True)
class BatchPlan:
    """Fixed identity and ordered input manifest for one batch."""

    batch_id: str
    item_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError("batch id must be a nonempty string")
        ids = tuple(self.item_ids)
        if not ids or any(not isinstance(item_id, str) or not item_id for item_id in ids):
            raise ValueError("batch manifest must contain nonempty item ids")
        if len(set(ids)) != len(ids):
            raise ValueError("batch manifest contains duplicate item ids")
        object.__setattr__(self, "item_ids", ids)

    @property
    def content_hash(self) -> str:
        return digest(("anneal-census-batch-plan-v1", self.batch_id, self.item_ids))


@dataclass(frozen=True)
class ObservationBatch:
    """A complete batch: fixed batch identity plus its ordered contributions."""

    batch_id: str
    items: tuple[ObservationItem, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError("batch id must be a nonempty string")
        items = tuple(self.items)
        if not items or any(not isinstance(item, ObservationItem) for item in items):
            raise ValueError("batch must contain ObservationItem values")
        ids = [item.item_id for item in items]
        if len(set(ids)) != len(ids):
            raise ValueError("batch contains duplicate item identities")
        object.__setattr__(self, "items", items)

    @property
    def manifest(self) -> tuple[str, ...]:
        return tuple(item.item_id for item in self.items)

    @property
    def item_hashes(self) -> tuple[tuple[str, str], ...]:
        return tuple((item.item_id, item.content_hash) for item in self.items)

    @property
    def content_hash(self) -> str:
        return digest(("anneal-census-observation-batch-v1", self.batch_id, self.item_hashes))

    def plan(self) -> BatchPlan:
        return BatchPlan(self.batch_id, self.manifest)

    def score_table(self, width: int) -> tuple[float, ...]:
        tables = [_finite_table(item.log_likelihood, width, f"item {item.item_id}") for item in self.items]
        return tuple(fsum(table[state] for table in tables) for state in range(1 << width))


@dataclass(frozen=True)
class CompositeTemperedTarget:
    """
    Density used while one segment is added.

    ``locked_scores`` contains the model potential and every fully published
    earlier batch.  ``active_scores`` is the new segment annealed from zero to
    one.  At temperature zero the distribution is exactly the previous
    published endpoint; at temperature one the new batch is fully included.
    """

    width: int
    prior: Any
    locked_scores: tuple[float, ...]
    active_scores: tuple[float, ...]

    def __post_init__(self) -> None:
        if not 1 <= self.width <= 16:
            raise ValueError("unsupported model width")
        size = 1 << self.width
        if len(self.locked_scores) != size or len(self.active_scores) != size:
            raise ValueError("composite score tables have the wrong support size")

    def log_density(self, state: int, temperature: float) -> float:
        check_state(state, self.width)
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("temperature must be in [0, 1]")
        return (
            self.prior.log_mass(state)
            + self.locked_scores[state]
            + temperature * self.active_scores[state]
        )


@dataclass(frozen=True)
class PosteriorSnapshot:
    """Weighted posterior measurements plus full-state particle mass."""

    bits: tuple[float, ...]
    count: tuple[float, ...]
    pairs: tuple[tuple[int, int, float], ...]
    state_mass: tuple[float, ...]


def posterior_snapshot(population: Population, width: int) -> PosteriorSnapshot:
    weights = linear(population.log_weights)
    bit_values: list[list[float]] = [[] for _ in range(width)]
    count_values: list[list[float]] = [[] for _ in range(width + 1)]
    pair_values: dict[tuple[int, int], list[float]] = {
        (i, j): [] for i in range(width) for j in range(i + 1, width)
    }
    state_mass = [0.0] * (1 << width)

    for state, weight in zip(population.states, weights, strict=True):
        check_state(state, width)
        state_mass[state] += weight
        selected = tuple(active(state))
        count_values[len(selected)].append(weight)
        for position, bit in enumerate(selected):
            bit_values[bit].append(weight)
            for other in selected[position + 1 :]:
                pair_values[(bit, other)].append(weight)

    return PosteriorSnapshot(
        bits=tuple(fsum(values) for values in bit_values),
        count=tuple(fsum(values) for values in count_values),
        pairs=tuple((i, j, fsum(values)) for (i, j), values in sorted(pair_values.items())),
        state_mass=tuple(state_mass),
    )


@dataclass(frozen=True)
class ExactTemperatureReference:
    """Independent finite-enumeration reference and explicit estimator bias."""

    scope: str
    batch_id: str | None
    stage_index: int
    global_index: int
    temperature: float
    exact_log_evidence: float
    exact_state_mass: tuple[float, ...]
    particle_state_mass: tuple[float, ...]
    particle_cumulative_log_evidence: float
    evidence_bias: float
    max_state_abs_error: float
    total_variation: float
    max_bit_error: float
    estimator: str = "particle-adaptive-annealing"
    particle_estimate: bool = True

    @property
    def bias_reported_independently(self) -> bool:
        return True


def aggregate_particle_state_mass(population: Population, width: int) -> tuple[float, ...]:
    mass = [0.0] * (1 << width)
    for state, weight in zip(population.states, linear(population.log_weights), strict=True):
        mass[check_state(state, width)] += weight
    return tuple(mass)


def build_exact_reference(
    *,
    scope: str,
    batch_id: str | None,
    stage_index: int,
    global_index: int,
    temperature: float,
    width: int,
    prior_log_mass: tuple[float, ...],
    locked_scores: tuple[float, ...],
    active_scores: tuple[float, ...],
    population: Population,
    particle_cumulative_log_evidence: float,
) -> ExactTemperatureReference:
    log_densities = tuple(
        prior_log_mass[state] + locked_scores[state] + temperature * active_scores[state]
        for state in range(1 << width)
    )
    exact_log_evidence = logsumexp(log_densities)
    exact_mass = tuple(exp(value - exact_log_evidence) for value in log_densities)
    particle_mass = aggregate_particle_state_mass(population, width)

    max_state_error = max(abs(particle - exact) for particle, exact in zip(particle_mass, exact_mass))
    total_variation = 0.5 * fsum(abs(particle - exact) for particle, exact in zip(particle_mass, exact_mass))

    exact_bits = tuple(
        fsum(exact_mass[state] for state in range(1 << width) if state & (1 << bit))
        for bit in range(width)
    )
    particle_bits = tuple(
        fsum(particle_mass[state] for state in range(1 << width) if state & (1 << bit))
        for bit in range(width)
    )
    max_bit_error = max(abs(particle_bit - exact_bit)
                        for particle_bit, exact_bit in zip(particle_bits, exact_bits))

    return ExactTemperatureReference(
        scope=scope,
        batch_id=batch_id,
        stage_index=stage_index,
        global_index=global_index,
        temperature=temperature,
        exact_log_evidence=exact_log_evidence,
        exact_state_mass=exact_mass,
        particle_state_mass=particle_mass,
        particle_cumulative_log_evidence=particle_cumulative_log_evidence,
        evidence_bias=particle_cumulative_log_evidence - exact_log_evidence,
        max_state_abs_error=max_state_error,
        total_variation=total_variation,
        max_bit_error=max_bit_error,
    )
