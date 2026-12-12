"""Multi-temperature replica-exchange scheduling and deterministic replay.

This module implements the three contracts in the task:

1. Exact minimum-cost schedule over rounds.  In one round the selected pairs
   form a matching on the temperature graph.  Every required pair attempt is
   assigned to a distinct permitted round, subject to a round cost cap.
2. Deterministic centralized execution.  All temperature-local moves happen
   first with the stream belonging to that temperature.  Scheduled exchanges
   then use the post-move ordered states and exact rational boundary rule
   ``quantile < probability`` (equality rejects).  Accepted exchanges move both
   states and initial replica identities.
3. Idempotent distributed-report reconciliation.  A round is counted once by
   round number; duplicate/out-of-order reports are safe, and a round with an
   undecided exchange is excluded from the gradient.

The canonical JSON schema is documented in ``examples/replica_exchange_example.json``.
The implementation uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "ExchangeError", "InvalidInput", "ScheduleInfeasible", "IncompleteInput",
    "ReportConflict", "Issue", "Edge", "RoundPlan", "PlanningProblem",
    "ScheduledAttempt", "Schedule", "MoveRule", "DrawStream",
    "ProbabilityBook", "QuantileBook", "ExchangeInput", "AttemptTrace",
    "RoundTrace", "RunResult", "ReportReceipt", "ReportLedger",
    "as_fraction", "canonical_state", "parse_planning", "plan_schedule",
    "load_exchange_input", "load_json_file", "simulate", "run_exchange",
    "reports_from_result", "compare_reports", "result_to_jsonable", "main",
]


class ExchangeError(Exception):
    """Base class for replica-exchange task errors."""


class InvalidInput(ExchangeError):
    """The input is structurally invalid or uses an unsupported value."""


class ScheduleInfeasible(ExchangeError):
    """No schedule satisfies all attempt, matching and budget constraints."""

    def __init__(self, message: str, details: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.details = dict(details or {})


class IncompleteInput(ExchangeError):
    """Required probabilities or exchange quantiles are missing."""

    def __init__(self, issues: Sequence["Issue"]):
        self.issues = tuple(issues)
        super().__init__("; ".join(i.message for i in self.issues))


class ReportConflict(ExchangeError):
    """Two different settled reports were received for the same round."""


class MissingRandomDraw(InvalidInput):
    """A per-temperature random sequence ended before a move consumed a draw."""


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    round: int | None = None
    edge: str | None = None
    state_pair: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "round": self.round,
            "edge": self.edge,
            "state_pair": list(self.state_pair) if self.state_pair is not None else None,
        }


def as_fraction(value: Any, field_name: str = "value") -> Fraction:
    """Parse integers, decimal strings, ``a/b`` strings and rational objects."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise InvalidInput(f"{field_name} must not be a boolean")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        # JSON decimals arrive as float; str() recovers the written decimal.
        return Fraction(str(value))
    if isinstance(value, str):
        text = value.strip()
        try:
            return Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise InvalidInput(f"{field_name} is not a rational number: {value!r}") from exc
    if isinstance(value, Mapping):
        num = value.get("numerator", value.get("num"))
        den = value.get("denominator", value.get("den", 1))
        if num is not None and den is not None:
            return Fraction(as_fraction(num, f"{field_name}.numerator"),
                             as_fraction(den, f"{field_name}.denominator"))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        return Fraction(as_fraction(value[0], f"{field_name}[0]"),
                        as_fraction(value[1], f"{field_name}[1]"))
    raise InvalidInput(f"{field_name} is not a supported rational value: {value!r}")


def rational_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def json_number(value: Fraction) -> int | float:
    return value.numerator if value.denominator == 1 else float(value)


_CANONICAL_ALIASES: dict[str, str] = {
    # Top-level contract fields.
    "温度": "temperatures",
    "温度列表": "temperatures",
    "温度序列": "temperatures",
    "目标温度": "target_temperature",
    "指定温度": "target_temperature",
    "目标温度值": "target_temperature",
    "目标温度下标": "target_index",
    "目标温度索引": "target_index",
    "观测": "observations",
    "二元观测": "observations",
    "观测数据": "observations",
    "观测位": "observations",
    "温度对": "pairs",
    "相邻温度对": "pairs",
    "允许温度对": "pairs",
    "交换对": "pairs",
    "边": "pairs",
    "轮次": "rounds",
    "各轮": "rounds",
    "运行轮次": "rounds",
    "初态": "initial_states",
    "初始状态": "initial_states",
    "初始状态列表": "initial_states",
    "初始副本": "initial_replicas",
    "副本规格": "initial_replicas",
    "初始副本身份": "initial_replica_ids",
    "初始副本ID": "initial_replica_ids",
    "副本ID": "initial_replica_ids",
    "单温移动规则": "move_rules",
    "移动规则": "move_rules",
    "规则": "move_rules",
    "分温度随机序列": "random_sequences",
    "温度随机序列": "random_sequences",
    "随机序列": "random_sequences",
    "接受概率": "acceptance_probabilities",
    "有理接受概率": "acceptance_probabilities",
    "交换接受概率": "acceptance_probabilities",
    "交换概率": "acceptance_probabilities",
    "交换分位": "exchange_quantiles",
    "交换分位数": "exchange_quantiles",
    "分位": "exchange_quantiles",
    "目标状态": "target_state",
    "采样状态": "target_state",
    "目标采样状态": "target_state",
    "副本温度": "replica_temperatures",
    "副本逐轮温度": "replica_temperatures",
    "每个初始副本的逐轮温度": "replica_temperatures",
    "交换结果": "exchanges",
    "交换回报": "exchanges",
    "交换明细": "exchanges",
    "状态": "status",
    "是否接受": "accepted",
    "接受": "accepted",
    # Pair and round record fields.
    "对": "pair",
    "温度对(记录)": "pair",
    "端点": "endpoints",
    "左温度": "left",
    "右温度": "right",
    "费用": "cost",
    "每次尝试费用": "cost",
    "尝试费用": "cost",
    "单次费用": "cost",
    "最少尝试次数": "minimum_attempts",
    "最低尝试次数": "minimum_attempts",
    "至少尝试次数": "minimum_attempts",
    "最小尝试次数": "minimum_attempts",
    "允许尝试交换的相邻温度对": "allowed_pairs",
    "允许交换的相邻温度对": "allowed_pairs",
    "允许尝试的温度对": "allowed_pairs",
    "允许交换对": "allowed_pairs",
    "允许温度对列表": "allowed_pairs",
    "允许对": "allowed_pairs",
    "本轮费用上限": "budget",
    "各轮费用上限": "budget",
    "费用上限": "budget",
    "预算上限": "budget",
    "预算": "budget",
    "轮费用上限": "budget",
    "各对费用": "costs",
    "费用表": "costs",
    "分位值": "quantile",
    "轮号": "round",
    "轮索引": "round_index",
}


def normalize_aliases(value: Any) -> Any:
    """Recursively map common Chinese field names to the canonical schema."""
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            canonical_key = _CANONICAL_ALIASES.get(str(key), key)
            normalized[canonical_key] = normalize_aliases(item)
        return normalized
    if isinstance(value, list):
        return [normalize_aliases(item) for item in value]
    if isinstance(value, tuple):
        return tuple(normalize_aliases(item) for item in value)
    return value


def canonical_state(value: Any, width: int | None = None) -> int:
    """Canonicalize binary states to integer bitmasks.

    Observation column ``j`` is bit ``j``.  Arrays and ``01`` strings are read
    in column order, so ``[1, 0]`` and ``"10"`` both become ``1``.
    """
    if isinstance(value, bool):
        raise InvalidInput("a state must not be a boolean")
    if isinstance(value, int):
        state = value
    elif isinstance(value, Fraction):
        if value.denominator != 1:
            raise InvalidInput(f"non-integer state: {value}")
        state = value.numerator
    elif isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"[01]+", text):
            state = sum(int(ch) << i for i, ch in enumerate(text))
        else:
            try:
                state = int(text, 0)
            except ValueError as exc:
                raise InvalidInput(f"unsupported state string: {value!r}") from exc
    elif isinstance(value, Mapping):
        for key in ("state", "bits", "value"):
            if key in value:
                return canonical_state(value[key], width)
        raise InvalidInput(f"unsupported state mapping: {value!r}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        bits = list(value)
        if not bits or any(isinstance(v, (bool, float, str, Mapping, Sequence)) and
                           not (isinstance(v, int) and not isinstance(v, bool))
                           for v in bits):
            # Allow numeric booleans and numeric strings, but reject containers.
            try:
                bits = [int(v) for v in bits]
            except (TypeError, ValueError) as exc:
                raise InvalidInput(f"unsupported binary state: {value!r}") from exc
        else:
            bits = [int(v) for v in bits]
        if any(bit not in (0, 1) for bit in bits):
            raise InvalidInput(f"binary state contains non-bits: {value!r}")
        state = sum(bit << i for i, bit in enumerate(bits))
    else:
        raise InvalidInput(f"unsupported state: {value!r}")

    if width is not None and state >= (1 << width):
        raise InvalidInput(f"state {state} does not fit {width} binary variables")
    return state


def state_bit(state: Any, index: int) -> int:
    return (canonical_state(state) >> index) & 1


def resolve_temperature_ref(ref: Any, labels: Sequence[Any]) -> int:
    """Resolve a temperature value, label string or zero-based index."""
    if isinstance(ref, Mapping):
        if "index" in ref:
            return resolve_temperature_ref(ref["index"], labels)
        if "temperature" in ref:
            return resolve_temperature_ref(ref["temperature"], labels)
        raise InvalidInput(f"cannot resolve temperature reference: {ref!r}")
    if isinstance(ref, bool):
        raise InvalidInput("temperature reference must not be boolean")
    if isinstance(ref, int):
        for i, label in enumerate(labels):
            if label == ref and type(label) is type(ref):
                return i
        if 0 <= ref < len(labels):
            return ref
    if isinstance(ref, float):
        for i, label in enumerate(labels):
            try:
                if float(label) == ref:
                    return i
            except (TypeError, ValueError):
                pass
        if ref.is_integer() and 0 <= int(ref) < len(labels):
            return int(ref)
    if isinstance(ref, str):
        text = ref.strip()
        try:
            number = float(text)
            for i, label in enumerate(labels):
                try:
                    if float(label) == number:
                        return i
                except (TypeError, ValueError):
                    pass
        except ValueError:
            pass
        if text.lstrip("-").isdigit() and 0 <= int(text) < len(labels):
            return int(text)
        for i, label in enumerate(labels):
            if str(label) == text:
                return i
    raise InvalidInput(f"unknown temperature reference: {ref!r}")


_PAIR_SPLIT = re.compile(r"\s*[,|:/;]\s*")


def parse_pair_reference(ref: Any, labels: Sequence[Any] | None = None) -> tuple[int, int]:
    """Parse ``[a,b]``, ``"a-b"``, ``"a,b"`` or an endpoint mapping."""
    if isinstance(ref, Mapping):
        if "pair" in ref:
            return parse_pair_reference(ref["pair"], labels)
        if "endpoints" in ref:
            return parse_pair_reference(ref["endpoints"], labels)
        left = ref.get("left", ref.get("a", ref.get("i")))
        right = ref.get("right", ref.get("b", ref.get("j")))
        if left is None or right is None:
            raise InvalidInput(f"pair mapping needs left/right: {ref!r}")
        if labels is None:
            return int(left), int(right)
        return resolve_temperature_ref(left, labels), resolve_temperature_ref(right, labels)
    if isinstance(ref, str):
        text = ref.strip().strip("[]()")
        parts = _PAIR_SPLIT.split(text)
        if len(parts) != 2 and "-" in text:
            parts = text.split("-", 1)
        if len(parts) != 2:
            raise InvalidInput(f"cannot parse temperature pair: {ref!r}")
        if labels is None:
            return int(parts[0]), int(parts[1])
        return resolve_temperature_ref(parts[0], labels), resolve_temperature_ref(parts[1], labels)
    if isinstance(ref, Sequence) and not isinstance(ref, (str, bytes)) and len(ref) == 2:
        if labels is None:
            return int(ref[0]), int(ref[1])
        return resolve_temperature_ref(ref[0], labels), resolve_temperature_ref(ref[1], labels)
    raise InvalidInput(f"cannot parse temperature pair: {ref!r}")


@dataclass(frozen=True)
class Edge:
    id: str
    left: int
    right: int


@dataclass(frozen=True)
class RoundPlan:
    index: int
    allowed: tuple[str, ...]
    costs: Mapping[str, Fraction]
    budget: Fraction | None


@dataclass(frozen=True)
class PlanningProblem:
    temperature_count: int
    temperature_labels: tuple[Any, ...]
    edges: tuple[Edge, ...]
    rounds: tuple[RoundPlan, ...]
    requirements: Mapping[str, int]

    def edge(self, edge_id: str) -> Edge:
        for edge in self.edges:
            if edge.id == edge_id:
                return edge
        raise InvalidInput(f"unknown edge {edge_id!r}")

    def edge_index(self, edge_id: str) -> int:
        return tuple(e.id for e in self.edges).index(edge_id)


def try_resolve_edge_id(ref: Any, problem: PlanningProblem | None = None,
                         edges: Sequence[Edge] | None = None,
                         labels: Sequence[Any] | None = None) -> str | None:
    edge_list = tuple(edges or (problem.edges if problem else ()))
    label_list = labels if labels is not None else (problem.temperature_labels if problem else None)
    if isinstance(ref, int) and not isinstance(ref, bool):
        if 0 <= ref < len(edge_list):
            return edge_list[ref].id
        if label_list is not None and 0 <= ref < len(label_list):
            # A bare integer is ambiguous; scalar allowed references are edge indexes.
            return None
    if isinstance(ref, str):
        for edge in edge_list:
            if ref == edge.id:
                return edge.id
    try:
        left, right = parse_pair_reference(ref, label_list)
    except InvalidInput:
        return None
    low, high = sorted((left, right))
    for edge in edge_list:
        if (edge.left, edge.right) == (low, high):
            return edge.id
    return None


def resolve_edge_id(ref: Any, problem: PlanningProblem) -> str:
    edge_id = try_resolve_edge_id(ref, problem=problem)
    if edge_id is None:
        raise InvalidInput(f"unknown allowed pair reference: {ref!r}")
    return edge_id


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _optional_fraction(value: Any, field_name: str) -> Fraction | None:
    return None if value is None else as_fraction(value, field_name)


def parse_planning(data: Mapping[str, Any]) -> PlanningProblem:
    """Normalize the device-side schedule contract into a planning problem."""
    if not isinstance(data, Mapping):
        raise InvalidInput("input must be a JSON object")
    data = normalize_aliases(data)
    source = data.get("planning")
    source = source if isinstance(source, Mapping) else data

    temperature_raw = source.get("temperatures", source.get("temperature_values"))
    if temperature_raw is None:
        count = source.get("temperature_count", source.get("num_temperatures", source.get("K")))
        if count is None:
            raise InvalidInput("temperatures or temperature_count is required")
        if isinstance(count, bool) or not isinstance(count, int) or count < 2:
            raise InvalidInput("temperature_count must be an integer >= 2")
        labels: tuple[Any, ...] = tuple(range(count))
    else:
        if isinstance(temperature_raw, Mapping):
            temperature_raw = temperature_raw.get("temperatures", list(temperature_raw.values()))
        if not isinstance(temperature_raw, Sequence) or isinstance(temperature_raw, (str, bytes)):
            raise InvalidInput("temperatures must be a list")
        labels = tuple(temperature_raw)
        if len(labels) < 2:
            raise InvalidInput("at least two temperatures are required")

    pair_specs = source.get("pairs", source.get("edges", source.get("temperature_pairs",
                                                                          source.get("adjacent_pairs"))))
    if pair_specs is None:
        pair_specs = [{"pair": [i, i + 1]} for i in range(len(labels) - 1)]
    elif isinstance(pair_specs, Mapping):
        pair_specs = list(pair_specs.values())
    if not isinstance(pair_specs, Sequence) or isinstance(pair_specs, (str, bytes)):
        raise InvalidInput("pairs must be a list")

    global_costs: dict[str, Fraction] = {}
    requirements: dict[str, int] = {}
    edges: list[Edge] = []
    edge_ids: set[str] = set()

    default_cost = _optional_fraction(source.get("cost", source.get("attempt_cost",
                                                                   source.get("cost_per_attempt"))),
                                      "default attempt cost")
    cost_map = source.get("costs", source.get("attempt_costs", source.get("cost_by_pair")))
    if isinstance(cost_map, Mapping):
        for key, value in cost_map.items():
            # Edge ids are not known until specs are parsed; store raw and resolve later.
            global_costs[f"__raw__:{key}"] = as_fraction(value, f"costs[{key!r}]")
    elif isinstance(cost_map, Sequence) and not isinstance(cost_map, (str, bytes)):
        for pos, value in enumerate(cost_map):
            global_costs[f"__pos__:{pos}"] = as_fraction(value, f"costs[{pos}]")

    def remember_cost(eid: str, value: Any, field_name: str) -> None:
        cost = as_fraction(value, field_name)
        if cost < 0:
            raise InvalidInput(f"cost for {eid} must be non-negative")
        global_costs[eid] = cost

    for pos, spec in enumerate(pair_specs):
        explicit_id = None
        spec_cost = None
        requirement = None
        if isinstance(spec, Mapping):
            explicit_id = spec.get("id", spec.get("edge_id", spec.get("name")))
            pair_ref = spec.get("pair", spec.get("pairs", spec.get("edge",
                                          spec.get("endpoints", spec))))
            spec_cost = spec.get("cost", spec.get("attempt_cost", spec.get("fee")))
            requirement = spec.get("minimum_attempts", spec.get("min_attempts",
                                                                spec.get("required_attempts")))
        else:
            pair_ref = spec

        left, right = parse_pair_reference(pair_ref, labels)
        low, high = sorted((left, right))
        if low == high:
            raise InvalidInput(f"temperature pair cannot contain one temperature: {pair_ref!r}")
        eid = str(explicit_id) if explicit_id is not None else f"{low}-{high}"
        if eid in edge_ids:
            raise InvalidInput(f"duplicate temperature pair id {eid!r}")
        edge_ids.add(eid)
        edges.append(Edge(eid, low, high))

        if spec_cost is not None:
            remember_cost(eid, spec_cost, f"pair {eid} cost")
        if requirement is not None:
            if isinstance(requirement, bool) or not isinstance(requirement, int) or requirement < 0:
                raise InvalidInput(f"minimum_attempts for {eid} must be a non-negative integer")
            requirements[eid] = requirement

    problem_seed = PlanningProblem(len(labels), labels, tuple(edges), (), {e.id: 0 for e in edges})

    # Resolve global cost map keys now that edges exist.
    resolved_global_costs: dict[str, Fraction] = {}
    for key, cost in global_costs.items():
        if key.startswith("__raw__:"):
            raw_key = key[len("__raw__:"):]
            eid = resolve_edge_id(raw_key, problem_seed)
        elif key.startswith("__pos__:"):
            pos = int(key.split(":", 1)[1])
            if pos >= len(edges):
                raise InvalidInput("cost list has more entries than pairs")
            eid = edges[pos].id
        else:
            eid = key
        if cost < 0:
            raise InvalidInput(f"cost for {eid} must be non-negative")
        resolved_global_costs[eid] = cost
    global_costs = resolved_global_costs

    req_raw = source.get("minimum_attempts", source.get("min_attempts",
                                                        source.get("required_attempts",
                                                                   source.get("requirements"))))
    if isinstance(req_raw, Mapping):
        for key, value in req_raw.items():
            eid = resolve_edge_id(key, problem_seed)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidInput(f"minimum_attempts for {eid} must be a non-negative integer")
            requirements[eid] = value
    elif isinstance(req_raw, Sequence) and not isinstance(req_raw, (str, bytes)):
        for pos, item in enumerate(req_raw):
            if isinstance(item, Mapping):
                ref = item.get("pair", item.get("edge", item.get("id")))
                value = item.get("minimum_attempts", item.get("min_attempts", item.get("count")))
            else:
                ref, value = edges[pos].id, item
            eid = resolve_edge_id(ref, problem_seed)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise InvalidInput(f"minimum_attempts for {eid} must be a non-negative integer")
            requirements[eid] = value
    for edge in edges:
        requirements.setdefault(edge.id, 0)

    rounds_raw = source.get("rounds", source.get("round_specs", source.get("schedule_rounds")))
    if rounds_raw is None:
        round_count = source.get("round_count", source.get("num_rounds", source.get("horizon")))
        if round_count is None:
            raise InvalidInput("rounds or round_count is required")
        if isinstance(round_count, bool) or not isinstance(round_count, int) or round_count < 0:
            raise InvalidInput("round_count must be a non-negative integer")
        rounds_raw = [{} for _ in range(round_count)]
    elif isinstance(rounds_raw, Mapping):
        def round_sort_key(item: tuple[str, Any]) -> int:
            key = item[0]
            return int(key) if str(key).lstrip("-").isdigit() else 10**9
        rounds_raw = [value for _, value in sorted(rounds_raw.items(), key=round_sort_key)]
    if not isinstance(rounds_raw, Sequence) or isinstance(rounds_raw, (str, bytes)):
        raise InvalidInput("rounds must be a list")

    top_budgets = source.get("round_budgets", source.get("budgets", source.get("budget_limits")))
    top_round_costs = source.get("round_costs", source.get("round_cost_matrix"))
    rounds: list[RoundPlan] = []

    for r, round_data in enumerate(rounds_raw):
        if isinstance(round_data, Sequence) and not isinstance(round_data, (str, bytes)):
            round_data = {"allowed_pairs": list(round_data)}
        if not isinstance(round_data, Mapping):
            raise InvalidInput(f"round {r} must be an object or allowed-pair list")

        allowed_raw = round_data.get("allowed_pairs", round_data.get("allowed",
                                       round_data.get("pairs", round_data.get("candidate_pairs"))))
        if allowed_raw is None:
            allowed_raw = [edge.id for edge in edges]
        if not isinstance(allowed_raw, Sequence) or isinstance(allowed_raw, (str, bytes)):
            raise InvalidInput(f"round {r} allowed_pairs must be a list")

        allowed: list[str] = []
        round_costs: dict[str, Fraction] = {}
        item_costs = round_data.get("item_costs")
        for pos, item in enumerate(allowed_raw):
            override = None
            if isinstance(item, Mapping):
                ref = item.get("pair", item.get("pairs", item.get("edge",
                                               item.get("id", item.get("edge_id")))))
                override = item.get("cost", item.get("attempt_cost", item.get("fee")))
            else:
                ref = item
            eid = resolve_edge_id(ref, problem_seed)
            if eid not in allowed:
                allowed.append(eid)
            if override is not None:
                round_costs[eid] = as_fraction(override, f"round {r} cost {eid}")
                if round_costs[eid] < 0:
                    raise InvalidInput(f"cost for round {r} pair {eid} must be non-negative")
            if isinstance(item_costs, Mapping) and str(pos) in item_costs:
                round_costs[eid] = as_fraction(item_costs[str(pos)], f"round {r} item cost")

        cost_table = round_data.get("costs", round_data.get("pair_costs",
                                                             round_data.get("cost_by_pair")))
        if isinstance(cost_table, Mapping):
            for key, value in cost_table.items():
                eid = resolve_edge_id(key, problem_seed)
                cost = as_fraction(value, f"round {r} costs[{key!r}]")
                if cost < 0:
                    raise InvalidInput(f"cost for round {r} pair {eid} must be non-negative")
                round_costs[eid] = cost
        elif isinstance(cost_table, Sequence) and not isinstance(cost_table, (str, bytes)):
            if len(cost_table) != len(allowed):
                raise InvalidInput(f"round {r} cost list length does not match allowed pairs")
            for eid, value in zip(allowed, cost_table):
                cost = as_fraction(value, f"round {r} cost")
                if cost < 0:
                    raise InvalidInput(f"cost for round {r} pair {eid} must be non-negative")
                round_costs[eid] = cost

        scalar_round_cost = round_data.get("cost", round_data.get("attempt_cost",
                                                                  round_data.get("pair_cost")))
        scalar_round_cost_value = _optional_fraction(scalar_round_cost, f"round {r} cost")
        if scalar_round_cost_value is not None and scalar_round_cost_value < 0:
            raise InvalidInput(f"round {r} cost must be non-negative")

        matrix_costs = None
        if isinstance(top_round_costs, Sequence) and r < len(top_round_costs):
            matrix_costs = top_round_costs[r]
        if isinstance(matrix_costs, Mapping):
            for key, value in matrix_costs.items():
                eid = resolve_edge_id(key, problem_seed)
                round_costs[eid] = as_fraction(value, f"round cost matrix {key!r}")
        elif isinstance(matrix_costs, Sequence) and not isinstance(matrix_costs, (str, bytes)):
            for pos, value in enumerate(matrix_costs):
                if pos >= len(edges):
                    raise InvalidInput(f"round {r} cost matrix has too many entries")
                round_costs[edges[pos].id] = as_fraction(value, f"round {r} cost matrix")

        for eid in allowed:
            if eid not in round_costs:
                if eid in global_costs:
                    round_costs[eid] = global_costs[eid]
                elif scalar_round_cost_value is not None:
                    round_costs[eid] = scalar_round_cost_value
                elif default_cost is not None:
                    round_costs[eid] = default_cost
                else:
                    # A missing fee is treated as zero only for the planner API;
                    # canonical deployment inputs normally provide every fee.
                    round_costs[eid] = Fraction(0)

        budget_raw = round_data.get("budget", round_data.get("cost_limit",
                                   round_data.get("round_budget", round_data.get("cap",
                                                                               round_data.get("max_cost")))))
        if budget_raw is None and isinstance(top_budgets, Mapping):
            budget_raw = top_budgets.get(str(r), top_budgets.get(r))
        if budget_raw is None and isinstance(top_budgets, Sequence) and not isinstance(top_budgets, (str, bytes)) and r < len(top_budgets):
            budget_raw = top_budgets[r]
        budget = _optional_fraction(budget_raw, f"round {r} budget")
        if budget is not None and budget < 0:
            raise InvalidInput(f"round {r} budget must be non-negative")

        rounds.append(RoundPlan(r, tuple(allowed), dict(round_costs), budget))

    return PlanningProblem(len(labels), labels, tuple(edges), tuple(rounds), dict(requirements))


@dataclass(frozen=True)
class ScheduledAttempt:
    round: int
    edge_id: str
    cost: Fraction


@dataclass(frozen=True)
class Schedule:
    rounds: tuple[tuple[ScheduledAttempt, ...], ...]
    total_cost: Fraction

    def attempt_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for round_attempts in self.rounds:
            for attempt in round_attempts:
                counts[attempt.edge_id] = counts.get(attempt.edge_id, 0) + 1
        return counts

    def validate(self, problem: PlanningProblem) -> None:
        if len(self.rounds) != len(problem.rounds):
            raise ScheduleInfeasible("schedule round count differs from planning problem")
        counts = {edge.id: 0 for edge in problem.edges}
        for r, attempts in enumerate(self.rounds):
            plan = problem.rounds[r]
            used_vertices: set[int] = set()
            round_cost = Fraction(0)
            for attempt in attempts:
                if attempt.round != r:
                    raise ScheduleInfeasible("attempt is assigned to the wrong round")
                if attempt.edge_id not in plan.allowed:
                    raise ScheduleInfeasible(f"round {r} does not allow {attempt.edge_id}")
                edge = problem.edge(attempt.edge_id)
                if edge.left in used_vertices or edge.right in used_vertices:
                    raise ScheduleInfeasible(f"round {r} uses a temperature more than once")
                used_vertices.add(edge.left)
                used_vertices.add(edge.right)
                expected_cost = plan.costs[attempt.edge_id]
                if attempt.cost != expected_cost:
                    raise ScheduleInfeasible(f"round {r} {attempt.edge_id} cost mismatch")
                round_cost += attempt.cost
                counts[attempt.edge_id] += 1
            if plan.budget is not None and round_cost > plan.budget:
                raise ScheduleInfeasible(f"round {r} exceeds its budget")
        for edge_id, required in problem.requirements.items():
            if counts.get(edge_id, 0) < required:
                raise ScheduleInfeasible(f"pair {edge_id} has only {counts.get(edge_id, 0)} "
                                          f"attempts but requires {required}")
        if sum((a.cost for rs in self.rounds for a in rs), Fraction(0)) != self.total_cost:
            raise ScheduleInfeasible("schedule total cost is inconsistent")

    def to_jsonable(self) -> dict[str, Any]:
        round_json = []
        for attempts in self.rounds:
            round_cost = sum((a.cost for a in attempts), Fraction(0))
            round_json.append({
                "round": attempts[0].round if attempts else len(round_json),
                "selected_edges": [a.edge_id for a in attempts],
                "attempts": [{
                    "edge": a.edge_id,
                    "cost": json_number(a.cost),
                    "cost_rational": rational_text(a.cost),
                } for a in attempts],
                "round_cost": json_number(round_cost),
                "round_cost_rational": rational_text(round_cost),
            })
        return {
            "status": "feasible",
            "rounds": round_json,
            "total_cost": json_number(self.total_cost),
            "total_cost_rational": rational_text(self.total_cost),
            "attempt_counts": self.attempt_counts(),
        }


def _enumerate_round_options(plan: RoundPlan, problem: PlanningProblem):
    allowed_edges = [problem.edge(eid) for eid in plan.allowed]
    edge_order = {edge.id: i for i, edge in enumerate(problem.edges)}
    options: list[tuple[tuple[str, ...], Fraction]] = []

    def visit(pos: int, chosen: list[str], used: set[int], cost: Fraction) -> None:
        if pos == len(allowed_edges):
            ids = tuple(sorted(chosen, key=lambda eid: edge_order[eid]))
            options.append((ids, cost))
            return
        edge = allowed_edges[pos]
        eid = edge.id
        fee = plan.costs[eid]
        # Choice: do not select this edge.
        visit(pos + 1, chosen, used, cost)
        # Choice: select it if it is vertex-disjoint and the cap still holds.
        new_cost = cost + fee
        if (edge.left not in used and edge.right not in used and
                (plan.budget is None or new_cost <= plan.budget)):
            used.add(edge.left)
            used.add(edge.right)
            chosen.append(eid)
            visit(pos + 1, chosen, used, new_cost)
            chosen.pop()
            used.remove(edge.left)
            used.remove(edge.right)

    visit(0, [], set(), Fraction(0))
    # Deterministic order helps tie-breaking and tests.
    options.sort(key=lambda item: (item[0], item[1]))
    return options


def plan_schedule(problem: PlanningProblem) -> Schedule:
    """Return a minimum-cost schedule with deterministic lexicographic tie break.

    Count vectors are encoded as mixed-radix integers.  Fees are scaled to a
    common integer denominator for the DP; the returned schedule retains the
    original rational fees.  The forward pass finds reachable count states and
    the backward pass stores the first optimal matching option in sorted order.
    """
    from math import lcm

    options_by_round = [_enumerate_round_options(plan, problem) for plan in problem.rounds]
    edge_index = {edge.id: i for i, edge in enumerate(problem.edges)}
    requirements = tuple(problem.requirements[edge.id] for edge in problem.edges)

    # Common denominator for every exact rational attempt fee.
    cost_scale = 1
    for plan in problem.rounds:
        for fee in plan.costs.values():
            cost_scale = lcm(cost_scale, fee.denominator)

    def scaled_fee(fee: Fraction) -> int:
        return fee.numerator * (cost_scale // fee.denominator)

    scaled_options_by_round: list[list[tuple[tuple[str, ...], int]]] = []
    for r, options in enumerate(options_by_round):
        plan = problem.rounds[r]
        scaled_options: list[tuple[tuple[str, ...], int]] = []
        for option_ids, _option_cost in options:
            scaled_cost = sum((scaled_fee(plan.costs[eid]) for eid in option_ids), 0)
            scaled_options.append((option_ids, scaled_cost))
        scaled_options_by_round.append(scaled_options)

    radices = tuple(required + 1 for required in requirements)
    strides: list[int] = []
    stride = 1
    for radix in radices:
        strides.append(stride)
        stride *= radix
    zero_state = 0
    target_state = sum(required * strides[i] for i, required in enumerate(requirements))

    def increment(state: int, option_ids: tuple[str, ...]) -> int | None:
        new_state = state
        for edge_id in option_ids:
            idx = edge_index[edge_id]
            digit = (state // strides[idx]) % radices[idx]
            if digit >= requirements[idx]:
                return None
            new_state += strides[idx]
        return new_state

    # Forward reachability layers.  Layer r contains used-count states before
    # executing round r; layer R contains states after the final round.
    layers: list[set[int]] = [{zero_state}]
    for r, options in enumerate(scaled_options_by_round):
        next_layer: set[int] = set()
        for state in layers[r]:
            for option_ids, _option_cost in options:
                new_state = increment(state, option_ids)
                if new_state is not None:
                    next_layer.add(new_state)
        layers.append(next_layer)
        if not next_layer:
            break

    if target_state not in layers[-1]:
        missing = [f"{edge.id}>={problem.requirements[edge.id]}" for edge in problem.edges
                   if problem.requirements[edge.id] > len(problem.rounds) or
                   not any(edge.id in plan.allowed for plan in problem.rounds)]
        raise ScheduleInfeasible(
            "no matching schedule satisfies all minimum attempt counts and round caps",
            {"target": dict(zip((edge.id for edge in problem.edges), requirements)),
             "immediate_obstacles": missing},
        )

    # Backward cost-to-go.  ``next_costs`` maps a state after round r to the
    # minimum scaled cost of rounds r+1..R-1.  ``choice_layers[r][state]`` stores
    # the index of the first optimal option in lexicographic option order.
    next_costs: dict[int, int] = {target_state: 0}
    choice_layers: list[dict[int, int]] = [{} for _ in problem.rounds]

    for r in range(len(problem.rounds) - 1, -1, -1):
        current_costs: dict[int, int] = {}
        choices: dict[int, int] = {}
        options = scaled_options_by_round[r]
        for state in layers[r]:
            best_cost: int | None = None
            best_option: int | None = None
            for option_index, (option_ids, option_cost) in enumerate(options):
                new_state = increment(state, option_ids)
                if new_state is None:
                    continue
                future_cost = next_costs.get(new_state)
                if future_cost is None:
                    continue
                candidate_cost = option_cost + future_cost
                # Options are sorted lexicographically; strict < keeps the
                # first option on an exact cost tie.
                if best_cost is None or candidate_cost < best_cost:
                    best_cost = candidate_cost
                    best_option = option_index
            if best_cost is not None and best_option is not None:
                current_costs[state] = best_cost
                choices[state] = best_option
        choice_layers[r] = choices
        next_costs = current_costs

    if zero_state not in next_costs:
        raise ScheduleInfeasible("no complete optimal suffix was found")
    total_cost = Fraction(next_costs[zero_state], cost_scale)

    path: list[tuple[str, ...]] = []
    state = zero_state
    for r, options in enumerate(options_by_round):
        option_index = choice_layers[r].get(state)
        if option_index is None:
            raise ScheduleInfeasible(f"reconstruction failed at round {r}")
        option_ids, _option_cost = options[option_index]
        path.append(option_ids)
        new_state = increment(state, option_ids)
        assert new_state is not None
        state = new_state

    if state != target_state:
        raise ScheduleInfeasible("reconstructed schedule does not meet all requirements")

    scheduled_rounds: list[tuple[ScheduledAttempt, ...]] = []
    for r, option_ids in enumerate(path):
        attempts = tuple(
            ScheduledAttempt(r, edge_id, problem.rounds[r].costs[edge_id])
            for edge_id in option_ids
        )
        scheduled_rounds.append(attempts)
    schedule = Schedule(tuple(scheduled_rounds), total_cost)
    schedule.validate(problem)
    return schedule


class DrawStream:
    """Deterministic draws for one temperature in one round."""

    def __init__(self, values: Any):
        if values is None:
            values = ()
        elif isinstance(values, (str, bytes)):
            values = (values,)
        elif not isinstance(values, (list, tuple)):
            values = (values,)
        self.values: tuple[Any, ...] = tuple(values)
        self.pos = 0

    def take(self) -> Any:
        if self.pos >= len(self.values):
            raise MissingRandomDraw("temperature random sequence has no draw for this move")
        value = self.values[self.pos]
        self.pos += 1
        return value

    def bit_choice(self, width: int) -> int:
        if width <= 0:
            raise InvalidInput("move rule requires a positive binary width")
        value = self.take()
        if isinstance(value, bool):
            raise InvalidInput("random bit choice must not be boolean")
        if isinstance(value, int) and 0 <= value < width:
            return value
        quantile = as_fraction(value, "random bit draw")
        if quantile < 0 or quantile >= 1:
            raise InvalidInput(f"random bit draw {value!r} is outside [0, 1)")
        return min(width - 1, int(quantile * width))

    def uniform(self) -> float:
        value = self.take()
        if isinstance(value, bool):
            raise InvalidInput("uniform draw must not be boolean")
        if isinstance(value, (int, float)):
            number = float(value)
            if 0.0 <= number <= 1.0:
                return number
        return float(as_fraction(value, "uniform random draw"))


@dataclass(frozen=True)
class MoveRule:
    kind: str = "identity"
    params: Mapping[str, Any] = field(default_factory=dict)
    function: Callable[[int, int, DrawStream], int] | None = None

    def apply(self, temperature: int, state: int, draws: DrawStream, width: int) -> int:
        if self.function is not None:
            result = self.function(temperature, state, draws)
            return canonical_state(result, width)
        kind = self.kind.lower()
        if kind in ("identity", "noop", "none", "恒等", "不变", "无操作"):
            return state
        if kind in ("flip_bit", "flip_fixed_bit", "toggle_bit", "翻转固定位", "翻转指定位"):
            bit = int(self.params["bit"]) if "bit" in self.params else int(self.params["位"])
            if bit < 0 or (width and bit >= width):
                raise InvalidInput(f"fixed bit {bit} outside width {width}")
            return state ^ (1 << bit)
        if kind in ("flip_random_bit", "random_flip_bit", "random_bit", "随机翻转位"):
            rule_width = int(self.params.get("width") or self.params.get("宽度") or
                             width or max(1, state.bit_length()))
            bit = draws.bit_choice(rule_width)
            return state ^ (1 << bit)
        if kind in ("toggle_mask", "flip_mask", "翻转掩码"):
            mask = int(self.params["mask"] if "mask" in self.params else self.params["掩码"])
            if mask < 0:
                raise InvalidInput("mask must be non-negative")
            return state ^ mask
        if kind in ("table", "transition_table", "lookup"):
            table = self.params["table"]
            if not isinstance(table, Mapping):
                raise InvalidInput("table move rule requires a table mapping")
            for key in (state, str(state), hex(state)):
                if key in table:
                    return canonical_state(table[key], width)
            raise InvalidInput(f"move transition table has no entry for state {state}")
        raise InvalidInput(f"unsupported single-temperature move rule kind: {self.kind!r}")


def parse_move_rule(raw: Any) -> MoveRule:
    if callable(raw):
        return MoveRule("callable", function=raw)
    if isinstance(raw, MoveRule):
        return raw
    if isinstance(raw, str):
        return MoveRule(raw)
    if isinstance(raw, Mapping):
        kind = raw.get("type", raw.get("kind", raw.get("rule",
                       raw.get("move_rules", "table" if "table" in raw else "identity"))))
        params = {key: value for key, value in raw.items()
                  if key not in ("type", "kind", "rule", "move_rules", "function")}
        if "table" in raw and "table" not in params:
            params["table"] = raw["table"]
        return MoveRule(str(kind), params)
    raise InvalidInput(f"unsupported move rule: {raw!r}")


class ProbabilityBook:
    """Exact rational acceptance probabilities keyed by edge and ordered states."""

    def __init__(self, tables: Mapping[str, Mapping[tuple[int, int], Fraction]]):
        self.tables: dict[str, dict[tuple[int, int], Fraction]] = {
            eid: dict(table) for eid, table in tables.items()
        }

    @classmethod
    def from_raw(cls, raw: Any, problem: PlanningProblem) -> "ProbabilityBook":
        tables = {edge.id: {} for edge in problem.edges}
        if raw is None:
            return cls(tables)
        if isinstance(raw, Mapping) and isinstance(raw.get("probabilities"), Mapping):
            raw = raw["probabilities"]
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, Mapping):
                    raise InvalidInput("probability list entries must be objects")
                ref = entry.get("pair", entry.get("edge", entry.get("id")))
                eid = resolve_edge_id(ref, problem)
                table_raw = entry.get("probabilities", entry.get("table", entry.get("state_probabilities")))
                tables[eid].update(parse_state_probability_table(table_raw))
            return cls(tables)
        if not isinstance(raw, Mapping):
            raise InvalidInput("acceptance_probabilities must be an object or list")

        for key, value in raw.items():
            eid = try_resolve_edge_id(key, problem=problem)
            if eid is None and isinstance(key, str):
                # Maybe the outer object is itself one state table for the only edge.
                if len(problem.edges) == 1:
                    eid = problem.edges[0].id
                else:
                    raise InvalidInput(f"probability table has unknown pair key {key!r}")
            assert eid is not None
            if isinstance(value, Mapping) and any(
                isinstance(inner, Mapping) for inner in value.values()
            ):
                for left_state, inner in value.items():
                    if not isinstance(inner, Mapping):
                        raise InvalidInput("nested probability table must map state to states")
                    for right_state, probability in inner.items():
                        pair = (canonical_state(left_state), canonical_state(right_state))
                        tables[eid][pair] = parse_probability(probability, f"probability {pair}")
            else:
                tables[eid].update(parse_state_probability_table(value, outer_key=key))
        return cls(tables)

    def get(self, edge_id: str, left_state: int, right_state: int) -> Fraction | None:
        return self.tables.get(edge_id, {}).get((canonical_state(left_state),
                                                 canonical_state(right_state)))


def parse_probability(value: Any, field_name: str = "acceptance probability") -> Fraction:
    probability = as_fraction(value, field_name)
    if probability < 0 or probability > 1:
        raise InvalidInput(f"{field_name} must be in [0, 1], got {probability}")
    return probability


def parse_state_probability_table(raw: Any, outer_key: str = "") -> dict[tuple[int, int], Fraction]:
    result: dict[tuple[int, int], Fraction] = {}
    if raw is None:
        return result
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            probability_value = value
            if isinstance(value, Mapping):
                probability_value = value.get("probability", value.get("acceptance_probability",
                                                                        value.get("acceptance", value.get("p"))))
            if isinstance(key, tuple):
                pair = (canonical_state(key[0]), canonical_state(key[1]))
            else:
                pair = parse_state_pair_key(key)
            result[pair] = parse_probability(probability_value,
                                             f"probability for {outer_key} {pair}")
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for entry in raw:
            if isinstance(entry, Mapping):
                pair_raw = entry.get("states", entry.get("state_pair",
                                       entry.get("ordered_states", entry.get("pair_states"))))
                probability_value = entry.get("probability", entry.get("acceptance_probability",
                                                                        entry.get("acceptance", entry.get("p"))))
                if pair_raw is None:
                    raise InvalidInput("probability entry needs states/state_pair")
                if isinstance(pair_raw, str):
                    pair = parse_state_pair_key(pair_raw)
                else:
                    pair = (canonical_state(pair_raw[0]), canonical_state(pair_raw[1]))
            elif isinstance(entry, Sequence) and not isinstance(entry, (str, bytes)) and len(entry) >= 3:
                pair = (canonical_state(entry[0]), canonical_state(entry[1]))
                probability_value = entry[2]
            else:
                raise InvalidInput(f"unsupported probability table entry: {entry!r}")
            result[pair] = parse_probability(probability_value, f"probability for {pair}")
    else:
        raise InvalidInput(f"unsupported state probability table: {raw!r}")
    return result


def parse_state_pair_key(key: Any) -> tuple[int, int]:
    text = str(key).strip().strip("[]()")
    parts = _PAIR_SPLIT.split(text)
    if len(parts) != 2:
        # State tokens may themselves be binary strings; try common dash forms only
        # when the separator split did not find a delimiter.
        if "-" in text:
            left, right = text.split("-", 1)
            return canonical_state(left), canonical_state(right)
        raise InvalidInput(f"cannot parse ordered state pair key {key!r}")
    return canonical_state(parts[0]), canonical_state(parts[1])


class QuantileBook:
    def __init__(self, values: Mapping[tuple[int, str], Fraction] | None = None,
                 pair_lists: Mapping[str, Sequence[Fraction]] | None = None,
                 flat: Sequence[Fraction] | None = None):
        self.values = dict(values or {})
        self.pair_lists = {eid: tuple(items) for eid, items in (pair_lists or {}).items()}
        self.flat = tuple(flat) if flat is not None else None

    @classmethod
    def from_input(cls, data: Mapping[str, Any], problem: PlanningProblem) -> "QuantileBook":
        values: dict[tuple[int, str], Fraction] = {}
        pair_lists: dict[str, list[Fraction]] = {}
        flat: list[Fraction] | None = None

        def add(round_no: int, edge_ref: Any, raw_quantile: Any) -> None:
            eid = resolve_edge_id(edge_ref, problem)
            quantile = as_fraction(raw_quantile, f"exchange quantile round {round_no} {eid}")
            if quantile < 0 or quantile > 1:
                raise InvalidInput(f"exchange quantile for round {round_no} {eid} must be in [0, 1]")
            values[(round_no, eid)] = quantile

        raw_quantiles = data.get("exchange_quantiles", data.get("exchange_quantile",
                                   data.get("swap_quantiles", data.get("quantiles"))))
        if raw_quantiles is not None:
            if isinstance(raw_quantiles, list):
                record_objects = [x for x in raw_quantiles if isinstance(x, Mapping) and
                                  ("round" in x or "round_index" in x)]
                if record_objects and len(record_objects) == len(raw_quantiles):
                    for record in raw_quantiles:
                        r = int(record.get("round", record.get("round_index",
                                                                 record.get("rounds"))))
                        edge_ref = record.get("pair", record.get("pairs",
                                               record.get("edge", record.get("edge_id"))))
                        q = record.get("quantile", record.get("quantile_value",
                                                               record.get("value", record.get("u"))))
                        add(r, edge_ref, q)
                elif raw_quantiles and all(isinstance(x, Mapping) for x in raw_quantiles):
                    for r, round_map in enumerate(raw_quantiles):
                        for edge_ref, q in round_map.items():
                            add(r, edge_ref, q)
                elif raw_quantiles and all(isinstance(x, (int, float, str, Fraction)) for x in raw_quantiles):
                    flat = [as_fraction(x, "flat exchange quantile") for x in raw_quantiles]
                    if any(q < 0 or q > 1 for q in flat):
                        raise InvalidInput("flat exchange quantiles must be in [0, 1]")
                else:
                    raise InvalidInput("unsupported exchange_quantiles list format")
            elif isinstance(raw_quantiles, Mapping):
                for key, value in raw_quantiles.items():
                    composite = parse_round_edge_key(key, problem)
                    if composite is not None:
                        add(composite[0], composite[1], value)
                        continue
                    eid = try_resolve_edge_id(key, problem=problem)
                    if eid is not None and isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                        pair_lists[eid] = [as_fraction(x, f"quantile sequence {eid}") for x in value]
                        if any(q < 0 or q > 1 for q in pair_lists[eid]):
                            raise InvalidInput(f"quantile sequence for {eid} outside [0, 1]")
                    elif eid is not None:
                        # A single quantile for an edge is reused at every allowed
                        # round that may select that edge.
                        quantile = as_fraction(value, f"exchange quantile {eid}")
                        if quantile < 0 or quantile > 1:
                            raise InvalidInput(f"exchange quantile for {eid} outside [0, 1]")
                        for round_plan in problem.rounds:
                            if eid in round_plan.allowed:
                                values[(round_plan.index, eid)] = quantile
                    elif isinstance(value, Mapping):
                        # {round: quantile} for one edge.
                        eid = eid or (problem.edges[0].id if len(problem.edges) == 1 else None)
                        if eid is None:
                            raise InvalidInput(f"cannot interpret quantile mapping key {key!r}")
                        for r_key, q in value.items():
                            add(int(r_key), eid, q)
                    else:
                        raise InvalidInput(f"cannot interpret exchange_quantiles key {key!r}")
            else:
                raise InvalidInput("exchange_quantiles must be an object or list")

        # Per-round embedded quantile maps are convenient and take part in normalization.
        rounds_raw = data.get("rounds")
        if isinstance(rounds_raw, Sequence):
            for r, round_data in enumerate(rounds_raw):
                if not isinstance(round_data, Mapping):
                    continue
                qraw = round_data.get("exchange_quantiles", round_data.get("quantiles",
                                      round_data.get("exchange_quantile", round_data.get("swap_quantile"))))
                if qraw is None:
                    continue
                allowed = problem.rounds[r].allowed if r < len(problem.rounds) else ()
                if isinstance(qraw, Mapping):
                    for edge_ref, q in qraw.items():
                        add(r, edge_ref, q)
                elif isinstance(qraw, Sequence) and not isinstance(qraw, (str, bytes)):
                    if len(qraw) != len(allowed):
                        raise InvalidInput(f"round {r} quantile list length does not match allowed pairs")
                    for edge_ref, q in zip(allowed, qraw):
                        add(r, edge_ref, q)

        by_pair = data.get("exchange_quantiles_by_pair", data.get("quantiles_by_pair"))
        if isinstance(by_pair, Mapping):
            for edge_ref, sequence in by_pair.items():
                eid = resolve_edge_id(edge_ref, problem)
                if not isinstance(sequence, Sequence) or isinstance(sequence, (str, bytes)):
                    raise InvalidInput(f"quantile sequence for {eid} must be a list")
                pair_lists[eid] = [as_fraction(q, f"quantiles {eid}") for q in sequence]
                if any(q < 0 or q > 1 for q in pair_lists[eid]):
                    raise InvalidInput(f"quantile sequence for {eid} outside [0, 1]")

        return cls(values, pair_lists, flat)

    def get(self, round_no: int, edge_id: str, edge_ordinal: int,
            global_ordinal: int) -> Fraction | None:
        if (round_no, edge_id) in self.values:
            return self.values[(round_no, edge_id)]
        sequence = self.pair_lists.get(edge_id)
        if sequence is not None and edge_ordinal < len(sequence):
            return sequence[edge_ordinal]
        if self.flat is not None and global_ordinal < len(self.flat):
            return self.flat[global_ordinal]
        return None


def parse_round_edge_key(key: Any, problem: PlanningProblem) -> tuple[int, str] | None:
    text = str(key).strip()
    match = re.match(r"^(\d+)\s*[:|,;/\s]\s*(.+)$", text)
    if match:
        edge_id = try_resolve_edge_id(match.group(2).strip(), problem=problem)
        if edge_id is not None:
            return int(match.group(1)), edge_id
    match = re.match(r"^(\d+)[_-](.+)$", text)
    if match:
        edge_id = try_resolve_edge_id(match.group(2).strip(), problem=problem)
        if edge_id is not None:
            return int(match.group(1)), edge_id
    return None


@dataclass(frozen=True)
class ExchangeInput:
    data: Mapping[str, Any]
    problem: PlanningProblem
    target_index: int
    observations: tuple[tuple[int, ...], ...]
    width: int
    initial_states: tuple[int, ...]
    replica_ids: tuple[Any, ...]
    move_rules: tuple[MoveRule, ...]
    random_sequences: tuple[tuple[Any, ...], ...]
    probabilities: ProbabilityBook
    quantiles: QuantileBook


def _parse_observations(data: Mapping[str, Any]) -> tuple[tuple[int, ...], ...]:
    raw = data.get("observations", data.get("observed_bits", data.get("y", data.get("binary_observations"))))
    if raw is None:
        raise InvalidInput("observations are required")
    if isinstance(raw, Mapping):
        raw = raw.get("bits", raw.get("rows", list(raw.values())))
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise InvalidInput("observations must be a non-empty list of binary vectors")
    rows: list[tuple[int, ...]] = []
    width: int | None = None
    for row in raw:
        if isinstance(row, Mapping):
            row = row.get("bits", row.get("values", row.get("state")))
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise InvalidInput("each observation must be a binary vector")
        bits = tuple(int(x) for x in row)
        if any(bit not in (0, 1) for bit in bits):
            raise InvalidInput("observations must contain only 0 and 1")
        if width is None:
            width = len(bits)
            if width == 0:
                raise InvalidInput("observation vectors must be non-empty")
        elif len(bits) != width:
            raise InvalidInput("all observation vectors must have the same width")
        rows.append(bits)
    return tuple(rows)


def load_exchange_input(data: Mapping[str, Any]) -> ExchangeInput:
    if not isinstance(data, Mapping):
        raise InvalidInput("input must be a JSON object")
    data = normalize_aliases(data)
    problem = parse_planning(data)
    observations = _parse_observations(data)
    width = len(observations[0])

    target_raw = data.get("target_index", data.get("target_temperature",
                                  data.get("target", data.get("specified_temperature"))))
    if target_raw is None:
        raise InvalidInput("target_index or target_temperature is required")
    if "target_index" in data and data["target_index"] is not None:
        target_index = resolve_temperature_ref(data["target_index"], problem.temperature_labels)
    else:
        target_index = resolve_temperature_ref(target_raw, problem.temperature_labels)

    initial_raw = data.get("initial_states", data.get("states", data.get("initial_state")))
    replicas_raw = data.get("initial_replicas", data.get("replicas", data.get("replica_specs")))
    replica_ids: tuple[Any, ...] | None = None
    if replicas_raw is not None:
        if isinstance(replicas_raw, Mapping):
            replicas_raw = list(replicas_raw.values())
        if not isinstance(replicas_raw, Sequence) or isinstance(replicas_raw, (str, bytes)):
            raise InvalidInput("initial_replicas must be a list")
        states_from_replicas: list[int] = []
        ids: list[Any] = []
        for pos, replica in enumerate(replicas_raw):
            if not isinstance(replica, Mapping):
                raise InvalidInput("each initial replica must be an object")
            state_ref = replica.get("state", replica.get("initial_state"))
            if state_ref is None:
                raise InvalidInput(f"initial replica {pos} has no state")
            states_from_replicas.append(canonical_state(state_ref, width))
            ids.append(replica.get("id", replica.get("replica_id", pos)))
            temp_ref = replica.get("temperature_index", replica.get("temperature",
                                                                     replica.get("temperature_label")))
            if temp_ref is not None:
                temp_index = resolve_temperature_ref(temp_ref, problem.temperature_labels)
                if temp_index != pos:
                    raise InvalidInput("canonical initial replicas must be aligned with temperature order")
        initial_states = tuple(states_from_replicas)
        replica_ids = tuple(ids)
    else:
        if initial_raw is None:
            raise InvalidInput("initial_states or initial_replicas is required")
        if isinstance(initial_raw, Mapping):
            initial_raw = list(initial_raw.values())
        if not isinstance(initial_raw, Sequence) or isinstance(initial_raw, (str, bytes)):
            raise InvalidInput("initial_states must be a list aligned with temperatures")
        initial_states = tuple(canonical_state(state, width) for state in initial_raw)

    if len(initial_states) != problem.temperature_count:
        raise InvalidInput("initial_states length must equal the number of temperatures")
    if replica_ids is None:
        replica_ids = tuple(data.get("initial_replica_ids", data.get("replica_ids",
                                      data.get("copy_ids", range(problem.temperature_count)))))
    if len(replica_ids) != problem.temperature_count:
        raise InvalidInput("replica id list length must equal the number of temperatures")
    if len(set(map(str, replica_ids))) != len(replica_ids):
        raise InvalidInput("initial replica ids must be unique")

    rules_raw = data.get("move_rules", data.get("single_temperature_rules", data.get("rules")))
    if rules_raw is None:
        move_rules = tuple(MoveRule("identity") for _ in range(problem.temperature_count))
    elif isinstance(rules_raw, (str, Mapping, MoveRule, Callable)):
        rule = parse_move_rule(rules_raw)
        move_rules = tuple(rule for _ in range(problem.temperature_count))
    elif isinstance(rules_raw, Sequence) and not isinstance(rules_raw, (bytes,)):
        if len(rules_raw) == 1 and problem.temperature_count > 1:
            rule = parse_move_rule(rules_raw[0])
            move_rules = tuple(rule for _ in range(problem.temperature_count))
        elif len(rules_raw) == problem.temperature_count:
            move_rules = tuple(parse_move_rule(rule) for rule in rules_raw)
        else:
            raise InvalidInput("move_rules must contain one rule or one rule per temperature")
    else:
        raise InvalidInput("unsupported move_rules value")

    sequences_raw = data.get("random_sequences", data.get("temperature_random_sequences",
                                                          data.get("random_sequence")))
    if sequences_raw is None:
        random_sequences = tuple(() for _ in range(problem.temperature_count))
    elif isinstance(sequences_raw, Sequence) and not isinstance(sequences_raw, (str, bytes)):
        if len(sequences_raw) != problem.temperature_count:
            raise InvalidInput("random_sequences must have one sequence per temperature")
        random_sequences = tuple(tuple(sequence) if isinstance(sequence, Sequence) and
                                 not isinstance(sequence, (str, bytes)) else (sequence,)
                                 for sequence in sequences_raw)
    else:
        raise InvalidInput("random_sequences must be a list per temperature")

    probabilities = ProbabilityBook.from_raw(
        data.get("acceptance_probabilities", data.get("exchange_probabilities",
                                                        data.get("probabilities"))),
        problem,
    )
    quantiles = QuantileBook.from_input(data, problem)
    return ExchangeInput(data, problem, target_index, observations, width,
                         initial_states, replica_ids, move_rules, random_sequences,
                         probabilities, quantiles)


def load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise InvalidInput("JSON root must be an object")
    return value


@dataclass(frozen=True)
class AttemptTrace:
    round: int
    edge_id: str
    left: int
    right: int
    cost: Fraction
    states_after_moves: tuple[int, int]
    probability: Fraction | None
    quantile: Fraction | None
    accepted: bool | None
    states_after_exchange: tuple[int, int]
    replica_ids_after: tuple[Any, Any]
    issues: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "edge": self.edge_id,
            "pair": [self.left, self.right],
            "cost": json_number(self.cost),
            "cost_rational": rational_text(self.cost),
            "states_after_moves": list(self.states_after_moves),
            "ordered_state_pair": list(self.states_after_moves),
            "probability": json_number(self.probability) if self.probability is not None else None,
            "probability_rational": rational_text(self.probability) if self.probability is not None else None,
            "quantile": json_number(self.quantile) if self.quantile is not None else None,
            "quantile_rational": rational_text(self.quantile) if self.quantile is not None else None,
            "accepted": self.accepted,
            "states_after_exchange": list(self.states_after_exchange),
            "replica_ids_after": list(self.replica_ids_after),
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class RoundTrace:
    round: int
    moved_states: tuple[int, ...]
    final_states: tuple[int, ...]
    replica_ids: tuple[Any, ...]
    replica_temperatures: Mapping[str, int]
    attempts: tuple[AttemptTrace, ...]
    confirmed: bool
    issues: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "moved_states": list(self.moved_states),
            "final_states": list(self.final_states),
            "replica_ids": list(self.replica_ids),
            "replica_temperatures": dict(self.replica_temperatures),
            "attempts": [attempt.to_jsonable() for attempt in self.attempts],
            "confirmed": self.confirmed,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class RunResult:
    schedule: Schedule
    rounds: tuple[RoundTrace, ...]
    target_index: int
    observations: tuple[tuple[int, ...], ...]
    initial_replica_ids: tuple[Any, ...]
    observation_means: tuple[Fraction, ...]
    sampled_means: tuple[Fraction, ...] | None
    gradient: tuple[Fraction, ...] | None
    confirmed_rounds: tuple[int, ...]
    issues: tuple[Issue, ...]

    def replica_temperature_history(self) -> dict[str, list[int]]:
        history = {str(replica_id): [] for replica_id in self.initial_replica_ids}
        for round_trace in self.rounds:
            for replica_id in self.initial_replica_ids:
                history[str(replica_id)].append(round_trace.replica_temperatures[str(replica_id)])
        return history


def _bit_mean(states: Sequence[int], bit: int) -> Fraction:
    if not states:
        raise InvalidInput("cannot average an empty round set")
    return sum((state_bit(state, bit) for state in states), Fraction(0)) / len(states)


def simulate(input_data: ExchangeInput | Mapping[str, Any],
             schedule: Schedule | None = None,
             *, collect_issues: bool = True) -> RunResult:
    """Run the deterministic centralized replay.

    With ``collect_issues=True`` missing deployment data is accumulated on the
    result instead of raising immediately.  ``run_exchange`` turns non-empty
    issues into :class:`IncompleteInput`.
    """
    inp = input_data if isinstance(input_data, ExchangeInput) else load_exchange_input(input_data)
    if schedule is None:
        schedule = plan_schedule(inp.problem)
    schedule.validate(inp.problem)

    temperature_count = inp.problem.temperature_count
    states = list(inp.initial_states)
    replica_ids = list(inp.replica_ids)
    issues: list[Issue] = []
    round_traces: list[RoundTrace] = []
    confirmed_rounds: list[int] = []
    global_attempt = 0
    edge_ordinals: dict[str, int] = {}

    for r, scheduled_round in enumerate(schedule.rounds):
        round_issues: list[Issue] = []
        # Phase 1: every temperature performs its own local move using the
        # sequence that belongs to that temperature, regardless of replica id.
        moved_states: list[int] = []
        for temperature in range(temperature_count):
            temperature_sequence = inp.random_sequences[temperature]
            round_draw_values = (temperature_sequence[r]
                                 if r < len(temperature_sequence) else ())
            draws = DrawStream(round_draw_values)
            try:
                new_state = inp.move_rules[temperature].apply(
                    temperature, states[temperature], draws, inp.width)
            except MissingRandomDraw as exc:
                issue = Issue("missing_random_sequence", str(exc), round=r)
                issues.append(issue)
                round_issues.append(issue)
                new_state = states[temperature]
            moved_states.append(new_state)

        # Phase 2: settle the round's matching exchanges.  The schedule is a
        # matching, so processing order cannot change endpoint states.
        settled_states = list(moved_states)
        settled_replicas = list(replica_ids)
        attempt_traces: list[AttemptTrace] = []
        round_settled = True

        for attempt in scheduled_round:
            edge = inp.problem.edge(attempt.edge_id)
            left, right = edge.left, edge.right
            pair = (moved_states[left], moved_states[right])
            edge_ordinal = edge_ordinals.get(attempt.edge_id, 0)
            quantile = inp.quantiles.get(r, attempt.edge_id, edge_ordinal, global_attempt)
            probability = inp.probabilities.get(attempt.edge_id, pair[0], pair[1])
            trace_issues: list[str] = []

            if quantile is None:
                issue = Issue("missing_quantile",
                              f"round {r} pair {attempt.edge_id} has no exchange quantile",
                              round=r, edge=attempt.edge_id, state_pair=pair)
                issues.append(issue)
                round_issues.append(issue)
                trace_issues.append(issue.code)
                round_settled = False
            if probability is None:
                issue = Issue("missing_probability",
                              f"round {r} pair {attempt.edge_id} has no rational probability "
                              f"for ordered state pair {pair}",
                              round=r, edge=attempt.edge_id, state_pair=pair)
                issues.append(issue)
                round_issues.append(issue)
                trace_issues.append(issue.code)
                round_settled = False

            accepted: bool | None = None
            if quantile is not None and probability is not None:
                accepted = quantile < probability  # exact Fraction comparison; equality rejects
                if accepted:
                    settled_states[left], settled_states[right] = settled_states[right], settled_states[left]
                    settled_replicas[left], settled_replicas[right] = (
                        settled_replicas[right], settled_replicas[left])

            attempt_traces.append(AttemptTrace(
                round=r, edge_id=attempt.edge_id, left=left, right=right, cost=attempt.cost,
                states_after_moves=pair, probability=probability, quantile=quantile,
                accepted=accepted,
                states_after_exchange=(settled_states[left], settled_states[right]),
                replica_ids_after=(settled_replicas[left], settled_replicas[right]),
                issues=tuple(trace_issues),
            ))
            edge_ordinals[attempt.edge_id] = edge_ordinal + 1
            global_attempt += 1

        replica_temperatures = {
            str(replica_id): temperature for temperature, replica_id in enumerate(settled_replicas)
        }
        confirmed = round_settled and not round_issues
        trace = RoundTrace(
            round=r, moved_states=tuple(moved_states), final_states=tuple(settled_states),
            replica_ids=tuple(settled_replicas), replica_temperatures=replica_temperatures,
            attempts=tuple(attempt_traces), confirmed=confirmed,
            issues=tuple(i.to_dict()["message"] for i in round_issues),
        )
        round_traces.append(trace)
        if confirmed:
            confirmed_rounds.append(r)
        states = settled_states
        replica_ids = settled_replicas

    observation_means = tuple(
        sum((Fraction(row[j]) for row in inp.observations), Fraction(0)) / len(inp.observations)
        for j in range(inp.width)
    )
    sampled_means: tuple[Fraction, ...] | None = None
    gradient: tuple[Fraction, ...] | None = None
    if confirmed_rounds:
        target_states = [round_traces[r].final_states[inp.target_index] for r in confirmed_rounds]
        sampled_means = tuple(_bit_mean(target_states, j) for j in range(inp.width))
        # Exact requested check: observed bit mean minus confirmed target-temp sample mean.
        gradient = tuple(observation_means[j] - sampled_means[j] for j in range(inp.width))

    result = RunResult(
        schedule=schedule, rounds=tuple(round_traces), target_index=inp.target_index,
        observations=inp.observations, initial_replica_ids=inp.replica_ids,
        observation_means=observation_means, sampled_means=sampled_means,
        gradient=gradient, confirmed_rounds=tuple(confirmed_rounds), issues=tuple(issues),
    )
    if not collect_issues and issues:
        raise IncompleteInput(issues)
    return result


def run_exchange(input_data: ExchangeInput | Mapping[str, Any],
                  schedule: Schedule | None = None) -> RunResult:
    inp = input_data if isinstance(input_data, ExchangeInput) else load_exchange_input(input_data)
    result = simulate(inp, schedule, collect_issues=True)
    if result.issues:
        raise IncompleteInput(result.issues)
    return result


def result_to_jsonable(result: RunResult) -> dict[str, Any]:
    def fraction_list(values: Sequence[Fraction] | None) -> list[Any] | None:
        if values is None:
            return None
        return [json_number(value) for value in values]

    return {
        "status": "completed" if not result.issues else "incomplete",
        "schedule": result.schedule.to_jsonable(),
        "target_temperature_index": result.target_index,
        "observation_means": fraction_list(result.observation_means),
        "observation_means_rational": [rational_text(v) for v in result.observation_means],
        "sampled_means": fraction_list(result.sampled_means),
        "sampled_means_rational": [rational_text(v) for v in result.sampled_means]
        if result.sampled_means is not None else None,
        "gradient": fraction_list(result.gradient),
        "gradient_rational": [rational_text(v) for v in result.gradient]
        if result.gradient is not None else None,
        "confirmed_rounds": list(result.confirmed_rounds),
        "replica_temperature_history": result.replica_temperature_history(),
        "rounds": [round_trace.to_jsonable() for round_trace in result.rounds],
        "issues": [issue.to_dict() for issue in result.issues],
    }


@dataclass(frozen=True)
class ReportReceipt:
    round: int
    counted: bool
    duplicate: bool
    confirmed: bool
    message: str


def _semantic_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Remove transport-only fields before comparing redeliveries."""
    ignored = {"report_id", "delivery_id", "message_id", "received_at", "timestamp",
               "transport", "source_station"}
    return {key: value for key, value in report.items() if key not in ignored}


def reports_from_result(result: RunResult) -> list[dict[str, Any]]:
    """Create canonical per-round station reports from a centralized trace."""
    reports: list[dict[str, Any]] = []
    for round_trace in result.rounds:
        reports.append({
            "round": round_trace.round,
            "status": "confirmed" if round_trace.confirmed else "pending",
            "confirmed": round_trace.confirmed,
            "target_state": round_trace.final_states[result.target_index],
            "final_states": list(round_trace.final_states),
            "replica_ids": list(round_trace.replica_ids),
            "replica_temperatures": dict(round_trace.replica_temperatures),
            "exchanges": [attempt.to_jsonable() for attempt in round_trace.attempts],
        })
    return reports


class ReportLedger:
    """Deduplicate and confirm out-of-order round reports."""

    def __init__(self, schedule: Schedule | None = None, target_index: int | None = None,
                 replica_ids: Sequence[Any] | None = None):
        self.schedule = schedule
        self.target_index = target_index
        self.replica_ids = tuple(replica_ids or ())
        self.confirmed: dict[int, Mapping[str, Any]] = {}
        self.pending: dict[int, Mapping[str, Any]] = {}
        self.receipts: list[ReportReceipt] = []

    def submit(self, report: Mapping[str, Any]) -> ReportReceipt:
        if not isinstance(report, Mapping):
            raise InvalidInput("each report must be a JSON object")
        # "轮次" means the round number inside a report, whereas the same word
        # at the top level names the list of round specifications.
        report = dict(report)
        if "轮次" in report and "round" not in report and "round_index" not in report:
            report["round"] = report.pop("轮次")
        report = normalize_aliases(report)
        round_value = report.get("round", report.get("round_index"))
        if isinstance(round_value, str) and round_value.lstrip("-").isdigit():
            round_no = int(round_value)
        else:
            round_no = round_value
        if isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 0:
            raise InvalidInput("report round must be a non-negative integer")

        semantic = _semantic_report(report)
        if round_no in self.confirmed:
            old_semantic = _semantic_report(self.confirmed[round_no])
            if old_semantic == semantic:
                receipt = ReportReceipt(round_no, False, True, True, "duplicate confirmed round")
                self.receipts.append(receipt)
                return receipt
            raise ReportConflict(f"round {round_no} was already counted with different content")

        if round_no in self.pending:
            old_semantic = _semantic_report(self.pending[round_no])
            if old_semantic == semantic:
                receipt = ReportReceipt(round_no, False, True, False, "duplicate pending round")
                self.receipts.append(receipt)
                return receipt

        settled = self._is_settled(round_no, report)
        if settled:
            self.confirmed[round_no] = dict(report)
            self.pending.pop(round_no, None)
            receipt = ReportReceipt(round_no, True, False, True, "counted confirmed round")
        else:
            self.pending[round_no] = dict(report)
            receipt = ReportReceipt(round_no, False, False, False, "stored pending round")
        self.receipts.append(receipt)
        return receipt

    def _is_settled(self, round_no: int, report: Mapping[str, Any]) -> bool:
        status = str(report.get("status", report.get("state", ""))).lower()
        if status in {"pending", "partial", "undecided", "exchange_pending", "incomplete"}:
            return False
        if report.get("exchange_pending") is True or report.get("undecided") is True:
            return False
        if report.get("confirmed") is False:
            return False

        exchanges = report.get("exchanges", report.get("exchange_results", report.get("attempts")))
        exchange_records: Sequence[Mapping[str, Any]] = ()
        if isinstance(exchanges, Sequence) and not isinstance(exchanges, (str, bytes)):
            exchange_records = [x for x in exchanges if isinstance(x, Mapping)]
            for exchange in exchange_records:
                decision = exchange.get("accepted", exchange.get("decision"))
                if not isinstance(decision, bool):
                    return False

        if self.schedule is not None and round_no < len(self.schedule.rounds):
            expected = {attempt.edge_id for attempt in self.schedule.rounds[round_no]}
            seen: set[str] = set()
            for exchange in exchange_records:
                ref = exchange.get("edge", exchange.get("edge_id",
                                   exchange.get("pair", exchange.get("pairs"))))
                if isinstance(ref, (list, tuple)):
                    ref = f"{int(ref[0])}-{int(ref[1])}"
                if ref is not None:
                    seen.add(str(ref))
            if expected and not expected.issubset(seen):
                return False

        has_target_state = any(key in report for key in
                               ("target_state", "target_sample", "sampled_state", "final_state",
                                "final_states"))
        return has_target_state or bool(report.get("gradient_contribution") is not None and
                                       report.get("sampled_bit_means") is not None)

    @property
    def confirmed_rounds(self) -> tuple[int, ...]:
        return tuple(sorted(self.confirmed))

    def target_state(self, report: Mapping[str, Any] | None = None) -> int:
        report = self.confirmed[min(self.confirmed)] if report is None else report
        for key in ("target_state", "target_sample", "sampled_state"):
            if key in report:
                return canonical_state(report[key])
        final_states = report.get("final_states", report.get("final_state"))
        target = self.target_index
        if isinstance(final_states, Mapping):
            if target is not None and str(target) in final_states:
                return canonical_state(final_states[str(target)])
            if target is not None and target in final_states:
                return canonical_state(final_states[target])
            if final_states:
                return canonical_state(next(iter(final_states.values())))
        if isinstance(final_states, Sequence) and not isinstance(final_states, (str, bytes)):
            index = 0 if target is None else target
            return canonical_state(final_states[index])
        raise InvalidInput("confirmed report lacks a target-temperature state")

    def target_states(self) -> list[int]:
        return [self.target_state(self.confirmed[r]) for r in self.confirmed_rounds]

    def replica_temperature_map(self, report: Mapping[str, Any]) -> dict[str, int]:
        raw = report.get("replica_temperatures", report.get("replica_temperature",
                                                             report.get("copy_temperatures")))
        if isinstance(raw, Mapping):
            return {str(key): int(value) for key, value in raw.items()}
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            ids = self.replica_ids or tuple(range(len(raw)))
            return {str(replica_id): int(temperature)
                    for replica_id, temperature in zip(ids, raw)}
        raise InvalidInput("report lacks replica_temperatures")

    def gradient(self, observations: Sequence[Sequence[int]]) -> tuple[Fraction, ...] | None:
        rounds = self.confirmed_rounds
        if not rounds:
            return None
        width = len(observations[0])
        if any(len(row) != width for row in observations):
            raise InvalidInput("observations have inconsistent widths")
        target_states = [self.target_state(self.confirmed[r]) for r in rounds]
        observation_means = tuple(
            sum((Fraction(int(row[j])) for row in observations), Fraction(0)) / len(observations)
            for j in range(width)
        )
        sampled_means = tuple(_bit_mean(target_states, j) for j in range(width))
        return tuple(observation_means[j] - sampled_means[j] for j in range(width))

    def replica_temperature_history(self) -> dict[str, list[int]]:
        history = {str(replica_id): [] for replica_id in self.replica_ids}
        for round_no in self.confirmed_rounds:
            temperature_map = self.replica_temperature_map(self.confirmed[round_no])
            for replica_id in self.replica_ids:
                history[str(replica_id)].append(temperature_map[str(replica_id)])
        return history


@dataclass(frozen=True)
class ReconciliationResult:
    ok: bool
    counted_rounds: tuple[int, ...]
    duplicate_receipts: int
    pending_rounds: tuple[int, ...]
    ledger_gradient: tuple[Fraction, ...] | None
    central_gradient: tuple[Fraction, ...] | None
    mismatches: tuple[str, ...]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "counted_rounds": list(self.counted_rounds),
            "duplicate_receipts": self.duplicate_receipts,
            "pending_rounds": list(self.pending_rounds),
            "ledger_gradient": [json_number(v) for v in (self.ledger_gradient or ())],
            "ledger_gradient_rational": [rational_text(v) for v in (self.ledger_gradient or ())],
            "central_gradient": [json_number(v) for v in (self.central_gradient or ())],
            "central_gradient_rational": [rational_text(v) for v in (self.central_gradient or ())],
            "mismatches": list(self.mismatches),
        }


def compare_reports(result: RunResult, reports: Sequence[Mapping[str, Any]],
                    *, shuffle: bool = False, duplicate: int = 0) -> ReconciliationResult:
    """Feed reports through the ledger and compare every settled round."""
    import random

    ledger = ReportLedger(result.schedule, result.target_index, result.initial_replica_ids)
    ordered = list(reports)
    if shuffle:
        random.Random(20261211).shuffle(ordered)
    submitted: list[Mapping[str, Any]] = []
    for report in ordered:
        submitted.append(report)
        for _ in range(duplicate):
            submitted.append(report)
    # Duplicates are interspersed after each report; shuffle again if requested so
    # redelivery order is also arbitrary.
    if shuffle and duplicate:
        random.Random(99173).shuffle(submitted)
    duplicate_receipts = 0
    for report in submitted:
        receipt = ledger.submit(report)
        duplicate_receipts += int(receipt.duplicate)

    mismatches: list[str] = []
    for round_trace in result.rounds:
        report = ledger.confirmed.get(round_trace.round)
        if report is None:
            mismatches.append(f"round {round_trace.round} was not confirmed by reports")
            continue
        try:
            reported_state = ledger.target_state(report)
        except InvalidInput as exc:
            mismatches.append(f"round {round_trace.round}: {exc}")
            continue
        if reported_state != round_trace.final_states[result.target_index]:
            mismatches.append(
                f"round {round_trace.round}: target state report {reported_state} != "
                f"central {round_trace.final_states[result.target_index]}")
        try:
            reported_temps = ledger.replica_temperature_map(report)
        except InvalidInput as exc:
            mismatches.append(f"round {round_trace.round}: {exc}")
            continue
        central_temps = dict(round_trace.replica_temperatures)
        if reported_temps != central_temps:
            mismatches.append(f"round {round_trace.round}: replica temperatures "
                              f"{reported_temps} != central {central_temps}")

    ledger_gradient = ledger.gradient(result.observations)
    if ledger_gradient != result.gradient:
        mismatches.append(
            f"gradient mismatch: reports {ledger_gradient} != central {result.gradient}")
    pending = tuple(sorted(ledger.pending))
    ok = not mismatches and not pending and ledger.confirmed_rounds == result.confirmed_rounds
    return ReconciliationResult(ok, ledger.confirmed_rounds, duplicate_receipts, pending,
                                ledger_gradient, result.gradient, tuple(mismatches))


def _write_json(payload: Mapping[str, Any], output: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def cmd_plan(args: argparse.Namespace) -> int:
    data = load_json_file(args.input)
    problem = parse_planning(data)
    try:
        schedule = plan_schedule(problem)
    except ScheduleInfeasible as exc:
        _write_json({"status": "infeasible", "error": str(exc),
                     "details": exc.details}, args.output)
        return 3
    _write_json(schedule.to_jsonable(), args.output)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    data = load_json_file(args.input)
    inp = load_exchange_input(data)
    try:
        schedule = plan_schedule(inp.problem)
    except ScheduleInfeasible as exc:
        _write_json({"status": "infeasible", "error": str(exc), "details": exc.details}, args.output)
        return 3
    result = simulate(inp, schedule, collect_issues=True)
    payload = {
        "status": "complete" if not result.issues else "incomplete",
        "schedule": schedule.to_jsonable(),
        "issues": [issue.to_dict() for issue in result.issues],
    }
    _write_json(payload, args.output)
    return 0 if not result.issues else 4


def cmd_run(args: argparse.Namespace) -> int:
    data = load_json_file(args.input)
    try:
        inp = load_exchange_input(data)
        schedule = plan_schedule(inp.problem)
        result = simulate(inp, schedule, collect_issues=True)
    except ScheduleInfeasible as exc:
        _write_json({"status": "infeasible", "error": str(exc), "details": exc.details}, args.output)
        return 3
    except InvalidInput as exc:
        _write_json({"status": "invalid", "error": str(exc)}, args.output)
        return 2

    if result.issues:
        # The optimal schedule has already been computed; report it together
        # with every deployment-completeness problem and do not start a run.
        _write_json({
            "status": "incomplete",
            "schedule": schedule.to_jsonable(),
            "issues": [issue.to_dict() for issue in result.issues],
        }, args.output)
        return 4

    payload = result_to_jsonable(result)
    if args.reconcile_reports:
        reports_path = Path(args.reconcile_reports)
        reports_data = json.loads(reports_path.read_text(encoding="utf-8"))
        reports = reports_data.get("reports", reports_data) if isinstance(reports_data, Mapping) else reports_data
        if not isinstance(reports, list):
            raise InvalidInput("reports file must contain a list or {'reports': [...]}")
        reconciliation = compare_reports(result, reports, shuffle=args.shuffle_reports,
                                         duplicate=args.duplicate_reports)
        payload["reconciliation"] = reconciliation.to_jsonable()
    _write_json(payload, args.output)
    return 0


def cmd_reconcile(args: argparse.Namespace) -> int:
    data = load_json_file(args.input)
    reports_data = json.loads(Path(args.reports).read_text(encoding="utf-8"))
    reports = reports_data.get("reports", reports_data) if isinstance(reports_data, Mapping) else reports_data
    if not isinstance(reports, list):
        raise InvalidInput("reports file must contain a list or {'reports': [...]}")
    inp = load_exchange_input(data)
    try:
        result = run_exchange(inp)
    except (ScheduleInfeasible, IncompleteInput, InvalidInput) as exc:
        if isinstance(exc, IncompleteInput):
            payload = {"status": "incomplete", "issues": [i.to_dict() for i in exc.issues]}
            code = 4
        elif isinstance(exc, ScheduleInfeasible):
            payload = {"status": "infeasible", "error": str(exc)}
            code = 3
        else:
            payload = {"status": "invalid", "error": str(exc)}
            code = 2
        _write_json(payload, args.output)
        return code
    reconciliation = compare_reports(result, reports, shuffle=args.shuffle_reports,
                                     duplicate=args.duplicate_reports)
    _write_json({"central": result_to_jsonable(result),
                 "reconciliation": reconciliation.to_jsonable()}, args.output)
    return 0 if reconciliation.ok else 5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m annealcensus.replica_exchange",
        description="Optimize replica-exchange attempts and replay/reconcile deterministic rounds.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="print the minimum-cost feasible schedule")
    plan.add_argument("--input", "-i", required=True)
    plan.add_argument("--output", "-o")
    plan.set_defaults(func=cmd_plan)

    check = sub.add_parser("check", help="validate schedule and all probability/quantile inputs")
    check.add_argument("--input", "-i", required=True)
    check.add_argument("--output", "-o")
    check.set_defaults(func=cmd_check)

    run = sub.add_parser("run", help="plan, preflight and run the centralized deterministic replay")
    run.add_argument("--input", "-i", required=True)
    run.add_argument("--output", "-o")
    run.add_argument("--reconcile-reports", help="optional JSON report list to reconcile")
    run.add_argument("--shuffle-reports", action="store_true")
    run.add_argument("--duplicate-reports", type=int, default=0,
                     help="append this many duplicate copies after each report")
    run.set_defaults(func=cmd_run)

    reconcile = sub.add_parser("reconcile", help="reconcile a distributed report file")
    reconcile.add_argument("--input", "-i", required=True)
    reconcile.add_argument("--reports", "-r", required=True)
    reconcile.add_argument("--output", "-o")
    reconcile.add_argument("--shuffle-reports", action="store_true")
    reconcile.add_argument("--duplicate-reports", type=int, default=0)
    reconcile.set_defaults(func=cmd_reconcile)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (InvalidInput, ReportConflict, OSError, json.JSONDecodeError) as exc:
        payload = {"status": "invalid", "error": str(exc)}
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())





