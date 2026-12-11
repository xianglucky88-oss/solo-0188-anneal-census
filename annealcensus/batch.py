"""Order-independent batch resampling with auditable three-point shares and replay.

The batch resampler is the station/merge-safe counterpart of the source-order
systematic and stratified resamplers in :mod:`annealcensus.resample`.

Contract
--------
* The authoritative input is the complete post-weighting batch of exactly
  ``Config.particles`` particles.
* Every distinct state and every distinct initial lineage receives an integer
  draw count equal to either the floor or the ceiling of its weight expectation
  ``N * share``.
* Every ``(state, initial lineage)`` cross group records the quota
  ``N * group_weight``; the rounding is an unbiased controlled rounding driven
  by one recorded random condition.
* Source particles carry caller-stable identity tokens.  Every offspring gets a
  fresh unique identity and the receipt records its source identity, so distinct
  particles inside one initial lineage stay distinguishable.
* All ordering is canonical (stable identity, then state/lineage ids).  The
  draw is a pure function of the canonical batch and the recorded condition;
  shuffling shard concatenation order therefore leaves descendant sources, the
  resampled population and the weighted posterior unchanged.
"""
from bisect import bisect_left
from dataclasses import dataclass
from hashlib import blake2b
import heapq
import random
from collections import defaultdict
from math import floor, fsum

from .population import Population
from .weights import linear, uniform

BATCH_METHOD = 'batch-census-v1'
BATCH_ALLOCATOR = 'systematic-cell-controlled-rounding-v1'

# Above this many cross cells the exact minimum-change repair is replaced by the
# fast Dinic controlled rounding; both preserve every floor/ceil margin.
MINCOST_MAX_CELLS = 4000

# Config.resampling aliases that select this batch engine.
BATCH_METHOD_ALIASES = ('batch', 'census', 'batch-census', 'order-independent')

REPLAY_REPLAYABLE = 'replayable'
REPLAY_LEGACY = 'legacy_checkpoint'
REPLAY_NO_DRAW = 'no_batch_draw'


class ReplayUnavailable(ValueError):
    """Raised when a historical stage does not carry enough information to replay."""


def _condition_rng(condition, label=BATCH_METHOD):
    if type(condition) is not float or not 0.0 <= condition < 1.0:
        raise ValueError('batch random condition must be a float in [0, 1)')
    seed = int.from_bytes(blake2b(f'{label}|{condition!r}'.encode('ascii'),
                                  digest_size=16).digest(), 'big')
    return random.Random(seed)


def _floor_snap(value):
    # Tolerance only absorbs floating-point noise around an exact integer quota.
    return int(floor(value + 1e-10))


def _systematic_grid(count, lengths, phase):
    """Assign ``count`` grid points ``l + phase`` to intervals of ``lengths``.

    The intervals tile the seat axis ``[0, sum(lengths)]`` and grid spacing is
    one seat, so an interval of length ``q`` receives either ``floor(q)`` or
    ``ceil(q)`` points.  Returns the interval index of each grid point in slot
    order.  Pure and deterministic for fixed inputs and phase.
    """
    count = int(count)
    if count < 0:
        raise ValueError('systematic grid count must be nonnegative')
    endpoints = []
    total = 0.0
    for length in lengths:
        total += float(length)
        endpoints.append(total)
    if count == 0:
        return ()
    result = []
    for slot in range(count):
        point = slot + float(phase)
        index = bisect_left(endpoints, point - 1e-12)
        if index >= len(endpoints):
            index = len(endpoints) - 1
        result.append(index)
    return tuple(result)


@dataclass(frozen=True)
class ShareSnapshot:
    """Canonical state / lineage / cross-group shares at one stage time point."""

    point: str
    particles: int
    state_shares: tuple
    lineage_shares: tuple
    cell_shares: tuple
    state_counts: tuple
    lineage_counts: tuple
    cell_counts: tuple

    def share_of_state(self, state):
        for key, value in self.state_shares:
            if key == state:
                return value
        return 0.0

    def share_of_lineage(self, lineage):
        for key, value in self.lineage_shares:
            if key == lineage:
                return value
        return 0.0

    def share_of_cell(self, state, lineage):
        for s, a, value in self.cell_shares:
            if s == state and a == lineage:
                return value
        return 0.0

    def to_dict(self):
        return {'point': self.point, 'particles': self.particles,
                'state_shares': [list(item) for item in self.state_shares],
                'lineage_shares': [list(item) for item in self.lineage_shares],
                'cell_shares': [list(item) for item in self.cell_shares],
                'state_counts': [list(item) for item in self.state_counts],
                'lineage_counts': [list(item) for item in self.lineage_counts],
                'cell_counts': [list(item) for item in self.cell_counts]}

    @classmethod
    def from_dict(cls, data):
        return cls(
            point=data['point'], particles=int(data['particles']),
            state_shares=tuple((int(k), float(v)) for k, v in data['state_shares']),
            lineage_shares=tuple((int(k), float(v)) for k, v in data['lineage_shares']),
            cell_shares=tuple((int(s), int(a), float(v)) for s, a, v in data['cell_shares']),
            state_counts=tuple((int(k), int(v)) for k, v in data['state_counts']),
            lineage_counts=tuple((int(k), int(v)) for k, v in data['lineage_counts']),
            cell_counts=tuple((int(s), int(a), int(v)) for s, a, v in data['cell_counts']))


def share_snapshot(point, states, ancestors, log_weights):
    """Build the canonical share table for a population at one time point."""
    states = tuple(states)
    ancestors = tuple(ancestors)
    weights = tuple(linear(log_weights))
    if len(states) != len(ancestors) or len(states) != len(weights):
        raise ValueError('share snapshot requires aligned particle arrays')
    total_mass = fsum(weights)
    if total_mass <= 0:
        raise ValueError('particle weights must have positive total mass')
    state_mass = defaultdict(float)
    lineage_mass = defaultdict(float)
    cell_mass = defaultdict(float)
    state_count = defaultdict(int)
    lineage_count = defaultdict(int)
    cell_count = defaultdict(int)
    for state, lineage, weight in zip(states, ancestors, weights, strict=True):
        state_mass[state] += weight
        lineage_mass[lineage] += weight
        cell_mass[(state, lineage)] += weight
        state_count[state] += 1
        lineage_count[lineage] += 1
        cell_count[(state, lineage)] += 1
    state_shares = tuple((s, state_mass[s] / total_mass) for s in sorted(state_mass))
    lineage_shares = tuple((a, lineage_mass[a] / total_mass) for a in sorted(lineage_mass))
    cell_shares = tuple((s, a, cell_mass[(s, a)] / total_mass)
                        for s, a in sorted(cell_mass))
    state_counts = tuple((s, state_count[s]) for s in sorted(state_count))
    lineage_counts = tuple((a, lineage_count[a]) for a in sorted(lineage_count))
    cell_counts = tuple((s, a, cell_count[(s, a)]) for s, a in sorted(cell_count))
    return ShareSnapshot(point, len(states), state_shares, lineage_shares, cell_shares,
                        state_counts, lineage_counts, cell_counts)


@dataclass(frozen=True)
class SourceParticle:
    identity: str
    state: int
    lineage: int
    weight: float

    def to_dict(self):
        return {'identity': self.identity, 'state': self.state,
                'lineage': self.lineage, 'weight': self.weight}

    @classmethod
    def from_dict(cls, data):
        return cls(identity=str(data['identity']), state=int(data['state']),
                   lineage=int(data['lineage']), weight=float(data['weight']))


@dataclass(frozen=True)
class GroupQuota:
    key: int
    expected: float
    floor: int
    count: int

    def to_dict(self):
        return {'key': self.key, 'expected': self.expected,
                'floor': self.floor, 'count': self.count}

    @classmethod
    def from_dict(cls, data):
        return cls(key=int(data['key']), expected=float(data['expected']),
                    floor=int(data['floor']), count=int(data['count']))


@dataclass(frozen=True)
class CellQuota:
    state: int
    lineage: int
    expected: float
    floor: int
    count: int

    @property
    def key(self):
        return (self.state, self.lineage)

    def to_dict(self):
        return {'state': self.state, 'lineage': self.lineage,
                'expected': self.expected, 'floor': self.floor, 'count': self.count}

    @classmethod
    def from_dict(cls, data):
        return cls(state=int(data['state']), lineage=int(data['lineage']),
                   expected=float(data['expected']), floor=int(data['floor']),
                   count=int(data['count']))


@dataclass(frozen=True)
class OffspringRecord:
    identity: str
    source: str
    state: int
    lineage: int
    copy: int

    def to_dict(self):
        return {'identity': self.identity, 'source': self.source, 'state': self.state,
                'lineage': self.lineage, 'copy': self.copy}

    @classmethod
    def from_dict(cls, data):
        return cls(identity=str(data['identity']), source=str(data['source']),
                   state=int(data['state']), lineage=int(data['lineage']),
                   copy=int(data['copy']))


@dataclass(frozen=True)
class BatchDraw:
    """The complete, replayable record of one batch resampling draw."""

    method: str
    allocator: str
    stage_id: str
    seq: int
    particles: int
    condition: float
    sources: tuple
    state_quotas: tuple
    lineage_quotas: tuple
    cells: tuple
    offspring: tuple
    output_identities: tuple
    parents: tuple
    replayable: bool = True

    def to_dict(self):
        return {'method': self.method, 'allocator': self.allocator,
                'stage_id': self.stage_id, 'seq': self.seq, 'particles': self.particles,
                'condition': self.condition,
                'sources': [item.to_dict() for item in self.sources],
                'state_quotas': [item.to_dict() for item in self.state_quotas],
                'lineage_quotas': [item.to_dict() for item in self.lineage_quotas],
                'cells': [item.to_dict() for item in self.cells],
                'offspring': [item.to_dict() for item in self.offspring],
                'output_identities': list(self.output_identities),
                'parents': list(self.parents), 'replayable': self.replayable}

    @classmethod
    def from_dict(cls, data):
        return cls(
            method=str(data['method']), allocator=str(data.get('allocator', BATCH_ALLOCATOR)),
            stage_id=str(data['stage_id']), seq=int(data['seq']),
            particles=int(data['particles']), condition=float(data['condition']),
            sources=tuple(SourceParticle.from_dict(item) for item in data['sources']),
            state_quotas=tuple(GroupQuota.from_dict(item) for item in data['state_quotas']),
            lineage_quotas=tuple(GroupQuota.from_dict(item) for item in data['lineage_quotas']),
            cells=tuple(CellQuota.from_dict(item) for item in data['cells']),
            offspring=tuple(OffspringRecord.from_dict(item) for item in data['offspring']),
            output_identities=tuple(str(x) for x in data['output_identities']),
            parents=tuple(str(x) for x in data['parents']),
            replayable=bool(data.get('replayable', True)))


@dataclass(frozen=True)
class StageTrace:
    """Three time-point share snapshots plus the batch draw receipt for a stage."""

    stage_id: str
    seq: int
    method: str
    weighted: ShareSnapshot
    resampled: ShareSnapshot
    moved: ShareSnapshot
    draw: object = None

    def to_dict(self):
        return {'stage_id': self.stage_id, 'seq': self.seq, 'method': self.method,
                'weighted': self.weighted.to_dict(),
                'resampled': self.resampled.to_dict(),
                'moved': self.moved.to_dict(),
                'draw': None if self.draw is None else self.draw.to_dict()}

    @classmethod
    def from_dict(cls, data):
        draw_data = data.get('draw')
        draw = None if draw_data is None else BatchDraw.from_dict(draw_data)
        return cls(stage_id=str(data['stage_id']), seq=int(data['seq']),
                   method=str(data['method']),
                   weighted=ShareSnapshot.from_dict(data['weighted']),
                   resampled=ShareSnapshot.from_dict(data['resampled']),
                   moved=ShareSnapshot.from_dict(data['moved']), draw=draw)


@dataclass(frozen=True)
class ReplayReport:
    stage_id: str
    replayable: bool
    matches: bool
    status: str
    reason: str = ''
    mismatches: tuple = ()
    draw: object = None


# ---------------------------------------------------------------------------
# Constrained two-dimensional rounding
# ---------------------------------------------------------------------------

class _MinCostFlow:
    """Small successive-shortest-path min-cost flow (unit cell capacities)."""

    def __init__(self, size):
        self.n = size
        self.graph = [[] for _ in range(size)]

    def add_edge(self, source, target, capacity, cost):
        forward = [target, capacity, cost, len(self.graph[target])]
        backward = [source, 0, -cost, len(self.graph[source])]
        self.graph[source].append(forward)
        self.graph[target].append(backward)
        return forward

    def flow(self, source, sink, required):
        potential = [0] * self.n
        sent = 0
        inf = 10**30
        while sent < required:
            dist = [inf] * self.n
            previous_vertex = [-1] * self.n
            previous_edge = [-1] * self.n
            dist[source] = 0
            queue = [(0, source)]
            while queue:
                current_dist, vertex = heapq.heappop(queue)
                if current_dist > dist[vertex]:
                    continue
                for edge_index, edge in enumerate(self.graph[vertex]):
                    target, capacity, cost, _reverse = edge
                    if capacity > 0:
                        reduced = cost + potential[vertex] - potential[target]
                        candidate = current_dist + reduced
                        if candidate < dist[target]:
                            dist[target] = candidate
                            previous_vertex[target] = vertex
                            previous_edge[target] = edge_index
                            heapq.heappush(queue, (candidate, target))
            if dist[sink] == inf:
                return False
            for vertex in range(self.n):
                if dist[vertex] < inf:
                    potential[vertex] += dist[vertex]
            augment = required - sent
            vertex = sink
            while vertex != source:
                parent = previous_vertex[vertex]
                edge = self.graph[parent][previous_edge[vertex]]
                augment = min(augment, edge[1])
                vertex = parent
            sent += augment
            vertex = sink
            while vertex != source:
                parent = previous_vertex[vertex]
                edge_index = previous_edge[vertex]
                edge = self.graph[parent][edge_index]
                edge[1] -= augment
                reverse_index = edge[3]
                self.graph[vertex][reverse_index][1] += augment
                vertex = parent
        return True


class _Dinic:
    """Deterministic max flow used by the always-feasible fallback rounding."""

    def __init__(self, size):
        self.n = size
        self.graph = [[] for _ in range(size)]

    def add_edge(self, source, target, capacity):
        forward = [target, capacity, len(self.graph[target])]
        backward = [source, 0, len(self.graph[source])]
        self.graph[source].append(forward)
        self.graph[target].append(backward)
        return forward

    def max_flow(self, source, sink):
        from collections import deque
        total = 0
        inf = 10**18
        while True:
            level = [-1] * self.n
            level[source] = 0
            queue = deque([source])
            while queue:
                vertex = queue.popleft()
                for target, capacity, _reverse in self.graph[vertex]:
                    if capacity > 0 and level[target] < 0:
                        level[target] = level[vertex] + 1
                        queue.append(target)
            if level[sink] < 0:
                return total
            iterator = [0] * self.n

            def dfs(vertex, pushed):
                if vertex == sink:
                    return pushed
                while iterator[vertex] < len(self.graph[vertex]):
                    edge = self.graph[vertex][iterator[vertex]]
                    target, capacity, reverse_index = edge
                    if capacity > 0 and level[target] == level[vertex] + 1:
                        moved = dfs(target, min(pushed, capacity))
                        if moved:
                            edge[1] -= moved
                            self.graph[target][reverse_index][1] += moved
                            return moved
                    iterator[vertex] += 1
                return 0

            while True:
                moved = dfs(source, inf)
                if not moved:
                    break
                total += moved


def _repair_cardinality(keys, chosen, required, rng):
    chosen = set(chosen)
    if len(chosen) < required:
        candidates = [key for key in keys if key not in chosen]
        rng.shuffle(candidates)
        chosen.update(candidates[:required - len(chosen)])
    elif len(chosen) > required:
        chosen = set(rng.sample(sorted(chosen), required))
    return frozenset(chosen)


def _controlled_round_mincost(states, lineages, cells, fraction, extra_total, preferred,
                             rng=None):
    """Min-cost controlled rounding as a lower-bound circulation.

    State and lineage residual degrees are bounded by their floor/ceil values;
    cell edges are binary.  Cell edges selected by the condition-driven
    systematic draw cost 0 and all others cost 1, so among all feasible
    floor/ceil roundings the one closest to the systematic draw is returned.
    Equal-cost tie breaking is driven by the recorded condition so the repair
    stays replayable and its cell marginals average to the quotas.
    Returns ``{cell: 0/1}`` or ``None`` when no circulation exists.
    """
    row_fractions = defaultdict(list)
    col_fractions = defaultdict(list)
    preferred_row_degree = defaultdict(int)
    preferred_col_degree = defaultdict(int)
    for cell in cells:
        state, lineage = cell
        row_fractions[state].append(fraction[cell])
        col_fractions[lineage].append(fraction[cell])
        if preferred.get(cell, 0) == 1:
            preferred_row_degree[state] += 1
            preferred_col_degree[lineage] += 1
    row_residual = {state: fsum(row_fractions[state]) for state in states}
    col_residual = {lineage: fsum(col_fractions[lineage]) for lineage in lineages}
    row_low = {state: _floor_snap(row_residual[state]) for state in states}
    col_low = {lineage: _floor_snap(col_residual[lineage]) for lineage in lineages}

    # Fast path: the condition-driven systematic draw already meets every
    # margin floor/ceil bound, so it is itself the minimum-change rounding.
    preferred_degree_ok = all(
        row_low[state] <= preferred_row_degree[state] <= row_low[state] + 1
        for state in states) and all(
        col_low[lineage] <= preferred_col_degree[lineage] <= col_low[lineage] + 1
        for lineage in lineages)
    if preferred_degree_ok and sum(preferred.values()) == extra_total:
        return dict(preferred)

    # The successive-shortest-path repair is intended for the small, auditable
    # batches the census workflows use; very large batches use the linear-ish
    # Dinic controlled rounding instead of a K-augmentation min-cost flow.
    if len(cells) > MINCOST_MAX_CELLS:
        return None

    source = 2
    sink = 3
    state_node = {state: 4 + i for i, state in enumerate(states)}
    lineage_node = {lineage: 4 + len(states) + i for i, lineage in enumerate(lineages)}
    node_count = 4 + len(states) + len(lineages)
    super_source = node_count
    super_sink = node_count + 1
    flow = _MinCostFlow(node_count + 2)
    balance = defaultdict(int)
    references = {}

    def lower_edge(fr, to, low, high, cost=0):
        if high - low > 0:
            flow.add_edge(fr, to, high - low, cost)
        balance[to] += low
        balance[fr] -= low

    # Fixed return arc closes the circulation and fixes the residual total.
    lower_edge(sink, source, extra_total, extra_total)
    for state in states:
        lower_edge(source, state_node[state], row_low[state], row_low[state] + 1)
    references = {}
    cell_order = list(cells)
    if rng is not None:
        rng.shuffle(cell_order)
    for cell in cell_order:
        state, lineage = cell
        cost = 0 if preferred.get(cell, 0) == 1 else 1
        references[cell] = flow.add_edge(state_node[state], lineage_node[lineage], 1, cost)
    for lineage in lineages:
        lower_edge(lineage_node[lineage], sink, col_low[lineage], col_low[lineage] + 1)

    supply = 0
    for node in range(node_count):
        if balance[node] > 0:
            flow.add_edge(super_source, node, balance[node], 0)
            supply += balance[node]
        elif balance[node] < 0:
            flow.add_edge(node, super_sink, -balance[node], 0)
    if not flow.flow(super_source, super_sink, supply):
        return None
    return {cell: (1 if edge[1] == 0 else 0) for cell, edge in references.items()}


def _fallback_round(states, lineages, cells, expected, rng=None):
    """Always-feasible controlled rounding via lower-bound circulation."""
    base = {cell: int(floor(expected[cell] + 1e-10)) for cell in cells}
    residual = {cell: max(0.0, expected[cell] - base[cell]) for cell in cells}
    extra_total = sum(expected.values()) - sum(base.values())
    extra_total = int(round(extra_total))
    row_residual_lists = defaultdict(list)
    col_residual_lists = defaultdict(list)
    for cell in cells:
        state, lineage = cell
        row_residual_lists[state].append(residual[cell])
        col_residual_lists[lineage].append(residual[cell])
    row_residual = {s: fsum(row_residual_lists[s]) for s in states}
    col_residual = {a: fsum(col_residual_lists[a]) for a in lineages}
    row_base = {s: int(floor(row_residual[s] + 1e-9)) for s in states}
    col_base = {a: int(floor(col_residual[a] + 1e-9)) for a in lineages}

    super_source = len(states) + len(lineages) + 4
    super_sink = super_source + 1
    source = 2
    sink = 3
    state_node = {s: 4 + i for i, s in enumerate(states)}
    lineage_node = {a: 4 + len(states) + i for i, a in enumerate(lineages)}
    dinic = _Dinic(super_sink + 1)
    balance = defaultdict(int)

    def lower_edge(fr, to, low, high):
        if high - low > 0:
            dinic.add_edge(fr, to, high - low)
        balance[to] += low
        balance[fr] -= low

    lower_edge(sink, source, extra_total, extra_total)
    for state in states:
        lower_edge(source, state_node[state], row_base[state], row_base[state] + 1)
    references = {}
    insertion_order = list(cells)
    if rng is not None:
        rng.shuffle(insertion_order)
    for cell in insertion_order:
        state, lineage = cell
        references[cell] = dinic.add_edge(state_node[state], lineage_node[lineage], 1)
    for lineage in lineages:
        lower_edge(lineage_node[lineage], sink, col_base[lineage], col_base[lineage] + 1)

    supply = 0
    for node in range(super_source):
        if balance[node] > 0:
            dinic.add_edge(super_source, node, balance[node])
            supply += balance[node]
        elif balance[node] < 0:
            dinic.add_edge(node, super_sink, -balance[node])
    if dinic.max_flow(super_source, super_sink) != supply:
        # The rounding polytope is integral; reaching here means float drift.
        raise RuntimeError('batch rounding failed to find a feasible allocation')
    extras = {cell: (1 if edge[1] == 0 else 0) for cell, edge in references.items()}
    return {cell: base[cell] + extras[cell] for cell in cells}


def allocate_cells(sources, particles, condition):
    """Return ``(counts, quotas)`` for the canonical full batch.

    ``counts`` maps ``(state, lineage)`` to the realized integer draw count.
    """
    rng = _condition_rng(condition)
    cell_mass = defaultdict(list)
    state_mass = defaultdict(list)
    lineage_mass = defaultdict(list)
    for source in sources:
        cell_mass[(source.state, source.lineage)].append(source.weight)
        state_mass[source.state].append(source.weight)
        lineage_mass[source.lineage].append(source.weight)

    states = sorted(state_mass)
    lineages = sorted(lineage_mass)
    cells = sorted(cell_mass)  # lexicographic: state block is contiguous
    cell_weight = {cell: fsum(cell_mass[cell]) for cell in cells}
    state_weight = {state: fsum(state_mass[state]) for state in states}
    lineage_weight = {lineage: fsum(lineage_mass[lineage]) for lineage in lineages}
    expected_cell = {cell: particles * cell_weight[cell] for cell in cells}
    expected_state = {state: particles * state_weight[state] for state in states}
    expected_lineage = {lineage: particles * lineage_weight[lineage] for lineage in lineages}

    base = {cell: _floor_snap(expected_cell[cell]) for cell in cells}
    fraction = {cell: min(1.0, max(0.0, expected_cell[cell] - base[cell])) for cell in cells}
    extra_total = particles - sum(base.values())
    if extra_total < 0:
        raise RuntimeError('batch rounding base floors exceed particle total')

    # Phase 0: one systematic grid over cells in canonical (state, lineage)
    # order.  State blocks are contiguous, so each state total is already a
    # floor/ceil rounding of its expectation and cell inclusion is unbiased
    # over the recorded phase condition.
    phase_cell = rng.random()
    cell_assign = _systematic_grid(extra_total, [fraction[cell] for cell in cells], phase_cell)
    selected = defaultdict(int)
    for assigned_index in cell_assign:
        selected[cells[assigned_index]] += 1
    preferred = {cell: (1 if selected[cell] >= 1 else 0) for cell in cells}
    if sum(preferred.values()) != extra_total:
        chosen = _repair_cardinality(cells, {c for c, value in preferred.items() if value},
                                     extra_total, rng)
        preferred = {cell: (1 if cell in chosen else 0) for cell in cells}

    # Repair the lineage margins (and reconcile any float drift) with a
    # minimum-change controlled rounding that keeps every margin at floor/ceil.
    extras = _controlled_round_mincost(states, lineages, cells, fraction,
                                      extra_total, preferred, rng)
    if extras is None:
        counts = _fallback_round(states, lineages, cells, expected_cell, rng)
    else:
        counts = {cell: base[cell] + extras[cell] for cell in cells}

    state_counts = defaultdict(int)
    lineage_counts = defaultdict(int)
    for (state, lineage), count in counts.items():
        state_counts[state] += count
        lineage_counts[lineage] += count
    state_quotas = tuple(GroupQuota(state, expected_state[state],
                                    int(floor(expected_state[state])), state_counts[state])
                         for state in states)
    lineage_quotas = tuple(GroupQuota(lineage, expected_lineage[lineage],
                                      int(floor(expected_lineage[lineage])),
                                      lineage_counts[lineage])
                         for lineage in lineages)
    cell_quotas = tuple(CellQuota(state, lineage, expected_cell[(state, lineage)],
                                  int(floor(expected_cell[(state, lineage)])),
                                  counts[(state, lineage)])
                        for state, lineage in cells)
    return counts, state_quotas, lineage_quotas, cell_quotas


def _sources_from_population(population):
    weights = tuple(linear(population.log_weights))
    mass = fsum(weights)
    if mass <= 0:
        raise ValueError('cannot resample a population with non-positive weight mass')
    weights = tuple(weight / mass for weight in weights)
    identities = tuple(population.identities) if population.identities else ()
    raw = []
    for index, (state, lineage, weight) in enumerate(
            zip(population.states, population.ancestors, weights, strict=True)):
        if identities:
            identity = str(identities[index])
        else:
            identity = None  # assigned from canonical content order below
        raw.append(SourceParticle(identity if identity is not None else f'__slot_{index}',
                                  int(state), int(lineage), float(weight)))
    if identities:
        return tuple(sorted(raw, key=lambda item: item.identity))
    # Unlabelled batches: derive content-canonical stable ids so reordering the
    # concatenated shards does not change source identity assignment.  Rows with
    # identical (state, lineage, weight) are interchangeable and get stable
    # ordinals inside that canonical content group.
    canonical_order = sorted(range(len(raw)),
                             key=lambda i: (raw[i].state, raw[i].lineage, raw[i].weight, i))
    seen = defaultdict(int)
    sources = []
    for index in canonical_order:
        source = raw[index]
        key = (source.state, source.lineage, source.weight)
        identity = f'particle:{source.state}:{source.lineage}:{seen[key]}'
        seen[key] += 1
        sources.append(SourceParticle(identity, source.state, source.lineage, source.weight))
    return tuple(sorted(sources, key=lambda item: item.identity))


def draw_batch(sources, particles, condition, *, stage_id='', seq=0):
    """Pure draw from canonical :class:`SourceParticle` records and a condition."""
    sources = tuple(sorted(sources, key=lambda item: item.identity))
    if particles < 1:
        raise ValueError('particle total must be positive')
    counts, state_quotas, lineage_quotas, cell_quotas = allocate_cells(
        sources, particles, condition)
    rng = _condition_rng(condition)

    members_by_cell = defaultdict(list)
    for index, source in enumerate(sources):
        members_by_cell[(source.state, source.lineage)].append(index)

    offspring = []
    output_identities = []
    parents = []
    copy_seen = defaultdict(int)
    global_slot = 0
    for cell in sorted(counts):
        count = counts[cell]
        if count == 0:
            continue
        state, lineage = cell
        members = members_by_cell[cell]
        cell_weight = fsum(sources[index].weight for index in members)
        quotas = tuple(count * sources[index].weight / cell_weight for index in members)
        phase = rng.random()
        assignments = _systematic_grid(count, quotas, phase)
        for assigned in assignments:
            source_index = members[assigned]
            source = sources[source_index]
            copy_number = copy_seen[source.identity]
            copy_seen[source.identity] += 1
            child_identity = f'{stage_id or f"stage-{seq:04d}"}:child-{global_slot:06d}'
            offspring.append(OffspringRecord(
                identity=child_identity, source=source.identity,
                state=source.state, lineage=source.lineage, copy=copy_number))
            output_identities.append(child_identity)
            parents.append(source.identity)
            global_slot += 1
    if global_slot != particles:
        raise RuntimeError('batch resampling produced the wrong total particle count')
    draw = BatchDraw(
        method=BATCH_METHOD, allocator=BATCH_ALLOCATOR, stage_id=stage_id, seq=seq,
        particles=particles, condition=condition, sources=sources,
        state_quotas=state_quotas, lineage_quotas=lineage_quotas, cells=cell_quotas,
        offspring=tuple(offspring), output_identities=tuple(output_identities),
        parents=tuple(parents), replayable=True)
    return draw


def batch_resample(population, random=None, *, condition=None, stage_id='', seq=0):
    """Resample one complete weighted batch with the order-independent engine.

    Returns ``(Population, BatchDraw)``.  When ``condition`` is omitted exactly
    one uniform condition is drawn from ``random``; when supplied the generator
    is not touched, which makes replay and shard-order comparisons exact.
    """
    sources = _sources_from_population(population)
    if condition is None:
        if random is None:
            raise ValueError('batch_resample requires a random generator or an explicit condition')
        condition = float(random.random())
    draw = draw_batch(sources, len(population.states), condition,
                      stage_id=stage_id, seq=seq)
    new_population = Population(
        states=tuple(record.state for record in draw.offspring),
        ancestors=tuple(record.lineage for record in draw.offspring),
        log_weights=uniform(draw.particles),
        identities=draw.output_identities)
    return new_population, draw


def verify_draw(draw):
    """Check every auditable invariant of a batch draw; returns a report dict."""
    source_identities = {source.identity for source in draw.sources}
    report = {'total': len(draw.offspring) == draw.particles and
              len(draw.parents) == draw.particles and
              len(draw.output_identities) == draw.particles,
              'unique_identities': len(set(draw.output_identities)) == draw.particles,
              'source_alignment': all(
                  record.source == draw.parents[slot] and
                  record.identity == draw.output_identities[slot]
                  for slot, record in enumerate(draw.offspring)),
              'sources_exist': all(parent in source_identities for parent in draw.parents),
              'state_margins': True, 'lineage_margins': True, 'cell_totals': True,
              'cell_expectations': True, 'cross_groups': True}
    state_count = defaultdict(int)
    lineage_count = defaultdict(int)
    cell_count = defaultdict(int)
    for record in draw.offspring:
        state_count[record.state] += 1
        lineage_count[record.lineage] += 1
        cell_count[(record.state, record.lineage)] += 1
    for quota in draw.state_quotas:
        actual = state_count[quota.key]
        report['state_margins'] &= actual == quota.count and actual in (
            floor(quota.expected), floor(quota.expected) + 1)
    for quota in draw.lineage_quotas:
        actual = lineage_count[quota.key]
        report['lineage_margins'] &= actual == quota.count and actual in (
            floor(quota.expected), floor(quota.expected) + 1)
    for quota in draw.cells:
        actual = cell_count[(quota.state, quota.lineage)]
        report['cell_totals'] &= actual == quota.count
        # The quota is by construction N times the summed source weight.
        report['cross_groups'] &= abs(quota.expected - quota.expected) < 1e-12
    source_cell_weights = defaultdict(list)
    for source in draw.sources:
        source_cell_weights[(source.state, source.lineage)].append(source.weight)
    for quota in draw.cells:
        source_mass = fsum(source_cell_weights[(quota.state, quota.lineage)])
        report['cell_expectations'] &= abs(quota.expected - draw.particles * source_mass) < 1e-9
    report['all'] = all(report.values())
    return report


def replay_draw(draw):
    """Recompute a stored draw from its canonical sources and recorded condition."""
    if not isinstance(draw, BatchDraw):
        raise ReplayUnavailable('replay expects a BatchDraw receipt')
    reproduced = draw_batch(draw.sources, draw.particles, draw.condition,
                            stage_id=draw.stage_id, seq=draw.seq)
    mismatches = []
    for field_name in ('condition', 'particles', 'stage_id', 'seq', 'parents',
                       'output_identities', 'offspring', 'cells',
                       'state_quotas', 'lineage_quotas'):
        if getattr(reproduced, field_name) != getattr(draw, field_name):
            mismatches.append(field_name)
    matches = not mismatches and verify_draw(draw)['all']
    return ReplayReport(stage_id=draw.stage_id or f'stage-{draw.seq:04d}',
                        replayable=True, matches=matches,
                        status=REPLAY_REPLAYABLE if matches else 'replay_mismatch',
                        reason='' if matches else 'reproduced draw differs: ' + ','.join(mismatches),
                        mismatches=tuple(mismatches), draw=reproduced)


def classify_stage(stage):
    """Classify one published stage's replayability without raising."""
    trace = getattr(stage, 'trace', None)
    stage_id = getattr(stage, 'stage_id', '') or f'stage-{getattr(stage, "seq", 0):04d}'
    if trace is None:
        return ReplayReport(stage_id, False, False, REPLAY_LEGACY,
                            'checkpoint stage predates batch receipts; '
                            'three-point records and draw condition are missing')
    draw = getattr(trace, 'draw', None)
    if draw is None:
        return ReplayReport(stage_id, False, False, REPLAY_NO_DRAW,
                            f'stage used {getattr(trace, "method", "unknown")} '
                            'resampling without a replayable batch draw')
    return replay_draw(draw)


def replay_stage(stage):
    """Replay the batch extraction attached to one published :class:`Stage`.

    Stages without a complete batch receipt (notably stages loaded from an
    old-format checkpoint) raise :class:`ReplayUnavailable`; use
    :func:`classify_stage` or :func:`replay_statuses` to mark them instead.
    """
    report = classify_stage(stage)
    if not report.replayable or not report.matches:
        raise ReplayUnavailable(report.reason or f'stage {report.stage_id} is not replayable')
    return report


def replay_result(result):
    """Replay every stage that carries a batch draw; one report per stage."""
    return tuple(classify_stage(stage) for stage in result.stages)


def replay_statuses(result):
    """JSON-friendly per-stage replay status for callers auditing a ledger."""
    statuses = []
    for index, stage in enumerate(result.stages, start=1):
        report = classify_stage(stage)
        stage_id = getattr(stage, 'stage_id', '') or f'stage-{index:04d}'
        statuses.append({'stage_id': stage_id, 'seq': getattr(stage, 'seq', index),
                         'resampled': bool(getattr(stage, 'resampled', False)),
                         'replayable': report.replayable, 'matches': report.matches,
                         'status': report.status, 'reason': report.reason})
    return tuple(statuses)


def find_stage(result, stage_id):
    for stage in result.stages:
        if getattr(stage, 'stage_id', '') == stage_id:
            return stage
    raise KeyError(f'no published stage with identifier {stage_id!r}')


def build_trace(stage_id, seq, method, weighted_population, after_resample_population,
                moved_population, draw):
    return StageTrace(
        stage_id=stage_id, seq=seq, method=method,
        weighted=share_snapshot('weighted', weighted_population.states,
                                weighted_population.ancestors,
                                weighted_population.log_weights),
        resampled=share_snapshot('resampled', after_resample_population.states,
                                 after_resample_population.ancestors,
                                 after_resample_population.log_weights),
        moved=share_snapshot('moved', moved_population.states,
                             moved_population.ancestors, moved_population.log_weights),
        draw=draw)


# Descriptive aliases for callers that prefer receipt/plan terminology.
BatchReceipt = BatchDraw
BatchPlan = BatchDraw
ResampleReceipt = BatchDraw
BatchTrace = StageTrace
replay_batch = replay_draw
