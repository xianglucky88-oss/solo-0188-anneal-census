"""Stationed fixed-temperature batches over caller-defined legal domains.

A station owns one legal *region* for admission and shares one full legal
*domain* for kernel legality.  It admits only initialization and move tasks
whose current state lies in its own region and refuses anything else.  Because
every station runs the same restricted kernel over the same full domain, a
task moved by whichever station owns it follows exactly the centralized
trajectory for that particle's per-identity random condition.

Outputs may leave the region: a local flip or a global legal jump can land in
another station's region.  Such a task is handed back for re-routing and is
picked up by the owner of its new state.  Merging is by stable particle
identity, so batch arrival order never matters.  Consequently, given the same
initial-state quantiles and the same per-particle move conditions, the merged
stationed result equals centralized processing of the same legal domain.
"""
from dataclasses import dataclass

from .domain import Domain, DomainSampler, check_nonempty
from .kernel import legal_step
from .population import Population
from .weights import uniform


@dataclass(frozen=True)
class Task:
    """One initialization or move task bound to a stable particle identity."""

    identity: int
    state: int

    def __post_init__(self):
        if type(self.identity) is not int or self.identity < 0:
            raise ValueError('particle identity must be a nonnegative integer')
        if type(self.state) is not int or self.state < 0:
            raise ValueError('task state must be a nonnegative integer')


@dataclass(frozen=True)
class Batch:
    """Tasks produced by one station in one step."""

    tasks: tuple = ()

    def __post_init__(self):
        tasks = tuple(self.tasks)
        identities = [task.identity for task in tasks]
        if len(set(identities)) != len(identities):
            raise ValueError('stable particle identities must be unique within a batch')
        object.__setattr__(self, 'tasks', tasks)

    def states(self):
        return {task.identity: task.state for task in self.tasks}


def initial_tasks(domain, prior, quantiles):
    """Map initialization quantiles to legal states by relative prior share.

    Exactly one quantile is consumed per task, so the device issues exactly as
    many initialization opportunities as there are particles, however small
    the legal domain's prior mass is.
    """
    check_nonempty(domain)
    sampler = DomainSampler(domain, prior)
    items = sorted(quantiles.items()) if isinstance(quantiles, dict) else sorted(quantiles)
    return tuple(Task(identity, sampler.state_at_quantile(quantile)) for identity, quantile in items)


def _sources(tasks, condition, cache):
    """One persistent random source per stable identity, shared across steps."""
    for task in tasks:
        if task.identity not in cache:
            cache[task.identity] = condition(task.identity)
    return cache


class Station:
    """A station that admits only tasks whose state lies in its own region."""

    def __init__(self, domain, region=None, tasks=()):
        if not isinstance(domain, Domain):
            raise ValueError('a station requires a full legal Domain')
        check_nonempty(domain)
        if region is None:
            region = domain
        if not isinstance(region, Domain):
            raise ValueError('a station region must be a Domain')
        if region.width != domain.width:
            raise ValueError('station region and legal domain have different dimensions')
        if region.empty:
            raise ValueError('a station region may not be empty')
        if any(not domain.contains(state) for state in region.states):
            raise ValueError('station region must be inside the legal domain')
        self._domain = domain
        self._region = region
        self._tasks = self._admit(tasks)

    @property
    def domain(self):
        return self._domain

    @property
    def region(self):
        return self._region

    @property
    def tasks(self):
        return self._tasks

    @property
    def identities(self):
        return tuple(task.identity for task in self._tasks)

    def owns(self, state):
        return self._region.contains(state)

    def _admit(self, tasks):
        admitted = tuple(tasks)
        for task in admitted:
            if not isinstance(task, Task):
                raise ValueError('a station accepts Task objects')
            if not self._region.contains(task.state):
                raise ValueError('task state is outside the station legal region')
        identities = [task.identity for task in admitted]
        if len(set(identities)) != len(identities):
            raise ValueError('stable particle identities must be unique within a station')
        return tuple(sorted(admitted, key=lambda task: task.identity))

    def accept(self, tasks):
        """A new station holding the old tasks plus newly admitted ones."""
        incoming = tuple(tasks)
        existing = {task.identity for task in self._tasks}
        if any(task.identity in existing for task in incoming):
            raise ValueError('stable particle identity already belongs to this station')
        return Station(self._domain, self._region, self._tasks + incoming)

    def step(self, target, temperature, proposal, condition, sources):
        """One fixed-temperature step for every admitted task.

        ``sources`` maps stable identities to their persistent random source.
        Because a particle keeps its source across stations, re-routing never
        changes the per-particle move condition.  Returns a batch of outputs
        and the accepted-move count; outputs may lie outside the region.
        """
        if not callable(condition):
            raise ValueError('per-particle move conditions must be callable')
        _sources(self._tasks, condition, sources)
        output, accepted = [], 0
        for task in self._tasks:
            state, moved = legal_step(target, task.state, temperature, proposal, sources[task.identity], self._domain)
            output.append(Task(task.identity, state))
            accepted += moved
        return Batch(tuple(output)), accepted

    def batch(self):
        return Batch(self._tasks)


def move_tasks(target, domain, tasks, temperature, proposal, sweeps, condition):
    """Centralized move of ``tasks`` with one per-identity random condition.

    The station path (:meth:`Station.step` plus re-routing) performs exactly
    the same per-step work, so given the same conditions its merged result is
    identical to this centralized batch.
    """
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    if not callable(condition):
        raise ValueError('per-particle move conditions must be callable')
    output, accepted = [], 0
    for task in tasks:
        random = condition(task.identity)
        state = task.state
        for _ in range(sweeps):
            state, moved = legal_step(target, state, temperature, proposal, random, domain)
            accepted += moved
        output.append(Task(task.identity, state))
    return Batch(tuple(output)), accepted


def central_batch(target, domain, tasks, temperature, proposal, sweeps, condition):
    """Centralized reference batch over the whole legal domain."""
    if domain is None:
        raise ValueError('centralized processing requires a legal domain')
    ordered = tuple(sorted(tasks, key=lambda task: task.identity))
    return move_tasks(target, domain, ordered, temperature, proposal, sweeps, condition)


def region_domains(domain, count):
    """Split a legal domain into ``count`` disjoint, nonempty station regions."""
    return domain.partition(count)


def stations(domain, count):
    """Fresh stations whose regions partition the full legal domain."""
    return tuple(Station(domain, region) for region in region_domains(domain, count))


def route(tasks, stations):
    """Assign each task to exactly one station, by the owner of its state."""
    buckets = [[] for _ in stations]
    for task in tasks:
        for index, station in enumerate(stations):
            if station.owns(task.state):
                buckets[index].append(task)
                break
        else:
            raise ValueError('task state is outside every station region')
    return tuple(station.accept(bucket) for station, bucket in zip(stations, buckets, strict=True))


def settled(target, domain, tasks, temperature, proposal, sweeps, condition, count):
    """Run stationed moves to completion and merge by stable identity.

    Tasks migrate between stations whenever a step leaves the current region.
    Each particle keeps one persistent per-identity random source for the whole
    sweep, and the centralized path draws from the same source sequence, so the
    merged batch equals :func:`central_batch` exactly.
    """
    if type(sweeps) is not int or sweeps < 0:
        raise ValueError('invalid mutation sweep count')
    if not callable(condition):
        raise ValueError('per-particle move conditions must be callable')
    ordered = tuple(sorted(tasks, key=lambda task: task.identity))
    if not sweeps:
        return Batch(ordered), 0
    pool = tuple(stations(domain, count))
    assigned = route(ordered, pool)
    sources = {}
    accepted = 0
    following = []
    for _ in range(sweeps):
        following = []
        for station in assigned:
            batch, moved = station.step(target, temperature, proposal, condition, sources)
            accepted += moved
            following.extend(batch.tasks)
        assigned = route(following, pool)
    ordered = tuple(sorted(following, key=lambda task: task.identity))
    return Batch(ordered), accepted


def merge(batches):
    """Merge batches by stable particle identity, independent of batch order."""
    entries = {}
    for batch in batches:
        for task in batch.tasks:
            if task.identity in entries and entries[task.identity] != task.state:
                raise ValueError('conflicting states for one stable particle identity')
            entries[task.identity] = task.state
    identities = sorted(entries)
    if not identities:
        raise ValueError('cannot merge empty batches')
    return Population(tuple(entries[identity] for identity in identities),
                      tuple(identities), uniform(len(identities)))


def merge_batches(batches):
    """Merge batches into a batch ordered by stable identity."""
    entries = {}
    for batch in batches:
        for task in batch.tasks:
            if task.identity in entries and entries[task.identity] != task.state:
                raise ValueError('conflicting states for one stable particle identity')
            entries[task.identity] = task.state
    return Batch(tuple(Task(identity, entries[identity]) for identity in sorted(entries)))
