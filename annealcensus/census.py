"""Batch natural-scale evidence estimation with simultaneous confidence.

An eligible trial is an unbiased natural-scale estimate of its request's
evidence: it starts from the normalized prior reference at temperature zero,
follows a temperature table that ends at the target temperature one, and
reports ``exp`` of the summed stage evidence increments.  Each worker may be
given its own temperature table; the table must be fixed before the particles
used by that estimate are drawn, and a `TrialPlan` does exactly that by
freezing the table, the estimator identity and the complete proposal cost
before dispatch.

The caller declares finite lower and upper bounds on every potential energy
over the finite support, so the evidence lies in ``[exp(lower), exp(upper)]``
and every trial estimate does too.  Empirical-Bernstein bounds for a bounded
sample therefore give distribution-free intervals, and a union bound over all
requests and every possible number of eligible trials makes all published
intervals cover their true evidence values simultaneously with probability at
least ``confidence``: with ``R`` requests, the interval after ``n`` eligible
trials spends ``alpha_n = delta / (R * n * (n + 1))`` with ``delta = 1 -
confidence``, and summing over ``n >= 1`` and all requests spends ``delta``.
The bound is applied to each request's pooled trials, so trials from different
worker tables remain valid; between-table variation only widens the sample
variance.  Before any trial completes, the deterministic enclosure is
published.

A request's eligible trials are the longest dispatch-order prefix of complete
reports, so out-of-order delivery and repeated delivery cannot change an
estimate, an interval or a stopping decision for the same set of completed
trials.  When the whole-batch allowance is exhausted before the required
half-widths are met, the last published snapshot keeps its intervals and
reports the reserved and actually spent proposal counts.
"""
from dataclasses import dataclass, field
from hashlib import sha256
from math import exp, fsum, isfinite, log, sqrt

from .bits import states
from .config import Config
from .initial import initialize
from .ledger import Result
from .randomness import stream
from .stage import advance as _advance_stage

_DEFAULT_SEED = 0


class AllowanceError(ValueError):
    """The whole-batch proposal allowance cannot cover a requested trial."""


class CensusError(ValueError):
    """A trial or a report violates the frozen batch contract."""


def _finite(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def _whole(value, name, least=1):
    if type(value) is not int or value < least:
        raise ValueError(f'{name} must be an integer of at least {least}')
    return value


def _table(table):
    if isinstance(table, (str, bytes)) or not hasattr(table, '__iter__'):
        raise ValueError('temperature table must be an increasing sequence ending at one')
    values = tuple(_finite(value, 'temperature') for value in table)
    if not values or values[-1] != 1.0:
        raise ValueError('temperature table must end at the target temperature one')
    if any(not 0.0 < value <= 1.0 for value in values) or any(
            left >= right for left, right in zip(values, values[1:])):
        raise ValueError('temperature table must increase strictly inside (0, 1]')
    return values


def _grid(stages):
    stages = _whole(stages, 'stage count')
    return tuple(index / stages for index in range(1, stages + 1))


@dataclass(frozen=True)
class Request:
    """One evidence target with the caller's bounds on its potential energy."""

    target: object
    lower: float
    upper: float

    def __post_init__(self):
        lower = _finite(self.lower, 'potential lower bound')
        upper = _finite(self.upper, 'potential upper bound')
        if not lower <= upper:
            raise ValueError('potential lower bound must not exceed the upper bound')
        if not isfinite(exp(lower)) or not isfinite(exp(upper)):
            raise ValueError('potential bounds must have finite natural-scale powers')
        scores = tuple(self.target.potential.score(state) for state in states(self.target.width))
        if any(score < lower or score > upper for score in scores):
            raise ValueError('declared bounds exclude a potential energy on the finite support')
        object.__setattr__(self, 'lower', lower)
        object.__setattr__(self, 'upper', upper)

    @property
    def width(self):
        return self.target.width

    @property
    def scale(self):
        """Natural-scale enclosure ``[low, high]`` and its width."""
        low, high = exp(self.lower), exp(self.upper)
        return low, high, high - low

    def plan(self, config=None, seed=_DEFAULT_SEED, table=None):
        return TrialPlan(self, config or Config(), seed, table)


@dataclass(frozen=True)
class TrialPlan:
    """A trial whose temperature table, identity and proposal cost are frozen."""

    request: Request
    config: Config = field(default_factory=Config)
    seed: int = _DEFAULT_SEED
    table: tuple | None = None
    identity: str = field(init=False)
    proposals: int = field(init=False)

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**96:
            raise ValueError('trial seed must be a 96-bit nonnegative integer')
        if not isinstance(self.config, Config):
            raise ValueError('trial requires a particle configuration')
        frozen = _table(self.table) if self.table is not None else _grid(self.config.budget.stages)
        if len(frozen) > self.config.budget.stages:
            raise ValueError('temperature table exceeds the stage budget')
        cost = len(frozen) * self.config.particles * self.config.sweeps
        if cost > self.config.budget.proposals:
            raise ValueError('temperature table exceeds the proposal budget')
        object.__setattr__(self, 'table', frozen)
        object.__setattr__(self, 'identity', self._identify(frozen))
        object.__setattr__(self, 'proposals', cost)

    def _identify(self, table):
        payload = (self.request.width, self.request.target.prior.probabilities,
                   self.request.target.potential.unary, self.request.target.potential.pairs,
                   self.request.target.potential.offset, self.request.lower, self.request.upper,
                   self.config.particles, self.config.sweeps, self.config.resample_below,
                   self.config.resampling, self.config.proposal.pair_probability, self.seed, table)
        return sha256(repr(payload).encode()).hexdigest()

    @property
    def temperature(self):
        return self.table[-1]

    def run(self):
        """Execute the frozen table and return one complete natural-scale report."""
        target, config = self.request.target, self.config
        random = stream(self.seed, 'anneal')
        population = initialize(target, config.particles, random)
        total, proposed, lower, records = 0.0, 0, 0.0, []
        for upper in self.table:
            scores = tuple(target.potential.score(state) for state in population.states)
            population, record = _advance_stage(target, population, lower, upper, scores, config, random)
            total += record.log_increment
            proposed += record.proposed
            lower = record.upper
            records.append(record)
        result = Result(lower, population, tuple(records), 'target')
        return self.report(exp(total), proposed, result)

    def report(self, estimate, proposals=None, result=None):
        """Build a worker report from its own natural-scale estimate."""
        return Report(self.identity, _finite(estimate, 'evidence estimate'),
                      self.proposals if proposals is None else _whole(proposals, 'report proposals', 0),
                      self.temperature, True, result)


@dataclass(frozen=True)
class Report:
    """A worker's delivery for one dispatched trial."""

    identity: str
    estimate: float
    proposals: int
    temperature: float
    complete: bool
    result: object = None

    def __post_init__(self):
        if not isinstance(self.identity, str) or not self.identity:
            raise ValueError('report identity must be a nonempty string')
        object.__setattr__(self, 'estimate', _finite(self.estimate, 'evidence estimate'))
        _whole(self.proposals, 'report proposals', 0)
        object.__setattr__(self, 'temperature', _finite(self.temperature, 'report temperature'))


@dataclass(frozen=True)
class Estimate:
    """Published evidence mean and simultaneous interval for one request."""

    index: int
    trials: int
    mean: float | None
    low: float
    high: float

    @property
    def half_width(self):
        return (self.high - self.low) / 2

    @property
    def log_mean(self):
        return None if self.mean is None else log(self.mean)


@dataclass(frozen=True)
class Snapshot:
    """Every request's estimate published at one moment of the batch."""

    estimates: tuple
    confidence: float
    allowance: int
    reserved: int
    spent: int
    done: bool
    reason: str | None

    def __getitem__(self, index):
        return self.estimates[index]

    @property
    def stop(self):
        """True when no further trial should be dispatched."""
        return self.done or self.reason == 'allowance'

    @property
    def shortfall(self):
        """Reserved proposals that no complete eligible report has spent yet."""
        return self.reserved - self.spent


class Census:
    """Dispatch trials for a batch of requests and publish simultaneous intervals."""

    def __init__(self, requests, allowance, precision, *, confidence=0.95, seed=_DEFAULT_SEED):
        values = tuple(requests)
        if not values or any(not isinstance(request, Request) for request in values):
            raise ValueError('at least one evidence request required')
        self._requests = values
        self._allowance = _whole(allowance, 'whole-batch allowance', least=0)
        if type(precision) in (int, float):
            precision = (precision,) * len(values)
        precision = tuple(_finite(value, 'required half-width') for value in precision)
        if len(precision) != len(values) or any(value <= 0 for value in precision):
            raise ValueError('one positive required half-width per request needed')
        if type(confidence) not in (int, float) or not 0 < confidence < 1:
            raise ValueError('confidence must be strictly between zero and one')
        if type(seed) is not int:
            raise ValueError('batch seed must be an integer')
        self._precision = precision
        self._confidence = float(confidence)
        self._seed = seed
        self._plans = [[] for _ in values]
        self._reports = [[] for _ in values]
        self._reserved = 0
        self._blocked = False

    @property
    def requests(self):
        return self._requests

    @property
    def allowance(self):
        return self._allowance

    @property
    def remaining(self):
        return self._allowance - self._reserved

    @property
    def confidence(self):
        return self._confidence

    @property
    def precision(self):
        return self._precision

    def plan(self, index, config=None, seed=None, table=None):
        """Freeze a trial without reserving allowance so the caller may inspect it."""
        if type(index) is not int or not 0 <= index < len(self._requests):
            raise ValueError('unknown request index')
        if seed is None:
            seed = stream(self._seed, f'census/{index}/{len(self._plans[index])}').getrandbits(96)
        return self._requests[index].plan(config, seed, table)

    def dispatch(self, index, config=None, seed=None, table=None):
        """Reserve a frozen trial's full proposal cost before it is sent out."""
        if self.publish().done:
            raise CensusError('batch already meets its precision requirement')
        plan = self.plan(index, config, seed, table)
        if any(plan.identity == previous.identity for plans in self._plans for previous in plans):
            raise CensusError('a dispatched trial must have a fresh identity')
        if plan.proposals > self.remaining:
            raise AllowanceError('whole-batch allowance cannot cover the requested trial')
        self._plans[index].append(plan)
        self._reports[index].append(None)
        self._reserved += plan.proposals
        self._blocked = False
        return plan

    def wants(self, index, snapshot=None):
        """True when the request still needs a trial to meet its half-width target."""
        snapshot = snapshot or self.publish()
        return snapshot[index].half_width > self._precision[index]

    def round(self, config=None, tables=None):
        """Dispatch one trial for each request that still needs precision and fits.

        Trials are funded one request at a time, so leftover allowance is spent
        as long as some needed trial fits.  When no needed trial fits, nothing
        is dispatched and the batch stops on its allowance: later publications
        keep the last intervals and report reserved and spent proposals.
        """
        snapshot = self.publish()
        if snapshot.stop:
            return ()
        tables = (None,) * len(self._requests) if tables is None else tables
        if len(tables) != len(self._requests):
            raise ValueError('one optional temperature table per request needed')
        plans = []
        for index in range(len(self._requests)):
            if not self.wants(index, snapshot):
                continue
            plan = self.plan(index, config, table=tables[index])
            if plan.proposals > self.remaining:
                continue
            plans.append(self.dispatch(index, config, table=tables[index]))
        self._blocked = not plans and any(self.wants(index, snapshot)
                                          for index in range(len(self._requests)))
        return tuple(plans)

    def submit(self, report):
        """Accept one worker report; only dispatch-order prefixes update estimates."""
        if not isinstance(report, Report):
            raise ValueError('submit requires a report')
        for index, plans in enumerate(self._plans):
            for position, plan in enumerate(plans):
                if plan.identity != report.identity:
                    continue
                self._reports[index][position] = self._accept(index, plan, report,
                                                              self._reports[index][position])
                return self.publish()
        raise CensusError('report does not belong to a dispatched trial')

    def _accept(self, index, plan, report, held):
        if report.proposals != plan.proposals:
            raise CensusError('report does not match its frozen proposal cost')
        if report.complete:
            if report.temperature != plan.temperature:
                raise CensusError('complete report did not reach the target temperature')
            low, high, _ = self._requests[index].scale
            slack = 1e-9 * max(1.0, low, high)
            if not low - slack <= report.estimate <= high + slack:
                raise CensusError('report estimate lies outside the declared potential bounds')
            if held is not None and held.complete and held.estimate != report.estimate:
                raise CensusError('a completed trial cannot be redelivered with a new estimate')
            return report
        if not 0 < report.temperature <= plan.temperature:
            raise CensusError('partial report temperature is outside its temperature table')
        if (held is not None and held.complete) or (held is not None and report.temperature < held.temperature):
            return held
        return report

    def _eligible(self, index):
        """Longest dispatch-order prefix of complete trials."""
        estimates = []
        for report in self._reports[index]:
            if report is None or not report.complete:
                break
            estimates.append(report.estimate)
        return tuple(estimates)

    def _interval(self, index, estimates):
        low, high, span = self._requests[index].scale
        count = len(estimates)
        if count == 0:
            # Only the deterministic enclosure is known before any trial completes.
            return Estimate(index, 0, (low + high) / 2, low, high)
        mean = fsum(estimates) / count
        alpha = (1 - self._confidence) / (len(self._requests) * count * (count + 1))
        threshold = log(2 / alpha)
        if span == 0:
            return Estimate(index, count, mean, low, high)
        if count == 1:
            # One observation cannot separate spread from bias; keep the enclosure.
            return Estimate(index, count, mean, low, high)
        variance = fsum((value - mean)**2 for value in estimates) / count
        radius = sqrt(2 * variance * threshold / count) + 7 * span * threshold / (3 * (count - 1))
        return Estimate(index, count, mean, max(low, mean - radius), min(high, mean + radius))

    def publish(self):
        """Publish every request's estimate and simultaneous interval."""
        estimates = tuple(self._interval(index, self._eligible(index))
                          for index in range(len(self._requests)))
        spent = sum(report.proposals for index in range(len(self._requests))
                    for report in self._reports[index] if report is not None and report.complete)
        done = all(estimate.half_width <= precision for estimate, precision in zip(estimates, self._precision))
        if done:
            reason = 'precision'
        elif self._reserved >= self._allowance or self._blocked:
            reason = 'allowance'
        else:
            reason = None
        return Snapshot(estimates, self._confidence, self._allowance, self._reserved, spent, done, reason)
