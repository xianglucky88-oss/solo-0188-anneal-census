"""Declare weighted before/after scenario batches and land runs on control temperatures."""
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import exp, fsum

from .checkpoint import _digest, decode_checkpoint, encode_checkpoint
from .config import Config
from .logs import logsumexp
from .session import AnnealSession
from .target import Target


@dataclass(frozen=True)
class Scenario:
    """One trial condition: model, positive rational weight, configuration and seed."""
    name: str
    target: Target
    weight: Fraction
    config: Config = Config()
    seed: int = 0

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError('scenario name must be a nonempty string')
        if not isinstance(self.target, Target):
            raise ValueError('scenario target must be a Target')
        if type(self.weight) is not Fraction or self.weight <= 0:
            raise ValueError('scenario weight must be a positive rational')
        if not isinstance(self.config, Config):
            raise ValueError('scenario config must be a Config')
        if type(self.seed) is not int:
            raise ValueError('scenario seed must be an integer')


@dataclass(frozen=True)
class Side:
    """One model side: finite scenarios and their strictly increasing control temperatures."""
    scenarios: tuple
    controls: tuple

    def __post_init__(self):
        scenarios = tuple(self.scenarios)
        controls = tuple(self.controls)
        if not scenarios or any(not isinstance(scenario, Scenario) for scenario in scenarios):
            raise ValueError('a side declares at least one scenario')
        if len({scenario.name for scenario in scenarios}) != len(scenarios):
            raise ValueError('scenario names must be unique within a side')
        if (not controls or any(type(control) not in (int, float) or not 0 < control <= 1
                                for control in controls)):
            raise ValueError('control temperatures must lie in (0, 1]')
        controls = tuple(map(float, controls))
        if any(upper <= lower for lower, upper in zip(controls, controls[1:])):
            raise ValueError('control temperatures must be strictly increasing')
        object.__setattr__(self, 'scenarios', scenarios)
        object.__setattr__(self, 'controls', controls)


def _declaration(batch):
    def describe(side):
        return {'controls': list(side.controls), 'scenarios': [
            {'name': scenario.name, 'seed': scenario.seed, 'weight': scenario.weight,
             'target': asdict(scenario.target), 'config': asdict(scenario.config)}
            for scenario in side.scenarios]}
    return {'before': describe(batch.before), 'after': describe(batch.after)}


@dataclass(frozen=True)
class Batch:
    """A before and an after side compared at their declared control temperatures."""
    before: Side
    after: Side

    def __post_init__(self):
        if not isinstance(self.before, Side) or not isinstance(self.after, Side):
            raise ValueError('a batch pairs a before and an after side')
        names = [scenario.name for scenario in (*self.before.scenarios, *self.after.scenarios)]
        if len(set(names)) != len(names):
            raise ValueError('scenario names must be unique across the batch')

    @property
    def fingerprint(self):
        """Digest binding this declaration for cross-process reconciliation."""
        return _digest(_declaration(self))

    def side_of(self, name):
        for label in ('before', 'after'):
            side = getattr(self, label)
            for scenario in side.scenarios:
                if scenario.name == name:
                    return label, side, scenario
        raise ValueError(f'unknown scenario {name!r}')

    def scenario(self, name):
        return self.side_of(name)[2]


@dataclass(frozen=True)
class Snapshot:
    """Published measurement at one control temperature: evidence and aggregated weights."""
    temperature: float
    log_evidence: float
    states: tuple
    log_weights: tuple

    def __post_init__(self):
        states, log_weights = tuple(self.states), tuple(self.log_weights)
        if not states or len(states) != len(log_weights):
            raise ValueError('snapshot arrays must be nonempty and aligned')
        object.__setattr__(self, 'states', states)
        object.__setattr__(self, 'log_weights', log_weights)

    def posterior(self, states_of_interest):
        return fsum(exp(weight) for state, weight in zip(self.states, self.log_weights)
                    if state in states_of_interest)


@dataclass(frozen=True)
class Report:
    """Executor outcome for one scenario: stop reason, stages, snapshots and pause checkpoint."""
    scenario: str
    reason: str
    stages: tuple
    snapshots: tuple
    checkpoint: bytes | None

    def __post_init__(self):
        object.__setattr__(self, 'stages', tuple(self.stages))
        object.__setattr__(self, 'snapshots', tuple(self.snapshots))
        if self.checkpoint is not None and type(self.checkpoint) is not bytes:
            raise ValueError('report checkpoint must be bytes or None')

    def snapshot_at(self, temperature):
        for snapshot in self.snapshots:
            if snapshot.temperature == temperature:
                return snapshot
        return None


def execute(scenario, controls, session=None, prior=None, max_stages=None):
    """Run or resume one scenario, snapshotting each control temperature it reaches.

    Every control temperature that is reached becomes an actual completed stage
    boundary; the run otherwise follows the scenario's original conditional ESS
    schedule, budgets and stopping conditions. A paused run publishes its normal
    annealing checkpoint so another process can continue it later.
    """
    if max_stages is not None and (type(max_stages) is not int or max_stages < 0):
        raise ValueError('stage allowance must be a nonnegative integer or None')
    if prior is not None and prior.scenario != scenario.name:
        raise ValueError('prior report belongs to a different scenario')
    if session is None:
        if prior is not None:
            if prior.checkpoint is None:
                raise ValueError('a finalized report cannot be continued')
            session = decode_checkpoint(scenario.target, scenario.config, prior.checkpoint)
        else:
            session = AnnealSession(scenario.target, scenario.config, seed=scenario.seed)
    snapshots = list(prior.snapshots) if prior is not None else []
    allowance = max_stages
    for control in controls:
        while (session.result.reason == 'paused' and session.result.temperature < control
               and (allowance is None or allowance > 0)):
            completed = len(session.result.stages)
            session.advance(1, ceiling=control)
            if allowance is not None and len(session.result.stages) > completed:
                allowance -= 1
        if session.result.temperature == control and (not snapshots or snapshots[-1].temperature != control):
            result = session.result
            masses = {}
            for state, log_weight in zip(result.population.states, result.population.log_weights):
                masses.setdefault(state, []).append(log_weight)
            states = tuple(sorted(masses))
            snapshots.append(Snapshot(control, result.log_evidence, states,
                                      tuple(logsumexp(masses[state]) for state in states)))
    session.advance(allowance)
    result = session.result
    checkpoint = encode_checkpoint(session) if result.reason == 'paused' else None
    return Report(scenario.name, result.reason, result.stages, tuple(snapshots), checkpoint)


def execute_batch(batch, ledger=None, max_stages=None):
    """Dispatch only unfinished scenarios, resuming paused ones from their checkpoints."""
    if type(batch) is not Batch:
        raise ValueError('execute_batch requires a declared batch')
    reports = []
    for side in (batch.before, batch.after):
        for scenario in side.scenarios:
            prior = ledger.report(scenario.name) if ledger is not None else None
            if prior is not None and prior.reason != 'paused':
                continue
            reports.append(execute(scenario, side.controls, prior=prior, max_stages=max_stages))
    return tuple(reports)
