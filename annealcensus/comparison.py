"""Record scenario reports idempotently and publish paired per-temperature statistics."""
from dataclasses import dataclass
from fractions import Fraction
from math import exp, fsum, isfinite

from .checkpoint import decode_checkpoint
from .coupling import pair, statistics, verify_coupling
from .ledger import Stage
from .logs import logsumexp
from .paired import Batch, Report, Snapshot

_REASONS = ('target', 'stage_limit', 'proposal_limit', 'temperature_resolution', 'paused')


@dataclass(frozen=True)
class Entry:
    """One confirmed scenario's normalized rational weight and published measurements."""
    scenario: str
    weight: Fraction
    log_evidence: float
    posterior: float | None


@dataclass(frozen=True)
class Evaluation:
    """Published paired comparison at one control temperature."""
    temperature: float
    status: str
    confirmed_before: tuple
    confirmed_after: tuple
    proportion_before: Fraction
    proportion_after: Fraction
    unconfirmed: tuple
    entries_before: tuple
    entries_after: tuple
    coupling: tuple | None
    mean_difference: float | None
    min_variance: float | None
    independent_variance: float | None
    posterior_before: float | None
    posterior_after: float | None


def _prefix_of(earlier, later):
    return (earlier.stages == later.stages[:len(earlier.stages)]
            and earlier.snapshots == later.snapshots[:len(earlier.snapshots)])


def _validate_report(scenario, side, report):
    config = scenario.config
    if type(report) is not Report or report.scenario != scenario.name:
        raise ValueError('report does not match the declared scenario')
    if report.reason not in _REASONS:
        raise ValueError('unknown scenario stop reason')
    if (report.checkpoint is not None) != (report.reason == 'paused'):
        raise ValueError('checkpoints are published exactly for paused scenarios')
    stages = report.stages
    if any(type(record) is not Stage for record in stages):
        raise ValueError('invalid stage record')
    if len(stages) > config.budget.stages:
        raise ValueError('report exceeds the stage budget')
    lower = 0.0
    proposed = 0
    for record in stages:
        if not all(isfinite(value) for value in (record.lower, record.upper, record.log_increment,
                                                 record.conditional_fraction,
                                                 record.effective_after_weighting)):
            raise ValueError('stage record requires finite numbers')
        if not (record.lower == lower < record.upper <= 1):
            raise ValueError('stage temperatures do not chain')
        if not (0 <= record.conditional_fraction <= 1 + 1e-10):
            raise ValueError('invalid conditional ESS fraction')
        if record.conditional_fraction + 1e-10 < config.schedule.fraction:
            raise ValueError('stage violates the conditional ESS schedule')
        if not (1 - 1e-9 <= record.effective_after_weighting <= config.particles + 1e-9):
            raise ValueError('invalid stage effective sample size')
        if type(record.resampled) is not bool or record.resampled != (
                record.effective_after_weighting < config.resample_below * config.particles):
            raise ValueError('stage resampling flag is inconsistent')
        if (type(record.proposed) is not int or type(record.accepted) is not int
                or type(record.distinct_ancestors) is not int):
            raise ValueError('stage counts must be integers')
        if record.proposed != config.particles * config.sweeps:
            raise ValueError('stage proposal count does not match the configuration')
        if not (0 <= record.accepted <= record.proposed):
            raise ValueError('invalid stage acceptance count')
        if not (1 <= record.distinct_ancestors <= config.particles):
            raise ValueError('invalid stage ancestry count')
        lower = record.upper
        proposed += record.proposed
    if proposed > config.budget.proposals:
        raise ValueError('report exceeds the proposal budget')
    temperature = lower
    if (temperature == 1) != (report.reason == 'target'):
        raise ValueError('target completion is inconsistent with the stages')
    if report.reason == 'stage_limit' and len(stages) != config.budget.stages:
        raise ValueError('stage limit stop without an exhausted stage budget')
    if (report.reason == 'proposal_limit'
            and proposed + config.particles * config.sweeps <= config.budget.proposals):
        raise ValueError('proposal limit stop with remaining proposal budget')
    uppers = [record.upper for record in stages]
    seen = 0.0
    for snapshot in report.snapshots:
        if type(snapshot) is not Snapshot:
            raise ValueError('invalid snapshot record')
        if snapshot.temperature not in side.controls:
            raise ValueError('snapshot at an undeclared control temperature')
        if not seen < snapshot.temperature <= temperature:
            raise ValueError('snapshots must increase within the reported stages')
        seen = snapshot.temperature
        if snapshot.temperature not in uppers:
            raise ValueError('snapshot temperature is not a completed stage boundary')
        index = uppers.index(snapshot.temperature)
        if snapshot.log_evidence != fsum(record.log_increment for record in stages[:index + 1]):
            raise ValueError('snapshot evidence does not match the stage ledger')
        if not isfinite(snapshot.log_evidence):
            raise ValueError('invalid snapshot evidence')
        if any(type(state) is not int or not 0 <= state < (1 << scenario.target.width)
               for state in snapshot.states):
            raise ValueError('snapshot state outside the finite support')
        if any(second <= first for first, second in zip(snapshot.states, snapshot.states[1:])):
            raise ValueError('snapshot states must be strictly increasing')
        if any(type(weight) is not float or not isfinite(weight) or weight > 1e-10
               for weight in snapshot.log_weights):
            raise ValueError('invalid snapshot weights')
        if abs(logsumexp(snapshot.log_weights)) > 1e-9:
            raise ValueError('snapshot weights are not normalized')
    reached = [snapshot.temperature for snapshot in report.snapshots]
    for control in side.controls:
        if control <= temperature and control not in reached:
            raise ValueError('a reached control temperature was not published as a stage boundary')
    if report.checkpoint is not None:
        session = decode_checkpoint(scenario.target, scenario.config, report.checkpoint)
        if session.result.reason != 'paused' or session.result.stages != report.stages:
            raise ValueError('checkpoint does not continue the reported stages')


class Ledger:
    """Idempotent record of executor reports for one declared batch."""

    def __init__(self, batch):
        if type(batch) is not Batch:
            raise ValueError('a ledger tracks one declared batch')
        self._batch = batch
        self._reports = {}
        self._proposals = {}

    @property
    def batch(self):
        return self._batch

    def report(self, name):
        return self._reports.get(name)

    @property
    def reports(self):
        return tuple(self._reports[scenario.name]
                     for side in (self._batch.before, self._batch.after)
                     for scenario in side.scenarios if scenario.name in self._reports)

    def outstanding(self):
        return tuple(scenario.name
                     for side in (self._batch.before, self._batch.after)
                     for scenario in side.scenarios
                     if scenario.name not in self._reports
                     or self._reports[scenario.name].reason == 'paused')

    @property
    def complete(self):
        return not self.outstanding()

    @property
    def temperatures(self):
        return tuple(sorted(set(self._batch.before.controls) | set(self._batch.after.controls)))

    def submit(self, reports):
        """Record executor reports idempotently and reconcile the new cost.

        Identical or older re-deliveries are ignored at zero cost in any order;
        a paused report may only be extended by a consistent continuation.
        """
        if isinstance(reports, Report):
            reports = (reports,)
        recorded, duplicates, new_stages, new_proposals = [], [], 0, 0
        for report in reports:
            _, side, scenario = self._batch.side_of(report.scenario if isinstance(report, Report) else None)
            _validate_report(scenario, side, report)
            existing = self._reports.get(scenario.name)
            if existing is None:
                spent = sum(stage.proposed for stage in report.stages)
                self._reports[scenario.name] = report
                self._proposals[scenario.name] = spent
                new_stages += len(report.stages)
                new_proposals += spent
                recorded.append(scenario.name)
            elif _prefix_of(report, existing):
                duplicates.append(scenario.name)
            elif existing.reason == 'paused' and _prefix_of(existing, report):
                spent = sum(stage.proposed for stage in report.stages[len(existing.stages):])
                self._reports[scenario.name] = report
                self._proposals[scenario.name] += spent
                new_stages += len(report.stages) - len(existing.stages)
                new_proposals += spent
                recorded.append(scenario.name)
            else:
                raise ValueError(f'conflicting report for scenario {scenario.name!r}')
        return {'recorded': tuple(recorded), 'duplicates': tuple(duplicates),
                'new_stages': new_stages, 'new_proposals': new_proposals,
                'proposals': sum(self._proposals.values()),
                'usage': tuple((name, self._proposals[name],
                                self._batch.scenario(name).config.budget.proposals)
                               for name in recorded)}

    def accounting(self):
        """Cumulative proposal spend and budget usage per recorded scenario."""
        usage = tuple((scenario.name, self._proposals[scenario.name],
                       scenario.config.budget.proposals,
                       len(self._reports[scenario.name].stages), scenario.config.budget.stages)
                      for side in (self._batch.before, self._batch.after)
                      for scenario in side.scenarios if scenario.name in self._reports)
        return {'proposals': sum(self._proposals.values()), 'usage': usage}

    def record(self, side, scenario, temperature):
        """Read one submitted snapshot by batch, side, scenario and control temperature."""
        if side not in ('before', 'after'):
            raise ValueError('side must be before or after')
        declared = getattr(self._batch, side)
        if not any(item.name == scenario for item in declared.scenarios):
            raise ValueError(f'unknown scenario {scenario!r}')
        if temperature not in declared.controls:
            raise ValueError('temperature is not a declared control of the side')
        report = self._reports.get(scenario)
        return None if report is None else report.snapshot_at(temperature)

    def evaluate(self, temperature, states=None):
        """Confirm scenarios at one control temperature and publish paired statistics."""
        if not self.complete:
            raise ValueError('batch scenarios are still outstanding')
        if temperature not in self.temperatures:
            raise ValueError('temperature is not a declared control of the batch')
        interest = None
        if states is not None:
            interest = frozenset(states)
            if any(type(state) is not int or state < 0 for state in interest):
                raise ValueError('states of interest must be nonnegative integers')
        confirmed, entries, proportions, averages, unconfirmed = {}, {}, {}, {}, []
        for label in ('before', 'after'):
            side = getattr(self._batch, label)
            declared_total = sum((scenario.weight for scenario in side.scenarios), Fraction(0))
            found = []
            if temperature in side.controls:
                for scenario in side.scenarios:
                    report = self._reports[scenario.name]
                    snapshot = report.snapshot_at(temperature)
                    if snapshot is None:
                        unconfirmed.append((label, scenario.name, report.reason))
                    else:
                        found.append((scenario, snapshot))
            weight = sum((scenario.weight for scenario, _ in found), Fraction(0))
            proportions[label] = weight / declared_total
            confirmed[label] = tuple(scenario.name for scenario, _ in found)
            entries[label] = tuple(
                Entry(scenario.name, scenario.weight / weight, snapshot.log_evidence,
                      snapshot.posterior(interest) if interest is not None else None)
                for scenario, snapshot in found)
            averages[label] = (fsum(float(row.weight) * row.posterior for row in entries[label])
                               if interest is not None and entries[label] else None)
        if entries['before'] and entries['after']:
            after_items = tuple((row.scenario, row.weight, exp(row.log_evidence))
                                for row in entries['after'])
            before_items = tuple((row.scenario, row.weight, exp(row.log_evidence))
                                 for row in entries['before'])
            cells = pair(after_items, before_items)
            stats = statistics(after_items, before_items, cells)
            return Evaluation(temperature, 'paired', confirmed['before'], confirmed['after'],
                              proportions['before'], proportions['after'], tuple(unconfirmed),
                              entries['before'], entries['after'], cells,
                              stats['mean'], stats['paired_variance'], stats['independent_variance'],
                              averages['before'], averages['after'])
        return Evaluation(temperature, 'pending', confirmed['before'], confirmed['after'],
                          proportions['before'], proportions['after'], tuple(unconfirmed),
                          entries['before'], entries['after'], None, None, None, None,
                          averages['before'], averages['after'])


def verify_evaluation(batch, evaluation, states=None, tol=1e-9, reports=None):
    """Check a published evaluation against its declaration within an absolute tolerance.

    When the submitted reports are given, each confirmed entry's published log
    evidence and state-set posterior is additionally recomputed from the recorded
    snapshot at the evaluation temperature.
    """
    if type(batch) is not Batch or type(evaluation) is not Evaluation:
        return False
    if type(tol) not in (int, float) or not 0 < tol:
        return False
    if evaluation.temperature not in set(batch.before.controls) | set(batch.after.controls):
        return False
    interest = None if states is None else frozenset(states)
    if reports is not None:
        index = {}
        for report in reports:
            if type(report) is not Report or report.scenario in index:
                return False
            index[report.scenario] = report
    else:
        index = None
    sides = {'before': (batch.before, evaluation.confirmed_before, evaluation.entries_before,
                        evaluation.proportion_before),
             'after': (batch.after, evaluation.confirmed_after, evaluation.entries_after,
                       evaluation.proportion_after)}
    for label, (side, names, rows, proportion) in sides.items():
        declared = {scenario.name: scenario.weight for scenario in side.scenarios}
        if any(name not in declared for name in names) or len(set(names)) != len(names):
            return False
        if tuple(name for name in declared if name in set(names)) != tuple(names):
            return False
        missing = tuple(name for name in declared if name not in set(names))
        reported = tuple(name for side_label, name, _ in evaluation.unconfirmed if side_label == label)
        if evaluation.temperature in side.controls:
            if reported != missing:
                return False
        elif names or reported:
            return False
        if tuple(row.scenario for row in rows) != tuple(names):
            return False
        total = sum(declared.values())
        weight = sum((declared[name] for name in names), Fraction(0))
        if type(proportion) is not Fraction or proportion != weight / total:
            return False
        if rows:
            if any(type(row.weight) is not Fraction or row.weight <= 0 for row in rows):
                return False
            if any(row.weight != declared[row.scenario] / weight for row in rows):
                return False
            if sum((row.weight for row in rows), Fraction(0)) != 1:
                return False
            if any(not isfinite(row.log_evidence) for row in rows):
                return False
            if interest is None:
                if any(row.posterior is not None for row in rows):
                    return False
            elif any(type(row.posterior) is not float or not 0 <= row.posterior <= 1 for row in rows):
                return False
        if index is not None:
            for row in rows:
                report = index.get(row.scenario)
                snapshot = None if report is None else report.snapshot_at(evaluation.temperature)
                if snapshot is None or row.log_evidence != snapshot.log_evidence:
                    return False
                if interest is not None and abs(row.posterior - snapshot.posterior(interest)) > tol:
                    return False
    if any(side_label not in ('before', 'after') or reason not in _REASONS[:-1]
           for side_label, _, reason in evaluation.unconfirmed):
        return False
    paired = bool(evaluation.entries_before) and bool(evaluation.entries_after)
    if evaluation.status != ('paired' if paired else 'pending'):
        return False
    for rows, average in ((evaluation.entries_before, evaluation.posterior_before),
                          (evaluation.entries_after, evaluation.posterior_after)):
        expected = (fsum(float(row.weight) * row.posterior for row in rows)
                    if interest is not None and rows else None)
        if expected is None:
            if average is not None:
                return False
        elif average is None or abs(average - expected) > tol:
            return False
    if not paired:
        return (evaluation.coupling is None and evaluation.mean_difference is None
                and evaluation.min_variance is None and evaluation.independent_variance is None)
    after_items = tuple((row.scenario, row.weight, exp(row.log_evidence))
                        for row in evaluation.entries_after)
    before_items = tuple((row.scenario, row.weight, exp(row.log_evidence))
                         for row in evaluation.entries_before)
    if evaluation.coupling is None or not verify_coupling(after_items, before_items,
                                                          evaluation.coupling, tol):
        return False
    stats = statistics(after_items, before_items, evaluation.coupling)
    if any(value is None or abs(value - expected) > tol for value, expected in (
            (evaluation.mean_difference, stats['mean']),
            (evaluation.min_variance, stats['paired_variance']),
            (evaluation.independent_variance, stats['independent_variance']))):
        return False
    return evaluation.min_variance <= evaluation.independent_variance + tol
