"""Deterministic, stage-atomic execution with explicit cooperative suspension."""
from .config import Config
from .initial import initialize
from .ledger import Result
from .randomness import stream
from .stage import advance


class AnnealSession:
    def __init__(self, target, config=Config(), *, seed=0):
        random = stream(seed, 'anneal')
        self._restore(target, config, initialize(target, config.particles, random), (), 'paused', random)

    def _restore(self, target, config, population, records, reason, random):
        self._target = target
        self._config = config
        self._population = population
        self._records = list(records)
        self._temperature = records[-1].upper if records else 0.0
        self._proposed = sum(record.proposed for record in records)
        self._reason = reason
        self._random = random

    @property
    def result(self):
        return Result(self._temperature, self._population, tuple(self._records), self._reason)

    @property
    def traces(self):
        return {record.stage_id: record.trace for record in self._records if record.stage_id}

    def stage(self, stage_id):
        from .batch import find_stage
        return find_stage(self.result, stage_id)

    def replay_stage(self, stage_id):
        from .batch import replay_stage
        return replay_stage(self.stage(stage_id))

    def replay(self):
        from .batch import replay_result
        return replay_result(self.result)

    def _stop(self):
        if self._temperature == 1:
            return 'target'
        if len(self._records) == self._config.budget.stages:
            return 'stage_limit'
        if self._proposed + self._config.particles * self._config.sweeps > self._config.budget.proposals:
            return 'proposal_limit'
        return 'paused'

    def advance(self, max_stages=None):
        if max_stages is not None and (type(max_stages) is not int or max_stages < 0):
            raise ValueError('stage allowance must be a nonnegative integer or None')
        completed = 0
        while self._reason == 'paused':
            self._reason = self._stop()
            if self._reason != 'paused' or completed == max_stages:
                break
            scores = tuple(self._target.potential.score(state) for state in self._population.states)
            following = self._config.schedule.next(self._temperature, self._population.log_weights, scores)
            if following <= self._temperature:
                self._reason = 'temperature_resolution'
                break
            seq = len(self._records) + 1
            # Restore the generator if a failed transition drew from it before raising.
            before = self._random.getstate()
            try:
                population, record = advance(self._target, self._population, self._temperature, following,
                                             scores, self._config, self._random, seq=seq)
            except Exception:
                self._random.setstate(before)
                raise
            self._population = population
            self._records.append(record)
            self._temperature = record.upper
            self._proposed += record.proposed
            completed += 1
        return self.result
