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

    def _stop(self):
        if self._temperature == 1:
            return 'target'
        if len(self._records) == self._config.budget.stages:
            return 'stage_limit'
        if self._proposed + self._config.particles * self._config.sweeps > self._config.budget.proposals:
            return 'proposal_limit'
        return 'paused'

    def advance(self, max_stages=None, ceiling=None):
        if max_stages is not None and (type(max_stages) is not int or max_stages < 0):
            raise ValueError('stage allowance must be a nonnegative integer or None')
        if ceiling is not None and (type(ceiling) not in (int, float) or not 0 < ceiling <= 1):
            raise ValueError('stage ceiling must be a temperature in (0, 1] or None')
        completed = 0
        while self._reason == 'paused':
            self._reason = self._stop()
            if self._reason != 'paused' or completed == max_stages:
                break
            if ceiling is not None and self._temperature >= ceiling:
                break
            scores = tuple(self._target.potential.score(state) for state in self._population.states)
            following = self._config.schedule.next(self._temperature, self._population.log_weights, scores)
            if ceiling is not None:
                # Clamp the stage so a control temperature becomes a completed stage boundary.
                following = min(following, ceiling)
            if following <= self._temperature:
                self._reason = 'temperature_resolution'
                break
            # Restore the generator if a failed transition drew from it before raising.
            before = self._random.getstate()
            try:
                population, record = advance(self._target, self._population, self._temperature, following,
                                             scores, self._config, self._random)
            except Exception:
                self._random.setstate(before)
                raise
            self._population = population
            self._records.append(record)
            self._temperature = record.upper
            self._proposed += record.proposed
            completed += 1
        return self.result
