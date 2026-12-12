"""Resume a census run from a completed temperature.

The deterministic inputs named by the caller - the candidate grid, the initial
quantile draw, the mobile-only move rule and the per-particle random
conditioning - make continuation independent of where earlier legs ran.  A
restored session keeps the held-bit state, particle weights, evidence and the
published reports, then appends further legs that are identical to the legs a
single centralized run would have produced at those temperatures.
"""
from math import fsum

from .census import CensusConfig, CensusResult, build_report, run_leg, _scores
from .quantile import quantile_population


class CensusSession:
    """Stage-atomic, resumable driver over a candidate-temperature grid."""

    def __init__(self, target, config, *, seed=0):
        if not isinstance(config, CensusConfig):
            raise ValueError('config must be a CensusConfig')
        self._target = target
        self._config = config
        self._seed = seed
        self._population = quantile_population(target, config.particles, seed, config.roles)
        self._identities = tuple(range(config.particles))
        self._temperature = 0.0
        self._legs = []
        self._reports = []
        self._reason = 'paused'

    @property
    def result(self):
        return CensusResult(self._temperature, self._population, tuple(self._legs),
                            tuple(self._reports), self._reason)

    @property
    def seed(self):
        return self._seed

    @property
    def identities(self):
        return tuple(self._identities)

    def advance(self, max_legs=None):
        if max_legs is not None and (type(max_legs) is not int or max_legs < 0):
            raise ValueError('leg allowance must be a nonnegative integer or None')
        completed = 0
        while self._reason == 'paused' and (max_legs is None or completed < max_legs):
            if len(self._legs) >= self._config.max_legs:
                self._reason = 'leg_limit'
                break
            scores = _scores(self._target, self._population)
            following, grid_index, qualified = self._config.grid.select(
                self._temperature, self._population.log_weights, scores)
            if grid_index < 0:
                self._reason = 'stagnant'
                break
            leg = len(self._legs)
            self._population, record, self._identities = run_leg(
                self._target, self._config, self._population, self._temperature, following,
                grid_index, qualified, leg, self._seed, identities=self._identities)
            self._legs.append(record)
            self._temperature = following
            completed += 1
            evidence = fsum(item.log_increment for item in self._legs)
            self._reports.append(build_report(
                self._target, self._config, self._population, following, grid_index, evidence))
            if following >= 1.0 - 1e-15:
                self._reason = 'target'
        return self.result

    @classmethod
    def from_checkpoint(cls, target, config, result, identities, seed):
        """Restore a session at the last committed temperature of a checkpoint."""
        if len(identities) != config.particles:
            raise ValueError('restored identities must align with the particle count')
        session = cls(target, config, seed=seed)
        session._population = result.population
        session._identities = tuple(identities)
        session._temperature = result.temperature
        session._legs = list(result.legs)
        session._reports = list(result.reports)
        session._reason = result.reason
        return session
