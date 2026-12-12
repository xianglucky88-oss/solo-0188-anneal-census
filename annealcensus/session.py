"""Deterministic, stage-atomic execution with explicit cooperative suspension."""
from .config import Config
from .domain import check_nonempty
from .initial import initialize
from .ledger import Delivery, DomainReceipt, Result
from .randomness import stream
from .stage import advance


def _receipt(target):
    if hasattr(target, 'status') and hasattr(target, 'log_domain_mass'):
        domain = getattr(target, 'domain', None)
        status = target.status()
        states = 0 if domain is None else len(domain)
        return DomainReceipt(status, states, target.log_domain_mass())
    return DomainReceipt('unrestricted', 0, 0.0)


class AnnealSession:
    def __init__(self, target, config=Config(), *, seed=0):
        if hasattr(config, 'check_domain'):
            config.check_domain(target)
        domain = getattr(target, 'domain', None)
        check_nonempty(domain)
        random = stream(seed, 'anneal')
        population = initialize(target, config.particles, random)
        self._restore(target, config, population, (), 'paused', random)

    def _restore(self, target, config, population, records, reason, random, deliveries=None):
        self._target = target
        self._config = config
        self._population = population
        self._records = list(records)
        self._temperature = records[-1].upper if records else 0.0
        self._proposed = sum(record.proposed for record in records)
        self._reason = reason
        self._random = random
        self._domain = _receipt(target)
        self._deliveries = self._rebuild_deliveries(deliveries)

    def _rebuild_deliveries(self, deliveries=None):
        """Keep restored batches, or reconstruct them from committed stages."""
        if deliveries:
            return list(deliveries)
        rebuilt = []
        running = 0.0
        for record in self._records:
            running += record.log_increment
            rebuilt.append(Delivery(record.upper, self._population, record.log_increment,
                                    running + self._domain.log_mass, self._domain.log_mass,
                                    self._domain.status, record.resampled))
        return rebuilt

    @property
    def result(self):
        return Result(self._temperature, self._population, tuple(self._records), self._reason,
                      self._domain, tuple(self._deliveries))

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
            self._deliveries.append(self._delivery(record))
        return self.result

    def _delivery(self, record):
        running = self._deliveries[-1].log_evidence_conditional + record.log_increment if self._deliveries else record.log_increment
        return Delivery(record.upper, self._population, record.log_increment,
                        running + self._domain.log_mass, self._domain.log_mass,
                        self._domain.status, record.resampled)
