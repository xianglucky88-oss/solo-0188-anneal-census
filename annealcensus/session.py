"""Deterministic, stage-atomic execution with explicit cooperative suspension.

A call to :meth:`AnnealSession.advance` is one *relay*: work handed to one
process under its own proposal allowance. A relay may suspend inside a stage
after any proposal; the unfinished :class:`~annealcensus.stage.PendingStage`
and the exact generator position are then handed to another process through
a checkpoint. Published results still only contain whole stages, so readers
always see the posterior and evidence at the last completed temperature.
"""
from .config import Config
from .initial import initialize
from .ledger import Pending, Relay, Result, Usage
from .randomness import stream
from .stage import PendingStage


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
        self._pending = None
        self._relays = []
        self._usage = []

    @property
    def result(self):
        return Result(self._temperature, self._population, tuple(self._records), self._reason)

    @property
    def pending(self):
        """Accounting view of the unfinished next stage, or ``None`` at a boundary."""
        stage = self._pending
        if stage is None:
            return None
        return Pending(stage.lower, stage.upper, stage.planned, stage.attempted, stage.accepted)

    @property
    def proposals_used(self):
        """Proposals drawn in completed stages plus the suspended stage."""
        return self._proposed + (self._pending.attempted if self._pending is not None else 0)

    def _stop(self):
        if self._temperature == 1:
            return 'target'
        if len(self._records) == self._config.budget.stages:
            return 'stage_limit'
        if self._proposed + self._config.particles * self._config.sweeps > self._config.budget.proposals:
            return 'proposal_limit'
        return 'paused'

    def advance(self, max_stages=None, max_proposals=None):
        if max_stages is not None and (type(max_stages) is not int or max_stages < 0):
            raise ValueError('stage allowance must be a nonnegative integer or None')
        if max_proposals is not None and (type(max_proposals) is not int or max_proposals < 0):
            raise ValueError('proposal allowance must be a nonnegative integer or None')
        # Actual attempts never exceed this call's allowance, and cumulative
        # attempts across relays never exceed the original whole-run budget.
        whole_round_room = self._config.budget.proposals - self.proposals_used
        allowance = whole_round_room if max_proposals is None else min(max_proposals, whole_round_room)
        # A zero allowance at a stage boundary still opens an auditable relay:
        # it confirms the original cutoff and records zero attempted proposals.
        boundary_zero = allowance == 0 and self._pending is None
        if self._reason != 'paused' and not (boundary_zero and self._stop() == 'proposal_limit'):
            return self.result
        relay_id = len(self._relays)
        self._relays.append(Relay(relay_id, allowance, 0, 0))
        completed, drawn_total, accepted_total = 0, 0, 0
        try:
            while self._reason == 'paused':
                if self._pending is None:
                    # At a stage boundary the whole-round budget must still cover
                    # a complete stage; otherwise keep the original cutoff state.
                    self._reason = self._stop()
                    if self._reason != 'paused' or completed == max_stages or allowance == 0:
                        break
                    scores = tuple(self._target.potential.score(state) for state in self._population.states)
                    following = self._config.schedule.next(
                        self._temperature, self._population.log_weights, scores)
                    if following <= self._temperature:
                        self._reason = 'temperature_resolution'
                        break
                    # Restore the generator if opening the stage raised after drawing.
                    before = self._random.getstate()
                    try:
                        self._pending = PendingStage(
                            self._target, self._population, self._temperature, following,
                            scores, self._config, self._random)
                    except Exception:
                        self._random.setstate(before)
                        raise
                if allowance == 0:
                    # A zero allowance suspends inside the already-open stage;
                    # nothing is redone and the next relay continues the cursor.
                    break
                remaining = self._pending.planned - self._pending.attempted
                room = min(allowance, remaining)
                position_before = self._pending.cursor.position
                accepted_before = self._pending.accepted
                before = self._random.getstate()
                try:
                    finished = self._pending.drive(room)
                except Exception:
                    self._random.setstate(before)
                    raise
                drawn = self._pending.cursor.position - position_before
                allowance -= drawn
                drawn_total += drawn
                accepted_total += self._pending.accepted - accepted_before
                if finished:
                    population, record = self._pending.commit()
                    self._population = population
                    self._records.append(record)
                    self._temperature = record.upper
                    self._proposed += record.proposed
                    self._pending = None
                    completed += 1
                    self._reason = 'paused'
        except Exception:
            # A failed relay publishes nothing and restarts from its first draw.
            self._relays.pop()
            raise
        self._relays[-1] = Relay(relay_id, self._relays[-1].allowance, drawn_total, accepted_total)
        self._usage.append(self._close_usage(relay_id, self._relays[-1]))
        return self.result

    def _close_usage(self, relay_id, relay):
        completed_cumulative = sum(record.proposed for record in self._records)
        next_cumulative = self._pending.attempted if self._pending is not None else 0
        return Usage(relay_id, relay.allowance, relay.proposed, relay.accepted,
                     len(self._records), completed_cumulative, next_cumulative)

    def usage(self, relay_id=None):
        """Return relay usage records, or one record looked up by relay identity."""
        if relay_id is None:
            return tuple(self._usage)
        for record in self._usage:
            if record.relay_id == relay_id:
                return record
        raise KeyError(f'unknown relay: {relay_id}')

    @property
    def relays(self):
        return tuple(self._relays)
