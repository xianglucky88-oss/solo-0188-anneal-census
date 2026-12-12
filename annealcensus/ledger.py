"""Separate the pre-resampling ESS, mutation work and evidence by stage.

Relay records make mid-stage handoffs auditable: every relay owns a stable
identity, its own proposal allowance and the attempts (and acceptances) it
actually drew. Pending stage work is accounted separately from completed
stage receipts, so published results only ever contain whole stages.
"""
from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class Stage:
    lower: float
    upper: float
    log_increment: float
    conditional_fraction: float
    effective_after_weighting: float
    resampled: bool
    proposed: int
    accepted: int
    distinct_ancestors: int


@dataclass(frozen=True)
class Relay:
    """One contiguous stretch of work handed to a single process."""
    relay_id: int
    allowance: int
    proposed: int
    accepted: int

    def __post_init__(self):
        if (type(self.relay_id) is not int or self.relay_id < 0 or
                any(type(x) is not int or x < 0 for x in (self.allowance, self.proposed, self.accepted))
                or self.proposed > self.allowance or self.accepted > self.proposed):
            raise ValueError('invalid relay receipt')


@dataclass(frozen=True)
class Usage:
    """Stable usage record for one relay, queryable after later handoffs.

    ``completed_cumulative`` and ``next_stage_cumulative`` are the cumulative
    attempt counts at the same cut point, split between published stages and
    the still-unfinished next stage.
    """
    relay_id: int
    allowance: int
    proposed: int
    accepted: int
    completed_stage_index: int
    completed_cumulative: int
    next_stage_cumulative: int

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in
                (self.relay_id, self.allowance, self.proposed, self.accepted,
                 self.completed_stage_index, self.completed_cumulative, self.next_stage_cumulative))
                or self.proposed > self.allowance or self.accepted > self.proposed):
            raise ValueError('invalid usage receipt')


@dataclass(frozen=True)
class Pending:
    """Accounting view of the not-yet-published next stage."""
    lower: float
    upper: float
    planned: int
    attempted: int
    accepted: int


@dataclass(frozen=True)
class Result:
    temperature: float
    population: object
    stages: tuple
    reason: str

    @property
    def log_evidence(self):
        return fsum(record.log_increment for record in self.stages)

    @property
    def complete(self):
        return self.reason == 'target'
