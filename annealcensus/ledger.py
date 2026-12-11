"""Separate the pre-resampling ESS, mutation work and evidence by stage."""
from dataclasses import dataclass, field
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
    seq: int = 0
    stage_id: str = ''
    trace: object = field(default=None, repr=False)

    def __post_init__(self):
        # Checkpoint records store the trace as plain JSON-like dictionaries.
        if isinstance(self.trace, dict):
            from .batch import StageTrace
            object.__setattr__(self, 'trace', StageTrace.from_dict(self.trace))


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
