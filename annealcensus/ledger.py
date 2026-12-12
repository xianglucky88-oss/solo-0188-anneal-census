"""Separate the pre-resampling ESS, mutation work and evidence by stage."""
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
    local_increment: float | None = None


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
    def local_log_evidence(self):
        """Evidence with the constant term left out, resolved at the state scale.

        Legacy ledgers that predate ``local_increment`` cannot support this split;
        ``None`` distinguishes that from a genuinely zero deviation.
        """
        if any(record.local_increment is None for record in self.stages):
            return None
        return fsum(record.local_increment for record in self.stages)

    @property
    def complete(self):
        return self.reason == 'target'
