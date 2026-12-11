"""Particle and mutation controls for one reproducible annealing run."""
from dataclasses import dataclass
from .proposal import Proposal
from .schedule import Schedule
from .budget import Budget
from .batch import BATCH_METHOD_ALIASES


@dataclass(frozen=True)
class Config:
    particles: int = 256
    sweeps: int = 2
    resample_below: float = 0.55
    resampling: str = 'systematic'
    schedule: Schedule = Schedule()
    proposal: Proposal = Proposal()
    budget: Budget = Budget()

    def __post_init__(self):
        if type(self.particles) is not int or not 1 <= self.particles <= 100000:
            raise ValueError('unsupported particle count')
        if type(self.sweeps) is not int or self.sweeps < 0 or not 0 <= self.resample_below <= 1:
            raise ValueError('invalid mutation or resampling controls')
        if self.resampling not in ('systematic', 'stratified', *BATCH_METHOD_ALIASES):
            raise ValueError('invalid resampling method')
