"""Keep stage and proposal budgets explicit and distinct."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    stages: int = 100
    proposals: int = 1000000

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.stages, self.proposals)):
            raise ValueError('budgets must be nonnegative integers')
