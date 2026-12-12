"""Fixed candidate-temperature grid and farthest-qualified selection.

The whole batch starts at zero temperature.  The caller supplies an increasing
sequence of candidate temperatures.  At each leg the farthest candidate that
still keeps the conditional ESS fraction at or above the configured threshold
is selected.  Reaching a lower bound (the nearest candidate when nothing fully
qualifies) is optional.  When no candidate is usable the schedule reports
stagnation instead of manufacturing a temperature.
"""
from dataclasses import dataclass
from .ess import conditional_fraction


@dataclass(frozen=True)
class TemperatureGrid:
    candidates: tuple
    fraction: float = 0.8
    allow_floor: bool = False

    def __init__(self, candidates, fraction=0.8, allow_floor=False):
        values = tuple(float(x) for x in candidates)
        if not values or any(not 0.0 < x <= 1.0 for x in values):
            raise ValueError('candidate temperatures must lie in (0, 1]')
        if any(high <= low for low, high in zip(values, values[1:])):
            raise ValueError('candidate temperatures must be strictly increasing')
        if not 0.0 < fraction < 1.0:
            raise ValueError('conditional ESS fraction must lie in (0, 1)')
        object.__setattr__(self, 'candidates', values)
        object.__setattr__(self, 'fraction', float(fraction))
        object.__setattr__(self, 'allow_floor', bool(allow_floor))

    def select(self, temperature, log_weights, scores):
        """Return ``(next_temperature, grid_index, qualified)``.

        A stagnated selection returns the current temperature, ``-1`` and
        ``False``.  A floor acceptance is flagged with ``qualified=False``.
        """
        reachable = tuple((index, candidate) for index, candidate in enumerate(self.candidates)
                          if candidate > temperature + 1e-15)
        if not reachable:
            return temperature, -1, False
        last_good = None
        for index, candidate in reachable:
            delta = candidate - temperature
            if conditional_fraction(log_weights, scores, delta) + 1e-12 >= self.fraction:
                last_good = (index, candidate)
            else:
                break
        if last_good is not None:
            index, candidate = last_good
            return candidate, index, True
        if self.allow_floor:
            index, candidate = reachable[0]
            return candidate, index, False
        return temperature, -1, False
