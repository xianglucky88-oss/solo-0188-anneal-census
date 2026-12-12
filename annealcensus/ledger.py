"""Separate pre-resampling ESS, mutation work, directions and evidence by stage."""
from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class Direction:
    """Attempts and completions recorded for one directed move.

    ``attempted`` counts how often the proposal offered ``destination`` from
    ``source``; ``accepted`` counts how often that attempt actually moved the
    particle.  Attempts that never offered a destination are counted by
    ``Stage.unoffered`` instead.
    """

    source: int
    destination: int
    attempted: int
    accepted: int

    def __post_init__(self):
        if any(type(value) is not int for value in (self.source, self.destination,
                                                   self.attempted, self.accepted)):
            raise ValueError('direction counts and states must be integers')
        if self.source < 0 or self.destination < 0 or self.source == self.destination:
            raise ValueError('direction must join two distinct states')
        if self.attempted < 0 or not 0 <= self.accepted <= self.attempted:
            raise ValueError('direction attempts and completions are inconsistent')

    @property
    def attempts(self):
        """Alias for :attr:`attempted`."""
        return self.attempted

    @property
    def completions(self):
        """Alias for :attr:`accepted`."""
        return self.accepted

    def as_dict(self):
        return {'source': self.source, 'destination': self.destination,
                'attempted': self.attempted, 'accepted': self.accepted}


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
    directions: tuple = ()
    stayed: int = 0
    unoffered: int = 0
    self_targeted: int = 0

    def __post_init__(self):
        moves = []
        for entry in self.directions:
            if isinstance(entry, Direction):
                move = entry
            elif hasattr(entry, 'keys'):
                move = Direction(**entry)
            else:
                try:
                    source, destination, attempted, accepted = entry
                except (TypeError, ValueError) as error:
                    raise ValueError('invalid direction record') from error
                move = Direction(source, destination, attempted, accepted)
            moves.append(move)
        moves.sort(key=lambda move: (move.source, move.destination))
        object.__setattr__(self, 'directions', tuple(moves))
        if any(type(n) is not int or n < 0 for n in (self.stayed, self.unoffered, self.self_targeted)):
            raise ValueError('mutation stay counts must be nonnegative integers')

    @property
    def attempts(self):
        """Alias for :attr:`proposed`."""
        return self.proposed

    @property
    def stays(self):
        """Attempts that left the particle at its source state, including sinks."""
        return self.stayed

    @property
    def self_targeting(self):
        """Attempts whose proposal targeted the state the particle was already in."""
        return self.self_targeted

    @property
    def direction_map(self):
        return {(move.source, move.destination): move for move in self.directions}


@dataclass(frozen=True)
class Result:
    temperature: float
    population: object
    stages: tuple
    reason: str
    config: object = None

    @property
    def log_evidence(self):
        return fsum(record.log_increment for record in self.stages)

    @property
    def complete(self):
        return self.reason == 'target'

    @property
    def proposal(self):
        return getattr(self.config, 'proposal', None)

    @property
    def attempts(self):
        return sum(record.proposed for record in self.stages)

    @property
    def accepted(self):
        return sum(record.accepted for record in self.stages)

    @property
    def stayed(self):
        return sum(record.stayed for record in self.stages)

    @property
    def stays(self):
        return self.stayed

    @property
    def unoffered(self):
        return sum(record.unoffered for record in self.stages)

    @property
    def self_targeted(self):
        return sum(record.self_targeted for record in self.stages)

    @property
    def directions(self):
        """Aggregate directed attempts and completions over all stages."""
        totals = {}
        for record in self.stages:
            for move in record.directions:
                key = (move.source, move.destination)
                previous = totals.get(key)
                if previous is None:
                    totals[key] = Direction(move.source, move.destination, move.attempted, move.accepted)
                else:
                    totals[key] = Direction(previous.source, previous.destination,
                                            previous.attempted + move.attempted,
                                            previous.accepted + move.accepted)
        return dict(sorted(totals.items()))

    @property
    def direction_totals(self):
        return self.directions
