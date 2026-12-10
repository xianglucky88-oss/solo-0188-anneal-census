"""Repeat annealing on independent stable seeds and report actual completions."""
from dataclasses import dataclass
from .anneal import anneal
from .evidence import combine
from .randomness import stream


@dataclass(frozen=True)
class Repeated:
    runs: tuple
    combined: tuple | None


def repeat(target, config, count, seed=0):
    if type(count) is not int or count < 1:
        raise ValueError('replica count must be positive')
    runs = tuple(anneal(target, config, seed=stream(seed, i).getrandbits(96)) for i in range(count))
    combined = combine(run.log_evidence for run in runs) if all(run.complete for run in runs) else None
    return Repeated(runs, combined)
