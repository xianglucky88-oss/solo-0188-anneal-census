"""Run all available stages in one call using the same resumable execution path."""
from dataclasses import replace
from .batch import BATCH_METHOD_ALIASES
from .config import Config
from .session import AnnealSession


def anneal(target, config=Config(), *, seed=0):
    return AnnealSession(target, config, seed=seed).advance()


def batch_anneal(target, config=Config(), *, seed=0):
    """Run the normal annealing engine with the order-independent batch resampler."""
    if config.resampling not in BATCH_METHOD_ALIASES:
        config = replace(config, resampling='batch')
    return AnnealSession(target, config, seed=seed).advance()
