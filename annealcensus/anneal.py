"""Run all available stages in one call using the same resumable execution path."""
from .config import Config
from .session import AnnealSession


def anneal(target, config=Config(), *, seed=0):
    return AnnealSession(target, config, seed=seed).advance()
