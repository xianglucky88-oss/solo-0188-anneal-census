"""Per-particle deterministic randomness.

Shard and station deployments must reproduce the centralized run bit for bit.
Every random decision is therefore addressed by a stable particle identity,
the leg being executed and a local counter, instead of by draw order on a
single shared generator.  Splitting the population into shards changes neither
the stream bound to a particle nor any of its accept/reject decisions.
"""
from hashlib import blake2b
from random import Random


def _digest(*parts):
    payload = '/'.join(str(part) for part in parts).encode('ascii')
    return int.from_bytes(blake2b(payload, digest_size=16).digest(), 'big')


class ParticleStream:
    """An independently keyed generator for one particle of one leg."""

    def __init__(self, seed, particle_id, leg, stream_id=0):
        if type(particle_id) is not int or particle_id < 0:
            raise ValueError('particle identity must be a nonnegative integer')
        if type(leg) is not int or leg < 0:
            raise ValueError('leg index must be a nonnegative integer')
        self._random = Random(_digest(seed, stream_id, particle_id, leg))

    def random(self):
        return self._random.random()

    def randrange(self, stop):
        return self._random.randrange(stop)

    def getstate(self):
        return self._random.getstate()

    def setstate(self, state):
        self._random.setstate(state)


def particle_stream(seed, particle_id, leg, stream_id=0):
    return ParticleStream(seed, particle_id, leg, stream_id)


def resample_stream(seed, leg):
    """One shared, leg-addressed stream for the deterministic resampling draw."""
    return Random(_digest(seed, 'resample', leg))
