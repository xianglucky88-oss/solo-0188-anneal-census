"""Derive reproducible random substreams for independently repeated estimates."""
from hashlib import blake2b
from random import Random


def stream(seed, label):
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    payload = f'{seed}/{label}'.encode()
    return Random(int.from_bytes(blake2b(payload, digest_size=16).digest(), 'big'))
