"""Randomized fuzz: arbitrary relay splits must reproduce the continuous run."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from annealcensus import (AnnealSession, Config, Potential, Prior,
                          Target, decode_checkpoint, encode_checkpoint)
from annealcensus.budget import Budget
from annealcensus.proposal import Proposal
from annealcensus.schedule import Schedule
from annealcensus.verify import verify


def build_model():
    return Target(Prior((.35, .5, .55, .6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def one_trial(rng):
    particles = rng.randint(4, 20)
    sweeps = rng.randint(0, 4)
    planned = particles * sweeps
    config = Config(
        particles=particles, sweeps=sweeps,
        resample_below=rng.choice((.3, .55, .99)),
        resampling=rng.choice(('systematic', 'stratified')),
        proposal=Proposal(rng.choice((0.0, .25, .5))),
        schedule=Schedule(rng.choice((.7, .9, .98))),
        budget=Budget(stages=rng.randint(1, 50),
                      proposals=rng.choice((0, 1, planned, planned * 3, 10 ** 6))))
    seed = rng.randrange(10 ** 6)
    reference = AnnealSession(build_model(), config, seed=seed).advance()

    session = AnnealSession(build_model(), config, seed=seed)
    hops = 0
    while session._reason == 'paused' and hops < 500:
        allowance = rng.choice((0, 1, rng.randint(0, max(1, planned + 2)), 10 ** 9))
        session.advance(max_proposals=allowance)
        # Round-trip through the checkpoint at every cut point.
        session = decode_checkpoint(build_model(), config, encode_checkpoint(session))
        hops += 1
    assert session.result == reference
    assert verify(session.result, config)
    # Every relay reconciles and never overspends.
    spent = 0
    for relay in session.relays:
        assert relay.proposed <= relay.allowance
        assert 0 <= relay.accepted <= relay.proposed
        spent += relay.proposed
    assert spent == session.proposals_used <= config.budget.proposals
    return hops


def main():
    rng = random.Random(20261212)
    total_hops = 0
    for trial in range(300):
        total_hops += one_trial(rng)
    print(f'300 randomized trials, {total_hops} relays total: all match continuous runs')


if __name__ == '__main__':
    main()
