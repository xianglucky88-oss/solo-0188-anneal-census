"""Worker process for cross-process handoff verification.

Usage: worker.py <checkpoint_path> <max_proposals>
Reads the checkpoint, advances one relay, writes it back, prints usage.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from annealcensus import (AnnealSession, Config, Potential, Prior, Target,
                          load_checkpoint, save_checkpoint)
from annealcensus.schedule import Schedule


def build_model():
    return Target(Prior((.35, .5, .55, .6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def main():
    path, allowance = sys.argv[1], int(sys.argv[2])
    config = Config(particles=30, sweeps=3, schedule=Schedule(.98))
    if Path(path).exists():
        session = load_checkpoint(build_model(), config, path)
    else:
        session = AnnealSession(build_model(), config, seed=99)
    session.advance(max_proposals=allowance)
    save_checkpoint(session, path)
    pending = session.pending
    print(f"relay={session.relays[-1].relay_id} allowance={session.relays[-1].allowance} "
          f"proposed={session.relays[-1].proposed} accepted={session.relays[-1].accepted} "
          f"stages={len(session.result.stages)} reason={session.result.reason} "
          f"pending_attempted={0 if pending is None else pending.attempted} "
          f"temperature={session.result.temperature}")


if __name__ == '__main__':
    main()
