"""Drive the worker across separate OS processes and compare with continuous run."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from annealcensus import AnnealSession, Config, Potential, Prior, Target, load_checkpoint
from annealcensus.schedule import Schedule

HERE = Path(__file__).resolve().parent
CKPT = Path('/tmp/cross-process-checkpoint.json')


def build_model():
    return Target(Prior((.35, .5, .55, .6)),
                  Potential((-1, 3, -2, 2), ((0, 2, 4), (1, 3, 2))))


def main():
    if CKPT.exists():
        CKPT.unlink()
    config = Config(particles=30, sweeps=3, schedule=Schedule(.98))
    # Irregular allowances including zero and values landing inside a particle.
    allowances = [7, 0, 13, 1, 90, 5, 0, 2, 100000]
    for allowance in allowances:
        completed = subprocess.run(
            [sys.executable, str(HERE / 'worker.py'), str(CKPT), str(allowance)],
            check=True, capture_output=True, text=True)
        print(completed.stdout.strip())

    session = load_checkpoint(build_model(), config, CKPT)
    reference = AnnealSession(build_model(), config, seed=99).advance()
    assert session.result == reference, 'cross-process result differs from continuous run'

    # Relay usage is visible by stable identity across every process boundary.
    for entry in session.usage():
        assert entry.proposed <= entry.allowance
        assert 0 <= entry.accepted <= entry.proposed
        print(f"usage relay={entry.relay_id} allowance={entry.allowance} "
              f"proposed={entry.proposed} accepted={entry.accepted} "
              f"completed_cum={entry.completed_cumulative} next_cum={entry.next_stage_cumulative}")
    total = sum(entry.proposed for entry in session.usage())
    assert total == sum(stage.proposed for stage in reference.stages)
    assert total <= config.budget.proposals
    print('\ncross-process handoff matches continuous run exactly')


if __name__ == '__main__':
    main()
