#!/usr/bin/env python3
"""Convenience entry point for the replica-exchange scheduler/reconciler.

Equivalent to:

    python3 -m annealcensus.replica_exchange <command> [options]

This wrapper also works when Python is started in isolated mode with the
script path, because it explicitly adds the repository root to ``sys.path``.
"""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from annealcensus.replica_exchange import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
