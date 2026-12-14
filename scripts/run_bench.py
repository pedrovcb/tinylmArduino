#!/usr/bin/env python
"""Run the benchmark protocol on a board (or the simulator) and save CSVs.

    python scripts/run_bench.py --board sim --suite smoke
    python scripts/run_bench.py --board uno_r4_minima --suite standard --port /dev/ttyACM0

This is the same code path as `tinylm run`; the script exists for scripting.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinylm.cli import main  # noqa: E402


def run(argv: list[str]) -> int:
    return main(["run", *argv])


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
