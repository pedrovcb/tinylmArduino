#!/usr/bin/env python
"""Build the Markdown report (and figures) for one run.

    python scripts/make_report.py --latest
    python scripts/make_report.py --run results/raw/sim/<model>/<run>/run.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinylm.report.build import build_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--pdf", action="store_true", help="optional, needs pandoc/weasyprint")
    args = parser.parse_args(argv)
    if not args.run and not args.latest:
        parser.error("pass --run or --latest")
    target = build_report(run_manifest=args.run, latest=args.latest)
    print(target)
    if args.pdf:
        import shutil
        import subprocess

        if shutil.which("pandoc"):
            subprocess.run(
                ["pandoc", str(target / "report.md"), "-o", str(target / "report.pdf")], check=True
            )
            print(target / "report.pdf")
        else:
            print("pandoc not found: report.pdf skipped, report.md is ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
