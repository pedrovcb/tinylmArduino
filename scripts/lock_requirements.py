#!/usr/bin/env python
"""Convert a `pip install --dry-run --report` JSON file into a hashed lock file.

Usage:
    pip install --dry-run --ignore-installed --report report.json -r requirements.txt
    python scripts/lock_requirements.py report.json > requirements.lock
"""

from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    report = json.load(open(argv[1], encoding="utf-8"))
    lines: list[str] = []
    for entry in report["install"]:
        meta = entry["metadata"]
        name, version = meta["name"], meta["version"]
        digests = entry["download_info"].get("archive_info", {}).get("hashes", {})
        sha = digests.get("sha256") or next(iter(digests.values())).split(":")[-1]
        lines.append(f"{name}=={version} --hash=sha256:{sha}")
    lines.sort(key=str.lower)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
