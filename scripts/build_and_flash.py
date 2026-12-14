#!/usr/bin/env python
"""Compile (and optionally upload) a sketch with the pinned arduino-cli.

    python scripts/build_and_flash.py --board uno_r4_minima --model lm-r4-8b-d48-l2
    python scripts/build_and_flash.py --board uno_r3 --model lm-r3-8b-d16-l1 --dry-run

The compiler report (flash/SRAM) is saved under results/build/<board>/<model>/,
because those numbers go into the paper's table.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FLASH_RE = re.compile(r"Sketch uses (\d+) bytes.*?Maximum is (\d+) bytes", re.S)
SRAM_RE = re.compile(r"Global variables use (\d+) bytes.*?leaving (\d+) bytes", re.S)


def sketch_for(board) -> Path:
    family_sketch = {"avr": "sketch_r3", "renesas": "sketch_r4", "esp32": "sketch_r4"}
    return ROOT / "firmware" / family_sketch[board.family]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--arduino-cli", default="arduino-cli")
    parser.add_argument(
        "--headers",
        default=None,
        help="directory with model_config.h/model_data.h "
        "(default: firmware/generated/<model>, then artifacts/<model>/headers)",
    )
    args = parser.parse_args(argv)

    from tinylm.boards import load_board
    from tinylm.device import CommandPlan, check_allowed
    from tinylm.paths import RESULTS
    from tinylm.paths import ROOT as ROOT_PATH
    from tinylm.toolchain import cli_prefix, subprocess_env

    board = load_board(args.board)
    candidates = [
        Path(args.headers).resolve() if args.headers else None,
        ROOT_PATH / "firmware" / "generated" / args.model,
        ROOT_PATH / "artifacts" / args.model / "headers",
    ]
    headers = next(
        (path for path in candidates if path and (path / "model_config.h").exists()), None
    )
    if headers is None:
        print(
            "missing headers for "
            f"{args.model}; looked in: "
            + ", ".join(str(path) for path in candidates if path)
            + ". Run scripts/export_c.py (or use the committed artifacts/).",
            file=sys.stderr,
        )
        return 2
    sketch = sketch_for(board)
    build_dir = ROOT_PATH / "build" / board.id / args.model
    out_dir = RESULTS / "build" / board.id / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = (
        [args.arduino_cli]
        if args.arduino_cli != "arduino-cli"
        else (cli_prefix() or ["arduino-cli"])
    )
    compile_plan = CommandPlan(
        [
            *prefix,
            "compile",
            # arduino-cli caches by sketch + FQBN, not by our header path: without
            # --clean a second model would silently reuse the first model's objects.
            "--clean",
            "--fqbn",
            board.fqbn,
            "--library",
            str(ROOT_PATH / "firmware" / "common"),
            "--output-dir",
            str(build_dir),
            str(sketch),
        ],
        f"compile {sketch.name} for {board.fqbn} (writes nothing to the board)",
        writes_device=False,
    )
    check_allowed(compile_plan)
    if args.dry_run:
        print(f"[dry-run] {compile_plan.as_text()}")
        return 0

    # The generated model headers are passed through CPATH: it is an environment
    # variable, so paths with spaces (common on Windows) need no shell quoting.
    env = subprocess_env()
    env["CPATH"] = str(headers) + (os.pathsep + env["CPATH"] if env.get("CPATH") else "")
    result = subprocess.run(compile_plan.argv, capture_output=True, text=True, timeout=900, env=env)
    report = {
        "board": board.id,
        "fqbn": board.fqbn,
        "model": args.model,
        # Provenance: these numbers come from the compiler/linker only. No board
        # was attached, so flash/SRAM here are static sizes, not runtime memory.
        "method": "compiler-only",
        "board_attached": False,
        "command": compile_plan.argv,
        "returncode": result.returncode,
        "flash_bytes": None,
        "flash_max": None,
        "sram_bytes": None,
        "sram_free": None,
        "stdout_tail": result.stdout[-2000:],
        "stderr_tail": result.stderr[-2000:],
    }
    flash = FLASH_RE.search(result.stdout + result.stderr)
    sram = SRAM_RE.search(result.stdout + result.stderr)
    if flash:
        report["flash_bytes"], report["flash_max"] = int(flash.group(1)), int(flash.group(2))
    if sram:
        report["sram_bytes"], report["sram_free"] = int(sram.group(1)), int(sram.group(2))
    (out_dir / "build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if result.returncode != 0:
        print(result.stderr[-2000:], file=sys.stderr)
        print(f"compile failed; report in {out_dir / 'build.json'}", file=sys.stderr)
        return result.returncode
    print(f"compiled: flash={report['flash_bytes']} B  sram={report['sram_bytes']} B  -> {out_dir}")

    if args.upload:
        from tinylm.device import get_adapter

        adapter = get_adapter(board.id, dry_run=False, port=args.port)
        upload = adapter.upload(build_dir)
        print(f"upload ok={upload.ok}")
        if not upload.ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
