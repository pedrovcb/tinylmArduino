#!/usr/bin/env python
"""Package the trained ladder into artifacts/ (what a bench-only machine uses).

    python scripts/pack_artifacts.py

For every model in config/models/*.yaml this copies the quantized weights, the
generated headers, the metrics and the golden set, then writes a manifest with
the sha256 of every file. Nothing is edited by hand: rerunning reproduces the
same tree (given the same runs/).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=str(ROOT / "config" / "models"))
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    args = parser.parse_args(argv)

    from tinylm.data.dataset import sha256_file

    out_root = Path(args.out)
    manifest: dict[str, dict] = {}
    for spec_path in sorted(Path(args.models).glob("*.yaml")):
        model_id = spec_path.stem
        run_dir = Path(args.runs) / model_id
        if not (run_dir / "model_q.npz").exists():
            print(f"skip {model_id}: no quantized model in {run_dir}")
            continue
        target = out_root / model_id
        target.mkdir(parents=True, exist_ok=True)
        for name in ("model_q.npz", "metrics.json", "quant.json", "spec.json", "vocab.json"):
            source = run_dir / name
            if source.exists():
                shutil.copy2(source, target / name)
        if not (target / "headers" / "model_data.h").exists():
            print(f"warn {model_id}: headers missing, run scripts/export_c.py first")
        files = {}
        for path in sorted(target.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(target))] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        manifest[model_id] = files
        print(f"packed {model_id}: {len(files)} files")

    (out_root).mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(
        json.dumps(
            {
                "generated_by": "scripts/pack_artifacts.py",
                "models": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
