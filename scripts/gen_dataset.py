#!/usr/bin/env python
"""Generate data/generated/{train,val,test,ood}.jsonl from the phrase templates.

    python scripts/gen_dataset.py --language en
    python scripts/gen_dataset.py --language pt-br --out data/generated/pt-br

Deterministic: the same config, templates and seed always produce byte-identical
files, and manifest.json records the sha256 of each split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinylm.config import load_task  # noqa: E402
from tinylm.data.dataset import generate, write_dataset  # noqa: E402
from tinylm.data.templates import load_templates  # noqa: E402
from tinylm.paths import CONFIG, TEMPLATES  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG / "task.yaml"))
    parser.add_argument("--templates", default=None, help="default: data/templates/<language>.yaml")
    parser.add_argument("--language", default="en", choices=["en", "pt-br"])
    parser.add_argument("--out", default=None, help="default: data/generated (or .../<language>)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--noise", type=float, default=0.10)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    task = load_task(args.config)
    templates_path = Path(args.templates) if args.templates else TEMPLATES / f"{args.language}.yaml"
    templates = load_templates(templates_path, language=args.language)
    seed = task.seed if args.seed is None else args.seed
    rows = generate(task, templates, seed=seed, noise_rate=args.noise)
    out = Path(args.out) if args.out else ROOT / "data" / "generated"
    if args.language != "en" and args.out is None:
        out = out / args.language
    manifest = write_dataset(
        rows,
        out,
        task=task,
        templates=templates,
        seed=seed,
        noise_rate=args.noise,
    )
    if not args.quiet:
        print(f"language      : {manifest['language']}")
        print(f"templates     : {len(templates)} ({templates_path.name})")
        print(f"vocab size    : {manifest['vocab_size']}")
        for split, info in manifest["splits"].items():
            print(f"{split:<13} : {info['lines']:5d} lines  sha256={info['sha256'][:12]}")
        print(f"written to    : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
