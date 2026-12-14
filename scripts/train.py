#!/usr/bin/env python
"""Train one model of the ladder.

    python scripts/train.py --model config/models/b1-mlp-r3-8b-d16.yaml
    python scripts/train.py --model config/models/lm-r3-8b-d16-l1.yaml --epochs 60

Requires the [train] extra (PyTorch). Results go to runs/<model_id>/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="config/models/<id>.yaml")
    parser.add_argument("--config", default=str(ROOT / "config" / "task.yaml"))
    parser.add_argument("--data", default=str(ROOT / "data" / "generated"))
    parser.add_argument("--out", default=str(ROOT / "runs"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        print(
            "PyTorch is not installed. Training needs the [train] extra:\n"
            "  .venv/bin/pip install -e '.[train]'",
            file=sys.stderr,
        )
        return 2

    from tinylm.config import load_task
    from tinylm.models.spec import load_model_spec
    from tinylm.paths import RUNS
    from tinylm.train.loop import train

    task = load_task(args.config)
    spec = load_model_spec(args.model)
    if args.epochs is not None:
        spec.epochs = args.epochs
    if args.seed is not None:
        spec.seed = args.seed
    out = Path(args.out) if args.out != str(ROOT / "runs") else RUNS
    run_dir = out / spec.id
    metrics = train(spec, task, args.data, run_dir, seed=args.seed, verbose=not args.quiet)
    if not args.quiet:
        print(f"\nmodel   : {spec.id}")
        print(f"params  : {metrics['params']}")
        print(
            f"best    : epoch {metrics['best_epoch']} (val exact {metrics['splits']['val']['exact_match']:.3f})"
        )
        for split in ("val", "test", "ood"):
            m = metrics["splits"][split]
            print(
                f"{split:<7} : exact {m['exact_match']:.3f}  intent {m['intent_accuracy']:.3f}  "
                f"invalid {m['invalid_rate']:.3f}"
            )
        print(f"run dir : {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
