#!/usr/bin/env python
"""Export a quantized model as C headers for firmware/common.

    python scripts/export_c.py --model config/models/lm-r3-8b-d16-l1.yaml
    python scripts/export_c.py --model config/models/lm-r3-8b-d16-l1.yaml --allow-overflow

The static budget check runs before anything is written: a model that cannot fit
the target board stops here with a clear message. ``--allow-overflow`` exports
anyway so the limit can be measured and reported (the R3 case of the paper).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", default=str(ROOT / "data" / "generated"))
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--out", default=str(ROOT / "firmware" / "generated"))
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    parser.add_argument("--board", default=None, help="override the board profile")
    parser.add_argument("--allow-overflow", action="store_true")
    parser.add_argument("--golden-test", type=int, default=40)
    parser.add_argument("--golden-ood", type=int, default=20)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    from tinylm.boards import load_board
    from tinylm.config import load_task
    from tinylm.data.tokenizer import Vocab
    from tinylm.export.budget import check, estimate
    from tinylm.export.c_header import write_headers
    from tinylm.grammar import Grammar
    from tinylm.models.spec import load_model_spec
    from tinylm.quant.quantize import QuantizedModel
    from tinylm.train.loop import load_dataset

    spec = load_model_spec(args.model)
    run_dir = Path(args.runs) / spec.id
    quantized_path = run_dir / "model_q.npz"
    if not quantized_path.exists():
        print(
            f"no quantized model at {quantized_path}; run scripts/quantize.py first",
            file=sys.stderr,
        )
        return 2

    board = load_board(args.board or spec.board)
    model = QuantizedModel.load(quantized_path)
    budget = estimate(model, board)
    try:
        check(budget, allow_overflow=args.allow_overflow)
    except Exception as exc:  # BudgetError, keep the CLI exit code simple
        print(f"budget check failed: {exc}", file=sys.stderr)
        return 3

    task = load_task()
    vocab = Vocab.load(run_dir / "vocab.json")
    grammar = Grammar(task, vocab)
    out_dir = Path(args.out) / spec.id
    paths = write_headers(model, grammar, budget.to_dict(), out_dir)

    data = load_dataset(args.data)
    golden_rows = data["test"][: args.golden_test] + data["ood"][: args.golden_ood]
    golden = [
        {"text": row["text"], "input_ids": row["input_ids"], "target": row["target"]}
        for row in golden_rows
    ]

    if args.artifacts:
        target = Path(args.artifacts) / spec.id
        headers_dir = target / "headers"
        headers_dir.mkdir(parents=True, exist_ok=True)
        for path in paths.values():
            (headers_dir / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        (headers_dir / "budget.json").write_text(
            json.dumps(budget.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (target / "golden.json").write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")

    if not args.quiet:
        print(f"model        : {spec.id} ({model.meta['bits']}-bit {model.meta['kind']})")
        print(f"board        : {board.id} ({board.fqbn})")
        print(f"weights      : {budget.weights_bytes} B")
        print(f"flash (est.) : {budget.flash_estimate} / {budget.flash_app_max} B")
        print(f"sram (work)  : {budget.sram_working} / {budget.sram_budget} B")
        print(f"fits         : flash={budget.fits_flash} sram={budget.fits_sram}")
        print(f"headers      : {out_dir}")
        if args.artifacts:
            print(f"artifacts    : {Path(args.artifacts) / spec.id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
