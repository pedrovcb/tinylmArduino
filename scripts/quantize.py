#!/usr/bin/env python
"""Quantize a trained run (PTQ) and write runs/<model>/model_q.npz.

    python scripts/quantize.py --model config/models/lm-r3-8b-d16-l1.yaml

Requires the [train] extra: the quantization constants are derived from a
calibration pass over the training split, using the float model.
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        print("PyTorch is missing: install the [train] extra first.", file=sys.stderr)
        return 2

    from tinylm.config import load_task
    from tinylm.data.tokenizer import Vocab
    from tinylm.infer_int.engine import IntEngine, evaluate
    from tinylm.models.base import Grammar
    from tinylm.models.spec import load_model_spec
    from tinylm.quant.quantize import calibrate, quantize_model
    from tinylm.train.loop import build_model, load_dataset

    spec = load_model_spec(args.model)
    run_dir = Path(args.runs) / spec.id
    if not (run_dir / "model.pt").exists():
        print(f"no trained model at {run_dir}/model.pt", file=sys.stderr)
        return 2
    data = load_dataset(args.data)
    vocab = Vocab.load(run_dir / "vocab.json")
    model = build_model(spec, vocab.size)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    model.eval()
    if hasattr(model, "fold_constants"):
        model.fold_constants()  # burn the fixed gains into the weights first

    batches = []
    for start in range(0, len(data["train"]), args.batch_size):
        chunk = data["train"][start : start + args.batch_size]
        ids = [row["input_ids"][: spec.ctx] for row in chunk]
        padded = [row + [0] * (spec.ctx - len(row)) for row in ids]
        batches.append(torch.tensor(padded, dtype=torch.long))

    calib = calibrate(model, batches, spec)
    quantized = quantize_model(model, spec, vocab.size, calib)
    out = run_dir / "model_q.npz"
    quantized.save(out)

    # Quantized accuracy is measured with the integer reference, not the float
    # model: these are the numbers the device is expected to reproduce.
    task = load_task()
    engine = IntEngine(quantized)
    grammar = Grammar(task, vocab)
    quantized_metrics = {
        split: evaluate(engine, data[split], grammar) for split in ("val", "test", "ood")
    }

    report = {
        "model": spec.id,
        "bits": spec.bits,
        "vocab_size": vocab.size,
        "s_act": quantized.s_act,
        "weight_bytes": quantized.weight_bytes(),
        "tensors": len(quantized.weights),
        "multipliers": {k: list(v) for k, v in quantized.requant.items()},
        "quantized": quantized_metrics,
        "splits": quantized_metrics,
    }
    (run_dir / "quant.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"model        : {spec.id} ({spec.bits}-bit)")
        print(f"vocab        : {vocab.size}")
        print(f"s_act        : {quantized.s_act:.6f}")
        print(f"weights      : {quantized.weight_bytes()} bytes")
        print(f"tensors      : {len(quantized.weights)}")
        for split, result in quantized_metrics.items():
            print(
                f"{split:<13}: exact {result['exact_match']:.3f}  "
                f"intent {result['intent_accuracy']:.3f}"
            )
        print(f"written      : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
