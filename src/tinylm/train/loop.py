"""Training loop shared by every model of the ladder.

CPU only, seconds per epoch: the point is reproducibility, not throughput.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ..config import Task
from ..data.dataset import sha256_file
from ..data.tokenizer import Vocab
from ..models.base import Grammar, decode_heads, greedy_decode_ar
from ..models.spec import ModelSpec

PAD_LABEL = -100


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def read_split(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset(data_dir: str | Path) -> dict[str, list[dict]]:
    data_dir = Path(data_dir)
    return {split: read_split(data_dir / f"{split}.jsonl") for split in ("train", "val", "test", "ood")}


def _target_ids(row: dict, ctx: int) -> list[int]:
    return row["target_ids"][: min(3, ctx)]


def make_batch(rows: list[dict], spec: ModelSpec, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (inputs, labels) for a batch, padded to ctx / 3 positions."""
    if kind == "transformer":
        sequences, labels = [], []
        for row in rows:
            target = _target_ids(row, spec.ctx)
            prompt = row["input_ids"]
            if len(prompt) + len(target) > spec.ctx:
                prompt = prompt[: spec.ctx - len(target)]
            seq = (prompt + target)[: spec.ctx]
            # next-token labels: the last prompt position predicts target[0]
            lab = [PAD_LABEL] * len(seq)
            for i in range(len(prompt) - 1, len(seq) - 1):
                lab[i] = seq[i + 1]
            sequences.append(seq + [0] * (spec.ctx - len(seq)))
            labels.append(lab + [PAD_LABEL] * (spec.ctx - len(lab)))
        return torch.tensor(sequences, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
    inputs, labels = [], []
    for row in rows:
        ids = row["input_ids"][: spec.ctx]
        target = _target_ids(row, spec.ctx)
        target = target + [0] * (3 - len(target))
        inputs.append(ids + [0] * (spec.ctx - len(ids)))
        labels.append([t if t != 0 else PAD_LABEL for t in target])
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


# --------------------------------------------------------------------------
# model factory
# --------------------------------------------------------------------------
def build_model(spec: ModelSpec, vocab_size: int) -> nn.Module:
    if spec.kind == "mlp":
        from ..models.mlp import BagOfWordsMLP

        return BagOfWordsMLP(spec, vocab_size)
    if spec.kind == "transformer":
        from ..models.transformer import TinyTransformer

        return TinyTransformer(spec, vocab_size)
    if spec.kind == "gru":
        from ..models.gru import TinyGRU

        return TinyGRU(spec, vocab_size)
    raise ValueError(f"unknown model kind {spec.kind!r}")


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: nn.Module, rows: list[dict], spec: ModelSpec, grammar: Grammar) -> dict:
    model.eval()
    exact = 0
    intents_ok = 0
    invalid = 0
    predictions: list[list[str]] = []
    for row in rows:
        if spec.kind == "transformer":
            predicted = greedy_decode_ar(model, row["input_ids"], grammar, spec.ctx, 3)
        else:
            logits = model(torch.tensor([row["input_ids"][: spec.ctx]], dtype=torch.long))
            predicted = decode_heads(logits[0], grammar)
        predictions.append(predicted)
        if predicted == row["target"]:
            exact += 1
        if predicted and predicted[0] == row["target"][0]:
            intents_ok += 1
        if predicted and predicted[0] != "UNKNOWN":
            try:
                grammar.task.intent(predicted[0])
                if len(predicted) > 1:
                    grammar.task.parse_arg_token(predicted[1])
            except (KeyError, ValueError):
                invalid += 1
    n = max(len(rows), 1)
    return {
        "n": float(len(rows)),
        "exact_match": exact / n,
        "intent_accuracy": intents_ok / n,
        "invalid_rate": invalid / n,
        "predictions": predictions,
    }


def _teacher_forced_accuracy(
    model: nn.Module, rows: list[dict], spec: ModelSpec, vocab_size: int
) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(rows), 64):
            inputs, labels = make_batch(rows[start : start + 64], spec, spec.kind)
            logits = model(inputs)
            preds = logits.argmax(dim=-1)
            mask = labels != PAD_LABEL
            correct += int(((preds == labels) & mask).sum())
            total += int(mask.sum())
    return correct / max(total, 1)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(
    spec: ModelSpec,
    task: Task,
    data_dir: str | Path,
    run_dir: str | Path,
    *,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    seed = spec.seed if seed is None else seed
    torch.manual_seed(seed)
    random.seed(seed)

    data_dir = Path(data_dir)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset(data_dir)
    vocab = Vocab.load(data_dir / "vocab.json")
    grammar = Grammar(task, vocab)

    model = build_model(spec, vocab.size)
    optim = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_LABEL, label_smoothing=spec.label_smoothing)

    rng = random.Random(seed)
    train_rows = data["train"]
    best = {"exact_match": -1.0, "epoch": -1, "state": None}
    history: list[dict] = []
    started = time.time()

    for epoch in range(1, spec.epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(order), spec.batch_size):
            chunk = [train_rows[i] for i in order[start : start + spec.batch_size]]
            inputs, labels = make_batch(chunk, spec, spec.kind)
            logits = model(inputs)
            loss = loss_fn(logits.reshape(-1, vocab.size), labels.reshape(-1))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            epoch_loss += float(loss.item())
            batches += 1

        val = evaluate(model, data["val"], spec, grammar)
        memory = {"epoch": epoch, "loss": epoch_loss / max(batches, 1), **{
            k: v for k, v in val.items() if k != "predictions"
        }}
        history.append(memory)
        if verbose:
            print(
                f"epoch {epoch:3d}  loss {memory['loss']:.4f}  "
                f"val exact {val['exact_match']:.3f}  intent {val['intent_accuracy']:.3f}"
            )
        if val["exact_match"] > best["exact_match"]:
            best = {
                "exact_match": val["exact_match"],
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }
        elif epoch - best["epoch"] >= spec.early_stop_patience:
            if verbose:
                print(f"early stop at epoch {epoch} (best {best['epoch']})")
            break

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    torch.save(model.state_dict(), run_dir / "model.pt")

    metrics = {
        "model": spec.id,
        "spec": {k: v for k, v in asdict(spec).items() if k not in {"extra", "source"}},
        "seed": seed,
        "vocab_size": vocab.size,
        "params": int(sum(p.numel() for p in model.parameters())),
        "best_epoch": best["epoch"],
        "train_seconds": round(time.time() - started, 2),
        "data_sha256": {
            split: sha256_file(data_dir / f"{split}.jsonl") for split in data
        },
        "teacher_forced": {
            "val": _teacher_forced_accuracy(model, data["val"], spec, vocab.size),
        },
        "splits": {},
        "history": history,
    }
    for split in ("val", "test", "ood"):
        result = evaluate(model, data[split], spec, grammar)
        metrics["splits"][split] = {
            k: v for k, v in result.items() if k != "predictions"
        }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "spec.json").write_text(
        json.dumps({**asdict(spec), "source": None}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    vocab.save(run_dir / "vocab.json")
    return metrics
