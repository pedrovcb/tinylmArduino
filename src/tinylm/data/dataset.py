"""Deterministic dataset generation with template-level splits and an OOD set."""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import Task
from .templates import Template, all_rendered_phrases
from .tokenizer import Tokenizer, Vocab, tokenize

SPLITS = ("train", "val", "test", "ood")


@dataclass
class Row:
    text: str
    tokens: list[str]
    target: list[str]
    template_id: str
    split: str
    language: str
    frame_id: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def _typo(text: str, rng: random.Random) -> str:
    """Delete or duplicate one interior character of one long-enough word."""
    words = text.split()
    candidates = [i for i, w in enumerate(words) if len(w) > 3]
    if not candidates:
        return text
    index = rng.choice(candidates)
    word = words[index]
    pos = rng.randrange(1, len(word) - 1)
    if rng.random() < 0.5:
        word = word[:pos] + word[pos + 1 :]
    else:
        word = word[:pos] + word[pos] + word[pos:]
    words[index] = word
    return " ".join(words)


def add_noise(text: str, rng: random.Random, rate: float) -> str:
    """Light surface noise: case, extra spaces and a single typo."""
    if rng.random() >= rate:
        return text
    choice = rng.random()
    if choice < 0.45:
        return _typo(text, rng)
    if choice < 0.75:
        return unicodedata.normalize("NFKC", text).capitalize()
    return "  ".join(text.split())


def _target(task: Task, template: Template, value: int | None) -> list[str]:
    if template.intent == "UNKNOWN":
        return ["UNKNOWN"]
    return task.target_tokens(template.intent, value)


def generate(
    task: Task,
    templates: list[Template],
    *,
    seed: int | None = None,
    noise_rate: float = 0.10,
) -> dict[str, list[Row]]:
    rng = random.Random(task.seed if seed is None else seed)
    by_split: dict[str, dict[tuple[tuple[str, ...], tuple[str, ...]], Row]] = {
        split: {} for split in SPLITS
    }
    for template in templates:
        if template.split not in by_split:
            raise ValueError(f"unknown split {template.split!r} in template {template.id!r}")
        for text, value in template.expand(task):
            tokens = tokenize(text)
            target = _target(task, template, value)
            row = Row(
                text=text,
                tokens=tokens,
                target=target,
                template_id=template.id,
                split=template.split,
                language=template.language,
                frame_id=template.frame_id or template.id,
            )
            key = (tuple(row.tokens), tuple(row.target))
            by_split[template.split].setdefault(key, row)
            if template.split == "train" and noise_rate > 0:
                noisy = add_noise(text, rng, noise_rate)
                if noisy != text:
                    noisy_tokens = tokenize(noisy)
                    if noisy_tokens:
                        noisy_row = Row(
                            text=noisy,
                            tokens=noisy_tokens,
                            target=target,
                            template_id=template.id,
                            split=template.split,
                            language=template.language,
                            frame_id=template.frame_id or template.id,
                        )
                        by_split[template.split].setdefault(
                            (tuple(noisy_tokens), tuple(target)), noisy_row
                        )
    return {split: list(rows.values()) for split, rows in by_split.items()}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset(
    rows_by_split: dict[str, list[Row]],
    out_dir: str | Path,
    *,
    task: Task,
    templates: list[Template],
    seed: int,
    noise_rate: float,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.build(task, all_rendered_phrases(task, templates))
    vocab.save(out_dir / "vocab.json")
    # The encoded ids are stored too, so the device reference never has to
    # re-derive tokenization at benchmark time.
    tokenizer = Tokenizer(vocab, task.max_input_tokens)
    manifest: dict = {
        "seed": seed,
        "noise_rate": noise_rate,
        "language": templates[0].language if templates else task.default_language,
        "vocab_size": vocab.size,
        "max_input_tokens": task.max_input_tokens,
        "splits": {},
    }
    for split, rows in rows_by_split.items():
        path = out_dir / f"{split}.jsonl"
        lines = []
        for row in rows:
            payload = asdict(row)
            payload["input_ids"] = tokenizer.encode(row.text)
            payload["target_ids"] = tokenizer.encode_target(row.target)
            lines.append(json.dumps(payload, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest["splits"][split] = {
            "file": path.name,
            "lines": len(lines),
            "sha256": sha256_file(path),
            "templates": sorted({row.template_id for row in rows}),
        }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
