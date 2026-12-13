"""Load a trained run and predict commands from raw text.

This is the Python-side reference used by the tests and by the report when it
needs to show what the float model would answer; the device path is the integer
reference in `tinylm.infer_int`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import Task
from ..data.tokenizer import Tokenizer, Vocab
from .base import Grammar, decode_heads, greedy_decode_ar
from .spec import ModelSpec


@dataclass
class Predictor:
    spec: ModelSpec
    model: torch.nn.Module
    vocab: Vocab
    tokenizer: Tokenizer
    grammar: Grammar

    @classmethod
    def load(cls, run_dir: str | Path, task: Task) -> Predictor:
        from ..train.loop import build_model

        run_dir = Path(run_dir)
        spec_raw = json.loads((run_dir / "spec.json").read_text(encoding="utf-8"))
        spec_raw.pop("source", None)
        spec = ModelSpec.from_dict(spec_raw)
        vocab = Vocab.load(run_dir / "vocab.json")
        model = build_model(spec, vocab.size)
        state = torch.load(run_dir / "model.pt", map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        return cls(
            spec=spec,
            model=model,
            vocab=vocab,
            tokenizer=Tokenizer(vocab, task.max_input_tokens),
            grammar=Grammar(task, vocab),
        )

    @torch.no_grad()
    def predict(self, text: str) -> list[str]:
        ids = self.tokenizer.encode(text)
        if self.spec.kind == "transformer":
            return greedy_decode_ar(self.model, ids, self.grammar, self.spec.ctx, 3)
        logits = self.model(torch.tensor([ids], dtype=torch.long))
        return decode_heads(logits[0], self.grammar)

    def command(self, text: str) -> str:
        """Render the predicted tokens as the paper renders commands: "FWD 30"."""
        tokens = self.predict(text)
        if not tokens:
            return ""
        intent = tokens[0]
        if len(tokens) > 1 and tokens[0] != "UNKNOWN":
            grid_name, value = self.grammar.task.parse_arg_token(tokens[1])
            return f"{intent} {value}"
        return intent
