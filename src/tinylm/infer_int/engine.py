"""Integer-only reference inference (NumPy). This is the article's truth.

The firmware must reproduce this module bit for bit; `tests/test_golden_host.py`
compiles the C kernel on the host and compares outputs for every sentence of the
golden set. Accuracy of the quantized model is measured here, never on the float
model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..quant.quantize import QuantizedModel
from . import ops


class MaskSource(Protocol):
    """Minimal grammar interface (tinylm.grammar.Grammar and models.base.Grammar)."""

    eos: int
    vocab: object

    def mask(self, step: int, intent_token: str | None = None) -> list[int]: ...


class IntEngine:
    def __init__(self, model: QuantizedModel) -> None:
        self.q = model
        self.meta = model.meta
        self.exp_lut = np.array(
            [
                max(1, int(round(255.0 * np.exp(-k / self.meta["exp_lut_divisor"]))))
                for k in range(256)
            ],
            dtype=np.int64,
        )
        self.exp_lut[0] = 255

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> IntEngine:
        return cls(QuantizedModel.load(path))

    # -- building blocks -------------------------------------------------
    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        mult, shift = self.q.requant[name]
        return ops.linear(x, self.q.weights[name], self.q.biases[name], mult, shift)

    def _embed(self, ids: list[int]) -> np.ndarray:
        table = self.q.weights["tok"]
        idx = np.clip(np.array(ids, dtype=np.int64), 0, table.shape[0] - 1)
        x = table[idx].copy()
        if "pos" in self.q.weights:
            pos = self.q.weights["pos"][: len(ids)]
            x = ops.sat_add(x, pos)
        if "emb" in self.q.requant:
            mult, shift = self.q.requant["emb"]
            x = ops.requant(x, mult, shift)
        return x

    # -- forward passes --------------------------------------------------
    def forward(self, ids: list[int]) -> np.ndarray:
        if self.q.kind == "transformer":
            return self._forward_transformer(ids)
        if self.q.kind == "mlp":
            return self._forward_mlp(ids)
        raise ValueError(f"unsupported kind {self.q.kind!r}")

    def _forward_transformer(self, ids: list[int]) -> np.ndarray:
        d = int(self.meta["d_model"])
        heads = int(self.meta["n_heads"])
        d_head = d // heads
        seq = len(ids)
        x = self._embed(ids)
        factor = int(self.meta.get("norm_factor", 2))
        for layer in range(int(self.meta["n_layers"])):
            prefix = f"L{layer}"
            hidden = ops.rmsnorm(x, self.q.weights[f"{prefix}.norm1"], factor)
            q = self._linear(hidden, f"{prefix}.q").reshape(seq, heads, d_head).transpose(1, 0, 2)
            k = self._linear(hidden, f"{prefix}.k").reshape(seq, heads, d_head).transpose(1, 0, 2)
            v = self._linear(hidden, f"{prefix}.v").reshape(seq, heads, d_head).transpose(1, 0, 2)
            att_mult, att_shift = self.q.requant[f"{prefix}.att"]
            out_mult, out_shift = self.q.requant[f"{prefix}.attn"]
            context = np.zeros((seq, heads, d_head), dtype=np.int8)
            for h in range(heads):
                scores = (q[h].astype(np.int32) @ k[h].astype(np.int32).T).astype(np.int32)
                s8 = ops.requant(scores, att_mult, att_shift)
                # causal mask: j > i is never attended
                masked = np.full((seq, seq), np.int8(-127), dtype=np.int8)
                for i in range(seq):
                    masked[i, : i + 1] = s8[i, : i + 1]
                weights = ops.softmax_int(masked, self.exp_lut)  # [T, T]
                ctx = (weights @ v[h].astype(np.int64)).astype(np.int32)  # int64 products
                context[:, h, :] = ops.requant(ctx, out_mult, out_shift)
            flat = context.reshape(seq, d)
            branch = self._linear(flat, f"{prefix}.proj")
            residual = ops.requant(x, *self.q.requant[f"{prefix}.res"])
            x = ops.rmsnorm(
                ops.sat_add(residual, branch), self.q.weights[f"{prefix}.post1"], factor
            )
            hidden = ops.rmsnorm(x, self.q.weights[f"{prefix}.norm2"], factor)
            hidden = ops.relu(self._linear(hidden, f"{prefix}.fc1"))
            branch = self._linear(hidden, f"{prefix}.fc2")
            residual = ops.requant(x, *self.q.requant[f"{prefix}.res"])
            x = ops.rmsnorm(
                ops.sat_add(residual, branch), self.q.weights[f"{prefix}.post2"], factor
            )
        return self._linear(x, "head")

    def _forward_mlp(self, ids: list[int]) -> np.ndarray:
        seq = len(ids)
        x = self._embed(ids)
        total = x.astype(np.int32).sum(axis=0)
        pooled = np.empty_like(x[0])
        for dim in range(x.shape[1]):
            pooled[dim] = ops.div_floor(int(total[dim]) + seq // 2, seq)
        pooled = np.clip(pooled, -127, 127).astype(np.int8)
        return np.stack([self._linear(pooled, f"H{head}") for head in range(3)])

    # -- decoding --------------------------------------------------------
    def decode(
        self,
        ids: list[int],
        grammar: MaskSource,
        max_tokens: int = 3,
    ) -> list[str]:
        """Greedy decoding with the grammar mask; same algorithm as the firmware."""
        out: list[str] = []
        intent: str | None = None
        if self.q.kind == "transformer":
            prompt = list(ids)
            for step in range(max_tokens):
                allowed = grammar.mask(step, intent)
                if not allowed:
                    break
                logits = self.forward(prompt[-int(self.meta["ctx"]) :])[-1]
                chosen = _argmax_allowed(logits, allowed)
                token = grammar.vocab.token(chosen)  # type: ignore[attr-defined]
                if chosen == grammar.eos:
                    break
                out.append(token)
                if step == 0:
                    intent = token
                prompt.append(chosen)
            return out
        logits = self.forward(ids)
        for step in range(max_tokens):
            allowed = grammar.mask(step, intent)
            if not allowed:
                break
            chosen = _argmax_allowed(logits[step], allowed)
            token = grammar.vocab.token(chosen)  # type: ignore[attr-defined]
            if chosen == grammar.eos:
                break
            out.append(token)
            if step == 0:
                intent = token
        return out


def _argmax_allowed(logits: np.ndarray, allowed: list[int]) -> int:
    """Argmax restricted to `allowed`, ties broken by the lowest token id."""
    best = -(10**9)
    best_id = allowed[0]
    for token in sorted(allowed):
        value = int(logits[token])
        if value > best:
            best = value
            best_id = token
    return best_id


def evaluate(engine: IntEngine, rows: list[dict], grammar: MaskSource) -> dict:
    """Quantized accuracy: the numbers the device would produce, measured exactly."""
    exact = 0
    intent_ok = 0
    invalid = 0
    for row in rows:
        predicted = engine.decode(row["input_ids"], grammar, 3)
        if predicted == row["target"]:
            exact += 1
        if predicted and predicted[0] == row["target"][0]:
            intent_ok += 1
    total = max(len(rows), 1)
    return {
        "n": float(len(rows)),
        "exact_match": exact / total,
        "intent_accuracy": intent_ok / total,
        "invalid_rate": invalid / total,
    }
