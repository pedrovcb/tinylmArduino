"""Model specifications, loaded from config/models/*.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import load_yaml


@dataclass
class ModelSpec:
    id: str
    kind: str                      # transformer | mlp | gru
    board: str                     # board profile id (config/boards)
    d_model: int
    n_layers: int = 1
    n_heads: int = 2
    d_ff: int = 0                  # 0 -> 4 * d_model
    ctx: int = 12
    bits: int = 8                  # 8 or 4
    quant: str = "ptq"             # ptq | qat
    seed: int = 0
    lr: float = 2e-3
    epochs: int = 40
    batch_size: int = 32
    weight_decay: float = 0.01
    dropout: float = 0.0
    label_smoothing: float = 0.0
    early_stop_patience: int = 10
    extra: dict[str, Any] = field(default_factory=dict)
    source: Path | None = None

    def __post_init__(self) -> None:
        if self.d_ff <= 0:
            self.d_ff = 4 * self.d_model
        if self.n_heads <= 0:
            self.n_heads = 1
        if self.d_model % self.n_heads:
            raise ValueError(f"{self.id}: d_model={self.d_model} not divisible by {self.n_heads} heads")
        if self.kind not in {"transformer", "mlp", "gru"}:
            raise ValueError(f"{self.id}: unknown kind {self.kind!r}")
        if self.bits not in (4, 8):
            raise ValueError(f"{self.id}: bits must be 4 or 8")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source: Path | None = None) -> ModelSpec:
        known = {f for f in cls.__dataclass_fields__ if f not in {"extra", "source"}}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(**kwargs, extra=extra, source=source)

    def param_count(self, vocab_size: int) -> int:
        """Analytic parameter count, used for the export budget check."""
        d, v, ctx = self.d_model, vocab_size, self.ctx
        emb = v * d + ctx * d
        if self.kind == "transformer":
            per_layer = 4 * d * d + d + 2 * d * self.d_ff + self.d_ff + d
            out = v * d + v
            return emb + self.n_layers * per_layer + out
        if self.kind == "mlp":
            return emb + 3 * (v * d + v)
        # GRU: 3 gates, each with input and recurrent weights + biases
        gru = 3 * (d * d + d * d + 2 * d)
        return emb + gru + 3 * (v * d + v)


def load_model_spec(path: str | Path) -> ModelSpec:
    path = Path(path)
    return ModelSpec.from_dict(load_yaml(path), source=path)
