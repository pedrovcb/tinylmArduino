"""Quantized model container and the integer contract helpers.

This module is deliberately **torch-free**: it is imported by the integer
reference, the exporter and the benchmark, all of which must work on a machine
that only installed the [bench] extra (docs/architecture.md §13.3). The training
side of quantization lives in `tinylm.quant.quantize`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAX_SHIFT = 40
EXP_LUT_SIZE = 256
EXP_LUT_DIVISOR = 24.0

_LINEAR_PARTS = {"q", "k", "v", "proj", "fc1", "fc2", "head"}


def is_packed_weight(name: str, bits: int) -> bool:
    """True when this tensor is packed into nibbles in the 4-bit export.

    Embeddings and RMSNorm gains stay 8-bit: the kernel reads them byte by byte
    (``TINYLM_TOK``/``TINYLM_POS``/``layer->norm1``), so packing them would make
    the firmware disagree with the integer reference.
    """
    if bits != 4:
        return False
    return name in {"H0", "H1", "H2"} or name.split(".")[-1] in _LINEAR_PARTS


def exp_lut() -> np.ndarray:
    """exp(-k/24) mapped to 1..255; index 0 is the maximum (255)."""
    table = np.array(
        [max(1, int(round(255.0 * math.exp(-k / EXP_LUT_DIVISOR)))) for k in range(EXP_LUT_SIZE)],
        dtype=np.int32,
    )
    table[0] = 255
    return table


def requant_params(ratio: float, max_shift: int = MAX_SHIFT) -> tuple[int, int]:
    """Return (mult, shift) for ``y = (acc * mult + 2^(shift-1)) >> shift``."""
    if ratio <= 0:
        raise ValueError(f"requant ratio {ratio!r} must be positive")
    exponent = math.floor(math.log2(ratio))
    shift = min(max_shift, max(1, 30 - exponent))
    mult = int(round(ratio * (1 << shift)))
    while mult >= (1 << 31) and shift > 1:
        shift -= 1
        mult = int(round(ratio * (1 << shift)))
    if mult <= 0:
        raise ValueError(f"requant ratio {ratio!r} collapsed to zero")
    if mult >= (1 << 31):
        raise ValueError(f"requant multiplier {mult} does not fit int32")
    return mult, shift


@dataclass
class QuantizedModel:
    meta: dict
    s_act: float
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    scales: dict[str, float] = field(default_factory=dict)
    biases: dict[str, np.ndarray] = field(default_factory=dict)
    requant: dict[str, tuple[int, int]] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "meta": np.array(json.dumps(self.meta)),
            "s_act": np.float64(self.s_act),
            "exp_lut": exp_lut(),
        }
        for name, value in self.weights.items():
            payload[f"w__{name}"] = value
        for name, value in self.scales.items():
            payload[f"s__{name}"] = np.float64(value)
        for name, value in self.biases.items():
            payload[f"b__{name}"] = value
        for name, (mult, shift) in self.requant.items():
            payload[f"m__{name}"] = np.int64(mult)
            payload[f"sh__{name}"] = np.int64(shift)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> QuantizedModel:
        with np.load(Path(path), allow_pickle=False) as data:
            model = cls(meta=json.loads(str(data["meta"].item())), s_act=float(data["s_act"]))
            for key in data.files:
                if key.startswith("w__"):
                    model.weights[key[3:]] = data[key].astype(np.int8)
                elif key.startswith("s__"):
                    model.scales[key[3:]] = float(data[key])
                elif key.startswith("b__"):
                    model.biases[key[3:]] = data[key].astype(np.int32)
                elif key.startswith("m__"):
                    name = key[3:]
                    model.requant[name] = (int(data[key]), int(data[f"sh__{name}"]))
        return model

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def kind(self) -> str:
        return self.meta["kind"]

    @property
    def vocab_size(self) -> int:
        return int(self.meta["vocab_size"])

    def weight_bytes(self) -> int:
        total = 0
        for name, value in self.weights.items():
            total += (
                (value.size + 1) // 2 if is_packed_weight(name, self.meta["bits"]) else value.size
            )
        return total
