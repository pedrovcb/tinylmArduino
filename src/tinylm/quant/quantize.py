"""Post-training quantization with a bit-exact integer contract.

Scheme (documented in docs/model_ladder.md):

* one activation scale for the whole network (`s_act`), int8;
* per-tensor symmetric weight scales (`s_w`), int8 `[-127, 127]` or int4 `[-7, 7]`;
* bias folded into the int32 accumulator: ``b_q = round(b / (s_act * s_w))``;
* one requantization per linear: ``y = clamp((acc * mult + 2^(shift-1)) >> shift)``
  with ``mult/shift ≈ (s_act * s_w) / s_act = s_w``... see :func:`requant_params`.

The multiplier is chosen in ``[2**14, 2**15)`` with a fixed shift of 15, which
keeps the 32-bit accumulator safe while leaving ~15 bits of precision.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..models.spec import ModelSpec

SHIFT = 15
EXP_LUT_SIZE = 256
EXP_LUT_DIVISOR = 24.0


def exp_lut() -> np.ndarray:
    """exp(-k/24) mapped to 1..255; index 0 is the maximum (255)."""
    table = np.array(
        [max(1, int(round(255.0 * math.exp(-k / EXP_LUT_DIVISOR)))) for k in range(EXP_LUT_SIZE)],
        dtype=np.int32,
    )
    table[0] = 255
    return table


MAX_SHIFT = 40  # keeps acc(32-bit) * mult(31-bit) inside int64


def requant_params(ratio: float, max_shift: int = MAX_SHIFT) -> tuple[int, int]:
    """Return (mult, shift) for ``y = (acc * mult + 2^(shift-1)) >> shift``.

    The multiplier is normalized into [2**30, 2**31) so small weight scales still
    keep ~30 bits of precision, while the product stays inside int64.
    """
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

    # -- io --------------------------------------------------------------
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
            meta = json.loads(str(data["meta"].item()))
            model = cls(meta=meta, s_act=float(data["s_act"]))
            for key in data.files:
                if key.startswith("w__"):
                    model.weights[key[3:]] = data[key].astype(np.int8)
                elif key.startswith("s__"):
                    model.scales[key[3:]] = float(data[key])
                elif key.startswith("b__"):
                    model.biases[key[3:]] = data[key].astype(np.int32)
                elif key.startswith("m__"):
                    name = key[3:]
                    shift = int(data[f"sh__{name}"])
                    model.requant[name] = (int(data[key]), shift)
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
        """Bytes on the device (int4 packs two values per byte)."""
        total = 0
        for value in self.weights.values():
            if self.meta["bits"] == 4:
                total += (value.size + 1) // 2
            else:
                total += value.size
        return total


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
def _attach_stats(model: nn.Module) -> tuple[dict[str, float], list]:
    stats: dict[str, float] = {}
    handles = []

    def record(name: str, tensor: torch.Tensor) -> None:
        peak = float(tensor.detach().abs().max().item())
        stats[name] = max(stats.get(name, 0.0), peak)

    def linear_hook(name: str):
        def hook(module, inputs, output):
            record(f"{name}.in", inputs[0])
            record(f"{name}.out", output)

        return hook

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook(name)))
        elif isinstance(module, nn.Embedding):
            handles.append(
                module.register_forward_hook(lambda m, i, o, n=name: record(f"{n}.out", o))
            )
        elif name and module.__class__.__name__ == "Block":
            def block_hook(m, inputs, output, n=name, blk=module):
                x = inputs[0]
                q = blk.q(x)
                k = blk.k(x)
                scores = q @ k.transpose(-1, -2)
                record(f"{n}.scores", scores)

            handles.append(module.register_forward_hook(block_hook))
    return stats, handles


@torch.no_grad()
def calibrate(model: nn.Module, inputs: list[torch.Tensor], spec: ModelSpec) -> dict[str, float]:
    model.eval()
    stats: dict[str, float] = {}
    handles = []
    h_stats, handles = _attach_stats(model)
    for batch in inputs:
        model(batch)
    for handle in handles:
        handle.remove()
    stats.update(h_stats)
    if not stats:
        raise RuntimeError("calibration collected no statistics")
    return stats


# --------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------
def _quantize_tensor(tensor: torch.Tensor, bits: int) -> tuple[np.ndarray, float]:
    array = tensor.detach().cpu().numpy().astype(np.float32)
    qmax = 127 if bits == 8 else 7
    peak = float(np.abs(array).max()) if array.size else 0.0
    if peak == 0.0:
        return np.zeros_like(array, dtype=np.int8), 1.0
    scale = peak / qmax
    quantized = np.clip(np.round(array / scale), -qmax, qmax).astype(np.int8)
    return quantized, scale


def _linear_names(spec: ModelSpec) -> list[str]:
    names: list[str] = []
    if spec.kind == "transformer":
        for layer in range(spec.n_layers):
            names += [f"L{layer}.{part}" for part in ("q", "k", "v", "proj", "fc1", "fc2")]
        names.append("head")
    elif spec.kind == "mlp":
        names += ["H0", "H1", "H2"]
    else:  # pragma: no cover - gru is not part of this release
        raise ValueError(f"unsupported kind {spec.kind!r}")
    return names


def _module_for(model: nn.Module, name: str) -> nn.Module:
    if name == "head":
        return model.head
    if name.startswith("H"):
        return model.heads[int(name[1:])]
    layer, part = name.split(".")
    return getattr(model.blocks[int(layer[1:])], part)


def quantize_model(model: nn.Module, spec: ModelSpec, vocab_size: int, calib: dict[str, float]) -> QuantizedModel:
    model.eval()
    if hasattr(model, "fold_constants"):
        model.fold_constants()

    activation_keys = [k for k in calib if not k.endswith(".scores")]
    peak = max(calib[k] for k in activation_keys)
    s_act = peak / 127.0 if peak > 0 else 1.0

    q = QuantizedModel(
        meta={
            "id": spec.id,
            "kind": spec.kind,
            "bits": spec.bits,
            "vocab_size": vocab_size,
            "d_model": spec.d_model,
            "n_layers": spec.n_layers,
            "n_heads": spec.n_heads,
            "d_ff": spec.d_ff,
            "ctx": spec.ctx,
            "d_head": spec.d_head,
            "s_act": s_act,
            "exp_lut_divisor": EXP_LUT_DIVISOR,
            "shift": SHIFT,
        },
        s_act=s_act,
    )

    with torch.no_grad():
        # Embeddings share the activation scale, so their stored integers are
        # directly readable in the same fixed-point domain.
        qmax = 127 if spec.bits == 8 else 7
        tok = np.clip(
            np.round(model.tok.weight.detach().cpu().numpy() / s_act), -qmax, qmax
        ).astype(np.int8)
        q.weights["tok"] = tok
        q.scales["tok"] = s_act
        if hasattr(model, "pos"):
            pos = np.clip(
                np.round(model.pos.weight.detach().cpu().numpy() / s_act), -qmax, qmax
            ).astype(np.int8)
            q.weights["pos"] = pos
            q.scales["pos"] = s_act

        # int4 weights use their own scale; force the value range to ±7.
        for name in _linear_names(spec):
            module: nn.Linear = _module_for(model, name)  # type: ignore[assignment]
            weight, w_scale = _quantize_tensor(module.weight, spec.bits)
            q.weights[name] = weight
            q.scales[name] = w_scale
            if module.bias is None:
                q.biases[name] = np.zeros(weight.shape[0], dtype=np.int32)
            else:
                bias = module.bias.detach().cpu().numpy().astype(np.float64)
                q.biases[name] = np.round(bias / (s_act * w_scale)).astype(np.int32)
            q.requant[name] = requant_params((s_act * w_scale) / s_act)

        if spec.kind == "transformer":
            for layer in range(spec.n_layers):
                scores_peak = calib.get(f"blocks.{layer}.scores", 1.0)
                s_score = max(scores_peak, 1e-6) / 127.0
                q.meta.setdefault("scores", {})[f"L{layer}"] = s_score
                q.requant[f"L{layer}.att"] = requant_params((s_act * s_act) / s_score)
                q.requant[f"L{layer}.attn"] = requant_params(1.0 / 255.0)
    return q
