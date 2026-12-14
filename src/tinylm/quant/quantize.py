"""Post-training quantization with a bit-exact integer contract.

Fixed-point layout (documented in docs/model_ladder.md):

* ``S_NORM = 2/127``: scale of the residual stream and of every norm output;
* ``S_GAMMA = 4/127``: scale of the learned RMSNorm gains;
* ``s_emb``: embedding table scale, requantized to ``S_NORM`` on entry;
* ``s_qkv``, ``s_ctx``, ``s_ff``, ``s_res``: per-domain activation scales;
* ``s_logit``: output head scale (only the argmax matters);
* weights: per-tensor symmetric int8 ``[-127, 127]`` (or int4 ``[-7, 7]``),
  with one int64 multiplier + shift per linear.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..models.spec import ModelSpec

S_NORM = 2.0 / 127.0
S_GAMMA = 4.0 / 127.0
NORM_FACTOR = int(round(S_GAMMA / S_NORM))  # 2

MAX_SHIFT = 40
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
        for value in self.weights.values():
            total += (value.size + 1) // 2 if self.meta["bits"] == 4 else value.size
        return total


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
_STATS: dict[str, float] = {}


def _attach_stats(model: torch.nn.Module) -> list:
    _STATS.clear()

    def record(name: str, tensor: torch.Tensor) -> None:
        peak = float(tensor.detach().abs().max().item())
        _STATS[name] = max(_STATS.get(name, 0.0), peak)

    handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):

            def linear_hook(m, inputs, output, n=name):
                record(f"{n}.in", inputs[0])
                record(f"{n}.out", output)

            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, torch.nn.Embedding):

            def emb_hook(m, inputs, output, n=name):
                record(f"{n}.out", output)

            handles.append(module.register_forward_hook(emb_hook))
        elif module.__class__.__name__ == "Block":

            def block_hook(m, inputs, output, n=name, blk=module):
                hidden = blk.norm1(inputs[0])
                record(f"{n}.scores", blk.q(hidden) @ blk.k(hidden).transpose(-1, -2))

            handles.append(module.register_forward_hook(block_hook))
    return handles


@torch.no_grad()
def calibrate(
    model: torch.nn.Module, batches: list[torch.Tensor], spec: ModelSpec
) -> dict[str, float]:
    model.eval()
    handles = _attach_stats(model)
    for batch in batches:
        model(batch)
    for handle in handles:
        handle.remove()
    stats = dict(_STATS)
    if not stats:
        raise RuntimeError("calibration collected no statistics")
    return stats


# --------------------------------------------------------------------------
# scales
# --------------------------------------------------------------------------
def _peak(calib: dict[str, float], *keys: str) -> float:
    values = [calib[k] for k in keys if k in calib]
    return max(values) if values else 1.0


def compute_scales(spec: ModelSpec, calib: dict[str, float]) -> dict[str, float]:
    if spec.kind == "mlp":
        res = _peak(calib, "heads.0.in", "heads.1.in", "heads.2.in")
        qkv = ctx = ff = 1.0
    else:
        res_keys: list[str] = []
        qkv_keys: list[str] = []
        ctx_keys: list[str] = []
        ff_keys: list[str] = []
        for layer in range(spec.n_layers):
            prefix = f"blocks.{layer}"
            res_keys += [f"{prefix}.proj.out", f"{prefix}.fc2.out"]
            qkv_keys += [f"{prefix}.q.out", f"{prefix}.k.out", f"{prefix}.v.out"]
            ctx_keys.append(f"{prefix}.proj.in")
            ff_keys.append(f"{prefix}.fc1.out")
        res = _peak(calib, *res_keys)
        qkv = _peak(calib, *qkv_keys)
        ctx = _peak(calib, *ctx_keys)
        ff = _peak(calib, *ff_keys)
    return {
        "norm": S_NORM,
        "gamma": S_GAMMA,
        "emb": _peak(calib, "tok.out", "pos.out") / 127.0,
        "res": max(res, 1e-6) / 127.0,
        "qkv": max(qkv, 1e-6) / 127.0,
        "ctx": max(ctx, 1e-6) / 127.0,
        "ff": max(ff, 1e-6) / 127.0,
        "logit": max(_peak(calib, "head.out", "heads.0.out"), 1e-6) / 127.0,
    }


# --------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------
def _quantize_weight(tensor: torch.Tensor, bits: int) -> tuple[np.ndarray, float]:
    array = tensor.detach().cpu().numpy().astype(np.float32)
    qmax = 127 if bits == 8 else 7
    peak = float(np.abs(array).max()) if array.size else 0.0
    if peak == 0.0:
        return np.zeros_like(array, dtype=np.int8), 1.0
    scale = peak / qmax
    return np.clip(np.round(array / scale), -qmax, qmax).astype(np.int8), scale


def linear_names(spec: ModelSpec) -> list[str]:
    if spec.kind == "transformer":
        names: list[str] = []
        for layer in range(spec.n_layers):
            names += [f"L{layer}.{part}" for part in ("q", "k", "v", "proj", "fc1", "fc2")]
        return names + ["head"]
    if spec.kind == "mlp":
        return ["H0", "H1", "H2"]
    raise ValueError(f"unsupported kind {spec.kind!r}")


def _module_for(model: torch.nn.Module, name: str) -> torch.nn.Linear:
    if name == "head":
        return model.head
    if name.startswith("H"):
        return model.heads[int(name[1:])]
    layer, part = name.split(".")
    return getattr(model.blocks[int(layer[1:])], part)


def _linear_scales(spec: ModelSpec, name: str, scales: dict[str, float]) -> tuple[float, float]:
    part = name.split(".")[-1]
    if spec.kind == "mlp":
        return S_NORM, scales["logit"]
    if part in {"q", "k", "v"}:
        return S_NORM, scales["qkv"]
    if part == "fc1":
        return S_NORM, scales["ff"]
    if part == "fc2":
        return scales["ff"], scales["res"]
    if part == "proj":
        return scales["ctx"], scales["res"]
    if part == "head":
        return S_NORM, scales["logit"]
    raise ValueError(f"unknown linear {name!r}")


def quantize_model(
    model: torch.nn.Module, spec: ModelSpec, vocab_size: int, calib: dict[str, float]
) -> QuantizedModel:
    model.eval()
    if hasattr(model, "fold_constants"):
        model.fold_constants()

    scales = compute_scales(spec, calib)
    meta = {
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
        "s_act": S_NORM,
        "s_norm": S_NORM,
        "s_gamma": S_GAMMA,
        "norm_factor": NORM_FACTOR,
        "s_emb": scales["emb"],
        "s_res": scales["res"],
        "s_qkv": scales["qkv"],
        "s_ctx": scales["ctx"],
        "s_ff": scales["ff"],
        "s_logit": scales["logit"],
        "exp_lut_divisor": EXP_LUT_DIVISOR,
    }
    q = QuantizedModel(meta=meta, s_act=S_NORM)

    with torch.no_grad():
        qmax = 127 if spec.bits == 8 else 7
        s_emb = scales["emb"]
        q.weights["tok"] = np.clip(
            np.round(model.tok.weight.detach().cpu().numpy() / s_emb), -qmax, qmax
        ).astype(np.int8)
        q.scales["tok"] = s_emb
        if hasattr(model, "pos"):
            q.weights["pos"] = np.clip(
                np.round(model.pos.weight.detach().cpu().numpy() / s_emb), -qmax, qmax
            ).astype(np.int8)
            q.scales["pos"] = s_emb
        q.requant["emb"] = requant_params(s_emb / S_NORM)

        if spec.kind == "transformer":
            for layer in range(spec.n_layers):
                block = model.blocks[layer]
                for norm_name in ("norm1", "norm2", "post1", "post2"):
                    gamma = getattr(block, norm_name).weight.detach().cpu().numpy()
                    q.weights[f"L{layer}.{norm_name}"] = np.clip(
                        np.round(gamma / S_GAMMA), -127, 127
                    ).astype(np.int8)
                    q.scales[f"L{layer}.{norm_name}"] = S_GAMMA
                q.requant[f"L{layer}.res"] = requant_params(S_NORM / scales["res"])

        for name in linear_names(spec):
            module = _module_for(model, name)
            weight, w_scale = _quantize_weight(module.weight, spec.bits)
            q.weights[name] = weight
            q.scales[name] = w_scale
            s_in, s_out = _linear_scales(spec, name, scales)
            if module.bias is None:
                q.biases[name] = np.zeros(weight.shape[0], dtype=np.int32)
            else:
                bias = module.bias.detach().cpu().numpy().astype(np.float64)
                q.biases[name] = np.round(bias / (s_in * w_scale)).astype(np.int32)
            q.requant[name] = requant_params((s_in * w_scale) / s_out)

        if spec.kind == "transformer":
            for layer in range(spec.n_layers):
                s_score = max(calib.get(f"blocks.{layer}.scores", 1.0), 1e-6) / 127.0
                q.requant[f"L{layer}.att"] = requant_params((scales["qkv"] ** 2) / s_score)
                q.requant[f"L{layer}.attn"] = requant_params(
                    (scales["qkv"] / 255.0) / scales["ctx"]
                )
    return q
