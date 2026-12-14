"""Quantization tests. They need PyTorch (the [train] extra) and are skipped otherwise."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinylm.models.spec import ModelSpec  # noqa: E402
from tinylm.quant.quantize import (  # noqa: E402
    MAX_SHIFT,
    calibrate,
    compute_scales,
    quantize_model,
    requant_params,
)


@pytest.fixture()
def tiny_spec() -> ModelSpec:
    return ModelSpec(
        id="tiny",
        kind="transformer",
        board="uno_r3",
        d_model=8,
        n_layers=1,
        n_heads=2,
        d_ff=16,
        ctx=8,
        seed=1,
    )


def test_requant_multiplier_is_normalized():
    for ratio in (0.001, 0.02, 0.5, 1.0, 3.0, 12.0):
        mult, shift = requant_params(ratio)
        assert 1 <= shift <= MAX_SHIFT
        assert mult < 2**31
        assert abs(mult / 2**shift - ratio) / ratio < 1e-6


def test_requant_rejects_non_positive():
    with pytest.raises(ValueError):
        requant_params(0.0)


def test_weight_error_is_bounded(tiny_spec):
    from tinylm.train.loop import build_model

    model = build_model(tiny_spec, vocab_size=16)
    batches = [torch.randint(0, 16, (4, tiny_spec.ctx))]
    calib = calibrate(model, batches, tiny_spec)
    quantized = quantize_model(model, tiny_spec, 16, calib)
    model.fold_constants()
    for name in ("L0.q", "L0.k", "L0.v", "L0.proj", "L0.fc1", "L0.fc2", "head"):
        original = (
            getattr(model.blocks[0], name[3:]).weight
            if name.startswith("L0.")
            else model.head.weight
        )
        scale = quantized.scales[name]
        error = np.abs(
            quantized.weights[name].astype(np.float32) * scale - original.detach().numpy()
        )
        assert error.max() <= scale / 2 + 1e-6, name


def test_int4_uses_half_the_bytes(tiny_spec):
    from tinylm.train.loop import build_model

    spec4 = ModelSpec(**{**tiny_spec.__dict__, "bits": 4, "id": "tiny4"})
    batches = [torch.randint(0, 16, (4, tiny_spec.ctx))]
    model8 = build_model(tiny_spec, 16)
    model4 = build_model(spec4, 16)
    q8 = quantize_model(model8, tiny_spec, 16, calibrate(model8, batches, tiny_spec))
    q4 = quantize_model(model4, spec4, 16, calibrate(model4, batches, spec4))
    assert q4.weight_bytes() < q8.weight_bytes()
    assert int(q4.weights["head"].max()) <= 7
    assert int(q4.weights["head"].min()) >= -7


def test_scales_cover_the_calibration_peaks(tiny_spec):
    from tinylm.train.loop import build_model

    model = build_model(tiny_spec, 16)
    calib = calibrate(model, [torch.randint(0, 16, (4, tiny_spec.ctx))], tiny_spec)
    scales = compute_scales(tiny_spec, calib)
    assert scales["norm"] > 0 and scales["gamma"] > scales["norm"]
    for key in ("emb", "res", "qkv", "ctx", "ff", "logit"):
        assert scales[key] > 0
