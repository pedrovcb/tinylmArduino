"""Post-training quantization.

`tinylm.quant.model` (container + integer helpers) is importable without PyTorch;
`tinylm.quant.quantize` needs the [train] extra.
"""

from __future__ import annotations

from .model import (
    EXP_LUT_DIVISOR,
    MAX_SHIFT,
    QuantizedModel,
    exp_lut,
    requant_params,
)

__all__ = [
    "EXP_LUT_DIVISOR",
    "MAX_SHIFT",
    "QuantizedModel",
    "exp_lut",
    "requant_params",
]
