"""Post-training quantization (int8 / int4) shared by export and the reference.

Everything the firmware needs is decided here and stored as integers, so the
NumPy reference (`tinylm.infer_int`) and the C kernel run the exact same
arithmetic: per-tensor weight scales, int32 biases, and one 15-bit multiplier
plus shift per linear layer.
"""

from __future__ import annotations

from .quantize import QuantizedModel, quantize_model

__all__ = ["QuantizedModel", "quantize_model"]
