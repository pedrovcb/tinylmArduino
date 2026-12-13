"""Grammar-constrained decoding shared by the float model, the integer reference,
the benchmark and the C exporter. Torch-free on purpose: the [bench]-only install
must be able to validate a command without PyTorch."""

from __future__ import annotations

from .mask import Grammar

__all__ = ["Grammar"]
