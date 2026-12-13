"""Integer primitives shared by the NumPy reference and mirrored by the C kernel.

Every function here has an exact counterpart in firmware/common/tinylm_infer.c.
When one changes, both must change: tests/test_infer_int.py and the golden host
test compare them bit for bit.
"""

from __future__ import annotations

import numpy as np

ACT_MIN = -127
ACT_MAX = 127


def requant(acc: np.ndarray | int, mult: int, shift: int) -> np.ndarray:
    """``clamp((acc * mult + 2^(shift-1)) >> shift, -127, 127)``.

    Uses int64 like the C kernel so the product never wraps; the shift is an
    arithmetic shift, i.e. floor for negative values in both languages.
    """
    acc64 = np.asarray(acc, dtype=np.int64) * np.int64(mult)
    if shift > 0:
        acc64 = (acc64 + (np.int64(1) << np.int64(shift - 1))) >> np.int64(shift)
    return np.clip(acc64, ACT_MIN, ACT_MAX).astype(np.int8)


def sat_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Saturating int8 addition (the residual connections)."""
    return np.clip(
        a.astype(np.int16) + b.astype(np.int16), ACT_MIN, ACT_MAX
    ).astype(np.int8)


def linear(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, mult: int, shift: int
) -> np.ndarray:
    """``y = requant(x @ W.T + b)`` with int32 accumulation, exactly as in C."""
    acc = x.astype(np.int32) @ weight.astype(np.int32).T
    acc = acc + bias.astype(np.int32)
    return requant(acc, mult, shift)


def softmax_int(scores: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Causal integer softmax; returns weights in 0..255 (``p * 255``).

    scores: int8 [T, T] with j > i already excluded by the caller.
    """
    size = scores.shape[0]
    weights = np.zeros((size, size), dtype=np.int64)
    for i in range(size):
        row = scores[i, : i + 1].astype(np.int64)
        top = row.max()
        exponents = lut[(top - row).astype(np.int64)]       # 1..255
        total = int(exponents.sum())
        weights[i, : i + 1] = (exponents * 255) // total
    return weights


def div_floor(value: int, count: int) -> int:
    """Floor division, matching the C helper (C truncates toward zero)."""
    return value // count


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.int8(0)).astype(np.int8)


def isqrt(value: int) -> int:
    """Integer floor square root (Newton), identical to the C helper."""
    if value <= 0:
        return 1
    x = value
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + value // x) // 2
    return max(x, 1)


def rmsnorm(x: np.ndarray, gamma: np.ndarray, factor: int) -> np.ndarray:
    """Integer RMSNorm: ``y = clamp(factor * gamma * x / rms)``.

    x is int8 with the residual scale, gamma int8 with the gain scale; the
    result is int8 with the fixed norm scale (S_NORM).
    """
    rows, dim = x.shape
    xi = x.astype(np.int32)
    gamma_i = gamma.astype(np.int32)
    squares = (xi * xi).sum(axis=1)
    out = np.empty_like(x)
    for row in range(rows):
        rms = isqrt(int(squares[row]) // dim)
        numerator = factor * gamma_i * xi[row]
        out[row] = np.clip((numerator + rms // 2) // rms, -127, 127).astype(np.int8)
    return out
