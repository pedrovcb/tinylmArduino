"""Integer reference tests: exact ops, determinism and grammar validity.

Runs without PyTorch: the synthetic model is built by hand, so a machine with
only the [bench] extra can still verify the integer contract.
"""

from __future__ import annotations

import numpy as np

from tinylm.infer_int import ops
from tinylm.infer_int.engine import IntEngine
from tinylm.quant.quantize import QuantizedModel, requant_params


class FakeVocab:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = {token: i for i, token in enumerate(tokens)}

    def token(self, idx: int) -> str:
        return self.tokens[idx]


class FakeGrammar:
    """Intent "A" takes argument "X1"; intent "B" takes none; token 3 is eos."""

    def __init__(self) -> None:
        self.eos = 3
        self.vocab = FakeVocab(["<pad>", "A", "X1", "<eos>", "B"])

    def mask(self, step: int, intent_token: str | None = None) -> list[int]:
        if step == 0:
            return [1, 4]
        if step == 1:
            return [2] if intent_token == "A" else [self.eos]
        if step == 2:
            return [self.eos] if intent_token == "A" else []
        return []


def _dummy_mlp() -> QuantizedModel:
    vocab, dim = 5, 4
    rng = np.random.default_rng(0)
    weights = {"tok": rng.integers(-60, 60, size=(vocab, dim), dtype=np.int8)}
    biases, requant = {}, {}
    for head in ("H0", "H1", "H2"):
        weights[head] = rng.integers(-100, 100, size=(vocab, dim), dtype=np.int8)
        biases[head] = np.zeros(vocab, dtype=np.int32)
        requant[head] = requant_params(0.5)
    requant["emb"] = requant_params(0.3)
    meta = {
        "id": "dummy",
        "kind": "mlp",
        "bits": 8,
        "vocab_size": vocab,
        "d_model": dim,
        "n_layers": 0,
        "n_heads": 1,
        "d_ff": 8,
        "ctx": 6,
        "d_head": dim,
        "s_norm": 2 / 127,
        "norm_factor": 2,
        "exp_lut_divisor": 24.0,
    }
    return QuantizedModel(
        meta=meta,
        s_act=2 / 127,
        weights=weights,
        scales={},
        biases=biases,
        requant=requant,
    )


def test_requant_matches_the_reference_formula():
    acc = np.array([[-1000, -1, 0, 1, 1000]], dtype=np.int32)
    mult, shift = 123456, 20
    expected = np.clip((acc.astype(np.int64) * mult + (1 << (shift - 1))) >> shift, -127, 127)
    np.testing.assert_array_equal(ops.requant(acc, mult, shift), expected)


def test_requant_saturates():
    mult, shift = requant_params(8.0)
    assert ops.requant(np.array([10_000_000], dtype=np.int32), mult, shift)[0] == 127
    assert ops.requant(np.array([-10_000_000], dtype=np.int32), mult, shift)[0] == -127


def test_sat_add_never_wraps():
    a = np.array([120, -120, 5], dtype=np.int8)
    b = np.array([120, -120, 0], dtype=np.int8)
    np.testing.assert_array_equal(ops.sat_add(a, b), np.array([127, -127, 5], dtype=np.int8))


def test_softmax_weights_sum_to_255():
    scores = np.array([[0, -10, -20], [-127, 0, -5], [-127, -127, 0]], dtype=np.int8)
    lut = np.array([max(1, int(round(255 * np.exp(-k / 24)))) for k in range(256)])
    weights = ops.softmax_int(scores, lut)
    for row in range(3):
        # Integer division loses at most one unit per element.
        assert 255 - (row + 1) <= int(weights[row, : row + 1].sum()) <= 255
    assert weights[0, 0] == 255  # a single-element row is a point mass


def test_isqrt_is_exact():
    for value in (0, 1, 2, 3, 4, 15, 16, 17, 1_000_000):
        root = ops.isqrt(value)
        assert root * root <= max(value, 1) < (root + 1) * (root + 1)


def test_rmsnorm_is_scale_invariant():
    rng = np.random.default_rng(3)
    x = rng.integers(-40, 40, size=(5, 8), dtype=np.int8)
    gamma = np.full(8, 32, dtype=np.int8)
    first = ops.rmsnorm(x, gamma, 2)
    doubled = ops.rmsnorm(ops.sat_add(x, x), gamma, 2)
    # Doubling every component leaves the normalized direction unchanged.
    assert np.abs(first.astype(np.int16) - doubled.astype(np.int16)).max() <= 2


def test_decode_respects_the_grammar():
    engine = IntEngine(_dummy_mlp())
    grammar = FakeGrammar()
    result = engine.decode([1, 2], grammar, 3)
    assert result in (["A", "X1"], ["B"], ["A"])
    # Never emits an argument after a no-argument intent.
    if result and result[0] == "B":
        assert len(result) == 1


def test_decode_is_deterministic():
    engine = IntEngine(_dummy_mlp())
    grammar = FakeGrammar()
    first = engine.decode([1, 2, 4], grammar, 3)
    second = engine.decode([1, 2, 4], grammar, 3)
    assert first == second


def test_engine_roundtrip(tmp_path):
    model = _dummy_mlp()
    path = tmp_path / "dummy.npz"
    model.save(path)
    loaded = QuantizedModel.load(path)
    assert loaded.meta["id"] == "dummy"
    assert loaded.kind == "mlp"
    logits = IntEngine(loaded).forward([1, 2])
    assert logits.shape == (3, model.meta["vocab_size"])
    assert logits.dtype == np.int8
