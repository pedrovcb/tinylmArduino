"""The bench-only path must import without PyTorch (docs/architecture.md §13.3).

CI installs only `requirements.txt` (no `[train]` extra) and then runs the whole
suite. Importing `tinylm.quant` used to pull `torch` in through the quantizer
module, which broke `tinylm.infer_int`, the exporter and the benchmark on any
machine without PyTorch. This test reproduces that environment in-process.
"""

from __future__ import annotations

import importlib
import sys

import pytest

BENCH_MODULES = [
    "tinylm.quant",
    "tinylm.quant.model",
    "tinylm.infer_int",
    "tinylm.export",
    "tinylm.export.budget",
    "tinylm.export.c_header",
    "tinylm.bench",
    "tinylm.bench.runner",
    "tinylm.bench.client",
    "tinylm.report.build",
    "tinylm.cli",
]


@pytest.fixture()
def without_torch(monkeypatch):
    """Make `import torch` fail and drop the already imported modules."""
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in list(sys.modules):
        if name == "torch" or name.startswith("torch."):
            monkeypatch.delitem(sys.modules, name, raising=False)
        if name == "tinylm" or name.startswith("tinylm."):
            monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in list(sys.modules):
        if name == "tinylm" or name.startswith("tinylm."):
            sys.modules.pop(name, None)


def test_bench_modules_import_without_torch(without_torch):
    for name in BENCH_MODULES:
        module = importlib.import_module(name)
        assert module is not None


def test_integer_reference_does_not_import_torch(without_torch):
    engine = importlib.import_module("tinylm.infer_int.engine")
    assert "torch" not in sys.modules
    assert hasattr(engine, "IntEngine")


def test_quantized_model_container_is_torch_free(without_torch):
    model = importlib.import_module("tinylm.quant.model")
    loaded = model.QuantizedModel(
        meta={
            "id": "t",
            "kind": "transformer",
            "bits": 8,
            "vocab_size": 4,
            "d_model": 4,
            "n_layers": 0,
            "n_heads": 1,
            "d_ff": 8,
            "ctx": 4,
            "d_head": 4,
        },
        s_act=1.0,
    )
    assert loaded.weight_bytes() == 0
    assert "torch" not in sys.modules
