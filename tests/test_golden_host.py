"""Golden host test: compile the real C kernel on the PC and compare it with the
integer NumPy reference, sentence by sentence.

This is the test that guarantees the firmware and the article's reference agree
bit for bit, and it needs no board. It uses a committed artifact when available
and otherwise trains a tiny model (requires the [train] extra).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tinylm.boards import load_board
from tinylm.config import load_task
from tinylm.data.tokenizer import Vocab
from tinylm.export.budget import estimate
from tinylm.export.c_header import write_headers
from tinylm.grammar import Grammar
from tinylm.infer_int.engine import IntEngine

CC = shutil.which("cc") or shutil.which("gcc")
pytestmark = pytest.mark.skipif(CC is None, reason="no C compiler available")

ROOT = Path(__file__).resolve().parents[1]


def _artifacts() -> list[Path]:
    root = ROOT / "artifacts"
    if not root.exists():
        return []
    return sorted(root.glob("*/model_q.npz"))


ARTIFACTS = _artifacts()


def _tiny_model(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from tinylm.models.spec import ModelSpec
    from tinylm.quant.quantize import calibrate, quantize_model
    from tinylm.train.loop import build_model

    vocab_size = Vocab.load(ROOT / "data" / "generated" / "vocab.json").size
    spec = ModelSpec(
        id="golden-tiny",
        kind="transformer",
        board="uno_r4_minima",
        d_model=8,
        n_layers=1,
        n_heads=2,
        d_ff=16,
        ctx=12,
        seed=3,
    )
    model = build_model(spec, vocab_size=vocab_size)
    batches = [torch.randint(0, vocab_size, (4, spec.ctx))]
    quantized = quantize_model(model, spec, vocab_size, calibrate(model, batches, spec))
    path = tmp_path / "tiny.npz"
    quantized.save(path)
    return path


def _golden_rows(limit: int = 12) -> list[dict]:
    rows = []
    with open(ROOT / "data" / "generated" / "test.jsonl", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


@pytest.mark.parametrize(
    "artifact",
    ARTIFACTS or [None],
    ids=[path.parent.name for path in ARTIFACTS] or ["tiny"],
)
def test_c_kernel_matches_the_integer_reference(artifact, tmp_path):
    from tinylm.quant.model import QuantizedModel

    model_path = Path(artifact) if artifact else _tiny_model(tmp_path)
    model = QuantizedModel.load(model_path)
    task = load_task()
    vocab = Vocab.load(ROOT / "data" / "generated" / "vocab.json")
    assert model.vocab_size == vocab.size

    board = load_board("uno_r4_minima")
    write_headers(model, Grammar(task, vocab), estimate(model, board).to_dict(), tmp_path / "fw")

    binary = tmp_path / "golden"
    sources = [
        str(ROOT / "tests" / "host" / "golden_main.c"),
        str(ROOT / "firmware" / "common" / "src" / "tinylm_infer.c"),
        str(ROOT / "firmware" / "common" / "src" / "grammar_mask.c"),
    ]
    subprocess.run(
        [
            CC,
            "-std=c11",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "firmware" / "common" / "src"),
            "-I",
            str(tmp_path / "fw"),
            *sources,
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    rows = _golden_rows()
    payload = "\n".join(f"{len(r['input_ids'])} {' '.join(map(str, r['input_ids']))}" for r in rows)
    result = subprocess.run(
        [str(binary)], input=payload + "\n", capture_output=True, text=True, check=True
    )
    outputs = [line.split() for line in result.stdout.strip().splitlines()]
    assert len(outputs) == len(rows)

    engine = IntEngine(model)
    grammar = Grammar(task, vocab)
    for row, output in zip(rows, outputs, strict=False):
        count = int(output[0])
        c_tokens = [vocab.token(int(token)) for token in output[1 : 1 + count]]
        reference = engine.decode(row["input_ids"], grammar, 3)
        assert c_tokens == reference, row["text"]


def test_headers_are_deterministic(tmp_path):
    from tinylm.export.c_header import config_header, data_header
    from tinylm.quant.model import QuantizedModel

    artifact = ARTIFACTS[0] if ARTIFACTS else None
    model_path = artifact if artifact else _tiny_model(tmp_path)
    model = QuantizedModel.load(model_path)
    task = load_task()
    vocab = Vocab.load(ROOT / "data" / "generated" / "vocab.json")
    if model.vocab_size != vocab.size:
        pytest.skip("artifact vocabulary does not match data/generated/vocab.json")
    grammar = Grammar(task, vocab)
    budget = {"weights_bytes": 1, "flash_estimate": 2, "sram_working": 3}
    first = config_header(model, grammar, budget) + data_header(model)
    second = config_header(model, grammar, budget) + data_header(model)
    assert first == second
    assert "TINYLM_VOCAB" in first
    assert "TINYLM_TOK" in second


def test_committed_artifacts_match_the_current_exporter(tmp_path):
    """The headers the firmware builds on-site must be the ones this code emits."""
    from tinylm.boards import load_board
    from tinylm.export.c_header import write_headers
    from tinylm.quant.model import QuantizedModel

    if not ARTIFACTS:
        pytest.skip("no artifacts committed")
    task = load_task()
    vocab = Vocab.load(ROOT / "data" / "generated" / "vocab.json")
    grammar = Grammar(task, vocab)
    for artifact in ARTIFACTS:
        target = artifact.parent
        spec = json.loads((target / "spec.json").read_text(encoding="utf-8"))
        model = QuantizedModel.load(artifact)
        assert model.vocab_size == vocab.size, model.id
        board = load_board(spec["board"])
        out = tmp_path / model.id
        write_headers(model, grammar, estimate(model, board).to_dict(), out)
        for name in ("model_config.h", "model_data.h", "budget.json"):
            committed = target / "headers" / name
            assert committed.exists(), f"{model.id}: missing committed {name}"
            assert out.joinpath(name).read_text(encoding="utf-8") == committed.read_text(
                encoding="utf-8"
            ), (
                f"{model.id}: committed {name} is stale; rerun scripts/export_c.py then pack_artifacts.py"
            )
