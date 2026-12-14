"""End-to-end benchmark pipeline on the virtual device.

Exercises the code the hardware path uses (collect -> CSVs -> manifest -> report
-> package -> verify) without a board, so the only untested part left is the
upload itself.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from tinylm.bench.runner import RunContext, collect
from tinylm.paths import ARTIFACTS
from tinylm.safety.audit import AuditLog
from tinylm.sim import SimDevice, build_device

CC = shutil.which("cc") or shutil.which("gcc")
pytestmark = pytest.mark.skipif(CC is None, reason="no C compiler available")


@pytest.fixture(scope="module")
def model_dir() -> Path:
    candidates = sorted(p for p in ARTIFACTS.iterdir() if (p / "model_q.npz").exists())
    if not candidates:
        pytest.skip("no artifacts committed")
    return candidates[0]


def test_pipeline_writes_manifest_csvs_and_package(tmp_path, model_dir, monkeypatch):
    from tinylm.paths import RESULTS
    from tinylm.report.build import build_report
    from tinylm.report.package import build_package, verify_package

    monkeypatch.setattr("tinylm.bench.runner.RESULTS", tmp_path / "raw")
    binary = build_device(model_dir / "headers", tmp_path / "sim")
    audit = AuditLog(tmp_path / "audit.jsonl")

    with SimDevice(binary) as device:
        manifest_path = collect(
            RunContext(
                board_id="sim",
                model_id=model_dir.name,
                model_dir=model_dir,
                suite="smoke",
                simulated=True,
            ),
            device,
            {"name": "virtual", "simulated": True},
            audit,
        )

    run = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert run["simulated"] is True
    assert run["golden"]["passed"] is True
    assert run["accuracy"]["n"] > 0
    assert run["latency"]["tok_us"]["n"] > 0
    assert run["safety"] == {}

    run_dir = Path(manifest_path).parent
    assert (run_dir / "accuracy.csv").exists()
    assert (run_dir / "latency.csv").exists()

    report_dir = build_report(run_manifest=manifest_path)
    (report_dir / "report.md").read_text(encoding="utf-8").index("SIMULATED")

    package = build_package(manifest_path, report_dir)
    assert verify_package(package.path) == []
    assert package.summary
    _ = RESULTS
