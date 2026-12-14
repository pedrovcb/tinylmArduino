"""Run package: build, verify, and detect tampering."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from tinylm.report.package import build_package, verify_package


def _fake_run(tmp_path: Path, model: str = "sim-test-model") -> tuple[Path, Path]:
    dataset_hash = json.loads((Path("data/generated/manifest.json")).read_text(encoding="utf-8"))[
        "splits"
    ]["test"]["sha256"]
    report = tmp_path / "report"
    (report / "data").mkdir(parents=True)
    (report / "figures").mkdir()
    (report / "report.md").write_text("# report\n", encoding="utf-8")
    (report / "manifest.json").write_text('{"simulated": true}\n', encoding="utf-8")
    (report / "data" / "accuracy.csv").write_text("split,text\ntest,stop\n", encoding="utf-8")
    (report / "data" / "latency.csv").write_text("repetition,tok_us\n0,10\n", encoding="utf-8")
    run = {
        "run_id": "20261214T000000",
        "simulated": False,
        "board": "uno_r4_wifi",
        "model": model,
        "suite": "smoke",
        "environment": {"tinylm": "0.1.0", "commit": "abc"},
        "golden": {"passed": True, "mismatches": 0},
        "accuracy": {"splits": {"test": {"exact_match": 0.9}, "ood": {"exact_match": 0.8}}},
        "latency": {"tok_us": {"mean": 123.0}},
        "hashes": {"model_q": "0" * 64, "headers": "0" * 64, "dataset": dataset_hash},
    }
    run_path = report / "data" / "run.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    return run_path, report


def test_package_roundtrip(tmp_path):
    run, report = _fake_run(tmp_path)
    package = build_package(run, report)
    assert package.path.exists() and package.sha256
    assert "test 90.0%" in package.summary
    assert verify_package(package.path) == []


def test_tampered_package_is_detected(tmp_path):
    run, report = _fake_run(tmp_path)
    package = build_package(run, report)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(package.path) as archive:
        archive.extractall(unpacked)
    (unpacked / "report" / "data" / "accuracy.csv").write_text("split,text\ntest,forward\n")
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(tampered, "w") as archive:
        for path in sorted(unpacked.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(unpacked).as_posix())
    problems = verify_package(tampered)
    assert any("accuracy.csv" in problem for problem in problems)


def test_model_hash_must_match_the_committed_artifacts(tmp_path):
    run, report = _fake_run(tmp_path, model="lm-r3-8b-d16-l1")
    package = build_package(run, report)
    assert any("committed artifacts" in problem for problem in verify_package(package.path))


def test_fingerprint_is_stable_for_the_same_file(tmp_path):
    from tinylm.report.package import fingerprint

    run, report = _fake_run(tmp_path)
    package = build_package(run, report)
    assert fingerprint(package.path) == fingerprint(package.path)


def test_verify_explains_a_crlf_checkout(tmp_path):
    """A Windows checkout that converts LF to CRLF must get a clear hint."""
    from tinylm.cli import _line_ending_hint
    from tinylm.data.dataset import sha256_file

    text = tmp_path / "data.jsonl"
    text.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    expected = sha256_file(text)
    text.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')
    hint = _line_ending_hint(text, expected)
    assert "CRLF" in hint and "autocrlf" in hint
    assert _line_ending_hint(text, "0" * 64) == ""
