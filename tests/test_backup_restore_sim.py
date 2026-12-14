"""Backup -> write -> restore, including an interruption in the middle."""

from __future__ import annotations

import pytest

from tinylm.paths import ARTIFACTS
from tinylm.safety.audit import AuditLog
from tinylm.safety.restore import RestoreManager
from tinylm.safety.session import RunInProgress, RunSession


def _headers() -> str:
    candidates = sorted(ARTIFACTS.glob("*/headers"))
    if not candidates:
        pytest.skip("no artifacts committed")
    return str(candidates[0])


def test_simulated_backup_upload_restore(tmp_path):
    from tinylm.device.sim import SimAdapter

    adapter = SimAdapter(dry_run=False, headers_dir=_headers())
    audit = AuditLog(tmp_path / "audit.jsonl")
    manager = RestoreManager(adapter, audit, backups_dir=tmp_path / "backups")
    outcome = manager.take_backup()
    assert outcome.accepted
    artifact = tmp_path / "artifact"
    artifact.write_text("fake build output", encoding="utf-8")
    upload = adapter.upload(artifact)
    assert upload.ok
    restore = manager.restore(outcome.backup)
    assert restore.ok and restore.verified
    kinds = [entry["kind"] for entry in audit.entries()]
    assert kinds == ["backup", "restore"]


def test_restore_runs_when_the_run_fails(tmp_path):
    calls: list[str] = []
    lock = tmp_path / "RUN_IN_PROGRESS"
    with pytest.raises(RuntimeError):
        with RunSession(lock) as session:
            session.on_restore(lambda: calls.append("restore"))
            raise RuntimeError("benchmark exploded")
    assert calls == ["restore"]
    assert not lock.exists()


def test_lockfile_blocks_a_second_run(tmp_path):
    lock = tmp_path / "RUN_IN_PROGRESS"
    with RunSession(lock):
        with pytest.raises(RunInProgress):
            with RunSession(lock):
                pass
    assert not lock.exists()
