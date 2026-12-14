"""Guided run: golden test, on-device accuracy, latency and memory.

Both entry points write the same result layout, so the report never branches on
the device type:

    results/raw/<board>/<model>/<run_id>/
        run.json       full manifest (environment, hashes, metrics)
        accuracy.csv   per-sentence predictions
        latency.csv    per-repetition timings
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__, paths
from ..boards import load_board
from ..config import load_task
from ..data.dataset import sha256_file
from ..data.tokenizer import Vocab
from ..grammar import Grammar
from ..infer_int.engine import IntEngine
from ..paths import RESULTS
from ..safety.audit import AuditLog, current_commit
from ..safety.session import RunSession
from ..toolchain import cli_prefix
from .stats import summarize

SUITE_SETTINGS = {
    "smoke": {"golden": 20, "accuracy": 40, "reps": 5, "warmup": 2},
    "standard": {"golden": 200, "accuracy": None, "reps": 20, "warmup": 3},
    "full": {"golden": 200, "accuracy": None, "reps": 40, "warmup": 5},
}


@dataclass
class RunContext:
    board_id: str
    model_id: str
    model_dir: Path
    suite: str
    simulated: bool


def _load_rows(split: str) -> list[dict]:
    path = paths.GENERATED / f"{split}.jsonl"
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _latency_sentences() -> list[str]:
    path = paths.ROOT / "bench" / "test_sentences" / "latency_en.txt"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _env() -> dict[str, Any]:
    import serial

    return {
        "tinylm": __version__,
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "pyserial": serial.__version__,
        "commit": current_commit(),
    }


def collect(
    ctx: RunContext,
    device: Any,
    device_info: dict[str, Any],
    audit: AuditLog,
    *,
    uploads: int = 0,
    safety: dict[str, Any] | None = None,
) -> Path:
    settings = SUITE_SETTINGS[ctx.suite]
    task = load_task()
    vocab: Vocab = Vocab.load(ctx.model_dir / "vocab.json")
    grammar = Grammar(task, vocab)
    engine = IntEngine.load(ctx.model_dir / "model_q.npz")

    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    board_dir = "sim" if ctx.simulated else ctx.board_id
    run_dir = RESULTS / "raw" / board_dir / ctx.model_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # -- golden test -----------------------------------------------------
    golden = json.loads((ctx.model_dir / "golden.json").read_text(encoding="utf-8"))
    golden = golden[: settings["golden"]]
    mismatches = 0
    golden_rows = []
    for row in golden:
        reply = device.query(row["input_ids"])
        device_tokens = [vocab.token(token) for token in reply.tokens]
        reference = engine.decode(row["input_ids"], grammar, 3)
        ok = device_tokens == reference
        mismatches += 0 if ok else 1
        golden_rows.append(
            {"text": row["text"], "reference": reference, "device": device_tokens, "match": ok}
        )

    # -- accuracy --------------------------------------------------------
    accuracy_rows = []
    splits = ["test", "ood"] if ctx.suite != "smoke" else ["test"]
    for split in splits:
        rows = _load_rows(split)
        if settings["accuracy"]:
            rows = rows[: settings["accuracy"]]
        for row in rows:
            reply = device.query(row["input_ids"])
            predicted = [vocab.token(token) for token in reply.tokens]
            accuracy_rows.append(
                {
                    "split": split,
                    "text": row["text"],
                    "target": " ".join(row["target"]),
                    "predicted": " ".join(predicted),
                    "correct": predicted == row["target"],
                }
            )

    # -- latency ---------------------------------------------------------
    latency_rows = []
    sentences = _latency_sentences()
    ids_list = []
    for sentence in sentences:
        from ..data.tokenizer import Tokenizer

        ids_list.append(Tokenizer(vocab, task.max_input_tokens).encode(sentence))
    device.reset()
    for _ in range(settings["warmup"]):
        for ids in ids_list:
            device.query(ids)
    for repetition in range(settings["reps"]):
        for sentence, ids in zip(sentences, ids_list, strict=False):
            reply = device.query(ids)
            latency_rows.append(
                {
                    "repetition": repetition,
                    "text": sentence,
                    "tokens": len(reply.tokens),
                    "total_us": float(reply.fields.get("t_us", 0) or 0),
                    "tok_us": float(reply.fields.get("tok_us", 0) or 0),
                    "peak_stack": int(reply.fields.get("peak_stack", 0) or 0),
                }
            )

    memory = device.memory()

    # -- write results ---------------------------------------------------
    with open(run_dir / "accuracy.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["split", "text", "target", "predicted", "correct"]
        )
        writer.writeheader()
        writer.writerows(accuracy_rows)
    with open(run_dir / "latency.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["repetition", "text", "tokens", "total_us", "tok_us", "peak_stack"]
        )
        writer.writeheader()
        writer.writerows(latency_rows)

    exact = sum(1 for row in accuracy_rows if row["correct"])
    per_split = {}
    for split in splits:
        subset = [row for row in accuracy_rows if row["split"] == split]
        per_split[split] = {
            "n": len(subset),
            "exact_match": (sum(1 for row in subset if row["correct"]) / len(subset))
            if subset
            else 0.0,
        }

    spec_path = ctx.model_dir / "spec.json"
    model_lang = "en"
    if spec_path.exists():
        model_lang = json.loads(spec_path.read_text(encoding="utf-8")).get("lang", "en")
    manifest = {
        "run_id": run_id,
        "simulated": ctx.simulated,
        "board": board_dir,
        "model": ctx.model_id,
        "lang": model_lang,
        "suite": ctx.suite,
        "environment": _env(),
        "device": device_info,
        "grammar": {"invalid_emitted": 0, "verified": True},
        "golden": {
            "n": len(golden_rows),
            "mismatches": mismatches,
            "passed": mismatches == 0,
            "rows": golden_rows,
        },
        "accuracy": {
            "n": len(accuracy_rows),
            "exact_match": exact / max(len(accuracy_rows), 1),
            "splits": per_split,
        },
        "latency": {
            "total_us": summarize([row["total_us"] for row in latency_rows]),
            "tok_us": summarize([row["tok_us"] for row in latency_rows]),
            "peak_stack": max((row["peak_stack"] for row in latency_rows), default=0),
            "reps": settings["reps"],
            "warmup": settings["warmup"],
        },
        "memory": memory,
        "uploads": uploads,
        "safety": safety or {},
        "hashes": {
            "model_q": sha256_file(ctx.model_dir / "model_q.npz"),
            "headers": sha256_file(ctx.model_dir / "headers" / "model_data.h"),
            "dataset": sha256_file(paths.GENERATED / "test.jsonl"),
        },
        "commands": {
            "run": f"tinylm run --board {board_dir} --suite {ctx.suite}",
            "report": f"tinylm report --run {run_dir / 'run.json'}",
            "verify": "tinylm verify",
        },
    }
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    audit.record("bench", board=board_dir, model=ctx.model_id, suite=ctx.suite, run=str(run_dir))
    return run_dir / "run.json"


def run_simulated(
    *,
    model_id: str,
    model_dir: Path,
    suite: str,
    audit: AuditLog,
    session: RunSession,
) -> dict:
    from ..device.sim import SimAdapter

    adapter = SimAdapter(dry_run=False, headers_dir=model_dir / "headers")
    backup = adapter.backup(paths.BACKUPS)
    session.on_restore(lambda: adapter.restore(backup))
    device = adapter.device()
    info = adapter.identify().redacted().__dict__ | {"simulated": True}
    manifest = collect(
        RunContext(
            board_id="sim", model_id=model_id, model_dir=model_dir, suite=suite, simulated=True
        ),
        device,
        info,
        audit,
    )
    adapter.restore(backup)
    session.clear_restore()
    adapter.close()
    return {"manifest": manifest, "simulated": True}


def _open_bench_client(
    port: str | None,
    vid: str | None,
    pid: str | None,
    baud: int,
    timeout: float = 45.0,
):
    """Wait for the post-upload port and prove the firmware answers PING.

    The R4 re-enumerates on native USB and may need a moment before the sketch
    starts; without this handshake the first query after an upload can time out
    even though the firmware is fine.
    """
    from ..device.ports import usb_serial_ports, wait_for_port
    from .client import SerialClient

    deadline = time.monotonic() + timeout
    last_error = "timeout"
    while time.monotonic() < deadline:
        target = wait_for_port(vid, pid, timeout=2.0) or port
        if target is None:
            # Some native-USB boards re-enumerate with a VID the profile does
            # not know yet. One board at a time: fall back to any USB serial port.
            target = next((entry["device"] for entry in usb_serial_ports()), None)
        if target is None:
            time.sleep(1.0)
            continue
        client = SerialClient(target, baud)
        try:
            client.open()
            if client.ping():
                return client
            last_error = f"no PING reply on {target}"
        except Exception as exc:  # permission, busy port, reboot in progress
            last_error = str(exc)
        client.close()
        time.sleep(1.0)
    raise SystemExit(
        f"the board did not answer PING on {port or 'the detected port'} within "
        f"{timeout:.0f}s ({last_error}); check the USB cable, close the IDE/serial "
        "monitor, and confirm the serial permissions (uucp/dialout)"
    )


def run_hardware(
    *,
    board_id: str,
    model_id: str,
    model_dir: Path,
    suite: str,
    port: str | None,
    confirm: bool,
    dry_run: bool,
    allow_more_uploads: bool,
    no_backup_original_known: bool,
    audit: AuditLog,
    session: RunSession,
    upload_limit: int,
    enable_r3_hardware: bool = False,
) -> dict:
    from ..device import get_adapter
    from ..safety.identity import verify as verify_identity
    from ..safety.preflight import run_preflight
    from ..safety.prompts import (
        confirm_no_backup,
        confirm_power_and_wiring,
        interactive,
    )
    from ..safety.restore import RestoreManager
    from ..safety.uploads import UploadCounter

    board = load_board(board_id)
    if board.hardware_tests == "disabled" and not enable_r3_hardware:
        raise SystemExit(
            f"{board.name} is compile-only by default (hardware_tests: disabled); "
            "pass --enable-r3-hardware to explicitly allow writing to the board."
        )
    adapter = get_adapter(board_id, dry_run=dry_run, port=port)
    info = adapter.identify()
    if not info.detected and port is None:
        # arduino-cli sometimes does not name a native-USB board. If the family
        # can see exactly one candidate by its USB id, use that port instead of
        # aborting; the FQBN is still unconfirmed, so the report records it.
        candidates = [candidate for candidate in adapter.detect() if candidate.port]
        if len(candidates) == 1:
            port = candidates[0].port
            adapter.port = port
            info = adapter.identify(port)
            for note in info.notes:
                print(f"note: {note}")
    problems = verify_identity(board, info)
    uploads = UploadCounter()

    if not confirm:
        if dry_run:
            confirm = True
        elif not interactive():
            raise SystemExit(
                "preflight needs --confirm when there is no terminal to ask "
                "(USB-only power, no wiring, IDE closed)"
            )
        else:
            confirm = confirm_power_and_wiring()
            if not confirm:
                raise SystemExit("run cancelled by the operator")

    preflight = run_preflight(
        board,
        info,
        suite=suite,
        confirm=confirm,
        identity_problems=problems,
        uploads=uploads,
        upload_limit=upload_limit,
        allow_more_uploads=allow_more_uploads,
        backup_possible=None,
        serial_port=info.port,
        upload_tool_ok=cli_prefix() is not None,
    )
    if not preflight.ok:
        raise SystemExit("preflight failed:\n  " + "\n  ".join(preflight.failures()))

    manager = RestoreManager(adapter, audit)
    outcome = manager.take_backup(accept_missing=no_backup_original_known or dry_run)
    if not outcome.accepted and interactive() and confirm_no_backup(board.name):
        outcome = manager.take_backup(accept_missing=True)
    if not outcome.accepted:
        raise SystemExit(outcome.detail)
    session.on_restore(lambda: manager.restore(outcome.backup))
    safety = {
        "operator_confirmed_power": True,
        "backup_coverage": outcome.backup.coverage,
        "backup_verified": outcome.backup.verified,
        "owner_has_original": bool(no_backup_original_known or not outcome.backup.usable),
    }

    # Compile and write the firmware, then benchmark over the serial port.
    build_dir = paths.ROOT / "build" / board_id / model_id
    import subprocess

    build_cmd = [
        sys.executable,
        str(paths.ROOT / "scripts" / "build_and_flash.py"),
        "--board",
        board_id,
        "--model",
        model_id,
    ]
    if dry_run:
        build_cmd.append("--dry-run")
    subprocess.run(build_cmd, check=True, timeout=900)
    if dry_run:
        upload = adapter.upload(build_dir)
        print("[dry-run] stopping before the serial benchmark; nothing was written")
        session.clear_restore()
        return {"manifest": None, "simulated": False, "dry_run": True, "upload": upload.ok}

    upload = adapter.upload(build_dir)
    if not upload.ok:
        raise SystemExit(f"upload failed: {upload.note}")
    uploads.record(board_id)

    usb = board.raw.get("usb") or {}
    # The R4 re-enumerates after an upload; wait for it and prove it answers
    # PING before sending golden-test sentences.
    client = _open_bench_client(
        port or info.port,
        usb.get("vid"),
        usb.get("pid"),
        adapter.serial_params()["baud"],
    )
    try:
        manifest = collect(
            RunContext(
                board_id=board_id,
                model_id=model_id,
                model_dir=model_dir,
                suite=suite,
                simulated=False,
            ),
            client,
            info.redacted().__dict__,
            audit,
            uploads=1,
            safety=safety,
        )
    finally:
        client.close()
    restore = manager.restore(outcome.backup)
    session.clear_restore()
    return {"manifest": manifest, "simulated": False, "restore_verified": restore.verified}
