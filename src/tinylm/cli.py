"""`tinylm` command line: doctor, detect, run, restore, report, verify, bundle.

Every subcommand is a thin wrapper; the logic lives in the library modules so it
can be tested without a board.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

from . import __version__, paths
from .boards import list_boards, load_board
from .data.dataset import sha256_file

DEFAULT_MODEL = "lm-r4-8b-d48-l2"
SIM_MODEL = "lm-r3-8b-d16-l1"
BOARD_DEFAULT_MODELS = {"uno_r3": "mlp-r3-8b-d16"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _ok(name: str, detail: str = "") -> dict:
    return {"name": name, "ok": True, "detail": detail}


def _warn(name: str, detail: str, fix: str = "") -> dict:
    return {"name": name, "ok": True, "warn": True, "detail": detail, "fix": fix}


def _fail(name: str, detail: str, fix: str) -> dict:
    return {"name": name, "ok": False, "detail": detail, "fix": fix}


def _print_checks(checks: list[dict], title: str) -> bool:
    print(title)
    for check in checks:
        mark = "WARN" if check.get("warn") else ("ok  " if check["ok"] else "FAIL")
        print(f"  [{mark}] {check['name']}: {check['detail']}")
        if check.get("fix"):
            print(f"         fix: {check['fix']}")
    return all(check["ok"] for check in checks)


def _default_model(board_id: str) -> str:
    """The model used when `--model` is omitted, per board."""
    return BOARD_DEFAULT_MODELS.get(board_id, DEFAULT_MODEL)


def _validate_model_for_board(model_id: str, model_dir: Path, board_id: str) -> None:
    """Refuse an R4 model on an R3 (or vice versa) before compiling."""
    spec_path = model_dir / "spec.json"
    if not spec_path.exists():
        return
    target = json.loads(spec_path.read_text(encoding="utf-8")).get("board")
    if not target or target == board_id:
        return
    try:
        same_family = load_board(target).family == load_board(board_id).family
    except (FileNotFoundError, KeyError):
        same_family = True
    if not same_family:
        raise SystemExit(
            f"model {model_id} targets {target}, but --board is {board_id}; "
            "use the model listed for this board (R3: mlp-r3-8b-d16, "
            "R4: lm-r4-*)."
        )


def _artifacts_model(model_id: str | None) -> tuple[str, Path]:
    root = paths.ARTIFACTS
    if not root.exists():
        raise SystemExit("artifacts/ is missing; run scripts/pack_artifacts.py first")
    if model_id:
        target = root / model_id
    else:
        candidates = sorted(p for p in root.iterdir() if (p / "model_q.npz").exists())
        if not candidates:
            raise SystemExit("no quantized model in artifacts/")
        target = candidates[0]
    if not (target / "model_q.npz").exists():
        raise SystemExit(f"{target} has no model_q.npz")
    return target.name, target


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
def cmd_doctor(args) -> int:
    checks = []
    checks.append(_ok("system", f"{platform.system()} {platform.machine()}"))
    checks.append(_ok("python", sys.version.split()[0]))
    checks.append(
        _ok("virtualenv", sys.prefix)
        if ".venv" in sys.prefix
        else _fail("virtualenv", sys.prefix, "run ./setup.sh (or .\\setup.ps1) first")
    )
    for module in ("numpy", "pandas", "matplotlib", "serial", "jinja2", "yaml"):
        try:
            __import__(module)
            checks.append(_ok(f"python module {module}", "installed"))
        except ModuleNotFoundError:
            checks.append(_fail(f"python module {module}", "missing", "pip install -e '.[bench]'"))
    try:
        import torch  # noqa: F401

        checks.append(_ok("torch (optional)", "installed: you can retrain the ladder"))
    except ModuleNotFoundError:
        checks.append(_ok("torch (optional)", "not installed: artifacts/ is enough to benchmark"))

    from .toolchain import arduino_cli, cli_prefix, core_tool, describe, subprocess_env

    if arduino_cli():
        checks.append(_ok("arduino-cli", describe()))
    else:
        checks.append(
            _fail(
                "arduino-cli",
                "not found (PATH and .tools/arduino)",
                "run ./setup.sh (Linux/macOS) or .\\setup.ps1 (Windows), "
                "which installs the pinned arduino-cli into .tools/",
            )
        )
    prefix = cli_prefix()
    if prefix:
        checks.append(_ok("upload tool", f"{prefix[0]} (pinned for uploads)"))
    else:
        checks.append(
            _fail(
                "upload tool",
                "arduino-cli unavailable for the upload step",
                "run ./setup.sh --tools-only (or .\\setup.ps1) and retry",
            )
        )
    if prefix:
        core_list = subprocess.run(
            [*prefix, "core", "list"],
            capture_output=True,
            text=True,
            timeout=60,
            env=subprocess_env(),
        )
        missing = [
            core for core in ("arduino:avr", "arduino:renesas_uno") if core not in core_list.stdout
        ]
        if missing:
            checks.append(
                _warn(
                    "cores",
                    f"missing: {', '.join(missing)}",
                    "run ./setup.sh --tools-only to install the pinned cores",
                )
            )
        else:
            checks.append(_ok("cores", "arduino:avr and arduino:renesas_uno installed"))
    for tool in ("avrdude", "bossac"):
        path = core_tool(tool)
        checks.append(
            _ok(f"core tool {tool}", str(path))
            if path
            else _warn(
                f"core tool {tool}",
                "not found in .tools/arduino",
                "run ./setup.sh --tools-only; AVR backup needs avrdude, R4 upload needs bossac",
            )
        )
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    checks.append(
        _ok("C compiler", cc)
        if cc
        else _fail(
            "C compiler",
            "not found",
            "install gcc/clang (needed by the golden host test and the simulator)",
        )
    )
    try:
        from .device.ports import port_accessible, usb_serial_ports

        ports = usb_serial_ports()
        if ports:
            blocked = [port["device"] for port in ports if not port_accessible(port["device"])]
            if blocked:
                checks.append(
                    _fail(
                        "serial access",
                        f"cannot open: {', '.join(blocked)}",
                        "sudo usermod -aG uucp $USER (Arch) or dialout (Debian/Ubuntu), "
                        "then log out and back in; or grant an ACL on the device",
                    )
                )
            else:
                checks.append(
                    _ok(
                        "serial access",
                        f"{len(ports)} USB serial port(s): "
                        + ", ".join(port["device"] for port in ports),
                    )
                )
        else:
            checks.append(
                _warn(
                    "serial access",
                    "no USB serial port connected yet",
                    "plug the board in and rerun doctor; if it then fails, add the user to "
                    "uucp (Arch) or dialout (Debian/Ubuntu)",
                )
            )
    except ModuleNotFoundError:
        checks.append(_fail("serial ports", "pyserial missing", "pip install -e '.[bench]'"))
    if platform.system() == "Linux" and os.geteuid() != 0:
        import grp

        groups = set()
        for gid in os.getgroups():
            try:
                groups.add(grp.getgrgid(gid).gr_name)
            except KeyError:
                continue
        if not ({"uucp", "dialout"} & groups):
            checks.append(
                _warn(
                    "serial groups",
                    f"user groups: {', '.join(sorted(groups)) or 'unknown'}",
                    "sudo usermod -aG uucp $USER (Arch) or dialout (Debian/Ubuntu), "
                    "then log out and back in",
                )
            )
        else:
            checks.append(
                _ok(
                    "serial groups",
                    f"member of {'uucp' if 'uucp' in groups else 'dialout'}",
                )
            )
    usage = shutil.disk_usage(paths.ROOT)
    free_gb = usage.free / 1e9
    checks.append(
        _ok("disk", f"{free_gb:.1f} GB free")
        if free_gb > 1
        else _fail("disk", f"{free_gb:.1f} GB free", "free at least 1 GB")
    )
    ok = _print_checks(checks, "tinylm doctor")
    if not ok:
        print("\nFix the FAIL lines above and rerun.")
    elif any(check.get("warn") for check in checks):
        print("\nNo blocking problems; review the WARN lines before plugging the board.")
    else:
        print("\nAll good.")
    return 0 if ok else 1


# --------------------------------------------------------------------------
# detect
# --------------------------------------------------------------------------
def cmd_detect(args) -> int:
    boards = list_boards() if not args.board else [args.board]
    any_found = False
    for board_id in boards:
        try:
            profile = load_board(board_id)
        except FileNotFoundError:
            print(f"{board_id}: unknown profile")
            continue
        from .device import get_adapter

        adapter = get_adapter(board_id, dry_run=True, port=args.port)
        found = adapter.detect()
        if not found:
            print(f"{profile.id:16s} {profile.name:28s} not connected")
            continue
        any_found = True
        for info in found:
            redacted = info.redacted()
            print(
                f"{profile.id:16s} {info.name:28s} port={info.port} fqbn={info.fqbn} "
                f"vid={redacted.vid} pid={redacted.pid} serial={redacted.serial_number}"
            )
            if info.fqbn.lower() != profile.fqbn.lower():
                print(
                    f"  !! declared {profile.fqbn} but the board reports {info.fqbn}; "
                    "use the profile that matches the board silkscreen"
                )
            for note in info.notes:
                print(f"  note: {note}")
    if not any_found:
        print("\nNo board detected. Only a read-only scan was performed.")
    return 0


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def _require_hardware_allowed(board_id: str, *, enable_r3_hardware: bool) -> None:
    """v2 scope: the Uno R3 is compile-only unless explicitly enabled."""
    if board_id == "sim":
        return
    board = load_board(board_id)
    if board.hardware_tests == "disabled" and not enable_r3_hardware:
        raise SystemExit(
            f"{board.name} is compile-only by default (hardware_tests: disabled). "
            "Compile/budget with scripts/build_and_flash.py, or pass "
            "--enable-r3-hardware to explicitly allow writing to the board."
        )


def _models_for_board(board_id: str) -> list[tuple[str, Path]]:
    """All shipped artifacts compatible with the board family, in stable order."""
    target_family = load_board(board_id).family
    out: list[tuple[str, Path]] = []
    for directory in sorted(p for p in paths.ARTIFACTS.iterdir() if (p / "model_q.npz").exists()):
        spec_path = directory / "spec.json"
        if not spec_path.exists():
            continue
        try:
            target = json.loads(spec_path.read_text(encoding="utf-8")).get("board")
            if not target or load_board(target).family != target_family:
                continue
        except (FileNotFoundError, KeyError, ValueError):
            continue
        out.append((directory.name, directory))
    return out


def _execute_one(args, *, board_id: str, model_id: str, model_dir: Path, suite: str) -> dict:
    from .safety.audit import AuditLog
    from .safety.session import RunSession

    upload_limits = {"smoke": 4, "standard": 20, "full": 60}
    session = RunSession()
    try:
        session.__enter__()
    except Exception as exc:
        print(f"{exc}\nRun `tinylm restore` first.", file=sys.stderr)
        raise SystemExit(2) from exc

    audit = AuditLog(paths.ROOT / "audit.jsonl")
    try:
        if board_id == "sim":
            from .bench.runner import run_simulated

            return run_simulated(
                model_id=model_id,
                model_dir=model_dir,
                suite=suite,
                audit=audit,
                session=session,
            )
        from .bench.runner import run_hardware

        return run_hardware(
            board_id=board_id,
            model_id=model_id,
            model_dir=model_dir,
            suite=suite,
            port=args.port,
            confirm=args.confirm,
            dry_run=args.dry_run,
            allow_more_uploads=args.allow_more_uploads,
            no_backup_original_known=args.no_backup_original_known,
            audit=audit,
            session=session,
            upload_limit=upload_limits[suite],
            enable_r3_hardware=bool(getattr(args, "enable_r3_hardware", False)),
        )
    except SystemExit:
        raise
    except Exception as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        session.close()


def _write_combined_manifest(
    manifests: list[Path], *, board_id: str, suite: str, simulated: bool
) -> Path:
    from datetime import datetime

    from .paths import RESULTS

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    combined_dir = RESULTS / "raw" / board_id / "combined" / stamp
    combined_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    first_run = None
    for manifest_path in manifests:
        manifest_path = Path(manifest_path)
        run = json.loads(manifest_path.read_text(encoding="utf-8"))
        if first_run is None:
            first_run = run
        entries.append(
            {
                "model": run["model"],
                "manifest": str(manifest_path),
                "data_dir": manifest_path.parent.name,
                "lang": run.get("lang", "en"),
                "golden_passed": run["golden"]["passed"],
                "hashes": run.get("hashes", {}),
            }
        )
    combined = {
        "run_id": stamp,
        "combined": True,
        "simulated": simulated,
        "board": board_id,
        "model": "multiple",
        "suite": suite,
        "environment": (first_run or {}).get("environment", {}),
        "device": (first_run or {}).get("device", {}),
        "runs": entries,
    }
    path = combined_dir / "run.json"
    path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    return path


def cmd_run(args) -> int:
    suite = args.suite
    if not args.board or args.board == "auto":
        args.board = "sim" if args.sim else _pick_board()
    _require_hardware_allowed(
        args.board, enable_r3_hardware=bool(getattr(args, "enable_r3_hardware", False))
    )

    all_models = bool(getattr(args, "all_models", False)) and not args.model
    if all_models and args.board != "sim":
        targets = _models_for_board(args.board)
        if not targets:
            raise SystemExit(f"no compatible artifacts found for board {args.board}")
    else:
        default_model = SIM_MODEL if args.board == "sim" else _default_model(args.board)
        model_id, model_dir = _artifacts_model(args.model or default_model)
        if args.board != "sim":
            _validate_model_for_board(model_id, model_dir, args.board)
        targets = [(model_id, model_dir)]

    manifests: list[Path] = []
    for model_id, model_dir in targets:
        print(f"\n=== model: {model_id} ({args.board}, suite {suite}) ===")
        outcome = _execute_one(
            args, board_id=args.board, model_id=model_id, model_dir=model_dir, suite=suite
        )
        if outcome.get("dry_run") and not outcome.get("manifest"):
            print("\ndry-run complete: all commands were printed, nothing was written to the board")
            return 0
        if outcome.get("manifest"):
            manifests.append(Path(outcome["manifest"]))

    if not manifests:
        return 0
    for manifest in manifests:
        print(f"run manifest: {manifest}")
    target_manifest = manifests[0]
    if len(manifests) > 1:
        target_manifest = _write_combined_manifest(
            manifests, board_id=args.board, suite=suite, simulated=args.board == "sim"
        )
        print(f"combined manifest: {target_manifest}")
    if args.report:
        from .report.build import build_report

        report = build_report(run_manifest=target_manifest)
        print(f"report      : {report}")
    return 0


def _pick_board() -> str:
    for board_id in list_boards():
        from .device import get_adapter

        try:
            if get_adapter(board_id, dry_run=True).detect():
                return board_id
        except Exception:  # pragma: no cover - detection best effort
            continue
    raise SystemExit("no board detected; pass --board <id> or --board sim")


# --------------------------------------------------------------------------
# restore / report / verify / bundle
# --------------------------------------------------------------------------
def cmd_restore(args) -> int:
    from .device.base import BackupResult, get_adapter

    board_id = args.board or "uno_r3"
    backups = sorted(paths.BACKUPS.glob(f"{board_id}*.hex"))
    if not backups:
        print(f"no backup for {board_id} in {paths.BACKUPS}", file=sys.stderr)
        return 1
    path = backups[-1]
    adapter = get_adapter(board_id, dry_run=args.dry_run, port=args.port)
    result = adapter.restore(
        BackupResult(
            path=path, sha256=sha256_file(path), coverage="full_application_area", verified=True
        )
    )
    print(f"restore verified: {result.verified} ({result.note})")
    return 0 if result.ok else 1


def cmd_report(args) -> int:
    from .report.build import build_report

    out = build_report(run_manifest=Path(args.run) if args.run else None, latest=args.latest)
    print(out)
    if getattr(args, "zip", False):
        from .report.package import build_package

        package = build_package(out / "data" / "run.json", out)
        print(f"\npackage : {package.path}")
        print(f"sha256  : {package.sha256}")
        print(f"resumo  : {package.summary}")
        print("\nEnvie o .zip; o resumo e o sha256 podem ir como texto na mensagem.")
    return 0


def _line_ending_hint(path: Path, expected: str) -> str:
    """Explain a hash mismatch caused only by CRLF (Windows checkout)."""
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    if b"\r\n" not in data:
        return ""
    import hashlib

    normalized = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() == expected:
        return (
            " (content matches after normalizing line endings: this checkout "
            "converted LF to CRLF; re-clone or set core.autocrlf=false)"
        )
    return ""


def cmd_verify(args) -> int:
    if getattr(args, "package", None):
        from .report.package import fingerprint, verify_package

        package = Path(args.package)
        problems = verify_package(package)
        if problems:
            print("verify FAILED")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print(f"package ok: every hash matches ({package.name})")
        print(f"fingerprint: {fingerprint(package)}")
        return 0
    manifest_path = Path(args.manifest) if args.manifest else paths.ARTIFACTS / "manifest.json"
    if not manifest_path.exists():
        print(f"manifest not found: {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    problems = []
    for model, files in manifest.get("models", {}).items():
        for relative, info in files.items():
            path = root / model / relative
            if not path.exists():
                problems.append(f"missing: {model}/{relative}")
                continue
            digest = sha256_file(path)
            if digest != info["sha256"]:
                hint = _line_ending_hint(path, info["sha256"])
                problems.append(f"hash mismatch: {model}/{relative}{hint}")
    if problems:
        print("verify FAILED")
        for problem in problems:
            print(f"  {problem}")
        return 1
    total = sum(len(files) for files in manifest.get("models", {}).values())
    print(f"verify ok: {total} files match the manifest")
    return 0


def cmd_bundle(args) -> int:
    stamp = date.today().isoformat()
    out = Path(args.out) if args.out else paths.ROOT / "dist" / f"tinylm-bundle-{stamp}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    include = [
        "artifacts",
        "config",
        "data/generated",
        "firmware/common",
        "tests/host",
        "requirements.lock",
    ]
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for entry in include:
            path = paths.ROOT / entry
            if path.is_file():
                archive.write(path, entry)
            elif path.is_dir():
                for file in path.rglob("*"):
                    if file.is_file() and "__pycache__" not in file.parts:
                        archive.write(file, str(file.relative_to(paths.ROOT)))
        if paths.TOOLS.exists():
            for file in paths.TOOLS.rglob("*"):
                if file.is_file():
                    archive.write(file, str(file.relative_to(paths.ROOT)))
    print(f"bundle written: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tinylm", description="Tiny LMs on Arduino Unos")
    parser.add_argument("--version", action="version", version=f"tinylm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="diagnose the machine").set_defaults(func=cmd_doctor)

    detect = sub.add_parser("detect", help="list connected boards (read-only)")
    detect.add_argument("--board")
    detect.add_argument("--port")
    detect.set_defaults(func=cmd_detect)

    run = sub.add_parser("run", help="guided run: doctor, detect, backup, upload, bench, restore")
    run.add_argument("--board", default="sim", help="sim | auto | profile id")
    run.add_argument("--suite", default="smoke", choices=["smoke", "standard", "full"])
    run.add_argument("--model")
    run.add_argument(
        "--all-models",
        action="store_true",
        help="run every artifact compatible with the board family (one upload per model)",
    )
    run.add_argument("--port")
    run.add_argument("--sim", action="store_true", help="force the virtual device")
    run.add_argument("--confirm", action="store_true", help="confirm USB-only power, no wiring")
    run.add_argument("--dry-run", action="store_true", help="print every command, write nothing")
    run.add_argument("--allow-more-uploads", action="store_true")
    run.add_argument("--no-backup-original-known", action="store_true")
    run.add_argument(
        "--enable-r3-hardware",
        action="store_true",
        help="explicitly allow writing to the Uno R3 (compile-only by default)",
    )
    run.add_argument("--no-report", dest="report", action="store_false")
    run.set_defaults(func=cmd_run, report=True)

    restore = sub.add_parser("restore", help="restore the original firmware from a backup")
    restore.add_argument("--board", default="uno_r3")
    restore.add_argument("--port")
    restore.add_argument("--dry-run", action="store_true")
    restore.set_defaults(func=cmd_restore)

    report = sub.add_parser("report", help="generate the run report")
    report.add_argument("--run", help="path to a run manifest")
    report.add_argument("--latest", action="store_true")
    report.add_argument("--zip", action="store_true", help="also build the shareable package")
    report.set_defaults(func=cmd_report)

    verify = sub.add_parser("verify", help="recompute artifact or package hashes")
    verify.add_argument("--manifest")
    verify.add_argument("--package", help="verify a tinylm run .zip")
    verify.set_defaults(func=cmd_verify)

    bundle = sub.add_parser("bundle", help="zip the pinned tools and artifacts for offline use")
    bundle.add_argument("--out")
    bundle.set_defaults(func=cmd_bundle)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
