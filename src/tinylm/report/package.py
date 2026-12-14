"""Run package: one small file that carries the results and can be verified.

The package is what the board owner sends back (WhatsApp, e-mail, drive). It
contains the report, the raw CSVs, the run manifest, the audit trail and a
SHA256SUMS file; `tinylm verify --package` recomputes everything and cross-checks
the model/dataset hashes against the committed manifests.

Integrity honesty: this is **tamper-evident**, not tamper-proof. Someone who
rewrites a CSV *and* regenerates SHA256SUMS produces a self-consistent package;
the defence is the fingerprint of the zip sent through a second channel.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..data.dataset import sha256_file
from ..paths import ARTIFACTS, GENERATED, ROOT

FIXED_TIME = (1980, 1, 1, 0, 0, 0)


@dataclass
class PackageResult:
    path: Path
    sha256: str
    summary: str


def _summary(run: dict) -> str:
    if run.get("runs"):
        models = len(run["runs"])
        return (
            f"{models} models @ {run.get('board')} | suite {run.get('suite')} | {run.get('run_id')}"
        )
    splits = run.get("accuracy", {}).get("splits", {})
    test = splits.get("test", {}).get("exact_match")
    ood = splits.get("ood", {}).get("exact_match")
    latency = run.get("latency", {}).get("tok_us", {}).get("mean")
    golden = run.get("golden", {}).get("mismatches")
    parts = [
        f"{run.get('model')} @ {run.get('board')}",
        f"test {test * 100:.1f}%" if test is not None else "test n/a",
        f"ood {ood * 100:.1f}%" if ood is not None else "ood n/a",
        f"{latency:.0f} us/token" if latency else "latency n/a",
        f"golden {golden} div" if golden is not None else "golden n/a",
    ]
    return " | ".join(parts)


def build_package(run_manifest: Path, report_dir: Path) -> PackageResult:
    run_manifest = Path(run_manifest)
    report_dir = Path(report_dir)
    run = json.loads(run_manifest.read_text(encoding="utf-8"))

    out_dir = ROOT / "dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    if run.get("runs"):
        name = f"tinylm-{run['board']}-{run.get('suite', 'standard')}-{run['run_id']}.zip"
    else:
        name = f"tinylm-{run['board']}-{run['model']}-{run['run_id']}.zip"
    target = out_dir / name

    files: dict[str, bytes] = {}
    for path in sorted(report_dir.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            files[f"report/{path.relative_to(report_dir).as_posix()}"] = path.read_bytes()
    for extra, archive_name in (
        (ROOT / "audit.jsonl", "audit.jsonl"),
        (run_manifest, "run.json"),
    ):
        if extra.exists():
            files[archive_name] = extra.read_bytes()

    package_info = {
        "format": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "board": run.get("board"),
        "model": run.get("model") or ("multiple" if run.get("runs") else None),
        "run_id": run.get("run_id"),
        "suite": run.get("suite"),
        "simulated": run.get("simulated"),
        "on_board": not run.get("simulated", False),
        "golden_passed": (
            run.get("golden", {}).get("passed")
            if not run.get("runs")
            else all(entry.get("golden_passed") for entry in run["runs"])
        ),
        "environment": run.get("environment", {}),
        "hashes": run.get("hashes", {}),
        "summary": _summary(run),
    }
    if run.get("runs"):
        package_info["runs"] = run["runs"]
    files["PACKAGE.json"] = (json.dumps(package_info, indent=2) + "\n").encode("utf-8")
    guide = (
        "tinylmArduino — pacote de resultados\r\n"
        "=======================================\r\n\r\n"
        "Conteúdo:\r\n"
        "  report/report.md  -> relatório completo (abra em qualquer editor Markdown)\r\n"
        "  report/figures/   -> figuras geradas\r\n"
        "  report/data/      -> dados brutos (CSV/JSON) de cada modelo\r\n"
        "  report/audit.jsonl, audit.jsonl -> trilha de auditoria das escritas\r\n"
        "  report/manifest.json, PACKAGE.json -> hashes e metadados\r\n"
        "  SHA256SUMS        -> hashes de todos os arquivos do pacote\r\n\r\n"
        "Para verificar a integridade:\r\n"
        "  tinylm verify --package <este-arquivo.zip>\r\n\r\n"
        "Execução SIMULADA (quando marcada no relatório) não substitui medições reais.\r\n"
    )
    files["LEIA-ME.txt"] = guide.encode("utf-8")

    sums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    )
    files["SHA256SUMS"] = sums.encode("utf-8")

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)

    return PackageResult(path=target, sha256=sha256_file(target), summary=_summary(run))


def _expected_hashes(package: dict) -> list[str]:
    """Cross-check against the committed manifests (repo integrity, not the zip)."""
    problems: list[str] = []
    artifacts_manifest = ARTIFACTS / "manifest.json"
    artifacts_data = (
        json.loads(artifacts_manifest.read_text(encoding="utf-8"))
        if artifacts_manifest.exists()
        else {}
    )
    dataset_manifest = GENERATED / "manifest.json"
    dataset_expected = None
    if dataset_manifest.exists():
        data = json.loads(dataset_manifest.read_text(encoding="utf-8"))
        dataset_expected = ((data.get("splits") or {}).get("test") or {}).get("sha256")

    entries = package.get("runs") or [
        {
            "model": package.get("model"),
            "hashes": package.get("hashes") or {},
            "golden_passed": package.get("golden_passed"),
        }
    ]
    for entry in entries:
        model = entry.get("model")
        hashes = entry.get("hashes") or (package.get("hashes") or {})
        if artifacts_data and model:
            artifact = (artifacts_data.get("models") or {}).get(model, {})
            expected = (artifact.get("model_q.npz") or {}).get("sha256")
            if expected and hashes.get("model_q") and expected != hashes["model_q"]:
                problems.append(
                    f"model_q.npz hash does not match the committed artifacts ({model})"
                )
        if dataset_expected and hashes.get("dataset") and dataset_expected != hashes["dataset"]:
            problems.append("dataset hash does not match data/generated/manifest.json")
    return problems


def verify_package(path: Path) -> list[str]:
    path = Path(path)
    problems: list[str] = []
    if not path.exists():
        return [f"package not found: {path}"]
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if "SHA256SUMS" not in names:
            return ["SHA256SUMS missing from the package"]
        if "PACKAGE.json" not in names:
            return ["PACKAGE.json missing from the package"]
        listed: dict[str, str] = {}
        for line in archive.read("SHA256SUMS").decode("utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split("  ", 1)
            listed[name] = digest
        for name, digest in listed.items():
            if name not in names:
                problems.append(f"listed but missing from the zip: {name}")
                continue
            actual = hashlib.sha256(archive.read(name)).hexdigest()
            if actual != digest:
                problems.append(f"hash mismatch inside the package: {name}")
        extra = {name for name in names - set(listed) - {"SHA256SUMS"} if not name.endswith("/")}
        if extra:
            problems.append(f"files not covered by SHA256SUMS: {sorted(extra)}")
        package = json.loads(archive.read("PACKAGE.json").decode("utf-8"))
    problems.extend(_expected_hashes(package))
    return problems


def fingerprint(path: Path) -> str:
    return sha256_file(path)
