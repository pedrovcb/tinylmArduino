"""Report generator: Markdown + figures from a run manifest, nothing typed by hand."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..paths import ARTIFACTS, REPORTS, RESULTS
from ..safety.redact import redact_identifier

TEMPLATES = Path(__file__).parent / "templates"


def find_run(run_manifest: str | Path | None = None, latest: bool = False) -> Path:
    if run_manifest is not None:
        path = Path(run_manifest)
        if path.is_dir():
            path = path / "run.json"
        if not path.exists():
            raise FileNotFoundError(f"run manifest not found: {path}")
        return path
    if not latest:
        raise ValueError("pass a run manifest or --latest")
    candidates = list(RESULTS.glob("raw/*/*/*/run.json"))
    if not candidates:
        raise FileNotFoundError("no run found under results/raw; run `tinylm run` first")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _figure_accuracy(run: dict, out: Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:  # pragma: no cover - plotting is optional
        return None
    splits = run["accuracy"]["splits"]
    if not splits:
        return None
    names = list(splits)
    values = [splits[name]["exact_match"] * 100 for name in names]
    figure, axis = plt.subplots(figsize=(4, 3))
    axis.bar(names, values, color="#3b6ea5")
    axis.set_ylabel("exact match (%)")
    axis.set_ylim(0, 105)
    axis.set_title(f"{run['model']} - {run['board']}")
    for index, value in enumerate(values):
        axis.text(index, value + 2, f"{value:.1f}", ha="center", fontsize=8)
    figure.tight_layout()
    path = out / "accuracy.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path.name


def _figure_latency(rows: list[dict], out: Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:  # pragma: no cover
        return None
    values = [float(row["tok_us"]) for row in rows if float(row["tok_us"]) > 0]
    if not values:
        return None
    figure, axis = plt.subplots(figsize=(4, 3))
    axis.hist(values, bins=20, color="#6b8e23")
    axis.set_xlabel("us per token")
    axis.set_ylabel("count")
    figure.tight_layout()
    path = out / "latency.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path.name


def _read_csv(path: Path) -> list[dict]:
    import csv

    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _artifact_stats(model: str) -> dict:
    """Vocabulary size, parameter count and compiled weight bytes from artifacts."""
    stats = {"vocab_size": "n/a", "params": "n/a", "flash_bytes": "n/a"}
    root = ARTIFACTS / model
    try:
        vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        stats["vocab_size"] = len(vocab.get("tokens", []))
    except (OSError, ValueError):
        pass
    try:
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        stats["params"] = metrics.get("params", "n/a")
    except (OSError, ValueError):
        pass
    data_header = root / "headers" / "model_data.h"
    if data_header.exists():
        stats["flash_bytes"] = data_header.stat().st_size
    return stats


def _copy_audit(target: Path) -> None:
    audit = Path(__file__).resolve().parents[3] / "audit.jsonl"
    if audit.exists():
        shutil.copy2(audit, target / "audit.jsonl")


def _append_summary(run: dict, report_dir: Path) -> None:
    summary = RESULTS / "SUMMARY.md"
    header = "# Latest runs\n\n| run | board | model | suite | type | test | ood | golden |\n|---|---|---|---|---|---|---|---|\n"
    if not summary.exists():
        summary.write_text(header, encoding="utf-8")
    splits = run["accuracy"]["splits"]
    row = (
        f"| {run['run_id']} | {run['board']} | {run['model']} | {run['suite']} | "
        f"{'SIMULATED' if run['simulated'] else 'HARDWARE'} | "
        f"{splits.get('test', {}).get('exact_match', float('nan')):.3f} | "
        f"{splits.get('ood', {}).get('exact_match', float('nan')):.3f} | "
        f"{run['golden']['mismatches']} mismatches |\n"
    )
    with open(summary, "a", encoding="utf-8") as handle:
        handle.write(row)


def _render_single(manifest_path: Path, run: dict, target: Path) -> dict:
    run_dir = manifest_path.parent
    for name in ("accuracy.csv", "latency.csv", "run.json"):
        source = run_dir / name
        if source.exists():
            shutil.copy2(source, target / "data" / name)

    latency_rows = _read_csv(run_dir / "latency.csv")
    accuracy_rows = _read_csv(run_dir / "accuracy.csv")
    figures = {
        "accuracy": _figure_accuracy(run, target / "figures"),
        "latency": _figure_latency(latency_rows, target / "figures"),
    }
    errors = [row for row in accuracy_rows if row["correct"].lower() != "true"]
    device = dict(run.get("device", {}))
    device["serial_number"] = redact_identifier(device.get("serial_number"))
    stats = _artifact_stats(run["model"])
    stats["error_count"] = len(errors)
    stats["errors"] = errors[:20]
    stats["golden_passed"] = bool(run["golden"]["passed"])
    stats["golden_mismatches"] = run["golden"]["mismatches"]
    splits = run["accuracy"]["splits"]
    stats["test"] = splits.get("test", {}).get("exact_match")
    stats["ood"] = splits.get("ood", {}).get("exact_match")
    stats["tok_mean"] = run["latency"]["tok_us"]["mean"]
    stats["peak_stack"] = run["latency"].get("peak_stack", 0)
    stats["errors"] = errors[:20]
    stats["error_count"] = len(errors)

    environment = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(disabled_extensions=("j2",)),
    )
    template = environment.get_template("report.md.j2")
    rendered = template.render(
        run=run,
        device=device,
        errors=errors[:20],
        error_count=len(errors),
        figures=figures,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        latency=run["latency"],
        accuracy=run["accuracy"],
    )
    (target / "report.md").write_text(rendered, encoding="utf-8")
    return {"figures": figures, "stats": stats}


def _build_combined(manifest_path: Path, run: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    target = REPORTS / f"{stamp}_{run['board']}_{run['suite']}_combined"
    (target / "figures").mkdir(parents=True, exist_ok=True)
    (target / "data").mkdir(parents=True, exist_ok=True)
    rows = []
    combined_runs = []
    for entry in run["runs"]:
        source_manifest = Path(entry["manifest"])
        if not source_manifest.is_absolute():
            from ..paths import ROOT

            source_manifest = ROOT / source_manifest
        if not source_manifest.exists():
            # Fall back to the embedded copy path recorded in the combined manifest.
            source_manifest = manifest_path.parent / entry["data_dir"] / "run.json"
        sub_run = json.loads(source_manifest.read_text(encoding="utf-8"))
        sub_dir = target / "data" / sub_run["model"]
        sub_dir.mkdir(parents=True, exist_ok=True)
        for name in ("accuracy.csv", "latency.csv", "run.json"):
            source = source_manifest.parent / name
            if source.exists():
                shutil.copy2(source, sub_dir / name)
        latency_rows = _read_csv(source_manifest.parent / "latency.csv")
        accuracy_rows = _read_csv(source_manifest.parent / "accuracy.csv")
        errors = [row for row in accuracy_rows if row["correct"].lower() != "true"]
        stats = _artifact_stats(sub_run["model"])
        splits = sub_run["accuracy"]["splits"]
        row = {
            "model": sub_run["model"],
            "lang": sub_run.get("lang", "en"),
            "golden_passed": bool(sub_run["golden"]["passed"]),
            "golden_mismatches": sub_run["golden"]["mismatches"],
            "test": splits.get("test", {}).get("exact_match"),
            "ood": splits.get("ood", {}).get("exact_match"),
            "tok_mean": sub_run["latency"]["tok_us"]["mean"],
            "peak_stack": sub_run["latency"].get("peak_stack", 0),
            "vocab_size": stats["vocab_size"],
            "params": stats["params"],
            "flash_bytes": stats["flash_bytes"],
            "errors": errors[:20],
            "error_count": len(errors),
        }
        combined_runs.append(row)
        rows.extend(
            {
                "split": r.get("split"),
                "test": r.get("correct"),
                "text": r.get("text"),
                "target": r.get("target"),
                "predicted": r.get("predicted"),
            }
            for r in accuracy_rows
        )
        _ = latency_rows

    test_vals = [r["test"] for r in combined_runs if r["test"] is not None]
    ood_vals = [r["ood"] for r in combined_runs if r["ood"] is not None]
    first = (
        json.loads(
            (manifest_path.parent / run["runs"][0]["data_dir"] / "run.json").read_text(
                encoding="utf-8"
            )
        )
        if (manifest_path.parent / run["runs"][0]["data_dir"] / "run.json").exists()
        else run
    )
    device = dict(first.get("device", {}))
    device["serial_number"] = redact_identifier(device.get("serial_number"))
    environment = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(disabled_extensions=("j2",)),
    )
    template = environment.get_template("report_combined.md.j2")
    rendered = template.render(
        run_id=run["run_id"],
        board=run["board"],
        suite=run["suite"],
        simulated=run["simulated"],
        runs=combined_runs,
        golden_passed=sum(1 for r in combined_runs if r["golden_passed"]),
        overall_test=(sum(test_vals) / len(test_vals)) if test_vals else None,
        overall_ood=(sum(ood_vals) / len(ood_vals)) if ood_vals else None,
        device=device,
        environment=first.get("environment", {}),
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        command_run=f"tinylm run --board {run['board']} --suite {run['suite']} --all-models --confirm",
    )
    (target / "report.md").write_text(rendered, encoding="utf-8")
    return target


def build_report(run_manifest: str | Path | None = None, latest: bool = False) -> Path:
    manifest_path = find_run(run_manifest, latest)
    run = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "runs" in run:
        target = _build_combined(manifest_path, run)
        (target / "data" / "run.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8"
        )
        (target / "manifest.json").write_text(
            json.dumps(
                {
                    "run": str(manifest_path),
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "simulated": run["simulated"],
                    "models": [entry["model"] for entry in run["runs"]],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        _copy_audit(target)
        return target

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    target = REPORTS / f"{stamp}_{run['board']}_{run['run_id']}"
    (target / "figures").mkdir(parents=True, exist_ok=True)
    (target / "data").mkdir(parents=True, exist_ok=True)
    rendered = _render_single(manifest_path, run, target)
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "run": str(manifest_path),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "simulated": run["simulated"],
                "figures": rendered["figures"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _copy_audit(target)
    _append_summary(run, target)
    return target
