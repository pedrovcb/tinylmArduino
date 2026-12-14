"""Report generator: Markdown + figures from a run manifest, nothing typed by hand."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from ..paths import REPORTS, RESULTS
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
    candidates = sorted(RESULTS.glob("raw/*/*/*/run.json"))
    if not candidates:
        raise FileNotFoundError("no run found under results/raw; run `tinylm run` first")
    return candidates[-1]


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


def build_report(run_manifest: str | Path | None = None, latest: bool = False) -> Path:
    manifest_path = find_run(run_manifest, latest)
    run = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_dir = manifest_path.parent
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    target = REPORTS / f"{stamp}_{run['board']}_{run['run_id']}"
    (target / "figures").mkdir(parents=True, exist_ok=True)
    (target / "data").mkdir(parents=True, exist_ok=True)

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
    (target / "manifest.json").write_text(
        json.dumps(
            {
                "run": str(manifest_path),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "simulated": run["simulated"],
                "figures": figures,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _append_summary(run, target)
    return target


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
