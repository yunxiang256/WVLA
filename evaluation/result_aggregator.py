"""Aggregate benchmark results across tasks and seeds."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable


MetricSummary = dict[str, dict[str, float | int]]


def aggregate_result_files(paths: Iterable[str | Path]) -> MetricSummary:
    """Aggregate JSON result files by ``run_name``."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        target = Path(path)
        if not target.exists() or target.suffix.lower() != ".json":
            continue
        payload = json.loads(target.read_text(encoding="utf-8"))
        run_name = str(payload.get("run_name", payload.get("name", target.stem)))
        grouped.setdefault(run_name, []).append(payload)

    summary: MetricSummary = {}
    for run_name, rows in grouped.items():
        metrics: dict[str, float | int] = {"num_records": len(rows)}
        numeric_keys = sorted(
            {
                key
                for row in rows
                for key, value in row.items()
                if isinstance(value, (int, float)) and key not in {"seed"}
            }
        )
        for key in numeric_keys:
            values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
            if not values:
                continue
            metrics[f"{key}_mean"] = mean(values)
            metrics[f"{key}_std"] = pstdev(values) if len(values) > 1 else 0.0
        summary[run_name] = metrics
    return summary


def write_summary_json(summary: MetricSummary, output_path: str | Path) -> None:
    """Write aggregation summary as JSON."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def format_summary_table(summary: MetricSummary) -> str:
    """Render aggregate metrics as a markdown table."""
    metric_names = sorted({key for metrics in summary.values() for key in metrics if key != "num_records"})
    headers = ["run_name", "num_records", *metric_names]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for run_name in sorted(summary):
        metrics = summary[run_name]
        row = [run_name, str(metrics.get("num_records", 0))]
        for metric in metric_names:
            value = metrics.get(metric, "")
            row.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def write_summary_table(summary: MetricSummary, output_path: str | Path) -> None:
    """Write aggregate metrics as a markdown table."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(format_summary_table(summary), encoding="utf-8")
