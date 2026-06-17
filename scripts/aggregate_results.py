"""Aggregate benchmark result JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.result_aggregator import aggregate_result_files, write_summary_json, write_summary_table


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing per-run JSON result files.")
    parser.add_argument("--output-json", default="outputs/benchmark_summary.json")
    parser.add_argument("--output-md", default="outputs/benchmark_summary.md")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    paths = sorted(Path(args.input_dir).glob("*.json"))
    summary = aggregate_result_files(paths)
    write_summary_json(summary, args.output_json)
    write_summary_table(summary, args.output_md)
    print(f"Aggregated {len(paths)} result files into {args.output_json} and {args.output_md}")


if __name__ == "__main__":
    main()
