"""Run or export the WVLA server pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.server_pipeline import (
    build_server_pipeline,
    filter_pipeline_steps,
    run_pipeline,
    write_bash_script,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sci_route.yaml")
    parser.add_argument("--stage", action="append", default=None, help="Stage name to include; repeatable.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--execute", action="store_true", help="Execute selected commands.")
    parser.add_argument("--export-bash", default=None, help="Write selected commands to a bash script.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    steps = filter_pipeline_steps(build_server_pipeline(args.config), stages=args.stage)
    if args.export_bash:
        write_bash_script(steps, args.export_bash)
        print(f"Wrote server pipeline script to {args.export_bash}")
    dry_run = not args.execute or args.dry_run
    exit_code = run_pipeline(steps, dry_run=dry_run)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
