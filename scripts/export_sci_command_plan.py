"""Export shell commands for the SCI experiment route."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.adapter_factory import load_yaml_config
from experiments.command_plan import build_command_plan, write_command_plan


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sci_route.yaml")
    parser.add_argument("--output", default="outputs/sci_command_plan.md")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    config = load_yaml_config(args.config)
    commands = build_command_plan(config)
    write_command_plan(commands, args.output)
    print(f"Wrote {len(commands)} planned commands to {args.output}")


if __name__ == "__main__":
    main()
