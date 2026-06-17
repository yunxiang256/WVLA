"""Export server-side training instructions for WVLA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.server_training_guide import render_server_training_guide


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-url", default="https://github.com/yunxiang256/WVLA.git")
    parser.add_argument("--output", default="docs/server_training.md")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_server_training_guide(repo_url=args.repo_url), encoding="utf-8")
    print(f"Wrote server training guide to {output}")


if __name__ == "__main__":
    main()
