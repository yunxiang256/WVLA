"""Convert demonstration data into WVLA JSONL episodes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.demo_loaders import load_demos_auto, write_demo_jsonl


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input NPZ, JSONL, or LIBERO dataset path.")
    parser.add_argument("--source", default="auto", choices=["auto", "npz", "jsonl", "libero"])
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    episodes = load_demos_auto(args.input, source=args.source)
    write_demo_jsonl(episodes, args.output)
    print(f"Wrote {len(episodes)} demonstration episodes to {args.output}")


if __name__ == "__main__":
    main()
