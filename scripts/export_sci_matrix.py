"""Export the recommended SCI experiment matrix."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from experiments.sci_experiment_matrix import build_default_matrix


def load_output_path(config_path: str | Path) -> str:
    """Load the matrix output path from YAML config."""
    if yaml is None:
        return "outputs/sci_experiment_matrix.md"
    path = Path(config_path)
    if not path.exists():
        return "outputs/sci_experiment_matrix.md"
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return payload.get("outputs", {}).get("matrix_markdown", "outputs/sci_experiment_matrix.md")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sci_route.yaml")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    output_path = args.output or load_output_path(args.config)
    matrix = build_default_matrix()
    matrix.write_markdown(output_path)
    print(f"Wrote {len(matrix.runs)} SCI experiments to {output_path}")


if __name__ == "__main__":
    main()
