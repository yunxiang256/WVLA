"""Tests for server pipeline runner and bash export."""

from __future__ import annotations

from pathlib import Path

from experiments.server_pipeline import (
    build_server_pipeline,
    filter_pipeline_steps,
    render_bash_script,
)


def test_server_pipeline_contains_training_route() -> None:
    """Pipeline should include the full route from checks to aggregation."""
    steps = build_server_pipeline(config_path="configs/sci_route.yaml")
    names = [step.name for step in steps]

    assert "check_environment" in names
    assert "convert_demonstrations" in names
    assert "generate_dream_data" in names
    assert "train_openvla_oft" in names
    assert "aggregate_results" in names


def test_filter_pipeline_steps_selects_requested_stages() -> None:
    """Stage filtering should keep only requested steps."""
    steps = build_server_pipeline(config_path="configs/sci_route.yaml")
    filtered = filter_pipeline_steps(steps, stages=["train_openvla_oft"])

    assert [step.name for step in filtered] == ["train_openvla_oft"]


def test_render_bash_script_contains_strict_mode_and_commands() -> None:
    """Bash script export should be directly runnable on Linux."""
    steps = build_server_pipeline(config_path="configs/sci_route.yaml")
    script = render_bash_script(filter_pipeline_steps(steps, stages=["check_environment"]))

    assert "set -euo pipefail" in script
    assert "python scripts/check_sci_environment.py" in script


def test_pipeline_dry_run_script_can_be_written(tmp_path: Path) -> None:
    """Exported bash script should be written as plain text."""
    steps = build_server_pipeline(config_path="configs/sci_route.yaml")
    script = render_bash_script(filter_pipeline_steps(steps, stages=["aggregate_results"]))
    output = tmp_path / "run.sh"

    output.write_text(script, encoding="utf-8")

    assert "scripts/aggregate_results.py" in output.read_text(encoding="utf-8")
