"""Tests for demonstration loading and benchmark result aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dream_data_generation.types import DemoEpisode
from evaluation.result_aggregator import aggregate_result_files, format_summary_table
from experiments.demo_loaders import (
    LiberoDemoLoader,
    NpzDemoLoader,
    read_demo_jsonl,
    write_demo_jsonl,
)


def test_npz_demo_loader_reads_episode_arrays(tmp_path: Path) -> None:
    """NPZ files should convert observation/action arrays into DemoEpisode objects."""
    path = tmp_path / "demo.npz"
    observations = np.zeros((2, 3, 8, 8, 3), dtype=np.float32)
    actions = np.ones((2, 2, 4), dtype=np.float32)
    instructions = np.array(["pick up cup", "open drawer"])
    np.savez(path, observations=observations, actions=actions, instructions=instructions)

    episodes = NpzDemoLoader(path).load()

    assert len(episodes) == 2
    assert episodes[0].instruction == "pick up cup"
    assert len(episodes[0].observations) == 3
    assert len(episodes[0].expert_actions) == 2


def test_demo_jsonl_roundtrip(tmp_path: Path) -> None:
    """Demo episodes should round-trip through the shared JSONL format."""
    episode = DemoEpisode(
        episode_id="ep0",
        instruction="move block",
        observations=[np.zeros((4, 4, 3), dtype=np.float32)],
        expert_actions=[np.ones(2, dtype=np.float32)],
    )
    path = tmp_path / "episodes.jsonl"

    write_demo_jsonl([episode], path)
    loaded = read_demo_jsonl(path)

    assert loaded[0].episode_id == "ep0"
    assert np.allclose(loaded[0].expert_actions[0], np.ones(2))


def test_libero_loader_reports_missing_dependency() -> None:
    """LIBERO loader should explain installation when dependency is absent."""
    loader = LiberoDemoLoader(dataset_path="data/libero", task_suite="libero_goal")

    with pytest.raises(RuntimeError, match="LIBERO"):
        loader.load()


def test_result_aggregator_computes_mean_success(tmp_path: Path) -> None:
    """Benchmark JSON files should aggregate by run and metric."""
    first = tmp_path / "seed0.json"
    second = tmp_path / "seed1.json"
    first.write_text(json.dumps({"run_name": "real_only", "seed": 0, "success_rate": 0.4}), encoding="utf-8")
    second.write_text(json.dumps({"run_name": "real_only", "seed": 1, "success_rate": 0.6}), encoding="utf-8")

    summary = aggregate_result_files([first, second])
    table = format_summary_table(summary)

    assert summary["real_only"]["success_rate_mean"] == 0.5
    assert "real_only" in table
