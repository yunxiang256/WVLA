"""Tests for action-conditioned instruction imagination."""

from __future__ import annotations

import numpy as np

from dream_data_generation.instruction_imagination import (
    MockActionConditionedWorldModel,
    MockPlanner,
    MockVLAForImagination,
)


def test_sample_keeps_physically_consistent_action_conditioned_sequence() -> None:
    """A deterministic mock VLA should infer the same actions used for generation."""
    model = MockActionConditionedWorldModel(consistency_threshold=0.05)
    planner = MockPlanner(action_dim=2, horizon=5)
    vla = MockVLAForImagination(action_dim=2)
    initial_obs = np.zeros((16, 16, 3), dtype=np.float32)

    sample = model.sample(
        obs=initial_obs,
        instruction="move the cube to the target",
        action_planner=planner,
        vla=vla,
    )

    assert sample is not None
    assert len(sample.video_frames) == 6
    assert len(sample.actions) == 5
    assert sample.consistency_error <= 0.05
