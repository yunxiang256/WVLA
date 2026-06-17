"""Tests for targeted failure-risk augmentation utilities."""

from __future__ import annotations

import numpy as np

from dream_data_generation.targeted_augmentation import (
    MockVLA,
    MockWorldModel,
    SyntheticDemoLoader,
    TargetedAugmentor,
    select_top_k_failure_risk_frames,
)


def test_select_top_k_failure_risk_frames_orders_by_l2_error() -> None:
    """The largest action errors should be returned in descending risk order."""
    predicted = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
    expert = np.zeros_like(predicted)

    selected = select_top_k_failure_risk_frames(predicted, expert, k=2)

    assert selected == [1, 2]


def test_targeted_augmentor_generates_failure_and_recovery_pairs() -> None:
    """Mock augmentation should produce paired failure/recovery trajectories."""
    demos = SyntheticDemoLoader(num_episodes=1, horizon=8, action_dim=2).load()
    augmentor = TargetedAugmentor(
        vla=MockVLA(action_dim=2, bias=np.array([2.0, 2.0])),
        world_model=MockWorldModel(table_bounds=(-2.0, 2.0, -2.0, 2.0)),
        top_k=2,
        rollout_horizon=4,
        action_error_threshold=0.1,
    )

    examples = augmentor.generate(demos)

    assert examples
    assert examples[0].failure_trajectory
    assert examples[0].recovery_trajectory
    assert examples[0].successful is True
