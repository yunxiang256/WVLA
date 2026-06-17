"""Tests for dream quality filters and evaluator scaffolding."""

from __future__ import annotations

import numpy as np

from dream_data_generation.dream_evaluator import DreamTriplet, GPT4VEvaluator, QualityFilter


def test_quality_filter_rejects_non_smooth_actions() -> None:
    """Large adjacent action jumps should fail the rule-based filter."""
    frames = [np.zeros((8, 8, 3), dtype=np.float32) for _ in range(3)]
    smooth = DreamTriplet("place block", frames, [np.array([0.0]), np.array([0.1])])
    jumpy = DreamTriplet("place block", frames, [np.array([0.0]), np.array([10.0])])
    quality = QualityFilter(action_smoothness_threshold=1.0, evaluator=GPT4VEvaluator(simulate=True))

    assert quality.passes_rule_filters(smooth)
    assert not quality.passes_rule_filters(jumpy)
