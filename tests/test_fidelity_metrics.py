"""Tests for fidelity metric helpers."""

from __future__ import annotations

import numpy as np

from evaluation.fidelity_metrics import compute_psnr, categorize_fidelity


def test_compute_psnr_is_higher_for_identical_images() -> None:
    """Identical frames should score higher than visibly different frames."""
    frame = np.zeros((16, 16, 3), dtype=np.float32)
    different = np.ones((16, 16, 3), dtype=np.float32)

    assert compute_psnr(frame, frame) > compute_psnr(frame, different)


def test_categorize_fidelity_uses_thresholds() -> None:
    """Samples should be bucketed by visual, dynamics, and success thresholds."""
    assert categorize_fidelity(visual_score=35.0, dynamics_error=0.1, success=True) == "high_fidelity"
    assert categorize_fidelity(visual_score=23.0, dynamics_error=0.5, success=True) == "suspicious"
    assert categorize_fidelity(visual_score=10.0, dynamics_error=5.0, success=False) == "hallucination"
