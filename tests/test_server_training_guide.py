"""Tests for server training guide generation."""

from __future__ import annotations

from experiments.server_training_guide import build_server_training_steps, render_server_training_guide


def test_server_training_steps_cover_full_pipeline() -> None:
    """The server guide should include all major training phases."""
    steps = build_server_training_steps(repo_url="https://github.com/yunxiang256/WVLA.git")
    names = [step.name for step in steps]

    assert "clone_repository" in names
    assert "install_dependencies" in names
    assert "convert_demonstrations" in names
    assert "generate_dream_data" in names
    assert "train_openvla_oft" in names
    assert "aggregate_results" in names


def test_rendered_server_guide_mentions_gpu_and_openvla() -> None:
    """Rendered markdown should mention the intended hardware and OpenVLA-OFT."""
    guide = render_server_training_guide(repo_url="https://github.com/yunxiang256/WVLA.git")

    assert "2-3 RTX 4090" in guide
    assert "OpenVLA-OFT" in guide
    assert "CUDA_VISIBLE_DEVICES" in guide
    assert "python scripts/check_sci_environment.py" in guide
