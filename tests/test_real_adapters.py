"""Tests for real-model adapter scaffolding."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.real_env_adapters import LiberoEnvAdapter, SimplerEnvAdapter
from evaluation.openai_vision_evaluator import OpenAIVisionTrajectoryEvaluator
from experiments.sci_experiment_matrix import build_default_matrix
from vla_policy.real_vla_adapters import OpenPIAdapter, OpenVLAOFTAdapter
from world_model.real_world_model_adapters import CosmosPredictAdapter, IRASimAdapter


def test_openvla_adapter_reports_missing_dependency_without_mocking_success() -> None:
    """OpenVLA adapter should fail loudly when asked to load unavailable deps."""
    adapter = OpenVLAOFTAdapter(model_path="missing/openvla", device="cuda:0", load_on_init=False)

    with pytest.raises(RuntimeError, match="OpenVLA"):
        adapter.load()


def test_openpi_adapter_can_describe_training_command() -> None:
    """OpenPI adapter should expose a reproducible fine-tuning command draft."""
    adapter = OpenPIAdapter(model_path="checkpoints/pi0", device="cuda:1", load_on_init=False)

    command = adapter.build_finetune_command(config_path="configs/sci_route.yaml", output_dir="outputs/openpi")

    assert "configs/sci_route.yaml" in command
    assert "outputs/openpi" in command


def test_world_model_adapters_produce_action_conditioning_specs() -> None:
    """World-model adapters should describe expected action-conditioned inputs."""
    irasim = IRASimAdapter(checkpoint_path="checkpoints/irasim", device="cuda:1", load_on_init=False)
    cosmos = CosmosPredictAdapter(model_path="nvidia/Cosmos-Predict2.5-2B", device="cuda:1", load_on_init=False)

    assert irasim.action_conditioning_spec()["conditioning"] == "history_frames_plus_actions"
    assert cosmos.action_conditioning_spec()["model_family"] == "Cosmos-Predict2.5"


def test_openai_vision_evaluator_builds_prompt_without_api_call() -> None:
    """OpenAI trajectory evaluator should build the paper prompt offline."""
    evaluator = OpenAIVisionTrajectoryEvaluator(model="gpt-5.5", simulate=True)
    frames = [np.zeros((8, 8, 3), dtype=np.float32) for _ in range(2)]

    prompt = evaluator.build_prompt("place the cup on the shelf", frames)

    assert "place the cup" in prompt
    assert "yes or no" in prompt.lower()


def test_env_adapters_report_installation_guidance() -> None:
    """Real environment adapters should give precise dependency guidance."""
    libero = LiberoEnvAdapter(task_suite="libero_goal", load_on_init=False)
    simpler = SimplerEnvAdapter(task_name="google_robot_pick_coke_can", load_on_init=False)

    assert "LIBERO" in libero.installation_hint()
    assert "SIMPLER" in simpler.installation_hint()


def test_sci_matrix_contains_targeted_dream_ablation() -> None:
    """SCI matrix should include the core proposed ablation."""
    matrix = build_default_matrix()
    names = [run.name for run in matrix.runs]

    assert "openvla_oft_real_only" in names
    assert "openvla_oft_targeted_failure_recovery_filtered" in names
