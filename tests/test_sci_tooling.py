"""Tests for SCI-route tooling and experiment orchestration."""

from __future__ import annotations

from pathlib import Path

from evaluation.real_env_adapters import LiberoEnvAdapter
from evaluation.openai_vision_evaluator import OpenAIVisionTrajectoryEvaluator
from experiments.adapter_factory import build_adapter_bundle, load_yaml_config
from experiments.command_plan import build_command_plan, render_command_plan_markdown
from experiments.env_check import check_module, summarize_environment
from vla_policy.real_vla_adapters import OpenVLAOFTAdapter
from world_model.real_world_model_adapters import IRASimAdapter


def test_adapter_factory_builds_unloaded_real_backends() -> None:
    """SCI config should construct real backend adapters without loading weights."""
    config = load_yaml_config("configs/sci_route.yaml")

    bundle = build_adapter_bundle(config, load_on_init=False)

    assert isinstance(bundle.policy, OpenVLAOFTAdapter)
    assert isinstance(bundle.world_model_ablations["irasim"], IRASimAdapter)
    assert isinstance(bundle.envs["libero"], LiberoEnvAdapter)
    assert isinstance(bundle.vision_evaluator, OpenAIVisionTrajectoryEvaluator)


def test_command_plan_contains_core_ablation_and_gpu_assignments() -> None:
    """Generated commands should include the key filtered targeted-dream run."""
    config = load_yaml_config("configs/sci_route.yaml")

    plan = build_command_plan(config)
    markdown = render_command_plan_markdown(plan)

    assert "openvla_oft_targeted_failure_recovery_filtered" in markdown
    assert "CUDA_VISIBLE_DEVICES=0" in markdown
    assert "python dream_data_generation/targeted_augmentation.py" in markdown


def test_env_check_reports_missing_fake_module() -> None:
    """Environment checker should report missing optional dependencies clearly."""
    status = check_module("module_that_should_not_exist_for_wvla_tests")

    assert status.name == "module_that_should_not_exist_for_wvla_tests"
    assert status.available is False
    assert "not installed" in status.detail


def test_summarize_environment_returns_python_and_config_path() -> None:
    """Environment summary should be machine-readable and include config path."""
    summary = summarize_environment(config_path=Path("configs/sci_route.yaml"))

    assert "python" in summary
    assert summary["config_path"].endswith("configs/sci_route.yaml")
