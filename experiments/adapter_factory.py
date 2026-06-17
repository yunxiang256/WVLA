"""Factory helpers for constructing SCI-route adapters from YAML config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from evaluation.openai_vision_evaluator import OpenAIVisionTrajectoryEvaluator
from evaluation.real_env_adapters import LiberoEnvAdapter, SimplerEnvAdapter
from vla_policy.real_vla_adapters import OpenPIAdapter, OpenVLAOFTAdapter
from world_model.real_world_model_adapters import CosmosPredictAdapter, IRASimAdapter


@dataclass
class AdapterBundle:
    """Constructed adapters for the recommended SCI route."""

    policy: OpenVLAOFTAdapter | OpenPIAdapter
    policy_baselines: dict[str, OpenVLAOFTAdapter | OpenPIAdapter]
    world_model_ablations: dict[str, IRASimAdapter | CosmosPredictAdapter]
    envs: dict[str, LiberoEnvAdapter | SimplerEnvAdapter]
    vision_evaluator: OpenAIVisionTrajectoryEvaluator


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file as a dictionary."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML configs.")
    path = Path(config_path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    return payload or {}


def build_adapter_bundle(config: dict[str, Any], load_on_init: bool = False) -> AdapterBundle:
    """Build unloaded real adapters from SCI config."""
    hardware = config.get("hardware", {})
    policy_cfg = config.get("policy", {})
    world_cfg = config.get("world_model", {})
    benchmark_cfg = config.get("benchmarks", {})
    filtering_cfg = config.get("filtering", {})

    primary_backend = str(policy_cfg.get("primary_backend", "openvla_oft"))
    if primary_backend == "openpi":
        policy = OpenPIAdapter(
            model_path=str(policy_cfg.get("primary_model_path", policy_cfg.get("baseline_model_path", "checkpoints/openpi"))),
            device=str(hardware.get("policy_device", "cuda:0")),
            load_on_init=load_on_init,
        )
    else:
        policy = OpenVLAOFTAdapter(
            model_path=str(policy_cfg.get("primary_model_path", "checkpoints/openvla-oft")),
            device=str(hardware.get("policy_device", "cuda:0")),
            load_on_init=load_on_init,
            dtype=str(hardware.get("precision", "bf16")),
        )

    baselines: dict[str, OpenVLAOFTAdapter | OpenPIAdapter] = {
        "openpi": OpenPIAdapter(
            model_path=str(policy_cfg.get("baseline_model_path", "checkpoints/openpi-pi0")),
            device=str(hardware.get("policy_device", "cuda:0")),
            load_on_init=load_on_init,
        )
    }

    world_models: dict[str, IRASimAdapter | CosmosPredictAdapter] = {
        "irasim": IRASimAdapter(
            checkpoint_path=str(world_cfg.get("irasim_checkpoint", "checkpoints/irasim")),
            device=str(hardware.get("world_model_device", "cuda:1")),
            load_on_init=load_on_init,
        ),
        "cosmos": CosmosPredictAdapter(
            model_path=str(world_cfg.get("cosmos_model_path", "nvidia/Cosmos-Predict2.5-2B")),
            device=str(hardware.get("world_model_device", "cuda:1")),
            load_on_init=load_on_init,
        ),
    }

    envs: dict[str, LiberoEnvAdapter | SimplerEnvAdapter] = {
        "libero": LiberoEnvAdapter(
            task_suite=str((benchmark_cfg.get("libero_suites") or ["libero_goal"])[0]),
            load_on_init=load_on_init,
        ),
        "simpler": SimplerEnvAdapter(
            task_name=str(benchmark_cfg.get("simpler_task", "google_robot_pick_coke_can")),
            load_on_init=load_on_init,
        ),
    }

    evaluator = OpenAIVisionTrajectoryEvaluator(
        model=str(filtering_cfg.get("openai_vision_model", "gpt-5.5")),
        simulate=bool(filtering_cfg.get("simulate_openai", True)),
    )
    return AdapterBundle(
        policy=policy,
        policy_baselines=baselines,
        world_model_ablations=world_models,
        envs=envs,
        vision_evaluator=evaluator,
    )
