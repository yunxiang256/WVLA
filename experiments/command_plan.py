"""Generate reproducible command plans for the SCI experiment route."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.sci_experiment_matrix import ExperimentRun, build_default_matrix


@dataclass(frozen=True)
class PlannedCommand:
    """One shell command in the experiment plan."""

    run_name: str
    stage: str
    command: str
    gpu: int


def build_command_plan(config: dict[str, Any]) -> list[PlannedCommand]:
    """Build a concrete command plan from the default SCI matrix."""
    hardware = config.get("hardware", {})
    output_cfg = config.get("outputs", {})
    config_path = "configs/sci_route.yaml"
    policy_gpu = _device_to_index(str(hardware.get("policy_device", "cuda:0")))
    world_gpu = _device_to_index(str(hardware.get("world_model_device", "cuda:1")))
    eval_gpu = _device_to_index(str(hardware.get("evaluation_device", "cuda:2")))
    log_dir = str(output_cfg.get("logs_dir", "outputs/sci_logs"))

    commands: list[PlannedCommand] = []
    for run in build_default_matrix().runs:
        commands.extend(_commands_for_run(run, config_path, log_dir, policy_gpu, world_gpu, eval_gpu))
    return commands


def render_command_plan_markdown(commands: list[PlannedCommand]) -> str:
    """Render planned commands as markdown."""
    lines = ["# SCI Command Plan", "", "| run | stage | gpu | command |", "|---|---|---:|---|"]
    for item in commands:
        lines.append(f"| {item.run_name} | {item.stage} | {item.gpu} | `{item.command}` |")
    return "\n".join(lines) + "\n"


def write_command_plan(commands: list[PlannedCommand], output_path: str | Path) -> None:
    """Write the command plan to markdown."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_command_plan_markdown(commands), encoding="utf-8")


def _commands_for_run(
    run: ExperimentRun,
    config_path: str,
    log_dir: str,
    policy_gpu: int,
    world_gpu: int,
    eval_gpu: int,
) -> list[PlannedCommand]:
    """Create stage commands for one experiment run."""
    commands: list[PlannedCommand] = []
    if run.dream_policy != "none":
        commands.append(
            PlannedCommand(
                run_name=run.name,
                stage="targeted_dream_generation",
                gpu=world_gpu,
                command=(
                    f"CUDA_VISIBLE_DEVICES={world_gpu} python dream_data_generation/targeted_augmentation.py "
                    f"--config {config_path} --output {log_dir}/{run.name}_targeted.jsonl"
                ),
            )
        )
        commands.append(
            PlannedCommand(
                run_name=run.name,
                stage="instruction_imagination",
                gpu=world_gpu,
                command=(
                    f"CUDA_VISIBLE_DEVICES={world_gpu} python dream_data_generation/instruction_imagination.py "
                    f"--config {config_path} --output {log_dir}/{run.name}_instruction.jsonl"
                ),
            )
        )
    if run.filters:
        commands.append(
            PlannedCommand(
                run_name=run.name,
                stage="quality_filtering",
                gpu=eval_gpu,
                command=(
                    f"CUDA_VISIBLE_DEVICES={eval_gpu} python dream_data_generation/dream_evaluator.py "
                    f"--config {config_path} --output {log_dir}/{run.name}_filtered.jsonl"
                ),
            )
        )
    commands.append(
        PlannedCommand(
            run_name=run.name,
            stage="policy_training_eval",
            gpu=policy_gpu,
            command=(
                f"CUDA_VISIBLE_DEVICES={policy_gpu} python scripts/train_vla_with_dream.py "
                f"--config {config_path} --stage finetune_eval"
            ),
        )
    )
    return commands


def _device_to_index(device: str) -> int:
    """Extract GPU index from a device string like ``cuda:2``."""
    if ":" not in device:
        return 0
    try:
        return int(device.split(":", 1)[1])
    except ValueError:
        return 0
