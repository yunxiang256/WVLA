"""Server-side pipeline runner for the recommended WVLA route."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class PipelineStep:
    """One runnable server pipeline step."""

    name: str
    description: str
    commands: tuple[str, ...]


def build_server_pipeline(config_path: str = "configs/sci_route.yaml") -> list[PipelineStep]:
    """Build the default server pipeline for the recommended route."""
    return [
        PipelineStep(
            name="check_environment",
            description="Check GPUs, Python modules, and command availability.",
            commands=(
                "nvidia-smi",
                f"python scripts/check_sci_environment.py --config {config_path} --output outputs/sci_env_summary.json",
            ),
        ),
        PipelineStep(
            name="convert_demonstrations",
            description="Convert exported LIBERO demonstrations into WVLA JSONL.",
            commands=(
                "mkdir -p data outputs/sci_logs checkpoints",
                "python scripts/convert_demos.py --input data/libero_demos.npz --source npz --output data/libero_demos.jsonl",
            ),
        ),
        PipelineStep(
            name="plan_experiments",
            description="Export SCI matrix and multi-GPU command plan.",
            commands=(
                f"python scripts/export_sci_matrix.py --config {config_path}",
                f"python scripts/export_sci_command_plan.py --config {config_path} --output outputs/sci_command_plan.md",
            ),
        ),
        PipelineStep(
            name="generate_dream_data",
            description="Generate targeted dreams, instruction dreams, filters, and fidelity report.",
            commands=(
                "CUDA_VISIBLE_DEVICES=1 python dream_data_generation/targeted_augmentation.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=1 python dream_data_generation/instruction_imagination.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=2 python dream_data_generation/dream_evaluator.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=2 python evaluation/run_fidelity_report.py --config configs/dream_config.yaml",
            ),
        ),
        PipelineStep(
            name="train_openvla_oft",
            description="Launch OpenVLA-OFT LoRA fine-tuning with real and dream data.",
            commands=(
                "CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 -m openvla.train "
                "--config configs/openvla_oft_train.yaml "
                "--model_path checkpoints/openvla-oft "
                "--output_dir outputs/openvla_oft_dream "
                "--use_lora true --gradient_checkpointing true",
            ),
        ),
        PipelineStep(
            name="aggregate_results",
            description="Aggregate per-seed benchmark results into paper-ready tables.",
            commands=(
                "python scripts/aggregate_results.py --input-dir outputs/sci_logs "
                "--output-json outputs/benchmark_summary.json --output-md outputs/benchmark_summary.md",
            ),
        ),
    ]


def filter_pipeline_steps(steps: Iterable[PipelineStep], stages: list[str] | None = None) -> list[PipelineStep]:
    """Filter pipeline steps by stage name."""
    selected = list(steps)
    if not stages or "all" in stages:
        return selected
    wanted = set(stages)
    return [step for step in selected if step.name in wanted]


def render_bash_script(steps: Iterable[PipelineStep]) -> str:
    """Render pipeline steps as a strict bash script."""
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for step in steps:
        lines.append(f"echo '[WVLA] {step.name}: {step.description}'")
        lines.extend(step.commands)
        lines.append("")
    return "\n".join(lines)


def write_bash_script(steps: Iterable[PipelineStep], output_path: str | Path) -> None:
    """Write pipeline steps as a bash script."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_bash_script(steps), encoding="utf-8")


def run_pipeline(steps: Iterable[PipelineStep], dry_run: bool = True) -> int:
    """Run or print the selected pipeline steps."""
    for step in steps:
        print(f"[WVLA] {step.name}: {step.description}")
        for command in step.commands:
            print(command)
            if not dry_run:
                result = subprocess.run(command, shell=True, check=False)
                if result.returncode != 0:
                    return result.returncode
    return 0
