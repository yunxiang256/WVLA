"""Generate server-side training steps for the WVLA SCI route."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingStep:
    """One server training step."""

    name: str
    title: str
    commands: tuple[str, ...]
    notes: str


def build_server_training_steps(repo_url: str = "https://github.com/yunxiang256/WVLA.git") -> list[TrainingStep]:
    """Build the recommended server training steps for 2-3 RTX 4090 GPUs."""
    return [
        TrainingStep(
            name="clone_repository",
            title="Clone the WVLA Repository",
            commands=(
                f"git clone {repo_url}",
                "cd WVLA",
            ),
            notes="Use the GitHub repository as the source of truth for the experiment code.",
        ),
        TrainingStep(
            name="create_environment",
            title="Create a CUDA Python Environment",
            commands=(
                "conda create -n wvla python=3.11 -y",
                "conda activate wvla",
                "python -m pip install --upgrade pip",
            ),
            notes="Python 3.11 is recommended for robotics dependencies; keep this separate from your desktop Python.",
        ),
        TrainingStep(
            name="install_dependencies",
            title="Install WVLA and Optional SCI Dependencies",
            commands=(
                "pip install -r requirements.txt",
                "pip install -r requirements-sci-optional.txt",
                "# Install OpenVLA-OFT, LIBERO, OpenPI, IRASim, and Cosmos from their official repos as needed.",
            ),
            notes="The optional file lists common ML dependencies; benchmark/model repos may still require their own install steps.",
        ),
        TrainingStep(
            name="check_environment",
            title="Check Server Environment",
            commands=(
                "nvidia-smi",
                "python scripts/check_sci_environment.py --config configs/sci_route.yaml --output outputs/sci_env_summary.json",
            ),
            notes="Confirm CUDA visibility and record missing optional dependencies before launching expensive jobs.",
        ),
        TrainingStep(
            name="convert_demonstrations",
            title="Convert Demonstrations to WVLA JSONL",
            commands=(
                "mkdir -p data outputs/sci_logs checkpoints",
                "python scripts/convert_demos.py --input data/libero_demos.npz --source npz --output data/libero_demos.jsonl",
            ),
            notes="Export LIBERO demonstrations to NPZ first, or replace the input path with your own JSONL demonstrations.",
        ),
        TrainingStep(
            name="generate_experiment_plan",
            title="Generate SCI Experiment Plans",
            commands=(
                "python scripts/export_sci_matrix.py --config configs/sci_route.yaml",
                "python scripts/export_sci_command_plan.py --config configs/sci_route.yaml --output outputs/sci_command_plan.md",
            ),
            notes="The command plan assigns policy, world-model, and evaluator jobs across 2-3 RTX 4090 GPUs.",
        ),
        TrainingStep(
            name="generate_dream_data",
            title="Generate and Filter Dream Data",
            commands=(
                "CUDA_VISIBLE_DEVICES=1 python dream_data_generation/targeted_augmentation.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=1 python dream_data_generation/instruction_imagination.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=2 python dream_data_generation/dream_evaluator.py --config configs/dream_config.yaml",
                "CUDA_VISIBLE_DEVICES=2 python evaluation/run_fidelity_report.py --config configs/dream_config.yaml",
            ),
            notes="Start with the mock-compatible path, then switch adapters to IRASim/Cosmos once their checkpoints are configured.",
        ),
        TrainingStep(
            name="train_openvla_oft",
            title="Train OpenVLA-OFT with Real and Dream Data",
            commands=(
                "CUDA_VISIBLE_DEVICES=0,1,2 torchrun --nproc_per_node=3 -m openvla.train "
                "--config configs/openvla_oft_train.yaml "
                "--model_path checkpoints/openvla-oft "
                "--output_dir outputs/openvla_oft_dream "
                "--use_lora true --gradient_checkpointing true",
            ),
            notes="This is the intended real training command; adapt module names to the exact OpenVLA-OFT repository entry point.",
        ),
        TrainingStep(
            name="evaluate_policy",
            title="Evaluate on LIBERO/SIMPLER",
            commands=(
                "CUDA_VISIBLE_DEVICES=0 python scripts/train_vla_with_dream.py --config configs/dream_config.yaml --stage finetune_eval",
                "# Replace the mock evaluator with LIBERO/SIMPLER wrappers once installed.",
            ),
            notes="Run at least 3 seeds and keep per-run JSON files under outputs/sci_logs.",
        ),
        TrainingStep(
            name="aggregate_results",
            title="Aggregate Results for Paper Tables",
            commands=(
                "python scripts/aggregate_results.py --input-dir outputs/sci_logs "
                "--output-json outputs/benchmark_summary.json "
                "--output-md outputs/benchmark_summary.md",
            ),
            notes="Use the markdown table directly as a draft for paper tables and ablation summaries.",
        ),
    ]


def render_server_training_guide(repo_url: str = "https://github.com/yunxiang256/WVLA.git") -> str:
    """Render the server training guide as markdown."""
    steps = build_server_training_steps(repo_url=repo_url)
    lines = [
        "# WVLA Server Training Guide",
        "",
        "This guide targets a Linux server with 2-3 RTX 4090 GPUs. It prepares the WVLA SCI route, then runs OpenVLA-OFT style fine-tuning with dream data.",
        "",
        "## Hardware Assumptions",
        "",
        "- 2-3 RTX 4090 GPUs",
        "- CUDA-capable PyTorch environment",
        "- Enough disk for checkpoints, LIBERO data, generated dream data, and logs",
        "",
    ]
    for idx, step in enumerate(steps, start=1):
        lines.extend(
            [
                f"## {idx}. {step.title}",
                "",
                step.notes,
                "",
                "```bash",
                *step.commands,
                "```",
                "",
            ]
        )
    return "\n".join(lines)
