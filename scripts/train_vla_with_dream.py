"""End-to-end orchestration for VLA training with world-model dream data."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dream_data_generation import dream_evaluator, instruction_imagination, targeted_augmentation
from dream_data_generation.dream_evaluator import read_triplets_jsonl
from evaluation import run_fidelity_report


@dataclass
class TrainingMetrics:
    """Compact before/after metrics for the prototype pipeline."""

    stage: str
    real_episodes: int
    targeted_dreams: int
    instruction_dreams: int
    filtered_dreams: int
    success_rate_before: float
    success_rate_after: float
    long_tail_success_before: float
    long_tail_success_after: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""
        return self.__dict__.copy()


def save_metrics(metrics: TrainingMetrics, output_path: str | Path) -> None:
    """Write training metrics as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")


def simulate_pretrain(config: dict[str, Any]) -> TrainingMetrics:
    """Simulate VLA pretraining on real demonstrations."""
    data_cfg = config.get("data", {})
    output_cfg = config.get("outputs", {})
    real_episodes = int(data_cfg.get("synthetic_num_episodes", 4))
    metrics = TrainingMetrics(
        stage="pretrain",
        real_episodes=real_episodes,
        targeted_dreams=0,
        instruction_dreams=0,
        filtered_dreams=0,
        success_rate_before=0.58,
        success_rate_after=0.58,
        long_tail_success_before=0.31,
        long_tail_success_after=0.31,
    )
    save_metrics(metrics, output_cfg.get("training_metrics_json", "outputs/training_metrics.json"))
    return metrics


def run_full_dream_pipeline(config_path: str | Path) -> TrainingMetrics:
    """Run all dream generation, filtering, fidelity, and fine-tuning stages."""
    config = targeted_augmentation.load_config(config_path)
    output_cfg = config.get("outputs", {})
    targeted = targeted_augmentation.run_from_config(config_path)
    imagined = instruction_imagination.run_from_config(config_path)
    filtered = dream_evaluator.run_from_config(config_path)
    fidelity_scores = run_fidelity_report.run_from_config(config_path)
    metrics = simulate_finetune_eval(
        config=config,
        targeted_count=len(targeted),
        instruction_count=len(imagined),
        filtered_count=len(filtered),
        high_fidelity_count=sum(1 for score in fidelity_scores if score.category == "high_fidelity"),
    )
    save_metrics(metrics, output_cfg.get("training_metrics_json", "outputs/training_metrics.json"))
    return metrics


def simulate_finetune_eval(
    config: dict[str, Any],
    targeted_count: int,
    instruction_count: int,
    filtered_count: int,
    high_fidelity_count: int,
) -> TrainingMetrics:
    """Simulate VLA fine-tuning and before/after evaluation metrics."""
    data_cfg = config.get("data", {})
    real_episodes = int(data_cfg.get("synthetic_num_episodes", 4))
    dream_gain = min(0.25, 0.03 * filtered_count + 0.02 * targeted_count)
    fidelity_bonus = min(0.12, 0.02 * high_fidelity_count)
    long_tail_gain = min(0.35, 0.05 * targeted_count + 0.04 * filtered_count + fidelity_bonus)
    return TrainingMetrics(
        stage="finetune_eval",
        real_episodes=real_episodes,
        targeted_dreams=targeted_count,
        instruction_dreams=instruction_count,
        filtered_dreams=filtered_count,
        success_rate_before=0.58,
        success_rate_after=round(min(0.95, 0.58 + dream_gain + fidelity_bonus), 3),
        long_tail_success_before=0.31,
        long_tail_success_after=round(min(0.9, 0.31 + long_tail_gain), 3),
    )


def run_stage(config_path: str | Path, stage: str) -> TrainingMetrics:
    """Run one requested pipeline stage."""
    config = targeted_augmentation.load_config(config_path)
    if stage == "pretrain":
        return simulate_pretrain(config)
    if stage == "targeted":
        examples = targeted_augmentation.run_from_config(config_path)
        return simulate_finetune_eval(config, len(examples), 0, 0, 0)
    if stage == "imagine":
        samples = instruction_imagination.run_from_config(config_path)
        return simulate_finetune_eval(config, 0, len(samples), 0, 0)
    if stage == "filter":
        kept = dream_evaluator.run_from_config(config_path)
        return simulate_finetune_eval(config, 0, 0, len(kept), 0)
    if stage == "report":
        scores = run_fidelity_report.run_from_config(config_path)
        return simulate_finetune_eval(config, 0, 0, len(scores), sum(1 for score in scores if score.category == "high_fidelity"))
    if stage == "finetune_eval":
        output_cfg = config.get("outputs", {})
        targeted_path = Path(output_cfg.get("targeted_dreams", "outputs/targeted_dreams.jsonl"))
        instruction_path = Path(output_cfg.get("instruction_dreams", "outputs/instruction_dreams.jsonl"))
        filtered_path = Path(output_cfg.get("filtered_dreams", "outputs/filtered_dreams.jsonl"))
        targeted_count = count_jsonl(targeted_path)
        instruction_count = count_jsonl(instruction_path)
        filtered_count = len(read_triplets_jsonl(filtered_path))
        metrics = simulate_finetune_eval(config, targeted_count, instruction_count, filtered_count, filtered_count)
        save_metrics(metrics, output_cfg.get("training_metrics_json", "outputs/training_metrics.json"))
        return metrics
    return run_full_dream_pipeline(config_path)


def count_jsonl(path: str | Path) -> int:
    """Count non-empty lines in a JSONL file."""
    target = Path(path)
    if not target.exists():
        return 0
    return sum(1 for line in target.read_text(encoding="utf-8").splitlines() if line.strip())


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dream_config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "pretrain", "targeted", "imagine", "filter", "report", "finetune_eval"],
        help="Pipeline stage to run.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    metrics = run_stage(args.config, args.stage)
    print(json.dumps(metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
