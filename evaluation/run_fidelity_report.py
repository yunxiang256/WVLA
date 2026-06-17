"""Generate a PDF fidelity report for dream datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dream_data_generation.dream_evaluator import DreamTriplet, read_triplets_jsonl
from dream_data_generation.instruction_imagination import read_instruction_dreams_jsonl
from dream_data_generation.targeted_augmentation import load_config
from evaluation.fidelity_metrics import (
    FidelityScores,
    RuleBasedTableEnv,
    SimpleInverseDynamicsModel,
    evaluate_triplets,
    make_inverse_dynamics_pairs_from_triplets,
)


def load_triplets(path: str | Path) -> list[DreamTriplet]:
    """Load triplets from either evaluator JSONL or instruction-dream JSONL."""
    direct = read_triplets_jsonl(path)
    if direct:
        return direct
    samples = read_instruction_dreams_jsonl(path)
    return [
        DreamTriplet(
            instruction=sample.instruction,
            video_frames=sample.video_frames,
            actions=sample.actions,
            metadata={"consistency_error": sample.consistency_error},
        )
        for sample in samples
    ]


def save_scores_json(scores: list[FidelityScores], output_path: str | Path) -> None:
    """Save fidelity scores as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [score.__dict__ for score in scores]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def generate_pdf_report(scores: list[FidelityScores], output_path: str | Path) -> None:
    """Generate a compact PDF report with fidelity distributions."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    visual = [score.visual_score for score in scores]
    dynamics = [score.dynamics_error for score in scores]
    categories = [score.category for score in scores]
    unique_categories = ["high_fidelity", "suspicious", "hallucination"]
    counts = [categories.count(category) for category in unique_categories]

    with PdfPages(path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle("Dream Data Fidelity Report")

        axes[0, 0].hist(visual, bins=min(10, max(1, len(visual))), color="#4C78A8")
        axes[0, 0].set_title("Visual PSNR Distribution")
        axes[0, 0].set_xlabel("PSNR")
        axes[0, 0].set_ylabel("Count")

        axes[0, 1].hist(dynamics, bins=min(10, max(1, len(dynamics))), color="#F58518")
        axes[0, 1].set_title("Inverse Dynamics Error")
        axes[0, 1].set_xlabel("Mean L2 Error")

        axes[1, 0].bar(unique_categories, counts, color=["#54A24B", "#ECA82C", "#E45756"])
        axes[1, 0].set_title("Fidelity Categories")
        axes[1, 0].tick_params(axis="x", rotation=20)

        if scores:
            x = np.arange(len(scores))
            color_map = {"high_fidelity": "#54A24B", "suspicious": "#ECA82C", "hallucination": "#E45756"}
            axes[1, 1].scatter(
                visual,
                dynamics,
                c=[color_map.get(score.category, "#999999") for score in scores],
            )
            for idx, score in enumerate(scores):
                axes[1, 1].annotate(str(idx), (score.visual_score, score.dynamics_error), fontsize=7)
        axes[1, 1].set_title("Visual vs Dynamics Boundary")
        axes[1, 1].set_xlabel("PSNR")
        axes[1, 1].set_ylabel("Dynamics Error")

        fig.tight_layout(rect=(0, 0, 1, 0.95))
        pdf.savefig(fig)
        plt.close(fig)


def run_from_config(config_path: str | Path, output_pdf: str | Path | None = None) -> list[FidelityScores]:
    """Run fidelity evaluation and produce a PDF report."""
    config = load_config(config_path)
    output_cfg = config.get("outputs", {})
    eval_cfg = config.get("evaluation", {})
    generated_path = eval_cfg.get("generated_jsonl") or output_cfg.get("filtered_dreams", "outputs/filtered_dreams.jsonl")
    reference_path = eval_cfg.get("reference_jsonl") or output_cfg.get("instruction_dreams", "outputs/instruction_dreams.jsonl")
    generated = load_triplets(generated_path)
    reference = load_triplets(reference_path)
    train_pairs = make_inverse_dynamics_pairs_from_triplets(reference or generated)
    inverse_model = SimpleInverseDynamicsModel(ridge=float(eval_cfg.get("inverse_dynamics_ridge", 1e-3))).fit(train_pairs)
    env = RuleBasedTableEnv(
        target_radius=float(eval_cfg.get("target_radius", 0.35)),
        table_bounds=tuple(config.get("dream_generation", {}).get("table_bounds", [-2.0, 2.0, -2.0, 2.0])),
        step_scale=float(config.get("dream_generation", {}).get("world_model_step_scale", 0.4)),
        image_size=int(config.get("dream_generation", {}).get("image_size", 32)),
    )
    scores = evaluate_triplets(generated, reference or generated, inverse_model, env)
    report_path = output_pdf or output_cfg.get("fidelity_report_pdf", "outputs/fidelity_report.pdf")
    scores_path = output_cfg.get("fidelity_scores_json", "outputs/fidelity_scores.json")
    generate_pdf_report(scores, report_path)
    save_scores_json(scores, scores_path)
    return scores


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dream_config.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional PDF output path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    scores = run_from_config(args.config, args.output)
    print(f"Wrote fidelity report for {len(scores)} samples.")


if __name__ == "__main__":
    main()
