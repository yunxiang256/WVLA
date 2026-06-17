"""Multimodal dream evaluator and quality filters."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from dream_data_generation.instruction_imagination import (
    InstructionDreamSample,
    read_instruction_dreams_jsonl,
)
from dream_data_generation.targeted_augmentation import decode_position_from_image, load_config
from dream_data_generation.types import array_to_list, list_to_array

Image = np.ndarray
Action = np.ndarray


@dataclass
class DreamTriplet:
    """Instruction, video frames, and actions for evaluator input."""

    instruction: str
    video_frames: list[Image]
    actions: list[Action]
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "instruction": self.instruction,
            "video_frames": [array_to_list(frame) for frame in self.video_frames],
            "actions": [array_to_list(action) for action in self.actions],
            "metadata": self.metadata or {},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DreamTriplet":
        """Create a dream triplet from JSON-like data."""
        return cls(
            instruction=str(payload["instruction"]),
            video_frames=[list_to_array(frame) for frame in payload["video_frames"]],
            actions=[list_to_array(action) for action in payload["actions"]],
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class EvaluatorResult:
    """Result returned by a multimodal model evaluator."""

    completed: bool
    explanation: str
    simulated: bool
    score: float


def sample_keyframes(frames: list[Image], max_frames: int = 16) -> list[Image]:
    """Sample up to ``max_frames`` evenly spaced keyframes from a video."""
    if not frames:
        return []
    if len(frames) <= max_frames:
        return frames
    indices = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
    return [frames[int(idx)] for idx in indices]


def make_keyframe_grid(frames: list[Image], rows: int = 4, cols: int = 4) -> Image:
    """Tile keyframes into a grid image for GPT-4V-style evaluation."""
    keyframes = sample_keyframes(frames, rows * cols)
    if not keyframes:
        return np.zeros((1, 1, 3), dtype=np.float32)
    normalized = [np.asarray(frame, dtype=np.float32) for frame in keyframes]
    height, width, channels = normalized[0].shape
    grid = np.zeros((rows * height, cols * width, channels), dtype=np.float32)
    for idx, frame in enumerate(normalized):
        row = idx // cols
        col = idx % cols
        grid[row * height : (row + 1) * height, col * width : (col + 1) * width] = frame
    return grid


class GPT4VEvaluator:
    """GPT-4V-compatible evaluator with deterministic simulated fallback."""

    def __init__(
        self,
        simulate: bool = True,
        positive_probability: float = 0.75,
        request_latency_s: float = 0.01,
        seed: int = 7,
    ) -> None:
        self.simulate = simulate
        self.positive_probability = positive_probability
        self.request_latency_s = request_latency_s
        self._rng = random.Random(seed)

    async def evaluate(self, triplet: DreamTriplet) -> EvaluatorResult:
        """Evaluate whether a dream trajectory completed the instruction."""
        grid = make_keyframe_grid(triplet.video_frames)
        prompt = self._build_prompt(triplet.instruction, grid)
        if self.simulate:
            await asyncio.sleep(self.request_latency_s)
            completed = self._rng.random() < self.positive_probability
            score = 0.8 if completed else 0.2
            return EvaluatorResult(
                completed=completed,
                explanation=f"Simulated GPT-4V response for prompt length {len(prompt)}.",
                simulated=True,
                score=score,
            )
        return await self._call_real_api(prompt, grid)

    def _build_prompt(self, instruction: str, grid: Image) -> str:
        """Build the VLM prompt used for completion judging."""
        return (
            "Given the instruction and the following keyframes of an episode, "
            "did the robot complete the task? Answer with yes or no and explain briefly.\n"
            f"Instruction: {instruction}\n"
            f"Grid shape: {tuple(grid.shape)}"
        )

    async def _call_real_api(self, prompt: str, grid: Image) -> EvaluatorResult:
        """Placeholder for a real GPT-4V or multimodal model API call."""
        await asyncio.sleep(self.request_latency_s)
        return EvaluatorResult(
            completed=False,
            explanation="Real GPT-4V API integration is not configured; returning simulated negative result.",
            simulated=True,
            score=0.0,
        )


class QualityFilter:
    """Rule-based and model-based quality filter for dream triplets."""

    def __init__(
        self,
        action_smoothness_threshold: float = 2.0,
        position_jump_threshold: float = 1.5,
        evaluator: GPT4VEvaluator | None = None,
        model_score_threshold: float = 0.5,
    ) -> None:
        self.action_smoothness_threshold = action_smoothness_threshold
        self.position_jump_threshold = position_jump_threshold
        self.evaluator = evaluator or GPT4VEvaluator(simulate=True)
        self.model_score_threshold = model_score_threshold

    def passes_rule_filters(self, triplet: DreamTriplet) -> bool:
        """Return true if the trajectory passes deterministic quality checks."""
        return self._action_is_smooth(triplet.actions) and self._object_motion_is_continuous(triplet.video_frames)

    async def filter_batch(self, triplets: list[DreamTriplet], concurrency: int = 8) -> list[DreamTriplet]:
        """Filter a batch with rule checks and concurrent model evaluation."""
        rule_passed = [triplet for triplet in triplets if self.passes_rule_filters(triplet)]
        semaphore = asyncio.Semaphore(concurrency)

        async def guarded_eval(triplet: DreamTriplet) -> tuple[DreamTriplet, EvaluatorResult]:
            async with semaphore:
                result = await self.evaluator.evaluate(triplet)
                return triplet, result

        results = await asyncio.gather(*(guarded_eval(triplet) for triplet in rule_passed))
        kept: list[DreamTriplet] = []
        for triplet, result in results:
            if result.completed and result.score >= self.model_score_threshold:
                metadata = dict(triplet.metadata or {})
                metadata["model_evaluation"] = {
                    "completed": result.completed,
                    "explanation": result.explanation,
                    "simulated": result.simulated,
                    "score": result.score,
                }
                kept.append(
                    DreamTriplet(
                        instruction=triplet.instruction,
                        video_frames=triplet.video_frames,
                        actions=triplet.actions,
                        metadata=metadata,
                    )
                )
        return kept

    def _action_is_smooth(self, actions: list[Action]) -> bool:
        """Check adjacent action differences."""
        if len(actions) < 2:
            return True
        diffs = [
            np.linalg.norm(np.asarray(actions[idx + 1], dtype=np.float32) - np.asarray(actions[idx], dtype=np.float32))
            for idx in range(len(actions) - 1)
        ]
        return bool(max(diffs, default=0.0) <= self.action_smoothness_threshold)

    def _object_motion_is_continuous(self, frames: list[Image]) -> bool:
        """Approximate object continuity by checking decoded position jumps."""
        if len(frames) < 2:
            return True
        positions = [decode_position_from_image(frame) for frame in frames]
        jumps = [np.linalg.norm(positions[idx + 1] - positions[idx]) for idx in range(len(positions) - 1)]
        return bool(max(jumps, default=0.0) <= self.position_jump_threshold)


def samples_to_triplets(samples: Iterable[InstructionDreamSample]) -> list[DreamTriplet]:
    """Convert instruction dream samples to evaluator triplets."""
    return [
        DreamTriplet(
            instruction=sample.instruction,
            video_frames=sample.video_frames,
            actions=sample.actions,
            metadata={"consistency_error": sample.consistency_error, "simulated": sample.simulated},
        )
        for sample in samples
    ]


def read_triplets_jsonl(input_path: str | Path) -> list[DreamTriplet]:
    """Read evaluator triplets from JSONL."""
    path = Path(input_path)
    if not path.exists():
        return []
    triplets: list[DreamTriplet] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if "video_frames" in payload and "actions" in payload:
            triplets.append(DreamTriplet.from_dict(payload))
    return triplets


def write_triplets_jsonl(triplets: Iterable[DreamTriplet], output_path: str | Path) -> None:
    """Write evaluator triplets as JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for triplet in triplets:
            handle.write(json.dumps(triplet.to_dict()) + "\n")


async def run_from_config_async(config_path: str | Path, output_path: str | Path | None = None) -> list[DreamTriplet]:
    """Run dream quality filtering from a YAML config."""
    config = load_config(config_path)
    quality_cfg = config.get("quality_filter", {})
    output_cfg = config.get("outputs", {})
    input_path = quality_cfg.get("input_jsonl") or output_cfg.get("instruction_dreams", "outputs/instruction_dreams.jsonl")
    samples = read_instruction_dreams_jsonl(input_path)
    triplets = samples_to_triplets(samples) if samples else read_triplets_jsonl(input_path)
    evaluator = GPT4VEvaluator(
        simulate=bool(quality_cfg.get("simulate_gpt4v", True)),
        positive_probability=float(quality_cfg.get("mock_positive_probability", 0.9)),
        seed=int(quality_cfg.get("mock_seed", 7)),
    )
    quality_filter = QualityFilter(
        action_smoothness_threshold=float(quality_cfg.get("action_smoothness_threshold", 2.0)),
        position_jump_threshold=float(quality_cfg.get("position_jump_threshold", 1.5)),
        evaluator=evaluator,
        model_score_threshold=float(quality_cfg.get("model_score_threshold", 0.5)),
    )
    kept = await quality_filter.filter_batch(triplets, concurrency=int(quality_cfg.get("concurrency", 8)))
    target = output_path or output_cfg.get("filtered_dreams", "outputs/filtered_dreams.jsonl")
    write_triplets_jsonl(kept, target)
    return kept


def run_from_config(config_path: str | Path, output_path: str | Path | None = None) -> list[DreamTriplet]:
    """Synchronous wrapper for config-based filtering."""
    return asyncio.run(run_from_config_async(config_path, output_path))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dream_config.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional JSONL output path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    kept = run_from_config(args.config, args.output)
    print(f"Kept {len(kept)} high-quality dream triplets.")


if __name__ == "__main__":
    main()
