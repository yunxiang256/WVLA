"""Targeted dream augmentation for weak VLA states.

This module identifies states where a VLA policy disagrees with expert
demonstrations, then asks a world model to imagine both failure continuations
and expert-guided recovery continuations from those states.
"""

from __future__ import annotations

import argparse
import json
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
except ImportError:  # pragma: no cover - PyYAML is available in the target env.
    yaml = None

from dream_data_generation.types import DemoEpisode, DreamAugmentationExample, DreamStep
from vla_policy.base import AbstractVLA
from world_model.base import AbstractWorldModel

Image = np.ndarray
Action = np.ndarray


def _ensure_float_image(obs: Image) -> Image:
    """Return an image array in float32 [0, 1] range when possible."""
    arr = np.asarray(obs, dtype=np.float32)
    if arr.size and arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def encode_position_as_image(
    position: np.ndarray,
    image_size: int = 32,
    bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
) -> Image:
    """Create a tiny RGB observation with a bright dot encoding object position."""
    x_min, x_max, y_min, y_max = bounds
    x, y = np.asarray(position, dtype=np.float32)[:2]
    u = int(np.clip((x - x_min) / max(x_max - x_min, 1e-6) * (image_size - 1), 0, image_size - 1))
    v = int(np.clip((y - y_min) / max(y_max - y_min, 1e-6) * (image_size - 1), 0, image_size - 1))
    image = np.zeros((image_size, image_size, 3), dtype=np.float32)
    image[v, u, 0] = 1.0
    image[v, u, 1] = 0.5
    image[v, u, 2] = 0.25
    return image


def decode_position_from_image(
    obs: Image,
    bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
) -> np.ndarray:
    """Estimate the encoded 2D position from the brightest red pixel."""
    arr = _ensure_float_image(obs)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros(2, dtype=np.float32)
    y_idx, x_idx = np.unravel_index(int(np.argmax(arr[..., 0])), arr[..., 0].shape)
    height, width = arr.shape[:2]
    x_min, x_max, y_min, y_max = bounds
    x = x_min + (x_idx / max(width - 1, 1)) * (x_max - x_min)
    y = y_min + (y_idx / max(height - 1, 1)) * (y_max - y_min)
    return np.asarray([x, y], dtype=np.float32)


def select_top_k_failure_risk_frames(predicted_actions: np.ndarray, expert_actions: np.ndarray, k: int) -> list[int]:
    """Select frame indices with the largest VLA-vs-expert L2 action error."""
    predicted = np.asarray(predicted_actions, dtype=np.float32)
    expert = np.asarray(expert_actions, dtype=np.float32)
    if predicted.shape != expert.shape:
        raise ValueError(f"Predicted and expert actions must share shape, got {predicted.shape} and {expert.shape}.")
    if predicted.ndim != 2:
        raise ValueError("Expected action arrays with shape [time, action_dim].")
    if k <= 0:
        return []
    scores = np.linalg.norm(predicted - expert, axis=1)
    sorted_indices = np.argsort(-scores, kind="stable")
    return [int(idx) for idx in sorted_indices[: min(k, len(sorted_indices))]]


def score_action_errors(predicted_actions: np.ndarray, expert_actions: np.ndarray) -> np.ndarray:
    """Compute per-frame L2 action disagreement scores."""
    predicted = np.asarray(predicted_actions, dtype=np.float32)
    expert = np.asarray(expert_actions, dtype=np.float32)
    return np.linalg.norm(predicted - expert, axis=1)


def gpt4v_failure_judge_placeholder(frames: list[Image], instruction: str) -> dict[str, Any]:
    """Placeholder for a GPT-4V failure judge.

    Real integration should upload keyframes plus the instruction and return a
    structured judgment. The mock keeps the interface explicit without making
    network calls from research scripts.
    """
    return {
        "is_failure": False,
        "reason": "simulated GPT-4V hook not called; rule-based detector used",
        "simulated": True,
    }


@dataclass
class FailureDetectionResult:
    """Result from rule-based failure detection."""

    failed: bool
    reason: str


class RuleBasedFailureDetector:
    """Simple detector that marks an object as failed when it leaves table bounds."""

    def __init__(self, table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0)) -> None:
        self.table_bounds = table_bounds

    def evaluate(self, obs: Image) -> FailureDetectionResult:
        """Evaluate whether the encoded object location is outside the table bounds."""
        x_min, x_max, y_min, y_max = self.table_bounds
        position = decode_position_from_image(obs, self.table_bounds)
        x, y = float(position[0]), float(position[1])
        margin = 1e-3
        failed = x <= x_min + margin or x >= x_max - margin or y <= y_min + margin or y >= y_max - margin
        reason = "object_outside_table_bounds" if failed else "within_table_bounds"
        return FailureDetectionResult(failed=failed, reason=reason)


class MockVLA(AbstractVLA):
    """Deterministic VLA mock that moves toward the origin plus a configurable bias."""

    def __init__(
        self,
        action_dim: int = 2,
        bias: Action | None = None,
        table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
    ) -> None:
        self.action_dim = action_dim
        self.bias = np.zeros(action_dim, dtype=np.float32) if bias is None else np.asarray(bias, dtype=np.float32)
        self.table_bounds = table_bounds

    def predict_action(self, obs: Image, instruction: str) -> Action:
        """Predict a simple corrective action toward the origin plus bias."""
        position = decode_position_from_image(obs, self.table_bounds)
        action = -0.2 * position
        padded = np.zeros(self.action_dim, dtype=np.float32)
        padded[: min(self.action_dim, len(action))] = action[: self.action_dim]
        return padded + self.bias


class MockWorldModel(AbstractWorldModel):
    """Simple image world model that translates an encoded dot by the action."""

    def __init__(
        self,
        table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
        step_scale: float = 0.4,
        image_size: int = 32,
    ) -> None:
        self.table_bounds = table_bounds
        self.step_scale = step_scale
        self.image_size = image_size

    def step(self, obs: Image, action: Action) -> Image:
        """Move the encoded position by ``step_scale * action[:2]``."""
        position = decode_position_from_image(obs, self.table_bounds)
        delta = np.asarray(action, dtype=np.float32)[:2] * self.step_scale
        next_position = position + delta
        return encode_position_as_image(next_position, image_size=self.image_size, bounds=self.table_bounds)


class SyntheticDemoLoader:
    """Generate tiny expert demonstrations for local smoke tests."""

    def __init__(
        self,
        num_episodes: int = 3,
        horizon: int = 10,
        action_dim: int = 2,
        table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
    ) -> None:
        self.num_episodes = num_episodes
        self.horizon = horizon
        self.action_dim = action_dim
        self.table_bounds = table_bounds

    def load(self) -> list[DemoEpisode]:
        """Create deterministic demonstrations that move an object toward the origin."""
        episodes: list[DemoEpisode] = []
        for episode_idx in range(self.num_episodes):
            start = np.asarray([1.2 + 0.1 * episode_idx, 1.0 - 0.05 * episode_idx], dtype=np.float32)
            observations: list[Image] = []
            actions: list[Action] = []
            position = start.copy()
            for _ in range(self.horizon):
                observations.append(encode_position_as_image(position, bounds=self.table_bounds))
                action_xy = -0.35 * position
                action = np.zeros(self.action_dim, dtype=np.float32)
                action[:2] = action_xy[:2]
                actions.append(action)
                position = position + 0.4 * action_xy
            episodes.append(
                DemoEpisode(
                    episode_id=f"synthetic_{episode_idx:04d}",
                    instruction="move the object to the center of the table",
                    observations=observations,
                    expert_actions=actions,
                )
            )
        return episodes


class TargetedAugmentor:
    """Generate paired failure and recovery dreams from high-risk demo states."""

    def __init__(
        self,
        vla: AbstractVLA,
        world_model: AbstractWorldModel,
        top_k: int = 3,
        rollout_horizon: int = 8,
        action_error_threshold: float = 0.2,
        failure_detector: RuleBasedFailureDetector | None = None,
    ) -> None:
        self.vla = vla
        self.world_model = world_model
        self.top_k = top_k
        self.rollout_horizon = rollout_horizon
        self.action_error_threshold = action_error_threshold
        self.failure_detector = failure_detector or RuleBasedFailureDetector()

    def generate(self, demos: Iterable[DemoEpisode]) -> list[DreamAugmentationExample]:
        """Generate dream augmentation examples from demonstration episodes."""
        examples: list[DreamAugmentationExample] = []
        for episode in demos:
            predicted_actions = np.asarray(
                [self.vla.predict_action(obs, episode.instruction) for obs in episode.observations],
                dtype=np.float32,
            )
            expert_actions = np.asarray(episode.expert_actions, dtype=np.float32)
            scores = score_action_errors(predicted_actions, expert_actions)
            risk_frames = select_top_k_failure_risk_frames(predicted_actions, expert_actions, self.top_k)
            for frame_idx in risk_frames:
                if scores[frame_idx] < self.action_error_threshold:
                    continue
                example = self._generate_from_state(
                    episode=episode,
                    frame_idx=frame_idx,
                    risk_score=float(scores[frame_idx]),
                )
                if example is not None:
                    examples.append(example)
        return examples

    def _generate_from_state(
        self,
        episode: DemoEpisode,
        frame_idx: int,
        risk_score: float,
    ) -> DreamAugmentationExample | None:
        """Generate one paired failure/recovery example from a demo state."""
        initial_obs = episode.observations[frame_idx]
        failure_steps, failure_result = self._rollout_vla_failure(initial_obs, episode.instruction)
        if not failure_result.failed:
            return None
        recovery_steps = self._rollout_expert_recovery(episode, frame_idx)
        return DreamAugmentationExample(
            episode_id=episode.episode_id,
            instruction=episode.instruction,
            initial_state=initial_obs,
            failure_point_frame=frame_idx,
            failure_trajectory=failure_steps,
            recovery_trajectory=recovery_steps,
            successful=True,
            failure_reason=failure_result.reason,
            risk_score=risk_score,
        )

    def _rollout_vla_failure(self, initial_obs: Image, instruction: str) -> tuple[list[DreamStep], FailureDetectionResult]:
        """Roll out the current VLA open-loop in the world model."""
        obs = initial_obs
        steps: list[DreamStep] = []
        latest_result = self.failure_detector.evaluate(obs)
        for _ in range(self.rollout_horizon):
            action = self.vla.predict_action(obs, instruction)
            next_obs = self.world_model.step(obs, action)
            steps.append(DreamStep(obs=next_obs, action=action))
            latest_result = self.failure_detector.evaluate(next_obs)
            obs = next_obs
            if latest_result.failed:
                break
        return steps, latest_result

    def _rollout_expert_recovery(self, episode: DemoEpisode, frame_idx: int) -> list[DreamStep]:
        """Roll out expert actions from the same high-risk state."""
        obs = episode.observations[frame_idx]
        steps: list[DreamStep] = []
        end = min(len(episode.expert_actions), frame_idx + self.rollout_horizon)
        for action in episode.expert_actions[frame_idx:end]:
            next_obs = self.world_model.step(obs, action)
            steps.append(DreamStep(obs=next_obs, action=action))
            obs = next_obs
        return steps


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, returning an empty config when unavailable."""
    path = Path(config_path)
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML configs.")
    payload = yaml.safe_load(text)
    return payload or {}


def load_demo_episodes(path: str | Path | None, config: dict[str, Any]) -> list[DemoEpisode]:
    """Load JSONL demonstrations or synthesize small demos when no path exists."""
    if path is not None and Path(path).exists():
        episodes: list[DemoEpisode] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                episodes.append(DemoEpisode.from_dict(json.loads(line)))
        return episodes
    data_cfg = config.get("data", {})
    dream_cfg = config.get("dream_generation", {})
    return SyntheticDemoLoader(
        num_episodes=int(data_cfg.get("synthetic_num_episodes", 3)),
        horizon=int(data_cfg.get("synthetic_horizon", 10)),
        action_dim=int(data_cfg.get("action_dim", 2)),
        table_bounds=tuple(dream_cfg.get("table_bounds", [-2.0, 2.0, -2.0, 2.0])),
    ).load()


def write_examples_jsonl(examples: Iterable[DreamAugmentationExample], output_path: str | Path) -> None:
    """Write dream augmentation examples as JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict()) + "\n")


def build_default_augmentor(config: dict[str, Any]) -> TargetedAugmentor:
    """Construct mock VLA/world model components from config values."""
    dream_cfg = config.get("dream_generation", {})
    table_bounds = tuple(dream_cfg.get("table_bounds", [-2.0, 2.0, -2.0, 2.0]))
    action_dim = int(config.get("data", {}).get("action_dim", 2))
    bias = np.asarray(dream_cfg.get("mock_vla_bias", [2.0, 2.0]), dtype=np.float32)
    if len(bias) < action_dim:
        bias = np.pad(bias, (0, action_dim - len(bias)))
    return TargetedAugmentor(
        vla=MockVLA(action_dim=action_dim, bias=bias[:action_dim], table_bounds=table_bounds),
        world_model=MockWorldModel(
            table_bounds=table_bounds,
            step_scale=float(dream_cfg.get("world_model_step_scale", 0.4)),
            image_size=int(dream_cfg.get("image_size", 32)),
        ),
        top_k=int(dream_cfg.get("top_k_failure_frames", 3)),
        rollout_horizon=int(dream_cfg.get("rollout_horizon", 8)),
        action_error_threshold=float(dream_cfg.get("action_error_threshold", 0.2)),
        failure_detector=RuleBasedFailureDetector(table_bounds=table_bounds),
    )


def run_from_config(config_path: str | Path, output_path: str | Path | None = None) -> list[DreamAugmentationExample]:
    """Run targeted augmentation from a YAML config and write JSONL output."""
    config = load_config(config_path)
    data_cfg = config.get("data", {})
    output_cfg = config.get("outputs", {})
    demos = load_demo_episodes(data_cfg.get("real_demo_jsonl"), config)
    augmentor = build_default_augmentor(config)
    examples = augmentor.generate(demos)
    target = output_path or output_cfg.get("targeted_dreams", "outputs/targeted_dreams.jsonl")
    write_examples_jsonl(examples, target)
    return examples


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for targeted augmentation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dream_config.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional JSONL output path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    examples = run_from_config(args.config, args.output)
    print(f"Generated {len(examples)} targeted dream examples.")


if __name__ == "__main__":
    main()
