"""Instruction-conditioned dream generation with action-conditioned world models."""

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
except ImportError:  # pragma: no cover
    yaml = None

from dream_data_generation.targeted_augmentation import (
    decode_position_from_image,
    encode_position_as_image,
    load_config,
)
from dream_data_generation.types import array_to_list, list_to_array
from vla_policy.base import AbstractPlanner, AbstractVLA, PlannedActionSequence
from world_model.base import ActionConditionedWorldModel

Image = np.ndarray
Action = np.ndarray


@dataclass
class InstructionDreamSample:
    """A validated instruction-following dream triplet."""

    instruction: str
    video_frames: list[Image]
    actions: list[Action]
    actions_planned: list[Action]
    consistency_error: float
    planner_rationale: str = ""
    simulated: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "instruction": self.instruction,
            "video_frames": [array_to_list(frame) for frame in self.video_frames],
            "actions": [array_to_list(action) for action in self.actions],
            "actions_planned": [array_to_list(action) for action in self.actions_planned],
            "consistency_error": self.consistency_error,
            "planner_rationale": self.planner_rationale,
            "simulated": self.simulated,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "InstructionDreamSample":
        """Create a sample from a JSON-like dictionary."""
        return cls(
            instruction=str(payload["instruction"]),
            video_frames=[list_to_array(frame) for frame in payload["video_frames"]],
            actions=[list_to_array(action) for action in payload["actions"]],
            actions_planned=[list_to_array(action) for action in payload.get("actions_planned", payload["actions"])],
            consistency_error=float(payload.get("consistency_error", 0.0)),
            planner_rationale=str(payload.get("planner_rationale", "")),
            simulated=bool(payload.get("simulated", True)),
        )


def compute_action_consistency_error(planned: list[Action], inferred: list[Action]) -> float:
    """Return mean L2 difference between planned and inferred action sequences."""
    if len(planned) != len(inferred):
        raise ValueError(f"Planned and inferred actions must have same length, got {len(planned)} and {len(inferred)}.")
    if not planned:
        return 0.0
    diffs = [np.linalg.norm(np.asarray(p, dtype=np.float32) - np.asarray(i, dtype=np.float32)) for p, i in zip(planned, inferred)]
    return float(np.mean(diffs))


def infer_actions_from_video(vla: AbstractVLA, frames: list[Image], instruction: str) -> list[Action]:
    """Infer actions from generated frames using the VLA policy."""
    if len(frames) < 2:
        return []
    return [vla.predict_action(frame, instruction) for frame in frames[:-1]]


class MockPlanner(AbstractPlanner):
    """High-level mock planner that emits a smooth action sequence toward center."""

    def __init__(self, action_dim: int = 2, horizon: int = 8, gain: float = 0.25) -> None:
        self.action_dim = action_dim
        self.horizon = horizon
        self.gain = gain

    def plan_actions(self, obs: Image, instruction: str, horizon: int) -> PlannedActionSequence:
        """Plan constant corrective actions for the current encoded position."""
        effective_horizon = horizon or self.horizon
        position = decode_position_from_image(obs)
        action_xy = -self.gain * position
        action = np.zeros(self.action_dim, dtype=np.float32)
        action[:2] = action_xy[:2]
        actions = [action.copy() for _ in range(effective_horizon)]
        return PlannedActionSequence(actions=actions, rationale="mock center-seeking plan")


class MockVLAForImagination(AbstractVLA):
    """VLA mock that infers the previous planned action embedded in frames."""

    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim

    def predict_action(self, obs: Image, instruction: str) -> Action:
        """Read a planned-action marker from the top-left pixels of the image."""
        arr = np.asarray(obs, dtype=np.float32)
        action = np.zeros(self.action_dim, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[1] >= self.action_dim:
            encoded = arr[0, : self.action_dim, 2]
            action[: len(encoded)] = (encoded - 0.5) * 4.0
        return action


class MockActionConditionedWorldModel(ActionConditionedWorldModel):
    """Action-conditioned video model mock with consistency filtering."""

    def __init__(
        self,
        consistency_threshold: float = 0.5,
        table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
        step_scale: float = 0.4,
        image_size: int = 32,
    ) -> None:
        self.consistency_threshold = consistency_threshold
        self.table_bounds = table_bounds
        self.step_scale = step_scale
        self.image_size = image_size

    def predict_sequence(self, obs: Image, actions: list[Action]) -> list[Image]:
        """Generate future frames by translating the encoded position by actions."""
        position = decode_position_from_image(obs, self.table_bounds)
        frames: list[Image] = []
        for action in actions:
            current_frame = encode_position_as_image(position, image_size=self.image_size, bounds=self.table_bounds)
            frames.append(self._embed_action(current_frame, action))
            delta = np.asarray(action, dtype=np.float32)[:2] * self.step_scale
            position = position + delta
        final_frame = encode_position_as_image(position, image_size=self.image_size, bounds=self.table_bounds)
        frames.append(self._embed_action(final_frame, np.zeros_like(actions[0]) if actions else np.zeros(2, dtype=np.float32)))
        return frames

    def sample(
        self,
        obs: Image,
        instruction: str,
        action_planner: AbstractPlanner,
        vla: AbstractVLA,
    ) -> InstructionDreamSample | None:
        """Generate a sample and discard it if action-video consistency is poor."""
        planned = action_planner.plan_actions(obs, instruction, horizon=self._default_horizon(action_planner))
        frames = self.predict_sequence(obs, planned.actions)
        inferred = infer_actions_from_video(vla, frames, instruction)
        error = compute_action_consistency_error(planned.actions, inferred)
        if error > self.consistency_threshold:
            return None
        return InstructionDreamSample(
            instruction=instruction,
            video_frames=frames,
            actions=inferred,
            actions_planned=planned.actions,
            consistency_error=error,
            planner_rationale=planned.rationale,
            simulated=True,
        )

    def _default_horizon(self, planner: AbstractPlanner) -> int:
        """Read a planner horizon attribute when present."""
        return int(getattr(planner, "horizon", 8))

    def _embed_action(self, frame: Image, action: Action) -> Image:
        """Embed action values in the blue channel so the mock VLA can infer them."""
        arr = np.asarray(frame, dtype=np.float32).copy()
        action_arr = np.asarray(action, dtype=np.float32).ravel()
        width = min(arr.shape[1], len(action_arr))
        if arr.ndim == 3 and width > 0:
            arr[0, :width, 2] = np.clip(action_arr[:width] / 4.0 + 0.5, 0.0, 1.0)
        return arr


def generate_instruction_dreams(
    initial_observations: Iterable[Image],
    instructions: Iterable[str],
    world_model: ActionConditionedWorldModel,
    planner: AbstractPlanner,
    vla: AbstractVLA,
) -> list[InstructionDreamSample]:
    """Generate validated dreams for each ``(initial_obs, instruction)`` pair."""
    samples: list[InstructionDreamSample] = []
    for obs, instruction in zip(initial_observations, instructions):
        sample = world_model.sample(obs=obs, instruction=instruction, action_planner=planner, vla=vla)
        if sample is not None:
            samples.append(sample)
    return samples


def build_synthetic_instruction_inputs(config: dict[str, Any]) -> tuple[list[Image], list[str]]:
    """Create initial images and instructions for local CLI demos."""
    data_cfg = config.get("data", {})
    dream_cfg = config.get("dream_generation", {})
    count = int(data_cfg.get("synthetic_num_episodes", 3))
    bounds = tuple(dream_cfg.get("table_bounds", [-2.0, 2.0, -2.0, 2.0]))
    image_size = int(dream_cfg.get("image_size", 32))
    observations = [
        encode_position_as_image(np.asarray([1.2 - 0.1 * idx, 0.8 + 0.05 * idx]), image_size=image_size, bounds=bounds)
        for idx in range(count)
    ]
    instructions = ["move the object to the center of the table" for _ in range(count)]
    return observations, instructions


def write_instruction_dreams_jsonl(samples: Iterable[InstructionDreamSample], output_path: str | Path) -> None:
    """Write instruction dreams as JSONL."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict()) + "\n")


def read_instruction_dreams_jsonl(input_path: str | Path) -> list[InstructionDreamSample]:
    """Read instruction dreams from JSONL."""
    path = Path(input_path)
    samples: list[InstructionDreamSample] = []
    if not path.exists():
        return samples
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(InstructionDreamSample.from_dict(json.loads(line)))
    return samples


def run_from_config(config_path: str | Path, output_path: str | Path | None = None) -> list[InstructionDreamSample]:
    """Run action-conditioned instruction imagination from config."""
    config = load_config(config_path)
    data_cfg = config.get("data", {})
    dream_cfg = config.get("dream_generation", {})
    output_cfg = config.get("outputs", {})
    action_dim = int(data_cfg.get("action_dim", 2))
    observations, instructions = build_synthetic_instruction_inputs(config)
    model = MockActionConditionedWorldModel(
        consistency_threshold=float(dream_cfg.get("consistency_threshold", 0.5)),
        table_bounds=tuple(dream_cfg.get("table_bounds", [-2.0, 2.0, -2.0, 2.0])),
        step_scale=float(dream_cfg.get("world_model_step_scale", 0.4)),
        image_size=int(dream_cfg.get("image_size", 32)),
    )
    planner = MockPlanner(
        action_dim=action_dim,
        horizon=int(dream_cfg.get("instruction_horizon", dream_cfg.get("rollout_horizon", 8))),
        gain=float(dream_cfg.get("planner_gain", 0.25)),
    )
    vla = MockVLAForImagination(action_dim=action_dim)
    samples = generate_instruction_dreams(observations, instructions, model, planner, vla)
    target = output_path or output_cfg.get("instruction_dreams", "outputs/instruction_dreams.jsonl")
    write_instruction_dreams_jsonl(samples, target)
    return samples


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dream_config.yaml", help="Path to YAML config.")
    parser.add_argument("--output", default=None, help="Optional JSONL output path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    samples = run_from_config(args.config, args.output)
    print(f"Generated {len(samples)} instruction dream samples.")


if __name__ == "__main__":
    main()
