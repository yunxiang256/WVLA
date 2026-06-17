"""Shared typed data structures for dream-data generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

Image = np.ndarray
Action = np.ndarray


def array_to_list(value: np.ndarray) -> list[Any]:
    """Convert a NumPy array to a JSON-serializable Python list."""
    return np.asarray(value).tolist()


def list_to_array(value: Any, dtype: np.dtype[Any] | type = np.float32) -> np.ndarray:
    """Convert JSON-loaded data to a NumPy array."""
    return np.asarray(value, dtype=dtype)


@dataclass
class DreamStep:
    """One observation-action pair in a generated trajectory."""

    obs: Image
    action: Action

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {"obs": array_to_list(self.obs), "action": array_to_list(self.action)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DreamStep":
        """Create a step from a JSON-like dictionary."""
        return cls(obs=list_to_array(payload["obs"]), action=list_to_array(payload["action"]))


@dataclass
class DemoEpisode:
    """A real demonstration episode used to identify weak states."""

    episode_id: str
    instruction: str
    observations: list[Image]
    expert_actions: list[Action]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "observations": [array_to_list(obs) for obs in self.observations],
            "expert_actions": [array_to_list(action) for action in self.expert_actions],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DemoEpisode":
        """Create an episode from a JSON-like dictionary."""
        return cls(
            episode_id=str(payload["episode_id"]),
            instruction=str(payload["instruction"]),
            observations=[list_to_array(obs) for obs in payload["observations"]],
            expert_actions=[list_to_array(action) for action in payload["expert_actions"]],
        )


@dataclass
class DreamAugmentationExample:
    """Paired failure and correction dream trajectories from a risk state."""

    episode_id: str
    instruction: str
    initial_state: Image
    failure_point_frame: int
    failure_trajectory: list[DreamStep]
    recovery_trajectory: list[DreamStep]
    successful: bool
    failure_reason: str = ""
    risk_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation matching the research schema."""
        return {
            "episode_id": self.episode_id,
            "instruction": self.instruction,
            "initial_state": array_to_list(self.initial_state),
            "failure_point_frame": self.failure_point_frame,
            "failure_trajectory": [step.to_dict() for step in self.failure_trajectory],
            "recovery_trajectory": [step.to_dict() for step in self.recovery_trajectory],
            "successful": self.successful,
            "failure_reason": self.failure_reason,
            "risk_score": self.risk_score,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DreamAugmentationExample":
        """Create a dream example from a JSON-like dictionary."""
        return cls(
            episode_id=str(payload["episode_id"]),
            instruction=str(payload["instruction"]),
            initial_state=list_to_array(payload["initial_state"]),
            failure_point_frame=int(payload["failure_point_frame"]),
            failure_trajectory=[DreamStep.from_dict(step) for step in payload["failure_trajectory"]],
            recovery_trajectory=[DreamStep.from_dict(step) for step in payload["recovery_trajectory"]],
            successful=bool(payload["successful"]),
            failure_reason=str(payload.get("failure_reason", "")),
            risk_score=float(payload.get("risk_score", 0.0)),
        )
