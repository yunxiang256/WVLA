"""Adapters for real action-conditioned robot world models."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vla_policy.base import AbstractPlanner, AbstractVLA
from world_model.base import ActionConditionedWorldModel

Image = np.ndarray
Action = np.ndarray


@dataclass
class WorldModelLoadStatus:
    """Load status for real world-model adapters."""

    loaded: bool
    backend: str
    detail: str


class IRASimAdapter(ActionConditionedWorldModel):
    """Adapter for IRASim-style robot manipulation video world models."""

    def __init__(self, checkpoint_path: str, device: str = "cuda:1", load_on_init: bool = True) -> None:
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.pipeline: Any | None = None
        if load_on_init:
            self.load()

    def load(self) -> WorldModelLoadStatus:
        """Load an IRASim repository/checkpoint if installed."""
        try:
            irasim = importlib.import_module("irasim")
        except ImportError as exc:
            raise RuntimeError(
                "IRASim is not installed. Clone/install the IRASim project and set checkpoint_path to a trained model."
            ) from exc
        if not Path(self.checkpoint_path).exists():
            raise RuntimeError(f"IRASim checkpoint path does not exist: {self.checkpoint_path}")
        self.pipeline = irasim
        return WorldModelLoadStatus(loaded=True, backend="irasim", detail=self.checkpoint_path)

    def action_conditioning_spec(self) -> dict[str, str]:
        """Describe the expected action-conditioned inputs."""
        return {
            "backend": "irasim",
            "conditioning": "history_frames_plus_actions",
            "output": "future_robot_object_interaction_video",
        }

    def predict_sequence(self, obs: Image, actions: list[Action]) -> list[Image]:
        """Generate future frames conditioned on actions."""
        if self.pipeline is None:
            raise RuntimeError("IRASimAdapter is not loaded. Call load() after installing IRASim.")
        raise NotImplementedError("Wire IRASim generation API here after installing the official project.")

    def sample(
        self,
        obs: Image,
        instruction: str,
        action_planner: AbstractPlanner,
        vla: AbstractVLA,
    ) -> Any:
        """Generate one action-conditioned dream sample."""
        planned = action_planner.plan_actions(obs, instruction, horizon=16)
        return self.predict_sequence(obs, planned.actions)


class CosmosPredictAdapter(ActionConditionedWorldModel):
    """Adapter for NVIDIA Cosmos Predict2.5 action-conditioned Video2World."""

    def __init__(self, model_path: str, device: str = "cuda:1", load_on_init: bool = True) -> None:
        self.model_path = model_path
        self.device = device
        self.pipeline: Any | None = None
        if load_on_init:
            self.load()

    def load(self) -> WorldModelLoadStatus:
        """Load Cosmos dependencies and checkpoint if available."""
        try:
            cosmos = importlib.import_module("cosmos_predict")
        except ImportError as exc:
            raise RuntimeError(
                "Cosmos Predict is not installed. Install NVIDIA Cosmos Predict2.5 and configure the 2B checkpoint."
            ) from exc
        self.pipeline = cosmos
        return WorldModelLoadStatus(loaded=True, backend="cosmos_predict2_5", detail=self.model_path)

    def action_conditioning_spec(self) -> dict[str, str]:
        """Describe the expected action-conditioned inputs."""
        return {
            "backend": "cosmos_predict",
            "model_family": "Cosmos-Predict2.5",
            "conditioning": "video2world_action_conditioned",
            "recommended_scale": "2B LoRA/post-training on 2-3x RTX 4090",
        }

    def predict_sequence(self, obs: Image, actions: list[Action]) -> list[Image]:
        """Generate future frames conditioned on actions."""
        if self.pipeline is None:
            raise RuntimeError("CosmosPredictAdapter is not loaded. Call load() after installing Cosmos Predict.")
        raise NotImplementedError("Wire Cosmos Predict2.5 Video2World inference here after installing NVIDIA tools.")

    def sample(
        self,
        obs: Image,
        instruction: str,
        action_planner: AbstractPlanner,
        vla: AbstractVLA,
    ) -> Any:
        """Generate one action-conditioned dream sample."""
        planned = action_planner.plan_actions(obs, instruction, horizon=16)
        return self.predict_sequence(obs, planned.actions)
