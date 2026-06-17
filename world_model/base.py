"""Abstract interfaces for 2D and action-conditioned world models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from vla_policy.base import AbstractPlanner, AbstractVLA

Image = np.ndarray
Action = np.ndarray


class AbstractWorldModel(ABC):
    """One-step world model used by Dyna-style open-loop rollouts."""

    @abstractmethod
    def step(self, obs: Image, action: Action) -> Image:
        """Predict the next observation after applying ``action`` in ``obs``."""


class ActionConditionedWorldModel(ABC):
    """Video world model that predicts future frames conditioned on actions."""

    @abstractmethod
    def predict_sequence(self, obs: Image, actions: list[Action]) -> list[Image]:
        """Predict a frame sequence conditioned on a candidate action sequence."""

    @abstractmethod
    def sample(
        self,
        obs: Image,
        instruction: str,
        action_planner: AbstractPlanner,
        vla: AbstractVLA,
    ) -> Any:
        """Generate and validate an instruction-following dream sample."""


class AbstractEnv(ABC):
    """Environment abstraction for closed-loop replay of generated actions."""

    @abstractmethod
    def reset(self, obs: Image) -> Image:
        """Reset the environment to a state initialized from ``obs``."""

    @abstractmethod
    def step(self, action: Action) -> tuple[Image, bool]:
        """Apply ``action`` and return ``(next_obs, done_or_success)``."""
