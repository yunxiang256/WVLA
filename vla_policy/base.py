"""Abstract interfaces for visual-language-action policies and planners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np

Image = np.ndarray
Action = np.ndarray


@dataclass(frozen=True)
class PlannedActionSequence:
    """A planned action sequence with optional natural-language rationale."""

    actions: list[Action]
    rationale: str = ""


class AbstractVLA(ABC):
    """Interface for VLA policies that map observations and instructions to actions."""

    @abstractmethod
    def predict_action(self, obs: Image, instruction: str) -> Action:
        """Predict a single low-level action from an observation and instruction."""


class AbstractPlanner(ABC):
    """Interface for high-level planners used to seed action-conditioned dreams."""

    @abstractmethod
    def plan_actions(self, obs: Image, instruction: str, horizon: int) -> PlannedActionSequence:
        """Plan a sequence of low-level actions for the instruction."""


class PlaybackPlanner(AbstractPlanner):
    """Planner that replays a fixed action sequence, useful for deterministic tests."""

    def __init__(self, actions: Sequence[Action], rationale: str = "replay") -> None:
        self._actions = [np.asarray(action, dtype=np.float32) for action in actions]
        self._rationale = rationale

    def plan_actions(self, obs: Image, instruction: str, horizon: int) -> PlannedActionSequence:
        """Return at most ``horizon`` actions, padding with the final action if needed."""
        if not self._actions:
            return PlannedActionSequence(actions=[], rationale=self._rationale)
        actions = self._actions[:horizon]
        while len(actions) < horizon:
            actions.append(self._actions[-1].copy())
        return PlannedActionSequence(actions=actions, rationale=self._rationale)
