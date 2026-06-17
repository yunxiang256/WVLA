"""Adapters for real evaluation environments used in the SCI route."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from world_model.base import AbstractEnv

Image = np.ndarray
Action = np.ndarray


@dataclass
class EnvLoadStatus:
    """Load status for an evaluation environment."""

    loaded: bool
    backend: str
    detail: str


class LiberoEnvAdapter(AbstractEnv):
    """Adapter for the LIBERO benchmark tasks."""

    def __init__(self, task_suite: str = "libero_goal", load_on_init: bool = True) -> None:
        self.task_suite = task_suite
        self.env: Any | None = None
        if load_on_init:
            self.load()

    def installation_hint(self) -> str:
        """Describe how to install and configure LIBERO."""
        return (
            "LIBERO benchmark adapter. Install the LIBERO repository, MuJoCo, and the "
            "task suite assets, then point task_suite to libero_goal, libero_spatial, "
            "libero_object, or libero_10."
        )

    def load(self) -> EnvLoadStatus:
        """Load a LIBERO environment if the dependency is available."""
        try:
            import libero  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(self.installation_hint()) from exc
        self.env = libero  # type: ignore[name-defined]
        return EnvLoadStatus(loaded=True, backend="libero", detail=self.task_suite)

    def reset(self, obs: Image) -> Image:
        """Reset the environment from an observation."""
        if self.env is None:
            raise RuntimeError(self.installation_hint())
        raise NotImplementedError("Connect the LIBERO reset API here after installing the benchmark.")

    def step(self, action: Action) -> tuple[Image, bool]:
        """Advance the environment with a policy action."""
        if self.env is None:
            raise RuntimeError(self.installation_hint())
        raise NotImplementedError("Connect the LIBERO step API here after installing the benchmark.")


class SimplerEnvAdapter(AbstractEnv):
    """Adapter for the SIMPLER real-to-sim evaluation benchmark."""

    def __init__(self, task_name: str, load_on_init: bool = True) -> None:
        self.task_name = task_name
        self.env: Any | None = None
        if load_on_init:
            self.load()

    def installation_hint(self) -> str:
        """Describe how to install and configure SIMPLER."""
        return (
            "SIMPLER benchmark adapter. Install the SIMPLER environment and the real-to-sim "
            "robot evaluation assets, then set task_name to the benchmark task identifier."
        )

    def load(self) -> EnvLoadStatus:
        """Load a SIMPLER environment if the dependency is available."""
        try:
            import simpler  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(self.installation_hint()) from exc
        self.env = simpler  # type: ignore[name-defined]
        return EnvLoadStatus(loaded=True, backend="simpler", detail=self.task_name)

    def reset(self, obs: Image) -> Image:
        """Reset the environment from an observation."""
        if self.env is None:
            raise RuntimeError(self.installation_hint())
        raise NotImplementedError("Connect the SIMPLER reset API here after installing the benchmark.")

    def step(self, action: Action) -> tuple[Image, bool]:
        """Advance the environment with a policy action."""
        if self.env is None:
            raise RuntimeError(self.installation_hint())
        raise NotImplementedError("Connect the SIMPLER step API here after installing the benchmark.")
