"""Demonstration loaders for real benchmark data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from dream_data_generation.types import DemoEpisode


def read_demo_jsonl(path: str | Path) -> list[DemoEpisode]:
    """Read demonstration episodes from JSONL."""
    target = Path(path)
    episodes: list[DemoEpisode] = []
    if not target.exists():
        return episodes
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            episodes.append(DemoEpisode.from_dict(json.loads(line)))
    return episodes


def write_demo_jsonl(episodes: Iterable[DemoEpisode], path: str | Path) -> None:
    """Write demonstration episodes to JSONL."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for episode in episodes:
            handle.write(json.dumps(episode.to_dict()) + "\n")


class NpzDemoLoader:
    """Load demonstrations from compact NPZ arrays.

    Expected arrays:
    - ``observations``: ``[num_episodes, horizon + 1, height, width, channels]``
    - ``actions``: ``[num_episodes, horizon, action_dim]``
    - ``instructions``: ``[num_episodes]``
    """

    def __init__(self, path: str | Path, episode_prefix: str = "npz") -> None:
        self.path = Path(path)
        self.episode_prefix = episode_prefix

    def load(self) -> list[DemoEpisode]:
        """Load all episodes from the NPZ file."""
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        payload = np.load(self.path, allow_pickle=True)
        observations = payload["observations"]
        actions = payload["actions"]
        instructions = payload["instructions"]
        if len(observations) != len(actions) or len(observations) != len(instructions):
            raise ValueError("observations, actions, and instructions must share the episode dimension.")
        episodes: list[DemoEpisode] = []
        for idx in range(len(observations)):
            obs_seq = [np.asarray(frame, dtype=np.float32) for frame in observations[idx]]
            act_seq = [np.asarray(action, dtype=np.float32) for action in actions[idx]]
            episodes.append(
                DemoEpisode(
                    episode_id=f"{self.episode_prefix}_{idx:06d}",
                    instruction=str(instructions[idx]),
                    observations=obs_seq,
                    expert_actions=act_seq,
                )
            )
        return episodes


class LiberoDemoLoader:
    """Loader boundary for LIBERO demonstrations."""

    def __init__(self, dataset_path: str | Path, task_suite: str = "libero_goal", max_episodes: int | None = None) -> None:
        self.dataset_path = Path(dataset_path)
        self.task_suite = task_suite
        self.max_episodes = max_episodes

    def load(self) -> list[DemoEpisode]:
        """Load LIBERO demonstrations when the benchmark is installed."""
        try:
            import libero  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed. Install the LIBERO benchmark and export demonstrations "
                "to NPZ or implement the official dataset reader in LiberoDemoLoader."
            ) from exc
        raise NotImplementedError(
            "Wire the official LIBERO dataset API here. For now, export LIBERO demos to NPZ and use NpzDemoLoader."
        )


def load_demos_auto(path: str | Path, source: str = "auto") -> list[DemoEpisode]:
    """Load demonstrations by source type or file extension."""
    target = Path(path)
    effective_source = source
    if source == "auto":
        effective_source = target.suffix.lower().lstrip(".")
    if effective_source == "jsonl":
        return read_demo_jsonl(target)
    if effective_source == "npz":
        return NpzDemoLoader(target).load()
    if effective_source == "libero":
        return LiberoDemoLoader(target).load()
    raise ValueError(f"Unsupported demo source: {source}")
