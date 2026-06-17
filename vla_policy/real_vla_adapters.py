"""Adapters for real VLA policies used in the SCI experiment route."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vla_policy.base import AbstractVLA

Image = np.ndarray
Action = np.ndarray


def _missing_dependency_error(name: str, install_hint: str) -> RuntimeError:
    """Create a consistent dependency error."""
    return RuntimeError(f"{name} is not available in this environment. {install_hint}")


@dataclass
class AdapterLoadStatus:
    """Load status for a real model adapter."""

    loaded: bool
    backend: str
    detail: str


class OpenVLAOFTAdapter(AbstractVLA):
    """Adapter boundary for OpenVLA-OFT/OpenVLA policy inference.

    The real OpenVLA package and checkpoints are intentionally loaded lazily so
    the research codebase remains importable on machines without robotics deps.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        load_on_init: bool = True,
        action_dim: int = 7,
        dtype: str = "bf16",
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.action_dim = action_dim
        self.dtype = dtype
        self.model: Any | None = None
        self.processor: Any | None = None
        if load_on_init:
            self.load()

    def load(self) -> AdapterLoadStatus:
        """Load OpenVLA/OFT dependencies and checkpoint handles."""
        if not Path(self.model_path).exists():
            raise RuntimeError(f"OpenVLA model path does not exist: {self.model_path}")
        try:
            importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise _missing_dependency_error(
                "OpenVLA",
                "Install PyTorch, transformers, and the OpenVLA/OpenVLA-OFT repository dependencies.",
            ) from exc
        self.processor = getattr(transformers, "AutoProcessor", None)
        self.model = getattr(transformers, "AutoModelForVision2Seq", None)
        if self.processor is None or self.model is None:
            raise RuntimeError("OpenVLA requires transformers AutoProcessor and AutoModelForVision2Seq APIs.")
        return AdapterLoadStatus(loaded=True, backend="openvla_oft", detail=self.model_path)

    def predict_action(self, obs: Image, instruction: str) -> Action:
        """Run policy inference for one observation-instruction pair."""
        if self.model is None or self.processor is None:
            raise RuntimeError("OpenVLAOFTAdapter is not loaded. Call load() after installing dependencies.")
        raise NotImplementedError(
            "Wire the OpenVLA-OFT forward pass here after installing the official repository and checkpoint."
        )

    def build_finetune_command(self, config_path: str, output_dir: str) -> str:
        """Return a reproducible command draft for OpenVLA-OFT fine-tuning."""
        return (
            "torchrun --nproc_per_node=3 -m openvla.train "
            f"--config {config_path} --model_path {self.model_path} --output_dir {output_dir} "
            f"--device_map auto --dtype {self.dtype} --use_lora true --gradient_checkpointing true"
        )


class OpenPIAdapter(AbstractVLA):
    """Adapter boundary for Physical Intelligence OpenPI/π0 policies."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        load_on_init: bool = True,
        action_dim: int = 7,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.action_dim = action_dim
        self.policy: Any | None = None
        if load_on_init:
            self.load()

    def load(self) -> AdapterLoadStatus:
        """Load OpenPI dependencies and policy checkpoint."""
        try:
            openpi = importlib.import_module("openpi")
        except ImportError as exc:
            raise _missing_dependency_error(
                "OpenPI",
                "Install the Physical-Intelligence openpi repository and configure a π0 checkpoint.",
            ) from exc
        self.policy = openpi
        return AdapterLoadStatus(loaded=True, backend="openpi_pi0", detail=self.model_path)

    def predict_action(self, obs: Image, instruction: str) -> Action:
        """Run π0/OpenPI policy inference."""
        if self.policy is None:
            raise RuntimeError("OpenPIAdapter is not loaded. Call load() after installing OpenPI.")
        raise NotImplementedError("Wire the OpenPI policy inference API here after installing the official repository.")

    def build_finetune_command(self, config_path: str, output_dir: str) -> str:
        """Return a reproducible command draft for OpenPI fine-tuning."""
        return (
            "torchrun --nproc_per_node=3 -m openpi.training.train "
            f"--config {config_path} --checkpoint {self.model_path} --output_dir {output_dir} "
            "--precision bf16 --gradient_checkpointing true"
        )
