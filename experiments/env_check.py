"""Environment checks for the SCI route."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DependencyStatus:
    """Availability status for one dependency."""

    name: str
    available: bool
    detail: str


def check_module(module_name: str) -> DependencyStatus:
    """Check whether a Python module is importable."""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return DependencyStatus(name=module_name, available=False, detail=f"{module_name} not installed")
    return DependencyStatus(name=module_name, available=True, detail=str(spec.origin or "namespace package"))


def check_command(command_name: str) -> DependencyStatus:
    """Check whether a command exists on PATH."""
    path = shutil.which(command_name)
    if path is None:
        return DependencyStatus(name=command_name, available=False, detail=f"{command_name} not found on PATH")
    return DependencyStatus(name=command_name, available=True, detail=path)


def summarize_environment(config_path: str | Path) -> dict[str, Any]:
    """Return a machine-readable environment summary."""
    modules = ["numpy", "yaml", "matplotlib", "torch", "transformers", "libero", "simpler", "openpi", "irasim"]
    commands = ["git", "python"]
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config_path": Path(config_path).as_posix(),
        "modules": [check_module(module).__dict__ for module in modules],
        "commands": [check_command(command).__dict__ for command in commands],
        "gpus": detect_gpus(),
    }


def detect_gpus() -> list[dict[str, str]]:
    """Detect NVIDIA GPUs via nvidia-smi when available."""
    if shutil.which("nvidia-smi") is None:
        return []
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    gpus: list[dict[str, str]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"index": parts[0], "name": parts[1], "memory_total": parts[2]})
    return gpus
