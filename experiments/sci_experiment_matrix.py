"""SCI experiment matrix for dream-trained VLA research."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ExperimentRun:
    """One experiment configuration for the SCI study."""

    name: str
    description: str
    vla_backend: str
    world_model_backend: str
    env_backend: str
    dream_policy: str
    filters: tuple[str, ...] = ()
    seeds: tuple[int, ...] = (0, 1, 2)


@dataclass
class ExperimentMatrix:
    """Collection of SCI experiments."""

    runs: list[ExperimentRun] = field(default_factory=list)

    def names(self) -> list[str]:
        """Return the experiment names in order."""
        return [run.name for run in self.runs]

    def find(self, name: str) -> ExperimentRun:
        """Return one run by name."""
        for run in self.runs:
            if run.name == name:
                return run
        raise KeyError(name)

    def to_markdown(self) -> str:
        """Render the experiment matrix as a markdown table."""
        header = "| name | vla | world model | env | dream policy | filters | seeds |"
        separator = "|---|---|---|---|---|---|---|"
        rows = [
            "| {name} | {vla} | {wm} | {env} | {dream} | {filters} | {seeds} |".format(
                name=run.name,
                vla=run.vla_backend,
                wm=run.world_model_backend,
                env=run.env_backend,
                dream=run.dream_policy,
                filters=", ".join(run.filters) if run.filters else "-",
                seeds=", ".join(str(seed) for seed in run.seeds),
            )
            for run in self.runs
        ]
        return "\n".join([header, separator, *rows])

    def write_markdown(self, output_path: str | Path) -> None:
        """Write the matrix as markdown."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown(), encoding="utf-8")


def build_default_matrix() -> ExperimentMatrix:
    """Build the default SCI experiment matrix."""
    return ExperimentMatrix(
        runs=[
            ExperimentRun(
                name="openvla_oft_real_only",
                description="Real-data-only OpenVLA-OFT baseline.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="none",
                env_backend="LIBERO",
                dream_policy="none",
                filters=(),
            ),
            ExperimentRun(
                name="openvla_oft_random_dreams",
                description="Real data plus random dream augmentation.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="lightweight_latent_world_model",
                env_backend="LIBERO",
                dream_policy="random",
                filters=("rule",),
            ),
            ExperimentRun(
                name="openvla_oft_targeted_failure_recovery",
                description="Targeted failure and recovery dreams without filtering.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="lightweight_latent_world_model",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=(),
            ),
            ExperimentRun(
                name="openvla_oft_targeted_failure_recovery_filtered",
                description="Targeted failure-recovery dreams with full filtering.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="lightweight_latent_world_model",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=("rule", "inverse_dynamics", "vision_language"),
            ),
            ExperimentRun(
                name="openvla_oft_no_vlm_filter",
                description="Ablation removing the vision-language evaluator.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="lightweight_latent_world_model",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=("rule", "inverse_dynamics"),
            ),
            ExperimentRun(
                name="openvla_oft_no_dynamics_filter",
                description="Ablation removing inverse dynamics filtering.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="lightweight_latent_world_model",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=("rule", "vision_language"),
            ),
            ExperimentRun(
                name="openpi_real_only",
                description="π0/OpenPI baseline on the same task splits.",
                vla_backend="OpenPI",
                world_model_backend="none",
                env_backend="LIBERO",
                dream_policy="none",
                filters=(),
            ),
            ExperimentRun(
                name="irasim_world_model_ablation",
                description="Swap the latent world model for IRASim.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="IRASim",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=("rule", "inverse_dynamics", "vision_language"),
            ),
            ExperimentRun(
                name="cosmos_predict_ablation",
                description="Swap the latent world model for Cosmos Predict2.5.",
                vla_backend="OpenVLA-OFT",
                world_model_backend="Cosmos-Predict2.5",
                env_backend="LIBERO",
                dream_policy="targeted_failure_recovery",
                filters=("rule", "inverse_dynamics", "vision_language"),
            ),
        ]
    )
