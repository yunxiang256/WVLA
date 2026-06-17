"""Fidelity metrics for generated dream data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np

from dream_data_generation.dream_evaluator import DreamTriplet
from dream_data_generation.targeted_augmentation import decode_position_from_image, encode_position_as_image
from world_model.base import AbstractEnv

Image = np.ndarray
Action = np.ndarray


@dataclass
class FidelityScores:
    """Aggregate fidelity scores for one dream sample."""

    sample_id: str
    visual_score: float
    dynamics_error: float
    replay_success: bool
    category: str


class FramePairDataset(Protocol):
    """Protocol for datasets providing inverse-dynamics training pairs."""

    def __iter__(self) -> Iterable[tuple[Image, Image, Action]]:
        """Yield ``(obs_t, obs_t+1, action)`` tuples."""


def compute_psnr(generated: Image, reference: Image, max_value: float = 1.0) -> float:
    """Compute peak signal-to-noise ratio between generated and reference frames."""
    gen = np.asarray(generated, dtype=np.float32)
    ref = np.asarray(reference, dtype=np.float32)
    mse = float(np.mean((gen - ref) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(20.0 * np.log10(max_value / np.sqrt(mse)))


def compute_ssim_fallback(generated: Image, reference: Image) -> float:
    """Compute a lightweight global SSIM approximation without external deps."""
    gen = np.asarray(generated, dtype=np.float32).ravel()
    ref = np.asarray(reference, dtype=np.float32).ravel()
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = float(np.mean(gen))
    mu_y = float(np.mean(ref))
    sigma_x = float(np.var(gen))
    sigma_y = float(np.var(ref))
    sigma_xy = float(np.mean((gen - mu_x) * (ref - mu_y)))
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    return float(numerator / max(denominator, 1e-12))


def visual_realism_scores(generated_frames: list[Image], reference_frames: list[Image]) -> dict[str, float]:
    """Compute visual similarity scores against reference frames."""
    count = min(len(generated_frames), len(reference_frames))
    if count == 0:
        return {"psnr": 0.0, "ssim": 0.0}
    psnr_values = [compute_psnr(generated_frames[idx], reference_frames[idx]) for idx in range(count)]
    ssim_values = [compute_ssim_fallback(generated_frames[idx], reference_frames[idx]) for idx in range(count)]
    return {"psnr": float(np.mean(psnr_values)), "ssim": float(np.mean(ssim_values))}


class SimpleInverseDynamicsModel:
    """Tiny ridge-regression inverse dynamics model based on decoded positions."""

    def __init__(self, ridge: float = 1e-3) -> None:
        self.ridge = ridge
        self.weights: np.ndarray | None = None

    def featurize(self, obs_t: Image, obs_tp1: Image) -> np.ndarray:
        """Convert two frames into inverse-dynamics features."""
        pos_t = decode_position_from_image(obs_t)
        pos_tp1 = decode_position_from_image(obs_tp1)
        delta = pos_tp1 - pos_t
        return np.concatenate([pos_t, pos_tp1, delta, np.ones(1, dtype=np.float32)]).astype(np.float32)

    def fit(self, pairs: Iterable[tuple[Image, Image, Action]]) -> "SimpleInverseDynamicsModel":
        """Fit ridge regression on real transition pairs."""
        features: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for obs_t, obs_tp1, action in pairs:
            features.append(self.featurize(obs_t, obs_tp1))
            targets.append(np.asarray(action, dtype=np.float32).ravel())
        if not features:
            raise ValueError("At least one transition pair is required to fit inverse dynamics.")
        x = np.vstack(features)
        y = np.vstack(targets)
        regularizer = self.ridge * np.eye(x.shape[1], dtype=np.float32)
        self.weights = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
        return self

    def predict(self, obs_t: Image, obs_tp1: Image) -> Action:
        """Predict the action that connects two observations."""
        if self.weights is None:
            raise RuntimeError("SimpleInverseDynamicsModel must be fitted before prediction.")
        return self.featurize(obs_t, obs_tp1) @ self.weights

    def mean_error(self, triplet: DreamTriplet) -> float:
        """Compute mean inverse-dynamics action error on a generated triplet."""
        if len(triplet.video_frames) < 2 or not triplet.actions:
            return 0.0
        count = min(len(triplet.actions), len(triplet.video_frames) - 1)
        errors = []
        for idx in range(count):
            predicted = self.predict(triplet.video_frames[idx], triplet.video_frames[idx + 1])
            target = np.asarray(triplet.actions[idx], dtype=np.float32).ravel()
            action_dim = min(len(predicted), len(target))
            errors.append(np.linalg.norm(predicted[:action_dim] - target[:action_dim]))
        return float(np.mean(errors)) if errors else 0.0


class RuleBasedTableEnv(AbstractEnv):
    """Simple replay environment based on encoded object position."""

    def __init__(
        self,
        target_radius: float = 0.35,
        table_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
        step_scale: float = 0.4,
        image_size: int = 32,
    ) -> None:
        self.target_radius = target_radius
        self.table_bounds = table_bounds
        self.step_scale = step_scale
        self.image_size = image_size
        self._position = np.zeros(2, dtype=np.float32)

    def reset(self, obs: Image) -> Image:
        """Reset to the position decoded from ``obs``."""
        self._position = decode_position_from_image(obs, self.table_bounds)
        return encode_position_as_image(self._position, image_size=self.image_size, bounds=self.table_bounds)

    def step(self, action: Action) -> tuple[Image, bool]:
        """Apply action and report success when close to table center."""
        self._position = self._position + np.asarray(action, dtype=np.float32)[:2] * self.step_scale
        obs = encode_position_as_image(self._position, image_size=self.image_size, bounds=self.table_bounds)
        success = bool(np.linalg.norm(self._position) <= self.target_radius)
        return obs, success


def replay_actions(env: AbstractEnv, initial_obs: Image, actions: list[Action]) -> bool:
    """Replay generated actions and return final task success."""
    env.reset(initial_obs)
    success = False
    for action in actions:
        _, success = env.step(action)
    return success


def make_inverse_dynamics_pairs_from_triplets(triplets: Iterable[DreamTriplet]) -> list[tuple[Image, Image, Action]]:
    """Construct transition pairs from triplets for training or calibration."""
    pairs: list[tuple[Image, Image, Action]] = []
    for triplet in triplets:
        count = min(len(triplet.actions), len(triplet.video_frames) - 1)
        for idx in range(count):
            pairs.append((triplet.video_frames[idx], triplet.video_frames[idx + 1], triplet.actions[idx]))
    return pairs


def categorize_fidelity(
    visual_score: float,
    dynamics_error: float,
    success: bool,
    high_visual_threshold: float = 30.0,
    suspicious_visual_threshold: float = 18.0,
    high_dynamics_threshold: float = 0.25,
    suspicious_dynamics_threshold: float = 1.0,
) -> str:
    """Categorize samples as high-fidelity, suspicious, or hallucination."""
    if success and visual_score >= high_visual_threshold and dynamics_error <= high_dynamics_threshold:
        return "high_fidelity"
    if visual_score >= suspicious_visual_threshold and dynamics_error <= suspicious_dynamics_threshold:
        return "suspicious"
    return "hallucination"


def evaluate_triplets(
    generated_triplets: list[DreamTriplet],
    reference_triplets: list[DreamTriplet],
    inverse_model: SimpleInverseDynamicsModel,
    env: AbstractEnv,
) -> list[FidelityScores]:
    """Compute fidelity scores for generated dream triplets."""
    scores: list[FidelityScores] = []
    for idx, triplet in enumerate(generated_triplets):
        reference = reference_triplets[min(idx, len(reference_triplets) - 1)] if reference_triplets else triplet
        visual = visual_realism_scores(triplet.video_frames, reference.video_frames)
        dynamics_error = inverse_model.mean_error(triplet)
        success = replay_actions(env, triplet.video_frames[0], triplet.actions) if triplet.video_frames else False
        category = categorize_fidelity(visual["psnr"], dynamics_error, success)
        scores.append(
            FidelityScores(
                sample_id=str(idx),
                visual_score=visual["psnr"],
                dynamics_error=dynamics_error,
                replay_success=success,
                category=category,
            )
        )
    return scores
