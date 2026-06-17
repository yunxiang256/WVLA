"""OpenAI vision trajectory evaluator for dream samples."""

from __future__ import annotations

import asyncio
import base64
import io
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image as PILImage

from dream_data_generation.dream_evaluator import DreamTriplet, make_keyframe_grid

Image = np.ndarray


@dataclass
class TrajectoryJudgment:
    """Judgment returned by the vision-language evaluator."""

    completed: bool
    explanation: str
    simulated: bool
    score: float
    model: str


class OpenAIVisionTrajectoryEvaluator:
    """Evaluate whether a dream trajectory completed an instruction.

    The class intentionally keeps the OpenAI API call behind an explicit
    integration point so the research code still runs offline in simulation mode.
    """

    def __init__(
        self,
        model: str = "gpt-5.5",
        simulate: bool = True,
        seed: int = 11,
        request_timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.simulate = simulate
        self.request_timeout_s = request_timeout_s
        self._rng = random.Random(seed)

    def build_prompt(self, instruction: str, frames: list[Image]) -> str:
        """Build the evaluation prompt used for keyframe-based assessment."""
        grid = make_keyframe_grid(frames)
        return (
            "Given the instruction and the following keyframes of an episode, did the robot complete the task? "
            "Answer with yes or no and explain briefly.\n"
            f"Instruction: {instruction}\n"
            f"Keyframe grid shape: {tuple(grid.shape)}"
        )

    async def evaluate(self, triplet: DreamTriplet) -> TrajectoryJudgment:
        """Evaluate one trajectory asynchronously."""
        prompt = self.build_prompt(triplet.instruction, triplet.video_frames)
        if self.simulate:
            await asyncio.sleep(0.01)
            completed = self._rng.random() > 0.35
            score = 0.85 if completed else 0.15
            return TrajectoryJudgment(
                completed=completed,
                explanation=f"Simulated OpenAI vision judgment for prompt length {len(prompt)}.",
                simulated=True,
                score=score,
                model=self.model,
            )
        return await self._call_openai_api(prompt, triplet.video_frames)

    async def _call_openai_api(self, prompt: str, frames: list[Image]) -> TrajectoryJudgment:
        """Placeholder for the real OpenAI API call path."""
        _ = prompt
        _ = self._encode_frames(frames)
        await asyncio.sleep(0.01)
        raise NotImplementedError(
            "Connect the OpenAI Responses API here with vision input and a configured OPENAI_API_KEY."
        )

    def _encode_frames(self, frames: list[Image]) -> list[str]:
        """Encode frames as base64 PNG strings for multimodal transport."""
        encoded: list[str] = []
        for frame in frames:
            pil = PILImage.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8))
            buffer = io.BytesIO()
            pil.save(buffer, format="PNG")
            encoded.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        return encoded
