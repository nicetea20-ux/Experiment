"""Small, testable DYN-4B report metadata helpers."""

from __future__ import annotations

from typing import Any


def training_label(summary: dict[str, Any]) -> str:
    """Format training steps and seed, accepting both current and legacy summaries."""
    training = summary.get("training")
    if not isinstance(training, dict):
        raise ValueError("DYN-4B summary is missing its training object.")

    steps = training.get("steps")
    seed = training.get("seed", summary.get("seed"))
    if steps is None or seed is None:
        raise ValueError("DYN-4B summary is missing training steps or seed.")
    return f"{steps} steps, seed {seed}"
