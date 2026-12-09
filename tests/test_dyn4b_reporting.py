from __future__ import annotations

import pytest

from worker.dyn4b_reporting import training_label


def test_training_label_reads_seed_from_current_training_metadata() -> None:
    summary = {"seed": 17, "training": {"seed": 17, "steps": 300}}
    assert training_label(summary) == "300 steps, seed 17"


def test_training_label_supports_existing_pilot_summary_shape() -> None:
    summary = {"seed": 17, "training": {"steps": 300}}
    assert training_label(summary) == "300 steps, seed 17"


def test_training_label_fails_clearly_when_required_metadata_is_absent() -> None:
    with pytest.raises(ValueError, match="training steps or seed"):
        training_label({"training": {"steps": 300}})
