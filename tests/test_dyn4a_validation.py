from worker.run_dyn4a_validation import (
    SEEDS,
    build_validation_summary,
    validate_seed_outputs,
)


def _evaluation(value: float = 1.0) -> dict:
    return {
        "delay_1": {
            "internal": {
                "overall_accuracy": value,
                "updated_key_accuracy": value,
                "updated_key_old_value_rate": 0.0,
                "unchanged_key_accuracy": value,
            }
        },
        "delay_4": {
            "internal": {
                "overall_accuracy": value,
                "updated_key_accuracy": value,
                "updated_key_old_value_rate": 0.0,
                "unchanged_key_accuracy": value,
            }
        },
    }


def _training(seed: int) -> dict:
    return {
        "seed": seed,
        "device": "cuda",
        "steps": 900,
        "batch_size": 64,
        "num_symbols": 4,
        "num_pairs": 2,
        "max_delay_steps": 4,
        "learning_rate": 0.001,
        "evaluation_batches": 16,
        "elapsed_seconds": 25.0,
        "evaluation": _evaluation(),
    }


def _replay(seed: int) -> dict:
    return {
        "seed": seed,
        "device": "cuda",
        "mode": "evaluation_only",
        "batch_size": 64,
        "evaluation_batches": 16,
        "evaluation": _evaluation(),
    }


def test_validate_seed_outputs_requires_exact_checkpoint_round_trip():
    result = validate_seed_outputs(17, _training(17), _replay(17))
    assert result["checkpoint_round_trip_exact"] is True
    assert result["seed"] == 17


def test_validate_seed_outputs_rejects_metric_mismatch():
    replay = _replay(17)
    replay["evaluation"] = _evaluation(0.9)
    try:
        validate_seed_outputs(17, _training(17), replay)
    except ValueError as exc:
        assert "не совпал точно" in str(exc)
    else:
        raise AssertionError("A mismatched checkpoint replay must be rejected.")


def test_validation_summary_never_passes_gate_automatically():
    summary = build_validation_summary(
        {"gpu": "NVIDIA GeForce RTX 4060"},
        [
            {
                "seed": seed,
                "checkpoint_round_trip_exact": True,
                "evaluation": _evaluation(),
            }
            for seed in SEEDS
        ],
    )
    assert summary["status"] == "completed_for_review"
    assert summary["all_checkpoint_round_trips_exact"] is True
    assert summary["gate_status"].startswith("OPEN")
