from pathlib import Path


def test_model_validation_worker_is_available():
    root = Path(__file__).resolve().parents[1]
    assert (root / "worker" / "validate_model.py").is_file()


def test_activation_capture_worker_is_available():
    root = Path(__file__).resolve().parents[1]
    assert (root / "worker" / "capture_activations.py").is_file()
