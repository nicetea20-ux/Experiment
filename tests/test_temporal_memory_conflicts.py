import importlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
training = importlib.import_module("worker.train_temporal_memory_conflicts")


def _make_batch(seed=19):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return training.make_episode_batch(
        batch_size=32,
        num_symbols=4,
        num_pairs=2,
        generator=generator,
        device=torch.device("cpu"),
    )


def test_conflicting_episode_has_unique_initial_bindings_and_one_valid_update():
    observations, goal, targets, old_values, updated_mask, updated_keys = _make_batch()
    assert len(observations) == 3
    keys = torch.stack([row[:, :4].argmax(dim=-1) for row in observations], dim=1)
    values = torch.stack([row[:, 4:8].argmax(dim=-1) for row in observations], dim=1)

    assert (keys[:, 0] != keys[:, 1]).all()
    assert (values[:, 0] != values[:, 1]).all()
    assert torch.equal(goal.sum(dim=-1), torch.ones(32))
    assert torch.equal(keys[:, 2], updated_keys)
    assert (keys[:, 2] == keys[:, 0]).logical_or(keys[:, 2] == keys[:, 1]).all()
    assert (values[:, 2] != values[:, 0]).logical_and(values[:, 2] != values[:, 1]).all()
    assert torch.equal(updated_mask, goal.argmax(dim=-1) == updated_keys)
    assert torch.equal(
        targets,
        torch.where(updated_mask, values[:, 2], old_values),
    )
    assert all(torch.equal(row[:, -1], torch.zeros(32)) for row in observations)


def test_training_harness_runs_cpu_smoke():
    result = training.train(
        steps=2,
        batch_size=32,
        num_symbols=4,
        num_pairs=2,
        max_delay_steps=1,
        seed=11,
        device_name="cpu",
        evaluation_batches=1,
    )
    assert result["experiment"] == "DYN-3 contradictory update and selective forgetting"
    assert result["device"] == "cpu"
    assert "delay_1" in result["evaluation"]
    assert "updated_key_accuracy" in result["evaluation"]["delay_1"]["internal"]
    assert "updated_key_old_value_rate" in result["evaluation"]["delay_1"]["internal"]
    assert "unchanged_key_accuracy" in result["evaluation"]["delay_1"]["internal"]
    assert "shuffled_state" in result["evaluation"]["delay_1"]
    assert "random_state" in result["evaluation"]["delay_1"]

    # The explicit stale baseline must fail revised-key retrieval while retaining
    # the old value for unchanged keys, which is exactly its intended behavior.
    stale = result["evaluation"]["delay_1"]["stale_old_value"]
    assert stale["updated_key_accuracy"] == 0.0
    assert stale["updated_key_old_value_rate"] == 1.0
    assert stale["unchanged_key_accuracy"] == 1.0


def test_invalid_task_configuration_is_rejected():
    generator = torch.Generator(device="cpu").manual_seed(1)
    with pytest.raises(ValueError, match="num_pairs"):
        training.make_episode_batch(
            4, 4, 4, generator=generator, device=torch.device("cpu")
        )



def test_checkpoint_round_trip_reproduces_evaluation_without_training(tmp_path):
    checkpoint_path = tmp_path / "dyn3_core.pt"
    trained = training.train(
        steps=2,
        batch_size=16,
        num_symbols=4,
        num_pairs=2,
        max_delay_steps=2,
        seed=23,
        device_name="cpu",
        evaluation_batches=2,
        checkpoint_output=checkpoint_path,
    )

    assert checkpoint_path.exists()
    assert trained["checkpoint_path"] == str(checkpoint_path)

    evaluated = training.evaluate_checkpoint(checkpoint_path)
    assert evaluated["mode"] == "evaluation_only"
    assert evaluated["seed"] == 23
    assert evaluated["evaluation"] == trained["evaluation"]

    core, readout, metadata = training.load_checkpoint(checkpoint_path)
    assert metadata["format_version"] == training.CHECKPOINT_FORMAT_VERSION
    assert metadata["training"]["steps"] == 2
    assert not core.training
    assert not readout.training


def test_checkpoint_rejects_unsupported_format_version(tmp_path):
    checkpoint_path = tmp_path / "valid.pt"
    invalid_path = tmp_path / "invalid_version.pt"
    training.train(
        steps=1,
        batch_size=8,
        num_symbols=4,
        num_pairs=2,
        max_delay_steps=1,
        seed=29,
        device_name="cpu",
        evaluation_batches=1,
        checkpoint_output=checkpoint_path,
    )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload["format_version"] = training.CHECKPOINT_FORMAT_VERSION + 1
    torch.save(payload, invalid_path)

    with pytest.raises(ValueError, match="Unsupported.*format_version"):
        training.load_checkpoint(invalid_path)



def test_runner_can_be_executed_by_file_path_outside_repository_root(tmp_path):
    runner_path = training.__file__
    result = subprocess.run(
        [sys.executable, runner_path, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "--checkpoint-output" in result.stdout
    assert "--checkpoint" in result.stdout
