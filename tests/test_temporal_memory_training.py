import importlib

import pytest

torch = pytest.importorskip("torch")
training = importlib.import_module("worker.train_temporal_memory")


def test_episode_batch_contains_unique_bindings_and_one_hot_goal():
    generator = torch.Generator(device="cpu").manual_seed(19)
    observations, goal_drive, targets = training.make_episode_batch(
        batch_size=12,
        num_symbols=4,
        pairs_per_episode=2,
        generator=generator,
        device=torch.device("cpu"),
    )

    assert len(observations) == 2
    assert goal_drive.shape == (12, 4)
    assert targets.shape == (12,)
    assert torch.equal(goal_drive.sum(dim=-1), torch.ones(12))
    assert all(tuple(row.shape) == (12, 9) for row in observations)
    assert torch.equal(observations[0][:, -1], torch.zeros(12))
    assert torch.equal(observations[1][:, -1], torch.zeros(12))

    keys = torch.stack([row[:, :4].argmax(dim=-1) for row in observations], dim=1)
    values = torch.stack([row[:, 4:8].argmax(dim=-1) for row in observations], dim=1)
    assert all(torch.unique(row).numel() == 2 for row in keys)
    assert all(torch.unique(row).numel() == 2 for row in values)
    assert torch.equal(
        values[
            torch.arange(12),
            (keys == goal_drive.argmax(dim=-1, keepdim=True)).long().argmax(dim=1),
        ],
        targets,
    )


def test_training_harness_runs_a_small_cpu_smoke():
    result = training.train(
        steps=2,
        batch_size=4,
        num_symbols=4,
        pairs_per_episode=2,
        max_delay_steps=1,
        seed=11,
        device_name="cpu",
    )
    assert result["experiment"] == "DYN-3 endogenous-goal associative recall"
    assert result["device"] == "cpu"
    assert result["chance_accuracy"] == 0.25
    assert "delay_1" in result["evaluation"]
    assert "internal_accuracy" in result["evaluation"]["delay_1"]


def test_invalid_training_configuration_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        training.train(steps=0)
    with pytest.raises(ValueError, match="pairs_per_episode"):
        training.train(steps=1, pairs_per_episode=99)
