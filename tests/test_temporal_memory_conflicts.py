import importlib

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
