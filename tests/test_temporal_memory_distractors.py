import importlib

import pytest

torch = pytest.importorskip("torch")
training = importlib.import_module("worker.train_temporal_memory_distractors")


def _make_batch(placement="random", seed=19):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return training.make_episode_batch(
        batch_size=32,
        num_symbols=8,
        relevant_pairs=6,
        total_pairs=8,
        generator=generator,
        device=torch.device("cpu"),
        placement=placement,
    )


def test_distractor_batch_has_unique_bindings_and_correct_goal_target():
    observations, goal_drive, targets, eligible_keys = _make_batch()
    keys = torch.stack([row[:, :8].argmax(dim=-1) for row in observations], dim=1)
    values = torch.stack([row[:, 8:16].argmax(dim=-1) for row in observations], dim=1)

    assert all(torch.unique(row).numel() == 8 for row in keys)
    assert all(torch.unique(row).numel() == 8 for row in values)
    assert torch.equal(goal_drive.sum(dim=-1), torch.ones(32))
    assert torch.isin(goal_drive.argmax(dim=-1), eligible_keys).all()

    selected_index = (keys == goal_drive.argmax(dim=-1, keepdim=True)).long().argmax(dim=1)
    selected_values = values[torch.arange(32), selected_index]
    assert torch.equal(selected_values, targets)
    assert all(torch.equal(row[:, -1], torch.zeros(32)) for row in observations)


def test_distractor_first_and_last_placement_are_exact():
    first = _make_batch("distractors_first")
    last = _make_batch("distractors_last")

    for observations, _, _, eligible in (first, last):
        keys = torch.stack([row[:, :8].argmax(dim=-1) for row in observations], dim=1)
        relevant_mask = (keys.unsqueeze(-1) == eligible.unsqueeze(1)).any(dim=-1)
        assert relevant_mask.shape == (32, 8)

    first_keys = torch.stack([row[:, :8].argmax(dim=-1) for row in first[0]], dim=1)
    first_mask = (first_keys.unsqueeze(-1) == first[3].unsqueeze(1)).any(dim=-1)
    assert not first_mask[:, :2].any()
    assert first_mask[:, 2:].all()

    last_keys = torch.stack([row[:, :8].argmax(dim=-1) for row in last[0]], dim=1)
    last_mask = (last_keys.unsqueeze(-1) == last[3].unsqueeze(1)).any(dim=-1)
    assert last_mask[:, :6].all()
    assert not last_mask[:, 6:].any()


def test_training_harness_runs_cpu_smoke():
    result = training.train(
        steps=2,
        batch_size=4,
        num_symbols=8,
        relevant_pairs=6,
        total_pairs=8,
        max_delay_steps=1,
        seed=11,
        device_name="cpu",
        placement="random",
        evaluation_batches=1,
    )
    assert result["experiment"] == "DYN-3 distractor and recency retrieval"
    assert result["device"] == "cpu"
    assert result["distractor_pairs"] == 2
    assert result["uniform_reference_accuracy"] == 0.125
    assert "delay_1" in result["evaluation"]


def test_invalid_placement_and_pair_counts_are_rejected():
    with pytest.raises(ValueError, match="placement"):
        _make_batch("unknown")
    generator = torch.Generator(device="cpu").manual_seed(1)
    with pytest.raises(ValueError, match="relevant_pairs"):
        training.make_episode_batch(
            4, 8, 9, 8, generator=generator, device=torch.device("cpu")
        )
