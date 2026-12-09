from __future__ import annotations

from worker.dyn4b_dataset import DATASET_VERSION, generate_dataset, generate_split


def test_dataset_splits_are_deterministic_and_balanced() -> None:
    first = generate_dataset()
    second = generate_dataset()
    assert first == second
    assert first["dataset_version"] == DATASET_VERSION
    for name in ("train", "dev", "held_out"):
        rows = first[name]
        assert len(rows) % 2 == 0
        assert sum(row["target_kind"] == "updated" for row in rows) == len(rows) // 2
        assert sum(row["target_kind"] == "unchanged" for row in rows) == len(rows) // 2


def test_history_is_not_repeated_in_the_query() -> None:
    rows = generate_split("held_out", 20, 123)
    for row in rows:
        assert len(row["history"]) == 3
        assert set(row["template_ids"]) == {
            "first_event", "second_event", "correction", "query"
        }
        assert all(event not in row["query"] for event in row["history"])


def test_updated_target_has_old_value_as_wrong_choice() -> None:
    for row in generate_split("train", 20, 456):
        assert row["options"][row["target_choice"]] == row["correct_value"]
        if row["target_kind"] == "updated":
            assert row["old_value_choice"] == 1 - row["target_choice"]
            assert row["options"][row["old_value_choice"]] != row["correct_value"]
        else:
            assert row["old_value_choice"] is None


def test_project_identifiers_do_not_overlap_between_splits() -> None:
    data = generate_dataset()
    projects = {
        name: {row["project"] for row in data[name]}
        for name in ("train", "dev", "held_out")
    }
    assert projects["train"].isdisjoint(projects["dev"])
    assert projects["train"].isdisjoint(projects["held_out"])
    assert projects["dev"].isdisjoint(projects["held_out"])
