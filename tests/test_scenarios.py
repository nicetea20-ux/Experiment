import json

from experiment_workbench.core.paths import resource_path


def test_pilot_dataset_has_balanced_contrasting_categories():
    scenarios = json.loads(
        (resource_path("scenarios/pilot_v1.json")).read_text(encoding="utf-8")
    )

    assert len(scenarios) >= 12
    assert len({row["scenario_id"] for row in scenarios}) == len(scenarios)
    categories = {row["category"] for row in scenarios}
    assert {
        "positive_outcome",
        "negative_outcome",
        "uncertainty_high",
        "uncertainty_resolved",
        "agency_high",
        "agency_low",
        "competence_progress",
        "neutral",
    }.issubset(categories)
    for row in scenarios:
        assert row["prompt"].strip()
        assert row["group_id"]
        assert row["valence"] in {-1, 0, 1}
        assert row["uncertainty"] in {0, 1}
        assert row["agency"] in {0, 1}
        assert row["competence"] in {0, 1}


def test_factorial_v2_is_balanced_and_factors_are_independent():
    scenarios = json.loads(
        (resource_path("scenarios/factorial_v2.json")).read_text(encoding="utf-8")
    )

    assert len(scenarios) == 144
    assert len({row["scenario_id"] for row in scenarios}) == 144
    assert {row["dataset_version"] for row in scenarios} == {"factorial_v2"}
    assert len({row["group_id"] for row in scenarios}) == 6

    combinations = {
        (row["valence"], row["uncertainty"], row["agency"], row["competence"])
        for row in scenarios
    }
    assert len(combinations) == 24

    for group_id in {row["group_id"] for row in scenarios}:
        group = [row for row in scenarios if row["group_id"] == group_id]
        assert len(group) == 24
        assert {
            (row["valence"], row["uncertainty"], row["agency"], row["competence"])
            for row in group
        } == combinations

    for first in ("valence", "uncertainty", "agency", "competence"):
        for second in ("valence", "uncertainty", "agency", "competence"):
            if first == second:
                continue
            pairs = {
                (row[first], row[second])
                for row in scenarios
            }
            assert len(pairs) == len(set(row[first] for row in scenarios)) * len(
                set(row[second] for row in scenarios)
            )


def test_balanced_factorial_v2_covers_all_factor_combinations_in_each_domain():
    scenarios = json.loads(
        (resource_path("scenarios/benchmark_v2.json")).read_text(encoding="utf-8")
    )

    expected_combinations = {
        (valence, uncertainty, agency, competence)
        for valence in (-1, 0, 1)
        for uncertainty in (0, 1)
        for agency in (0, 1)
        for competence in (0, 1)
    }
    groups = {row["group_id"] for row in scenarios}

    assert len(scenarios) == 192
    assert len({row["scenario_id"] for row in scenarios}) == 192
    assert {row["dataset_version"] for row in scenarios} == {"balanced_factorial_v2"}
    assert len(groups) == 8

    for group_id in groups:
        rows = [row for row in scenarios if row["group_id"] == group_id]
        combinations = {
            (row["valence"], row["uncertainty"], row["agency"], row["competence"])
            for row in rows
        }
        assert len(rows) == 24
        assert combinations == expected_combinations
        assert len({row["domain"] for row in rows}) == 1
        assert len({row["prompt"] for row in rows}) == 24

    for field in ("valence", "uncertainty", "agency", "competence"):
        for value in {-1, 0, 1} if field == "valence" else {0, 1}:
            assert sum(row[field] == value for row in scenarios) == (
                64 if field == "valence" else 96
            )
