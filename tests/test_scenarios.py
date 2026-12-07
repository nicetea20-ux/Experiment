import json
from pathlib import Path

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
