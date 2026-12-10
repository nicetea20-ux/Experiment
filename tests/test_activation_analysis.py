import numpy as np

from worker.analyze_activations import analyze_activations, _write_report


def _pilot_fixture():
    rng = np.random.default_rng(42)
    valence = np.asarray([-1, 1, -1, 1, 0, 0, -1, 1], dtype=np.int64)
    uncertainty = np.asarray([0, 1, 1, 0, 0, 1, 0, 1], dtype=np.int64)
    agency = np.asarray([1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int64)
    competence = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    manifest = []
    for index in range(8):
        manifest.append({
            "scenario_id": f"S-{index + 1:02d}",
            "group_id": f"G-{index // 2 + 1}",
            "valence": int(valence[index]),
            "uncertainty": int(uncertainty[index]),
            "agency": int(agency[index]),
            "competence": int(competence[index]),
        })
    activations = rng.normal(0.0, 0.1, size=(8, 4, 12)).astype(np.float16)
    for row in range(8):
        activations[row, :, 0] += valence[row]
        activations[row, :, 1] += uncertainty[row]
        activations[row, :, 2] += agency[row]
        activations[row, :, 3] += competence[row]
    return activations, manifest


def test_analysis_returns_grouped_metrics_for_each_layer_and_target():
    activations, manifest = _pilot_fixture()
    original = activations.copy()

    metrics, counterfactual_metrics, summary = analyze_activations(activations, manifest)

    assert len(metrics) == 4 * 4
    assert summary["scenario_count"] == 8
    assert summary["hidden_state_count"] == 4
    assert summary["group_count"] == 4
    assert set(summary["targets"]) == {
        "valence", "uncertainty", "agency", "competence"
    }
    assert all(0.0 <= row["balanced_accuracy"] <= 1.0 for row in metrics)
    assert all(0.0 <= row["macro_f1"] <= 1.0 for row in metrics)
    assert all(len(row["confusion_matrix"]) == row["class_count"] for row in metrics)
    assert all(len(row["fold_metrics"]) == 4 for row in metrics)
    assert all(0.0 <= row["fold_balanced_accuracy_ci95"][0] <=
               row["fold_balanced_accuracy_ci95"][1] <= 1.0 for row in metrics)
    assert np.array_equal(activations, original)


def test_analysis_report_writes_separate_files_without_touching_source(tmp_path):
    activations, manifest = _pilot_fixture()
    metrics, counterfactual_metrics, summary = analyze_activations(activations, manifest)
    source = tmp_path / "source-run"
    source.mkdir()
    output = tmp_path / "analysis-run"

    _write_report(output, source, metrics, summary, counterfactual_metrics)

    assert (output / "analysis_summary.json").is_file()
    assert (output / "layer_metrics.csv").is_file()
    assert (output / "report.md").is_file()
    assert (output / "counterfactual_metrics.csv").is_file()
    assert list(source.iterdir()) == []


def test_analysis_rejects_mismatched_manifest():
    activations, manifest = _pilot_fixture()

    try:
        analyze_activations(activations, manifest[:-1])
    except ValueError as exc:
        assert "manifest" in str(exc).lower()
    else:
        raise AssertionError("Mismatched activation/manifest lengths must be rejected.")


def test_analysis_reports_macro_f1_confusion_and_group_variability():
    activations, manifest = _pilot_fixture()
    metrics, counterfactual_metrics, summary = analyze_activations(activations, manifest)

    row = next(item for item in metrics if item["target"] == "valence")
    assert row["confusion_matrix_labels"] == ["-1", "0", "1"]
    assert len(row["confusion_matrix"]) == 3
    assert all(len(line) == 3 for line in row["confusion_matrix"])
    assert set(row["per_class_f1"]) == {"-1", "0", "1"}
    assert len(row["fold_metrics"]) == 4
    assert "macro_f1" in summary["targets"]["valence"]
