from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from worker import analyze_crowd_envent as analyzer
from worker.crowd_envent_dataset import (
    APPRAISAL_FIELDS,
    PRIMARY_TARGETS,
    assign_grouped_folds,
)


def _build_tiny_run(root: Path) -> tuple[Path, Path, Path]:
    dataset_dir = root / "dataset"
    run_dir = root / "run"
    output_dir = root / "analysis"
    dataset_dir.mkdir()
    run_dir.mkdir()

    count = 20
    component_ids = [f"component-{index:03d}" for index in range(count)]
    fold_ids = assign_grouped_folds(component_ids, n_splits=5)
    records: list[dict[str, object]] = []
    for index in range(count):
        text = f"A person completed event number {index} in the local test fixture."
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ratings = {
            field: ((index * (field_index + 1) + field_index) % 5) + 1
            for field_index, field in enumerate(APPRAISAL_FIELDS)
        }
        records.append({
            "record_id": f"record-{index:03d}",
            "source_text_sha256": text_hash,
            "hidden_emo_text": text,
            "emotion": "joy" if index % 2 else "sadness",
            "component_id": component_ids[index],
            "fold_id": fold_ids[index],
            "ratings": ratings,
        })

    prepared_fields = [
        "record_id", "source_text_sha256", "hidden_emo_text", "emotion",
        "component_id", "fold_id", *APPRAISAL_FIELDS,
    ]
    with (dataset_dir / "prepared_records.tsv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=prepared_fields, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow({
                "record_id": record["record_id"],
                "source_text_sha256": record["source_text_sha256"],
                "hidden_emo_text": record["hidden_emo_text"],
                "emotion": record["emotion"],
                "component_id": record["component_id"],
                "fold_id": record["fold_id"],
                **record["ratings"],
            })

    dataset_manifest = [{
        "record_id": record["record_id"],
        "source_text_sha256": record["source_text_sha256"],
        "component_id": record["component_id"],
        "fold_id": record["fold_id"],
        "emotion": record["emotion"],
        "targets": {
            target: record["ratings"][target] for target in PRIMARY_TARGETS
        },
    } for record in records]
    (dataset_dir / "dataset_manifest.json").write_text(
        json.dumps(dataset_manifest), encoding="utf-8"
    )
    (dataset_dir / "dataset_audit.json").write_text(
        json.dumps({
            "dataset_version": "crowd_envent_naturalistic_v1",
            "archive_sha256": "a" * 64,
            "source_files": {
                "corpus/crowd-enVent_generation.tsv": {"sha256": "b" * 64},
                "corpus/crowd-enVent_validation.tsv": {"sha256": "c" * 64},
            },
            "primary_real_event_subset": {"record_count": count},
        }),
        encoding="utf-8",
    )

    rng = np.random.default_rng(42)
    activations = rng.normal(size=(count, 3, 6)).astype(np.float16)
    record_ids = np.asarray([record["record_id"] for record in records], dtype="U16")
    source_hashes = np.asarray(
        [record["source_text_sha256"] for record in records], dtype="U64"
    )
    fold_array = np.asarray(fold_ids, dtype=np.int16)
    np.savez_compressed(
        run_dir / "activations.npz",
        hidden_states=activations,
        record_ids=record_ids,
        source_text_sha256=source_hashes,
        fold_ids=fold_array,
    )
    activation_manifest = [{
        "record_id": record["record_id"],
        "source_text_sha256": record["source_text_sha256"],
        "component_id": record["component_id"],
        "fold_id": record["fold_id"],
        "emotion": record["emotion"],
        "targets": record["ratings"],
        "token_count": 12,
    } for record in records]
    (run_dir / "activation_manifest.json").write_text(
        json.dumps(activation_manifest), encoding="utf-8"
    )
    return dataset_dir, run_dir, output_dir


def test_selects_target_specific_alpha_predictions() -> None:
    predictions = np.asarray([
        [[10.0, 100.0], [11.0, 101.0]],
        [[20.0, 200.0], [21.0, 201.0]],
    ])
    selected = analyzer._diagonal_alpha_predictions(predictions)
    np.testing.assert_array_equal(selected, np.asarray([[10.0, 200.0], [11.0, 201.0]]))


def test_cluster_bootstrap_is_reproducible_and_component_based() -> None:
    values = np.asarray([1.0, 1.0, 3.0, 3.0, 5.0])
    components = np.asarray(["a", "a", "b", "b", "c"])
    first = analyzer._cluster_ci(values, components, seed=7, iterations=100)
    second = analyzer._cluster_ci(values, components, seed=7, iterations=100)
    assert first == second
    assert first[0] <= first[1]


def test_end_to_end_analyzer_writes_oof_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(analyzer, "WORD_BUCKETS", 4)
    monkeypatch.setattr(analyzer, "CHAR_BUCKETS", 4)
    monkeypatch.setattr(analyzer, "HASH_DIM", 8)
    monkeypatch.setattr(analyzer, "BOOTSTRAP_ITERATIONS", 20)
    dataset_dir, run_dir, output_dir = _build_tiny_run(tmp_path)

    summary = analyzer.analyze_run(
        run_dir, dataset_dir, output_dir, inner_folds=3, hash_dim=8
    )

    assert summary["record_count"] == 20
    assert summary["outer_fold_count"] == 5
    assert summary["primary_targets"] == list(PRIMARY_TARGETS)
    assert summary["primary_layer_index"] == 2
    for filename in (
        "analysis_summary.json", "target_metrics.csv", "oof_predictions.csv", "report.md"
    ):
        assert (output_dir / filename).is_file()

    with (output_dir / "oof_predictions.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == 20 * len(PRIMARY_TARGETS)
    assert all(row["hidden_state_last_layer"] for row in predictions)

    summary_file = json.loads(
        (output_dir / "analysis_summary.json").read_text(encoding="utf-8")
    )
    assert set(summary_file["metrics"]) == set(PRIMARY_TARGETS)
    with pytest.raises(FileExistsError):
        analyzer.analyze_run(run_dir, dataset_dir, output_dir, inner_folds=3, hash_dim=8)
