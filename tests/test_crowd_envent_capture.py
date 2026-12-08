from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from worker.capture_crowd_envent import load_prepared_records
from worker.crowd_envent_dataset import APPRAISAL_FIELDS, PRIMARY_TARGETS


def _dataset_dir(path: Path) -> list[dict[str, object]]:
    path.mkdir()
    records = []
    for index in range(2):
        text = f"A person described event number {index}."
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ratings = {field: 3 + index for field in APPRAISAL_FIELDS}
        records.append({
            "record_id": str(index + 1),
            "source_text_sha256": text_hash,
            "hidden_emo_text": text,
            "emotion": "joy",
            "component_id": f"component-{index}",
            "fold_id": index,
            "targets": {field: ratings[field] for field in PRIMARY_TARGETS},
            "ratings": ratings,
        })

    fields = [
        "record_id", "source_text_sha256", "hidden_emo_text", "emotion",
        "component_id", "fold_id", *APPRAISAL_FIELDS,
    ]
    with (path / "prepared_records.tsv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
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
    manifest = [{key: value for key, value in record.items() if key != "ratings"} for record in records]
    (path / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return manifest


def test_preflight_validates_and_preserves_record_order(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    manifest = _dataset_dir(dataset_dir)
    records, hashes = load_prepared_records(dataset_dir)

    assert [row["record_id"] for row in records] == ["1", "2"]
    assert [row["fold_id"] for row in records] == [0, 1]
    assert records[0]["targets"]["pleasantness"] == 3
    assert len(hashes["prepared_records_sha256"]) == 64
    assert len(hashes["dataset_manifest_sha256"]) == 64
    assert manifest[0]["record_id"] == records[0]["record_id"]


def test_preflight_rejects_manifest_order_mismatch(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    manifest = _dataset_dir(dataset_dir)
    manifest.reverse()
    (dataset_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match prepared records"):
        load_prepared_records(dataset_dir)


def test_preflight_rejects_modified_source_text_hash(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    _dataset_dir(dataset_dir)
    records_path = dataset_dir / "prepared_records.tsv"
    with records_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
        fields = list(rows[0])
    rows[0]["hidden_emo_text"] += " edited"
    with records_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="text SHA-256 mismatch"):
        load_prepared_records(dataset_dir)
