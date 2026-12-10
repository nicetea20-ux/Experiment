from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import pytest

from worker.crowd_envent_dataset import (
    APPRAISAL_FIELDS,
    GENERATION_MEMBER,
    IMAGINED_EVENT_LABEL,
    REAL_EVENT_LABEL,
    VALIDATION_MEMBER,
    assign_grouped_folds,
    audit_and_prepare_archive,
    build_author_text_components,
    normalize_text,
)


def _row(record_id: str, author_id: str, text: str, *, truth: str = REAL_EVENT_LABEL) -> dict[str, str]:
    row = {
        "text_id": record_id,
        "prolific_id": author_id,
        "emotion": "joy",
        "generated_text": text,
        "hidden_emo_text": text,
        "did_you_lie?": truth,
    }
    row.update({field: "3" for field in APPRAISAL_FIELDS})
    return row


def _tsv(rows: list[dict[str, str]]) -> bytes:
    fields = list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _fixture_zip(path: Path) -> None:
    generation = [
        _row("1", "author-a", "A person won a prize."),
        _row("2", "author-a", "A person lost a key."),
        _row("3", "author-b", "A person won a prize."),
        _row("4", "author-c", "A person found a book.", truth=IMAGINED_EVENT_LABEL),
        _row("5", "author-d", "A person missed a train."),
    ]
    validation = []
    for reader_index in range(5):
        row = {field: "3" for field in APPRAISAL_FIELDS}
        row.update({"text_id": "1", "prolific_id": f"reader-{reader_index}"})
        validation.append(row)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(GENERATION_MEMBER, _tsv(generation))
        archive.writestr(VALIDATION_MEMBER, _tsv(validation))


def test_normalize_text_only_normalizes_whitespace_and_case() -> None:
    assert normalize_text("  Hello\n  WORLD  ") == "hello world"


def test_components_join_same_author_and_duplicate_text_transitively() -> None:
    rows = [
        _row("1", "author-a", "same text"),
        _row("2", "author-a", "different text"),
        _row("3", "author-b", "  SAME   TEXT "),
        _row("4", "author-c", "another text"),
    ]
    component_ids, members = build_author_text_components(rows)
    assert component_ids[0] == component_ids[1] == component_ids[2]
    assert component_ids[3] != component_ids[0]
    assert sorted(len(value) for value in members.values()) == [1, 3]


def test_grouped_folds_are_deterministic_and_never_split_components() -> None:
    components = ["a", "a", "b", "c", "c", "d", "e", "f", "g", "h"]
    first = assign_grouped_folds(components, n_splits=5)
    second = assign_grouped_folds(components, n_splits=5)
    assert first == second
    by_component: dict[str, set[int]] = {}
    for component, fold in zip(components, first, strict=True):
        by_component.setdefault(component, set()).add(fold)
    assert all(len(folds) == 1 for folds in by_component.values())


def test_importer_creates_private_local_outputs_without_author_ids(tmp_path: Path) -> None:
    archive = tmp_path / "fixture.zip"
    output = tmp_path / "prepared"
    _fixture_zip(archive)

    audit = audit_and_prepare_archive(
        archive,
        output,
        expected_archive_sha256=None,
        n_splits=2,
    )

    assert audit["primary_real_event_subset"]["record_count"] == 4
    assert audit["primary_real_event_subset"]["component_count"] == 2
    assert audit["reader_validation"]["unique_text_count"] == 1
    assert (output / "prepared_records.tsv").is_file()
    assert (output / "dataset_manifest.json").is_file()
    assert (output / "dataset_audit.json").is_file()
    assert (output / "fold_assignments.csv").is_file()
    assert (output / "reader_aggregates.tsv").is_file()

    prepared = (output / "prepared_records.tsv").read_text(encoding="utf-8-sig")
    assert "author-a" not in prepared
    assert "reader-0" not in prepared
    assert "prolific_id" not in prepared

    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 4
    assert all("source_text_sha256" in row for row in manifest)
    assert all("component_id" in row and "fold_id" in row for row in manifest)


def test_importer_refuses_to_overwrite_existing_output(tmp_path: Path) -> None:
    archive = tmp_path / "fixture.zip"
    output = tmp_path / "prepared"
    _fixture_zip(archive)
    output.mkdir()
    with pytest.raises(FileExistsError):
        audit_and_prepare_archive(archive, output, expected_archive_sha256=None, n_splits=2)
