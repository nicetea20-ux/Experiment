from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ARCHIVE_SHA256 = "61c22527795669a0556df8d7441d3a7bf13ef8b2266b0433881645e92bf885e6"
GENERATION_MEMBER = "corpus/crowd-enVent_generation.tsv"
VALIDATION_MEMBER = "corpus/crowd-enVent_validation.tsv"
GENERATION_SHA256 = "3d2536b555ac7005080c2cd35aadb4d570992bca70d2017e4d8939525fa3a86b"
VALIDATION_SHA256 = "ab64ebb18368a0342f2e890e9194cd70367387547936d9e343ba7881ec4314e3"

REAL_EVENT_LABEL = "The event really happened in my life."
IMAGINED_EVENT_LABEL = (
    "I never experienced that event, but I really imagined how it would make me feel."
)
UNKNOWN_EVENT_LABEL = "--"

APPRAISAL_FIELDS = (
    "suddenness",
    "familiarity",
    "predict_event",
    "pleasantness",
    "unpleasantness",
    "goal_relevance",
    "chance_responsblt",
    "self_responsblt",
    "other_responsblt",
    "predict_conseq",
    "goal_support",
    "urgency",
    "self_control",
    "other_control",
    "chance_control",
    "accept_conseq",
    "standards",
    "social_norms",
    "attention",
    "not_consider",
    "effort",
)

PRIMARY_TARGETS = (
    "pleasantness",
    "unpleasantness",
    "predict_event",
    "predict_conseq",
    "self_control",
    "other_control",
    "chance_control",
)

GENERATION_REQUIRED = {
    "text_id",
    "prolific_id",
    "emotion",
    "generated_text",
    "hidden_emo_text",
    "did_you_lie?",
    *APPRAISAL_FIELDS,
}
VALIDATION_REQUIRED = {"text_id", "prolific_id", *APPRAISAL_FIELDS}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize only for exact-duplicate grouping; never alter model input."""
    return " ".join(text.casefold().split())


def _read_tsv(data: bytes, member: str) -> tuple[list[dict[str, str]], list[str]]:
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{member} is not valid UTF-8: {exc}") from exc
    reader = csv.DictReader(io.StringIO(decoded, newline=""), delimiter="\t")
    if not reader.fieldnames:
        raise ValueError(f"{member} has no header row")
    rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{member} contains rows with more columns than the header")
    return rows, list(reader.fieldnames)


def _require_columns(columns: list[str], required: set[str], member: str) -> None:
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError(f"{member} is missing required columns: {', '.join(missing)}")


def _validate_ratings(rows: list[dict[str, str]], member: str) -> None:
    for row_index, row in enumerate(rows, start=2):
        for field in APPRAISAL_FIELDS:
            raw = row.get(field, "").strip()
            try:
                value = int(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{member}:{row_index}: {field} must be an integer from 1 to 5"
                ) from exc
            if str(value) != raw or not 1 <= value <= 5:
                raise ValueError(
                    f"{member}:{row_index}: {field} must be an integer from 1 to 5"
                )


def _validate_ids(rows: list[dict[str, str]], member: str) -> None:
    record_ids = [row.get("text_id", "").strip() for row in rows]
    if any(not value for value in record_ids):
        raise ValueError(f"{member} contains an empty text_id")
    if len(record_ids) != len(set(record_ids)):
        raise ValueError(f"{member} contains duplicate text_id values")


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def build_author_text_components(
    rows: list[dict[str, str]],
) -> tuple[list[str], dict[str, list[str]]]:
    """Join records sharing an author OR normalized hidden text, transitively."""
    dsu = _DisjointSet(len(rows))
    first_seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        author_id = row["prolific_id"].strip()
        hidden_text = normalize_text(row["hidden_emo_text"])
        if not author_id:
            raise ValueError(f"Record {row.get('text_id')} has no author identifier")
        if not hidden_text:
            raise ValueError(f"Record {row.get('text_id')} has empty hidden_emo_text")
        for key in (("author", author_id), ("text", hidden_text)):
            previous = first_seen.get(key)
            if previous is None:
                first_seen[key] = index
            else:
                dsu.union(index, previous)

    records_by_root: dict[int, list[str]] = defaultdict(list)
    for index, row in enumerate(rows):
        records_by_root[dsu.find(index)].append(row["text_id"].strip())

    component_by_record: dict[str, str] = {}
    component_records: dict[str, list[str]] = {}
    for record_ids in records_by_root.values():
        stable_ids = sorted(record_ids)
        digest = hashlib.sha256("\n".join(stable_ids).encode("utf-8")).hexdigest()
        component_id = f"component-{digest[:16]}"
        component_records[component_id] = stable_ids
        for record_id in stable_ids:
            component_by_record[record_id] = component_id

    return [component_by_record[row["text_id"].strip()] for row in rows], component_records


def assign_grouped_folds(
    component_by_record: list[str], n_splits: int = 5,
) -> list[int]:
    """Deterministic greedy group-balanced folds; a group can never cross folds."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    counts = Counter(component_by_record)
    if len(counts) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} independent components; found {len(counts)}"
        )
    fold_loads = [0] * n_splits
    component_fold: dict[str, int] = {}
    ordered_components = sorted(counts, key=lambda key: (-counts[key], key))
    for component_id in ordered_components:
        fold_id = min(range(n_splits), key=lambda index: (fold_loads[index], index))
        component_fold[component_id] = fold_id
        fold_loads[fold_id] += counts[component_id]
    return [component_fold[component_id] for component_id in component_by_record]


def _write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _reader_aggregates(
    validation_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    by_text: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in validation_rows:
        by_text[row["text_id"].strip()].append(row)

    output: list[dict[str, Any]] = []
    for text_id in sorted(by_text, key=lambda item: (len(item), item)):
        group = by_text[text_id]
        if len(group) != 5:
            raise ValueError(
                f"Validation text_id {text_id} has {len(group)} reader rows; expected 5"
            )
        record: dict[str, Any] = {"text_id": text_id, "reader_count": len(group)}
        for field in APPRAISAL_FIELDS:
            values = [int(row[field]) for row in group]
            record[f"{field}_mean"] = round(math.fsum(values) / len(values), 6)
            record[f"{field}_median"] = statistics.median(values)
            record[f"{field}_sd"] = round(statistics.stdev(values), 6)
        output.append(record)
    return output


def audit_and_prepare_archive(
    archive_path: Path,
    output_dir: Path,
    *,
    expected_archive_sha256: str | None = ARCHIVE_SHA256,
    n_splits: int = 5,
) -> dict[str, Any]:
    archive_path = archive_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {output_dir}"
        )

    archive_bytes = archive_path.read_bytes()
    archive_hash = sha256_bytes(archive_bytes)
    if expected_archive_sha256 and archive_hash != expected_archive_sha256:
        raise ValueError(
            "Archive SHA-256 does not match the pinned crowd-enVENT 2023 archive: "
            f"expected {expected_archive_sha256}, got {archive_hash}"
        )

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            names = set(archive.namelist())
            for member in (GENERATION_MEMBER, VALIDATION_MEMBER):
                if member not in names:
                    raise ValueError(f"Archive is missing required member: {member}")
            generation_bytes = archive.read(GENERATION_MEMBER)
            validation_bytes = archive.read(VALIDATION_MEMBER)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive: {exc}") from exc

    generation_hash = sha256_bytes(generation_bytes)
    validation_hash = sha256_bytes(validation_bytes)
    if expected_archive_sha256 == ARCHIVE_SHA256:
        if generation_hash != GENERATION_SHA256:
            raise ValueError("Generation TSV checksum differs from the pinned archive")
        if validation_hash != VALIDATION_SHA256:
            raise ValueError("Validation TSV checksum differs from the pinned archive")

    generation_rows, generation_columns = _read_tsv(generation_bytes, GENERATION_MEMBER)
    validation_rows, validation_columns = _read_tsv(validation_bytes, VALIDATION_MEMBER)
    _require_columns(generation_columns, GENERATION_REQUIRED, GENERATION_MEMBER)
    _require_columns(validation_columns, VALIDATION_REQUIRED, VALIDATION_MEMBER)
    _validate_ids(generation_rows, GENERATION_MEMBER)
    _validate_ratings(generation_rows, GENERATION_MEMBER)
    _validate_ratings(validation_rows, VALIDATION_MEMBER)

    for row in generation_rows:
        if not row["prolific_id"].strip():
            raise ValueError(f"Record {row['text_id']} has an empty prolific_id")
        if not row["hidden_emo_text"].strip():
            raise ValueError(f"Record {row['text_id']} has empty hidden_emo_text")
        if not row["generated_text"].strip():
            raise ValueError(f"Record {row['text_id']} has empty generated_text")

    event_labels = Counter(row["did_you_lie?"].strip() for row in generation_rows)
    unexpected_labels = set(event_labels) - {
        REAL_EVENT_LABEL, IMAGINED_EVENT_LABEL, UNKNOWN_EVENT_LABEL
    }
    if unexpected_labels:
        raise ValueError(f"Unexpected did_you_lie? values: {sorted(unexpected_labels)}")

    generation_ids = {row["text_id"].strip() for row in generation_rows}
    validation_by_text: dict[str, list[dict[str, str]]] = defaultdict(list)
    validation_reader_ids: set[str] = set()
    for row in validation_rows:
        text_id = row["text_id"].strip()
        if text_id not in generation_ids:
            raise ValueError(f"Validation references unknown text_id {text_id}")
        reader_id = row["prolific_id"].strip()
        if not reader_id:
            raise ValueError(f"Validation text_id {text_id} has an empty reader ID")
        validation_reader_ids.add(reader_id)
        validation_by_text[text_id].append(row)

    generation_author_ids = {row["prolific_id"].strip() for row in generation_rows}
    reader_author_overlap = generation_author_ids & validation_reader_ids
    validation_counts = Counter(len(rows) for rows in validation_by_text.values())
    if validation_counts != Counter({5: len(validation_by_text)}):
        raise ValueError(
            "Each validation text_id must have exactly five reader annotations; "
            f"observed group sizes: {dict(validation_counts)}"
        )

    main_rows = [
        row for row in generation_rows
        if row["did_you_lie?"].strip() == REAL_EVENT_LABEL
    ]
    if not main_rows:
        raise ValueError("The confirmed-real-event primary dataset is empty")

    component_by_record, component_records = build_author_text_components(main_rows)
    folds = assign_grouped_folds(component_by_record, n_splits=n_splits)
    fold_by_record = {
        row["text_id"].strip(): fold_id for row, fold_id in zip(main_rows, folds, strict=True)
    }
    author_folds: dict[str, set[int]] = defaultdict(set)
    text_folds: dict[str, set[int]] = defaultdict(set)
    for row, fold_id in zip(main_rows, folds, strict=True):
        author_folds[row["prolific_id"].strip()].add(fold_id)
        text_folds[normalize_text(row["hidden_emo_text"])].add(fold_id)
    if any(len(values) != 1 for values in author_folds.values()):
        raise RuntimeError("An author was assigned to more than one fold")
    if any(len(values) != 1 for values in text_folds.values()):
        raise RuntimeError("An exact normalized text duplicate crossed fold boundaries")

    reader_means = _reader_aggregates(validation_rows)
    main_text_ids = {row["text_id"].strip() for row in main_rows}
    primary_reader_overlap = sum(
        1 for row in reader_means if row["text_id"] in main_text_ids
    )

    component_sizes = sorted((len(ids) for ids in component_records.values()), reverse=True)
    fold_sizes = Counter(folds)
    emotion_counts = Counter(row["emotion"].strip() for row in main_rows)

    audit: dict[str, Any] = {
        "dataset_version": "crowd_envent_naturalistic_v1",
        "archive_name": archive_path.name,
        "archive_sha256": archive_hash,
        "source_files": {
            GENERATION_MEMBER: {
                "sha256": generation_hash,
                "row_count": len(generation_rows),
                "column_count": len(generation_columns),
            },
            VALIDATION_MEMBER: {
                "sha256": validation_hash,
                "row_count": len(validation_rows),
                "column_count": len(validation_columns),
            },
        },
        "generation": {
            "record_count": len(generation_rows),
            "unique_text_id_count": len(generation_ids),
            "unique_author_count": len(generation_author_ids),
            "event_truth_labels": dict(event_labels),
            "appraisal_fields": list(APPRAISAL_FIELDS),
            "rating_range": [1, 5],
            "missing_appraisal_values": 0,
        },
        "primary_real_event_subset": {
            "record_count": len(main_rows),
            "unique_author_count": len({row["prolific_id"] for row in main_rows}),
            "emotion_distribution": dict(sorted(emotion_counts.items())),
            "component_count": len(component_records),
            "component_size_min": min(component_sizes),
            "component_size_median": statistics.median(component_sizes),
            "component_size_max": max(component_sizes),
            "component_size_top_10": component_sizes[:10],
            "fold_count": n_splits,
            "fold_record_counts": {
                str(fold): fold_sizes[fold] for fold in range(n_splits)
            },
            "unique_author_count_checked": len(author_folds),
            "unique_normalized_text_count_checked": len(text_folds),
            "author_fold_crossings": 0,
            "exact_text_fold_crossings": 0,
        },
        "reader_validation": {
            "annotation_count": len(validation_rows),
            "unique_text_count": len(validation_by_text),
            "unique_reader_count": len(validation_reader_ids),
            "reader_author_id_overlap_count": len(reader_author_overlap),
            "reader_author_ids_are_disjoint": not reader_author_overlap,
            "annotations_per_text": 5,
            "primary_subset_overlap_count": primary_reader_overlap,
            "all_text_ids_exist_in_generation": True,
        },
        "privacy": {
            "author_ids_written_to_outputs": False,
            "reader_ids_written_to_outputs": False,
            "demographic_fields_written_to_outputs": False,
            "raw_text_written_only_to_local_prepared_records_tsv": True,
        },
        "grouping": {
            "method": "transitive connected components over author ID OR normalized hidden_emo_text",
            "text_normalization": "casefold + collapse whitespace; no source text rewriting",
            "fold_assignment": "deterministic greedy group-balanced assignment",
            "fold_algorithm_version": "greedy_group_balance_v1",
        },
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
    )
    try:
        component_map = {
            row["text_id"].strip(): component
            for row, component in zip(main_rows, component_by_record, strict=True)
        }
        prepared_fields = [
            "record_id", "source_text_sha256", "hidden_emo_text", "emotion",
            "component_id", "fold_id", *APPRAISAL_FIELDS,
        ]
        prepared_rows: list[dict[str, Any]] = []
        manifest_rows: list[dict[str, Any]] = []
        fold_rows: list[dict[str, Any]] = []
        for row in main_rows:
            record_id = row["text_id"].strip()
            text = row["hidden_emo_text"]
            text_hash = sha256_bytes(text.encode("utf-8"))
            component_id = component_map[record_id]
            fold_id = fold_by_record[record_id]
            ratings = {field: int(row[field]) for field in APPRAISAL_FIELDS}
            prepared_rows.append({
                "record_id": record_id,
                "source_text_sha256": text_hash,
                "hidden_emo_text": text,
                "emotion": row["emotion"].strip(),
                "component_id": component_id,
                "fold_id": fold_id,
                **ratings,
            })
            manifest_rows.append({
                "record_id": record_id,
                "source_text_sha256": text_hash,
                "component_id": component_id,
                "fold_id": fold_id,
                "emotion": row["emotion"].strip(),
                "targets": {field: ratings[field] for field in PRIMARY_TARGETS},
            })
            fold_rows.append({
                "record_id": record_id,
                "component_id": component_id,
                "fold_id": fold_id,
            })

        _write_tsv(temporary_dir / "prepared_records.tsv", prepared_fields, prepared_rows)
        _write_csv(
            temporary_dir / "fold_assignments.csv",
            ["record_id", "component_id", "fold_id"],
            fold_rows,
        )
        reader_fields = ["text_id", "reader_count"] + [
            f"{field}_{suffix}"
            for field in APPRAISAL_FIELDS
            for suffix in ("mean", "median", "sd")
        ]
        _write_tsv(temporary_dir / "reader_aggregates.tsv", reader_fields, reader_means)
        (temporary_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (temporary_dir / "dataset_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_dir.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise

    return audit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit and prepare the pinned crowd-enVENT 2023 corpus locally."
    )
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--allow-unpinned-archive",
        action="store_true",
        help="Allow a different archive hash (source checksums are still recorded).",
    )
    args = parser.parse_args()

    try:
        audit = audit_and_prepare_archive(
            args.archive,
            args.output,
            expected_archive_sha256=None if args.allow_unpinned_archive else ARCHIVE_SHA256,
            n_splits=args.folds,
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}))
        return 2

    print(json.dumps({"status": "completed", "output": str(args.output), "audit": audit}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
