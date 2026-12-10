from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .crowd_envent_dataset import APPRAISAL_FIELDS, PRIMARY_TARGETS
else:
    from crowd_envent_dataset import APPRAISAL_FIELDS, PRIMARY_TARGETS


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def load_prepared_records(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load prepared records and prove row-level identity against the manifest."""
    records_path = dataset_dir / "prepared_records.tsv"
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not records_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            "Dataset directory must contain prepared_records.tsv and dataset_manifest.json"
        )

    records: list[dict[str, Any]] = []
    with records_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {
            "record_id", "source_text_sha256", "hidden_emo_text", "emotion",
            "component_id", "fold_id", *APPRAISAL_FIELDS,
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"prepared_records.tsv is missing columns: {', '.join(missing)}")
        for row_index, row in enumerate(reader, start=2):
            record_id = row["record_id"].strip()
            text = row["hidden_emo_text"]
            if not record_id or not text.strip():
                raise ValueError(f"prepared_records.tsv:{row_index}: empty record_id or text")
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text_hash != row["source_text_sha256"]:
                raise ValueError(f"prepared_records.tsv:{row_index}: text SHA-256 mismatch")
            try:
                fold_id = int(row["fold_id"])
                ratings = {field: int(row[field]) for field in APPRAISAL_FIELDS}
            except ValueError as exc:
                raise ValueError(f"prepared_records.tsv:{row_index}: invalid fold or rating") from exc
            if any(not 1 <= value <= 5 for value in ratings.values()):
                raise ValueError(f"prepared_records.tsv:{row_index}: appraisal rating outside 1..5")
            records.append({
                "record_id": record_id,
                "source_text_sha256": text_hash,
                "hidden_emo_text": text,
                "emotion": row["emotion"].strip(),
                "component_id": row["component_id"].strip(),
                "fold_id": fold_id,
                "targets": ratings,
            })

    if not records:
        raise ValueError("prepared_records.tsv contains no records")
    record_ids = [record["record_id"] for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise ValueError("prepared_records.tsv contains duplicate record_id values")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset_manifest.json is invalid JSON: {exc}") from exc
    if not isinstance(manifest, list) or len(manifest) != len(records):
        raise ValueError("dataset_manifest.json row count does not match prepared_records.tsv")

    for index, (record, metadata) in enumerate(zip(records, manifest, strict=True), start=1):
        if not isinstance(metadata, dict):
            raise ValueError(f"dataset_manifest.json row {index} is not an object")
        expected = {
            "record_id": record["record_id"],
            "source_text_sha256": record["source_text_sha256"],
            "component_id": record["component_id"],
            "fold_id": record["fold_id"],
            "emotion": record["emotion"],
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(
                    f"Row {index}: dataset manifest does not match prepared records for {key}"
                )
        manifest_targets = metadata.get("targets")
        if not isinstance(manifest_targets, dict):
            raise ValueError(f"Row {index}: manifest targets are missing")
        for target in PRIMARY_TARGETS:
            if manifest_targets.get(target) != record["targets"][target]:
                raise ValueError(f"Row {index}: manifest target mismatch for {target}")

    hashes = {
        "prepared_records_sha256": hashlib.sha256(records_path.read_bytes()).hexdigest(),
        "dataset_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    return records, hashes


def verify_activation_bundle(
    npz_path: Path, records: list[dict[str, Any]],
) -> dict[str, bool]:
    """Reopen the NPZ and verify row IDs, text hashes, folds and shape."""
    expected_ids = np.asarray([row["record_id"] for row in records], dtype=str)
    expected_hashes = np.asarray(
        [row["source_text_sha256"] for row in records], dtype="U64"
    )
    expected_folds = np.asarray([row["fold_id"] for row in records], dtype=np.int16)
    with np.load(npz_path, allow_pickle=False) as archive:
        required = {"hidden_states", "record_ids", "source_text_sha256", "fold_ids"}
        if set(archive.files) != required:
            raise ValueError(f"NPZ arrays differ from expected schema: {archive.files}")
        hidden_states = archive["hidden_states"]
        record_ids = archive["record_ids"]
        text_hashes = archive["source_text_sha256"]
        fold_ids = archive["fold_ids"]
        if hidden_states.ndim != 3 or hidden_states.shape[0] != len(records):
            raise ValueError("NPZ hidden_states shape does not match prepared record count")
        if not np.array_equal(record_ids, expected_ids):
            raise ValueError("NPZ record_ids do not match prepared record order")
        if not np.array_equal(text_hashes, expected_hashes):
            raise ValueError("NPZ source text hashes do not match prepared record order")
        if not np.array_equal(fold_ids, expected_folds):
            raise ValueError("NPZ fold IDs do not match prepared record order")
        if not np.isfinite(hidden_states).all():
            raise ValueError("NPZ hidden_states contains NaN or infinite values")
    return {
        "record_id_order_matches_manifest": True,
        "source_hash_order_matches_manifest": True,
        "fold_order_matches_manifest": True,
    }


def _capture(
    model_path: Path,
    records: list[dict[str, Any]],
    output_dir: Path,
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(f"Unable to import ML dependencies: {exc}") from exc

    if not model_path.is_dir():
        raise FileNotFoundError(f"Model folder not found: {model_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("activations.npz", "activation_manifest.json", "summary.json"):
        if (output_dir / filename).exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {filename}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    load_dtype = torch.float16 if device == "cuda" else torch.float32
    emit("Loading tokenizer locally…", phase="tokenizer_loading")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    emit(f"Loading model on {device}…", phase="model_loading")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
        device_map="auto",
        dtype=load_dtype,
    )
    model.eval()

    maximum_positions = getattr(model.config, "max_position_embeddings", None)
    started = time.monotonic()
    activation_array: np.ndarray | None = None
    capture_manifest: list[dict[str, Any]] = []
    input_device = model.get_input_embeddings().weight.device

    for index, record in enumerate(records, start=1):
        prompt = record["hidden_emo_text"]
        inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
        token_count = int(inputs["input_ids"].shape[-1])
        if isinstance(maximum_positions, int) and maximum_positions > 0:
            if token_count > maximum_positions:
                raise ValueError(
                    f"Record {record['record_id']} has {token_count} tokens; "
                    f"model context limit is {maximum_positions}. No truncation was applied."
                )
        inputs = {key: value.to(input_device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
            )
        states = outputs.hidden_states
        if states is None:
            raise RuntimeError("Model did not return hidden_states")

        if activation_array is None:
            layer_count = len(states)
            hidden_size = int(states[0].shape[-1])
            activation_array = np.empty(
                (len(records), layer_count, hidden_size), dtype=np.float16
            )
        elif len(states) != activation_array.shape[1]:
            raise RuntimeError("Hidden-state count changed between records")

        for layer_index, state in enumerate(states):
            activation_array[index - 1, layer_index, :] = (
                state[0, -1, :]
                .detach()
                .to(device="cpu", dtype=torch.float16)
                .numpy()
            )

        capture_manifest.append({
            "record_id": record["record_id"],
            "source_text_sha256": record["source_text_sha256"],
            "component_id": record["component_id"],
            "fold_id": record["fold_id"],
            "emotion": record["emotion"],
            "targets": record["targets"],
            "token_count": token_count,
        })
        emit(
            f"Captured record {index}/{len(records)}",
            phase="processing",
            progress=index,
            total=len(records),
        )
        del outputs, states, inputs

    if activation_array is None:
        raise RuntimeError("No activation rows were captured")

    record_id_width = max(len(row["record_id"]) for row in capture_manifest)
    record_ids = np.asarray(
        [row["record_id"] for row in capture_manifest], dtype=f"U{record_id_width}"
    )
    text_hashes = np.asarray(
        [row["source_text_sha256"] for row in capture_manifest], dtype="U64"
    )
    fold_ids = np.asarray([row["fold_id"] for row in capture_manifest], dtype=np.int16)
    activation_temp = output_dir / "activations.tmp.npz"
    manifest_temp = output_dir / "activation_manifest.tmp.json"
    summary_temp = output_dir / "summary.tmp.json"
    np.savez_compressed(
        activation_temp,
        hidden_states=activation_array,
        record_ids=record_ids,
        source_text_sha256=text_hashes,
        fold_ids=fold_ids,
    )
    alignment_checks = verify_activation_bundle(activation_temp, records)
    manifest_temp.write_text(
        json.dumps(capture_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    config = model.config
    activation_path = output_dir / "activations.npz"
    summary = {
        "dataset_version": "crowd_envent_naturalistic_v1",
        "record_count": len(records),
        "hidden_state_count_including_embedding": int(activation_array.shape[1]),
        "transformer_layer_count": max(0, int(activation_array.shape[1]) - 1),
        "hidden_size": int(activation_array.shape[2]),
        "activation_shape": list(activation_array.shape),
        "activation_dtype": str(activation_array.dtype),
        "npz_arrays": [
            "hidden_states", "record_ids", "source_text_sha256", "fold_ids"
        ],
        **alignment_checks,
        "source_hashes": source_hashes,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "model_type": getattr(config, "model_type", None),
        "model_name": model_path.name,
        "maximum_positions": maximum_positions,
        "token_count_min": min(row["token_count"] for row in capture_manifest),
        "token_count_max": max(row["token_count"] for row in capture_manifest),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "activation_file": activation_path.name,
        "activation_bytes": activation_temp.stat().st_size,
    }
    summary_temp.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(activation_temp, output_dir / "activations.npz")
    os.replace(manifest_temp, output_dir / "activation_manifest.json")
    os.replace(summary_temp, output_dir / "summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture hidden states for prepared crowd-enVENT records."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        records, source_hashes = load_prepared_records(args.dataset_dir)
        emit(f"Validated {len(records)} prepared records and manifest alignment.", phase="preflight")
        summary = _capture(args.model, records, args.output, source_hashes)
    except Exception as exc:
        emit(f"Capture failed: {type(exc).__name__}: {exc}", phase="failed")
        return 2

    emit("crowd-enVENT activation capture completed.", phase="completed", summary=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
