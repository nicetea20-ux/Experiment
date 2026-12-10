from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .capture_crowd_envent import load_prepared_records, verify_activation_bundle
    from .crowd_envent_dataset import PRIMARY_TARGETS, assign_grouped_folds
else:
    from capture_crowd_envent import load_prepared_records, verify_activation_bundle
    from crowd_envent_dataset import PRIMARY_TARGETS, assign_grouped_folds

ALPHAS = np.asarray([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], dtype=np.float64)
INNER_FOLDS = 3
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_SEED = 20261208
WORD_BUCKETS = 512
CHAR_BUCKETS = 512
HASH_DIM = WORD_BUCKETS + CHAR_BUCKETS


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def _ridge_predictions(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Predictions shaped [alpha, test row, target], using primal ridge."""
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x_train = (x_train.astype(np.float64) - mean) / scale
    x_test = (x_test.astype(np.float64) - mean) / scale
    gram = x_train.T @ x_train
    eigenvalues, eigenvectors = np.linalg.eigh((gram + gram.T) * 0.5)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    y_mean = y_train.mean(axis=0)
    projected = eigenvectors.T @ (x_train.T @ (y_train - y_mean))
    output = np.empty((len(alphas), len(x_test), y_train.shape[1]), dtype=np.float64)
    for index, alpha in enumerate(alphas):
        coefficients = eigenvectors @ (projected / (eigenvalues[:, None] + alpha))
        output[index] = x_test @ coefficients + y_mean
    return output


def _diagonal_alpha_predictions(predictions: np.ndarray) -> np.ndarray:
    """Select alpha i for target i from [alpha, row, target]."""
    if predictions.ndim != 3 or predictions.shape[0] != predictions.shape[2]:
        raise ValueError("Per-target alpha array must have matching alpha and target axes")
    return np.stack(
        [predictions[index, :, index] for index in range(predictions.shape[2])], axis=1
    )


def _select_alphas(
    features: np.ndarray,
    targets: np.ndarray,
    component_ids: list[str],
    inner_folds: int = INNER_FOLDS,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if len(set(component_ids)) < inner_folds:
        raise ValueError(f"Need at least {inner_folds} independent components for inner CV")
    folds = assign_grouped_folds(component_ids, n_splits=inner_folds)
    error_sum = np.zeros((len(ALPHAS), targets.shape[1]), dtype=np.float64)
    for fold in range(inner_folds):
        test = np.asarray(folds) == fold
        train = ~test
        predictions = _ridge_predictions(
            features[train], features[test], targets[train], ALPHAS
        )
        for alpha_index in range(len(ALPHAS)):
            error_sum[alpha_index] += np.abs(predictions[alpha_index] - targets[test]).sum(axis=0)
    mean_error = error_sum / len(targets)
    selected_indices = np.argmin(mean_error, axis=0)
    selected = ALPHAS[selected_indices]
    details = [
        {
            "target": target,
            "selected_alpha": float(selected[index]),
            "inner_validation_mae_by_alpha": {
                str(float(alpha)): float(mean_error[alpha_index, index])
                for alpha_index, alpha in enumerate(ALPHAS)
            },
        }
        for index, target in enumerate(PRIMARY_TARGETS)
    ]
    return selected, details


def _hashed_counts(texts: list[str]) -> list[dict[int, float]]:
    rows: list[dict[int, float]] = []
    for text in texts:
        counts: dict[int, float] = defaultdict(float)
        normalized = " ".join(text.casefold().split())
        words = re.findall(r"\w+", normalized, flags=re.UNICODE)
        terms = words + [f"{words[i]} {words[i + 1]}" for i in range(max(0, len(words) - 1))]
        for term in terms:
            token_hash = hashlib.blake2b(
                term.encode("utf-8"), digest_size=8, person=b"envent-w"
            ).digest()
            counts[int.from_bytes(token_hash, "little") % WORD_BUCKETS] += 1.0
        for size in (3, 4, 5):
            for start in range(max(0, len(normalized) - size + 1)):
                token_hash = hashlib.blake2b(
                    normalized[start:start + size].encode("utf-8"),
                    digest_size=8,
                    person=b"envent-c",
                ).digest()
                counts[WORD_BUCKETS + int.from_bytes(token_hash, "little") % CHAR_BUCKETS] += 1.0
        rows.append(dict(counts))
    return rows


def _tfidf(
    counts: list[dict[int, float]], train_indices: np.ndarray, test_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    df = np.zeros(HASH_DIM, dtype=np.float64)
    for index in train_indices:
        for feature in counts[int(index)]:
            df[feature] += 1
    idf = np.log((1.0 + len(train_indices)) / (1.0 + df)) + 1.0
    active = df > 0

    def materialize(indices: np.ndarray) -> np.ndarray:
        matrix = np.zeros((len(indices), HASH_DIM), dtype=np.float32)
        for row_index, source_index in enumerate(indices):
            for feature, count in counts[int(source_index)].items():
                if active[feature]:
                    matrix[row_index, feature] = (1.0 + math.log(count)) * idf[feature]
            norm = float(np.linalg.norm(matrix[row_index]))
            if norm:
                matrix[row_index] /= norm
        return matrix

    return materialize(train_indices), materialize(test_indices)


def _select_text_alphas(
    counts: list[dict[int, float]],
    train_indices: np.ndarray,
    targets: np.ndarray,
    component_ids: list[str],
    inner_folds: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    folds = assign_grouped_folds(component_ids, n_splits=inner_folds)
    train_targets = targets[train_indices]
    error_sum = np.zeros((len(ALPHAS), train_targets.shape[1]), dtype=np.float64)
    for fold in range(inner_folds):
        test_mask = np.asarray(folds) == fold
        inner_train = train_indices[~test_mask]
        inner_test = train_indices[test_mask]
        x_train, x_test = _tfidf(counts, inner_train, inner_test)
        predictions = _ridge_predictions(
            x_train, x_test, train_targets[~test_mask], ALPHAS
        )
        for alpha_index in range(len(ALPHAS)):
            error_sum[alpha_index] += np.abs(
                predictions[alpha_index] - train_targets[test_mask]
            ).sum(axis=0)
    mean_error = error_sum / len(train_indices)
    selected_indices = np.argmin(mean_error, axis=0)
    selected = ALPHAS[selected_indices]
    details = [
        {
            "target": target,
            "selected_alpha": float(selected[index]),
            "inner_validation_mae_by_alpha": {
                str(float(alpha)): float(mean_error[alpha_index, index])
                for alpha_index, alpha in enumerate(ALPHAS)
            },
        }
        for index, target in enumerate(PRIMARY_TARGETS)
    ]
    return selected, details


def _emotion_baseline(
    y_train: np.ndarray,
    train_emotions: np.ndarray,
    test_emotions: np.ndarray,
) -> np.ndarray:
    global_mean = y_train.mean(axis=0)
    means = {
        str(emotion): y_train[train_emotions == emotion].mean(axis=0)
        for emotion in np.unique(train_emotions)
    }
    return np.vstack([means.get(str(emotion), global_mean) for emotion in test_emotions])


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    result = float(np.corrcoef(left, right)[0, 1])
    return result if math.isfinite(result) else None


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    residual = actual - predicted
    total = float(np.sum(np.square(actual - actual.mean())))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "pearson": _correlation(actual, predicted),
        "spearman": _correlation(_rank(actual), _rank(predicted)),
        "r2": 1.0 - float(np.sum(np.square(residual))) / total if total else None,
    }


def _cluster_ci(
    values: np.ndarray,
    components: np.ndarray,
    seed: int,
    iterations: int = BOOTSTRAP_ITERATIONS,
) -> list[float]:
    """Bootstrap independent author/text components, retaining all rows per draw."""
    keys = sorted(np.unique(components).tolist())
    if len(keys) < 2:
        value = float(np.mean(values))
        return [value, value]
    sums = np.asarray([values[components == key].sum() for key in keys])
    counts = np.asarray([np.count_nonzero(components == key) for key in keys])
    rng = np.random.default_rng(seed)
    selections = rng.integers(0, len(keys), size=(iterations, len(keys)))
    estimates = sums[selections].sum(axis=1) / counts[selections].sum(axis=1)
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_run(
    run_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    *,
    inner_folds: int = INNER_FOLDS,
    hash_dim: int = HASH_DIM,
) -> dict[str, Any]:
    if hash_dim != HASH_DIM:
        raise ValueError(f"This protocol version fixes hashed TF-IDF dimension at {HASH_DIM}")
    if inner_folds < 2:
        raise ValueError("inner_folds must be at least 2")
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Analysis output path is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).exists() for name in (
        "analysis_summary.json", "target_metrics.csv", "oof_predictions.csv", "report.md"
    )):
        raise FileExistsError("Refusing to overwrite an existing crowd-enVENT analysis")

    records, dataset_hashes = load_prepared_records(dataset_dir)
    audit_path = dataset_dir / "dataset_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError("Dataset directory is missing dataset_audit.json")
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"dataset_audit.json is invalid JSON: {exc}") from exc
    if audit.get("dataset_version") != "crowd_envent_naturalistic_v1":
        raise ValueError("dataset_audit.json has an unexpected dataset_version")
    if audit.get("primary_real_event_subset", {}).get("record_count") != len(records):
        raise ValueError("dataset_audit.json record_count does not match prepared dataset")

    activation_path = run_dir / "activations.npz"
    activation_manifest_path = run_dir / "activation_manifest.json"
    if not activation_path.is_file() or not activation_manifest_path.is_file():
        raise FileNotFoundError("Run directory must contain activations.npz and activation_manifest.json")
    try:
        activation_manifest = json.loads(activation_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"activation_manifest.json is invalid JSON: {exc}") from exc
    if not isinstance(activation_manifest, list) or len(activation_manifest) != len(records):
        raise ValueError("Activation manifest row count does not match prepared dataset")
    verify_activation_bundle(activation_path, records)

    with np.load(activation_path, allow_pickle=False) as archive:
        activations = archive["hidden_states"]
    if activations.ndim != 3 or activations.shape[0] != len(records):
        raise ValueError("Activation shape does not match prepared dataset")
    if not np.isfinite(activations).all():
        raise ValueError("Activation array contains NaN or infinite values")

    for index, (record, metadata) in enumerate(zip(records, activation_manifest, strict=True)):
        expected = {
            "record_id": record["record_id"],
            "source_text_sha256": record["source_text_sha256"],
            "component_id": record["component_id"],
            "fold_id": record["fold_id"],
            "emotion": record["emotion"],
            "targets": record["targets"],
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Activation manifest row {index} does not match dataset manifest")

    targets = np.asarray(
        [[record["targets"][target] for target in PRIMARY_TARGETS] for record in records],
        dtype=np.float64,
    )
    emotions = np.asarray([record["emotion"] for record in records], dtype=str)
    components = np.asarray([record["component_id"] for record in records], dtype=str)
    fold_ids = np.asarray([record["fold_id"] for record in records], dtype=np.int16)
    texts = [record["hidden_emo_text"] for record in records]
    outer_folds = sorted(np.unique(fold_ids).tolist())
    if len(outer_folds) != 5:
        raise ValueError(f"Expected five preassigned outer folds; found {outer_folds}")
    component_folds: dict[str, set[int]] = defaultdict(set)
    for component, fold in zip(components, fold_ids, strict=True):
        component_folds[str(component)].add(int(fold))
    if any(len(values) != 1 for values in component_folds.values()):
        raise ValueError("A connected author/text component crosses outer folds")

    started = time.monotonic()
    row_count, layer_count, hidden_size = activations.shape
    target_count = len(PRIMARY_TARGETS)
    hidden_oof = np.full((row_count, layer_count, target_count), np.nan, dtype=np.float32)
    text_oof = np.full((row_count, target_count), np.nan, dtype=np.float32)
    mean_oof = np.full((row_count, target_count), np.nan, dtype=np.float32)
    emotion_oof = np.full((row_count, target_count), np.nan, dtype=np.float32)
    text_counts = _hashed_counts(texts)
    alpha_selection: list[dict[str, Any]] = []

    for outer_fold in outer_folds:
        test_indices = np.flatnonzero(fold_ids == outer_fold)
        train_indices = np.flatnonzero(fold_ids != outer_fold)
        train_components = [str(components[index]) for index in train_indices]
        if len(set(train_components)) < inner_folds:
            raise ValueError("Not enough components for inner grouped cross-validation")
        emit(
            f"Outer fold {int(outer_fold) + 1}/5: selecting regularization…",
            phase="alpha_selection",
            progress=int(outer_fold) + 1,
            total=5,
        )

        selected_hidden, hidden_details = _select_alphas(
            activations[train_indices, -1, :], targets[train_indices], train_components, inner_folds
        )
        selected_text, text_details = _select_text_alphas(
            text_counts, train_indices, targets, train_components, inner_folds
        )
        alpha_selection.append({
            "outer_fold": int(outer_fold),
            "hidden_state_targets": hidden_details,
            "text_baseline_targets": text_details,
        })

        y_train = targets[train_indices]
        mean_oof[test_indices] = y_train.mean(axis=0)
        emotion_oof[test_indices] = _emotion_baseline(
            y_train, emotions[train_indices], emotions[test_indices]
        )
        for layer_index in range(layer_count):
            predictions = _ridge_predictions(
                activations[train_indices, layer_index, :],
                activations[test_indices, layer_index, :],
                y_train,
                selected_hidden,
            )
            hidden_oof[test_indices, layer_index, :] = _diagonal_alpha_predictions(predictions)
            emit(
                f"Outer fold {int(outer_fold) + 1}/5, layer {layer_index + 1}/{layer_count}",
                phase="layer_analysis",
                fold=int(outer_fold) + 1,
                layer=layer_index + 1,
                layer_total=layer_count,
            )

        x_train, x_test = _tfidf(text_counts, train_indices, test_indices)
        text_predictions = _ridge_predictions(x_train, x_test, y_train, selected_text)
        text_oof[test_indices] = _diagonal_alpha_predictions(text_predictions)

    if not all(np.isfinite(value).all() for value in (hidden_oof, text_oof, mean_oof, emotion_oof)):
        raise RuntimeError("Not every record received a finite out-of-fold prediction")

    target_metrics: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    target_summary: dict[str, dict[str, Any]] = {}
    for target_index, target in enumerate(PRIMARY_TARGETS):
        actual = targets[:, target_index]
        primary_prediction = hidden_oof[:, -1, target_index].astype(np.float64)
        for layer_index in range(layer_count):
            predicted = hidden_oof[:, layer_index, target_index].astype(np.float64)
            interval = (
                _cluster_ci(
                    np.abs(actual - predicted), components,
                    BOOTSTRAP_SEED + target_index * 100 + layer_index,
                )
                if layer_index == layer_count - 1 else [None, None]
            )
            target_metrics.append({
                "model": "hidden_state_ridge",
                "target": target,
                "layer_index": layer_index,
                "layer_name": "Embedding" if layer_index == 0 else f"Layer {layer_index}",
                "primary_layer": layer_index == layer_count - 1,
                **_metrics(actual, predicted),
                "mae_ci95_low": interval[0],
                "mae_ci95_high": interval[1],
            })

        baseline_data: dict[str, dict[str, Any]] = {}
        for model_name, prediction_matrix in (
            ("hashed_word_char_tfidf_ridge", text_oof),
            ("prompt_emotion_mean", emotion_oof),
            ("training_mean", mean_oof),
        ):
            baseline = prediction_matrix[:, target_index].astype(np.float64)
            interval = _cluster_ci(
                np.abs(actual - baseline), components, BOOTSTRAP_SEED + 10000 + target_index
            )
            improvement = np.abs(actual - baseline) - np.abs(actual - primary_prediction)
            baseline_data[model_name] = {
                "baseline_mae": _metrics(actual, baseline)["mae"],
                "hidden_state_mae_improvement": float(np.mean(improvement)),
                "improvement_ci95": _cluster_ci(
                    improvement, components,
                    BOOTSTRAP_SEED + 20000 + target_index * 10 + len(baseline_data),
                ),
            }
            target_metrics.append({
                "model": model_name,
                "target": target,
                "layer_index": None,
                "layer_name": "n/a",
                "primary_layer": False,
                **_metrics(actual, baseline),
                "mae_ci95_low": interval[0],
                "mae_ci95_high": interval[1],
            })

        target_summary[target] = {
            "hidden_state_last_layer": _metrics(actual, primary_prediction),
            "hidden_state_mae_ci95": _cluster_ci(
                np.abs(actual - primary_prediction),
                components,
                BOOTSTRAP_SEED + target_index * 100 + layer_count - 1,
            ),
            "baselines": baseline_data,
        }
        for row_index, record in enumerate(records):
            prediction_rows.append({
                "record_id": record["record_id"],
                "component_id": record["component_id"],
                "fold_id": record["fold_id"],
                "emotion": record["emotion"],
                "target": target,
                "actual": float(actual[row_index]),
                "hidden_state_last_layer": float(primary_prediction[row_index]),
                "hashed_word_char_tfidf": float(text_oof[row_index, target_index]),
                "prompt_emotion_mean": float(emotion_oof[row_index, target_index]),
                "training_mean": float(mean_oof[row_index, target_index]),
            })

    audit_sources = audit.get("source_files", {})
    hashes = {
        **dataset_hashes,
        "source_archive_sha256": audit.get("archive_sha256"),
        "generation_tsv_sha256": audit_sources.get("corpus/crowd-enVent_generation.tsv", {}).get("sha256"),
        "validation_tsv_sha256": audit_sources.get("corpus/crowd-enVent_validation.tsv", {}).get("sha256"),
        "dataset_audit_sha256": _sha256_file(audit_path),
        "activations_npz_sha256": _sha256_file(activation_path),
        "activation_manifest_sha256": _sha256_file(activation_manifest_path),
    }
    summary = {
        "dataset_version": "crowd_envent_naturalistic_v1",
        "record_count": int(row_count),
        "author_text_component_count": int(len(np.unique(components))),
        "outer_fold_count": int(len(outer_folds)),
        "inner_fold_count": int(inner_folds),
        "hidden_state_count_including_embedding": int(layer_count),
        "transformer_layer_count": max(0, int(layer_count) - 1),
        "hidden_size": int(hidden_size),
        "primary_layer_index": int(layer_count - 1),
        "primary_layer_name": f"Layer {layer_count - 1}",
        "primary_targets": list(PRIMARY_TARGETS),
        "alpha_grid": ALPHAS.tolist(),
        "alpha_selection_layer": int(layer_count - 1),
        "secondary_layer_profile_uses_primary_layer_alphas": True,
        "text_baseline": {
            "name": "hashed word/character TF-IDF + ridge regression",
            "dimension": HASH_DIM,
            "word_buckets": WORD_BUCKETS,
            "character_buckets": CHAR_BUCKETS,
            "word_ngrams": [1, 2],
            "character_ngrams": [3, 4, 5],
        },
        "metrics": target_summary,
        "fold_alpha_selection": alpha_selection,
        "source_hashes": hashes,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "limitations": [
            "The last Transformer block is the preregistered primary layer; other layers are exploratory.",
            "The prompt-emotion baseline uses the emotion assigned in the source task, not a model input.",
            "Hashed TF-IDF is an approximate lexical baseline with fixed feature hashing.",
            "No label-permutation control is implemented in this analyzer version.",
            "Performance associations do not demonstrate subjective experience or consciousness.",
        ],
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(
        output_dir / "target_metrics.csv",
        ["model", "target", "layer_index", "layer_name", "primary_layer", "mae", "rmse",
         "pearson", "spearman", "r2", "mae_ci95_low", "mae_ci95_high"],
        target_metrics,
    )
    _write_csv(
        output_dir / "oof_predictions.csv",
        ["record_id", "component_id", "fold_id", "emotion", "target", "actual",
         "hidden_state_last_layer", "hashed_word_char_tfidf", "prompt_emotion_mean", "training_mean"],
        prediction_rows,
    )

    report = [
        "# crowd-enVENT naturalistic validation report",
        "",
        f"- Records: {row_count}",
        f"- Independent author/text components: {len(np.unique(components))}",
        f"- Outer folds: {len(outer_folds)}; inner folds: {inner_folds}",
        f"- Activation shape: {list(activations.shape)}",
        f"- Primary layer: Layer {layer_count - 1}",
        "- Primary model: ridge regression on last-layer hidden states",
        "- Lexical baseline: hashed word/character TF-IDF + ridge regression",
        "",
        "## Primary-layer results",
        "",
        "| Target | Hidden MAE | TF-IDF MAE | Emotion MAE | Mean MAE | Δ vs TF-IDF |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for target in PRIMARY_TARGETS:
        item = target_summary[target]
        tfidf = item["baselines"]["hashed_word_char_tfidf_ridge"]
        emotion = item["baselines"]["prompt_emotion_mean"]
        mean = item["baselines"]["training_mean"]
        report.append(
            f"| {target} | {item['hidden_state_last_layer']['mae']:.3f} | "
            f"{tfidf['baseline_mae']:.3f} | {emotion['baseline_mae']:.3f} | "
            f"{mean['baseline_mae']:.3f} | {tfidf['hidden_state_mae_improvement']:.3f} |"
        )
    report.extend([
        "",
        "Positive Δ means the hidden-state model has lower MAE than the baseline.",
        "The report uses out-of-fold predictions only; all scaler and alpha choices are made within training folds.",
        "Confidence intervals are reported for the preregistered primary layer and baselines; secondary layer profiles are exploratory.",
        "See target_metrics.csv for layer profiles and oof_predictions.csv for per-record predictions.",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in summary["limitations"]],
        "",
    ])
    (output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run nested grouped regression probes on crowd-enVENT activations."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    args = parser.parse_args()

    try:
        summary = analyze_run(
            args.run_dir, args.dataset_dir, args.output, inner_folds=args.inner_folds
        )
    except Exception as exc:
        emit(f"Analysis failed: {type(exc).__name__}: {exc}", phase="failed")
        return 2
    emit("crowd-enVENT regression analysis completed.", phase="completed", summary=summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
