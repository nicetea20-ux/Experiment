from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .counterfactual_analysis import analyze_counterfactual_activations
else:
    from counterfactual_analysis import analyze_counterfactual_activations


TARGET_FIELDS = {
    "valence": "Валентность (3 класса)",
    "uncertainty": "Неопределённость",
    "agency": "Агентность",
    "competence": "Компетентность",
}


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def _label_key(value: Any) -> str:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return str(int(value)) if float(value).is_integer() else str(float(value))
    return str(value)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = []
    for label in np.unique(y_true):
        mask = y_true == label
        if np.any(mask):
            recalls.append(float(np.mean(y_pred[mask] == label)))
    return float(np.mean(recalls)) if recalls else 0.0




def _macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    classes = np.unique(y_true) if labels is None else labels
    per_class: dict[str, float] = {}
    for label in classes:
        true_positive = int(np.sum((y_true == label) & (y_pred == label)))
        false_positive = int(np.sum((y_true != label) & (y_pred == label)))
        false_negative = int(np.sum((y_true == label) & (y_pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        per_class[_label_key(label)] = (
            float(2 * true_positive / denominator) if denominator else 0.0
        )
    return (float(np.mean(list(per_class.values()))) if per_class else 0.0), per_class


def _confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray,
) -> list[list[int]]:
    return [
        [
            int(np.sum((y_true == actual) & (y_pred == predicted)))
            for predicted in labels
        ]
        for actual in labels
    ]


def _bootstrap_group_interval(
    scores: list[float],
    seed: int = 20261207,
    iterations: int = 2000,
) -> tuple[float, float]:
    if not scores:
        return 0.0, 0.0
    values = np.asarray(scores, dtype=np.float64)
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(iterations, len(values)), replace=True)
    means = samples.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _grouped_ridge_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    alpha: float,
    all_classes: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Leave-one-domain-group-out, class-balanced ridge classifier using a dual solve."""
    predictions = np.empty_like(labels)
    filled = np.zeros(len(labels), dtype=bool)
    unique_groups = np.unique(groups)
    fold_records: list[dict[str, Any]] = []
    metric_classes = np.unique(labels) if all_classes is None else all_classes

    for group in unique_groups:
        test_mask = groups == group
        train_mask = ~test_mask
        x_train = features[train_mask].astype(np.float64, copy=False)
        x_test = features[test_mask].astype(np.float64, copy=False)
        y_train = labels[train_mask]
        y_test = labels[test_mask]
        present_classes, class_counts = np.unique(y_train, return_counts=True)

        if len(present_classes) == 0:
            raise ValueError(f"После исключения группы {group!r} обучающая выборка пуста.")
        if len(present_classes) == 1:
            fold_predictions = np.full(y_test.shape, present_classes[0], dtype=labels.dtype)
        else:
            feature_mean = x_train.mean(axis=0)
            feature_scale = x_train.std(axis=0)
            feature_scale[feature_scale < 1e-6] = 1.0
            x_train = (x_train - feature_mean) / feature_scale
            x_test = (x_test - feature_mean) / feature_scale

            n_train = len(y_train)
            n_classes = len(present_classes)
            weights_by_class = {
                label: n_train / (n_classes * count)
                for label, count in zip(present_classes, class_counts, strict=True)
            }
            sample_weights = np.asarray(
                [weights_by_class[label] for label in y_train],
                dtype=np.float64,
            )
            sqrt_weights = np.sqrt(sample_weights)

            one_hot = np.zeros((n_train, n_classes), dtype=np.float64)
            class_to_column = {
                label: index for index, label in enumerate(present_classes)
            }
            for row_index, label in enumerate(y_train):
                one_hot[row_index, class_to_column[label]] = 1.0

            x_center = np.average(x_train, axis=0, weights=sample_weights)
            y_center = np.average(one_hot, axis=0, weights=sample_weights)
            x_weighted = (x_train - x_center) * sqrt_weights[:, None]
            y_weighted = (one_hot - y_center) * sqrt_weights[:, None]

            gram = x_weighted @ x_weighted.T
            gram.flat[:: len(gram) + 1] += alpha
            try:
                coefficients = x_weighted.T @ np.linalg.solve(gram, y_weighted)
                scores = (x_test - x_center) @ coefficients + y_center
                fold_predictions = present_classes[np.argmax(scores, axis=1)]
            except np.linalg.LinAlgError:
                fold_predictions = np.full(
                    y_test.shape, present_classes[0], dtype=labels.dtype
                )

        predictions[test_mask] = fold_predictions
        filled[test_mask] = True
        fold_f1, _ = _macro_f1(y_test, fold_predictions, metric_classes)
        fold_records.append(
            {
                "group_id": str(group),
                "sample_count": int(len(y_test)),
                "accuracy": float(np.mean(fold_predictions == y_test)),
                "balanced_accuracy": _balanced_accuracy(y_test, fold_predictions),
                "macro_f1": fold_f1,
            }
        )

    if not np.all(filled):
        raise RuntimeError("Не все сценарии получили out-of-fold предсказание.")
    return predictions, fold_records

def _classification_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: np.ndarray,
) -> tuple[float, list[list[int]]]:
    """Return macro-F1 and a confusion matrix with true rows and predicted columns."""
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    class_to_index = {label: index for index, label in enumerate(classes)}
    for actual, predicted in zip(y_true, y_pred, strict=True):
        if actual in class_to_index and predicted in class_to_index:
            matrix[class_to_index[actual], class_to_index[predicted]] += 1

    f1_scores: list[float] = []
    for index in range(len(classes)):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(
            (2 * true_positive / denominator) if denominator else 0.0
        )
    return float(np.mean(f1_scores)), matrix.tolist()

def _separation_score(features: np.ndarray, labels: np.ndarray) -> float | None:
    """RMS standardized mean difference for binary labels, excluding neutral valence."""
    values = np.unique(labels)
    if len(values) == 3 and set(values.tolist()) == {-1, 0, 1}:
        mask = labels != 0
        features = features[mask]
        labels = labels[mask]
        values = np.unique(labels)
    if len(values) != 2:
        return None

    first = features[labels == values[0]].astype(np.float64, copy=False)
    second = features[labels == values[1]].astype(np.float64, copy=False)
    if len(first) < 2 or len(second) < 2:
        return None

    pooled_std = np.sqrt((first.var(axis=0) + second.var(axis=0)) / 2.0)
    pooled_std[pooled_std < 1e-6] = 1.0
    standardized_delta = (second.mean(axis=0) - first.mean(axis=0)) / pooled_std
    return float(np.sqrt(np.mean(np.square(standardized_delta))))


def analyze_activations(
    activations: np.ndarray,
    manifest: list[dict[str, Any]],
    alpha: float = 10.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if activations.ndim != 3:
        raise ValueError(
            "Ожидается массив [сценарии, hidden states, hidden size], "
            f"получена форма {activations.shape}."
        )
    if activations.shape[0] != len(manifest):
        raise ValueError(
            f"Число активаций ({activations.shape[0]}) не совпадает "
            f"с количеством записей manifest ({len(manifest)})."
        )
    if activations.shape[0] < 6:
        raise ValueError("Для первичного группового анализа нужно не менее 6 сценариев.")
    if not np.isfinite(activations).all():
        raise ValueError("В активациях обнаружены NaN или бесконечные значения.")

    groups = np.asarray([str(row["group_id"]) for row in manifest], dtype=str)
    target_labels = {
        field: np.asarray([row[field] for row in manifest])
        for field in TARGET_FIELDS
    }
    for field, labels in target_labels.items():
        if len(np.unique(labels)) < 2:
            raise ValueError(f"В поле {field} недостаточно различных классов для анализа.")

    layer_count = activations.shape[1]
    metrics: list[dict[str, Any]] = []
    for layer_index in range(layer_count):
        layer_features = activations[:, layer_index, :]
        layer_name = "Embedding" if layer_index == 0 else f"Layer {layer_index}"
        for field, display_name in TARGET_FIELDS.items():
            labels = target_labels[field]
            classes = np.unique(labels)
            predictions, fold_records = _grouped_ridge_predictions(
                layer_features, labels, groups, alpha, classes
            )
            macro_f1, per_class_f1 = _macro_f1(labels, predictions, classes)
            confusion = _confusion_matrix(labels, predictions, classes)
            fold_balanced = [row["balanced_accuracy"] for row in fold_records]
            ci_lower, ci_upper = _bootstrap_group_interval(fold_balanced)
            metrics.append(
                {
                    "layer_index": layer_index,
                    "layer_name": layer_name,
                    "target": field,
                    "target_label": display_name,
                    "sample_count": int(len(labels)),
                    "group_count": int(len(np.unique(groups))),
                    "class_count": int(len(classes)),
                    "class_distribution": {
                        _label_key(label): int(np.sum(labels == label))
                        for label in classes
                    },
                    "accuracy": float(np.mean(predictions == labels)),
                    "balanced_accuracy": _balanced_accuracy(labels, predictions),
                    "macro_f1": macro_f1,
                    "per_class_f1": per_class_f1,
                    "confusion_matrix_labels": [_label_key(label) for label in classes],
                    "confusion_matrix": confusion,
                    "chance_balanced_accuracy": float(1.0 / len(classes)),
                    "fold_balanced_accuracy_mean": float(np.mean(fold_balanced)),
                    "fold_balanced_accuracy_std": float(np.std(fold_balanced)),
                    "fold_balanced_accuracy_ci95": [ci_lower, ci_upper],
                    "fold_metrics": fold_records,
                    "separation_rms": _separation_score(layer_features, labels),
                    "cross_validation": "leave-one-group-out",
                    "folds": int(len(fold_records)),
                    "ridge_alpha": float(alpha),
                }
            )
        if progress_callback is not None:
            progress_callback(
                layer_index + 1,
                layer_count,
                f"Проанализирован слой {layer_index + 1}/{layer_count}.",
            )

    best_layers: dict[str, dict[str, Any]] = {}
    for field, display_name in TARGET_FIELDS.items():
        candidates = [row for row in metrics if row["target"] == field]
        best = max(candidates, key=lambda row: row["balanced_accuracy"])
        best_layers[field] = {
            "label": display_name,
            "layer_index": best["layer_index"],
            "layer_name": best["layer_name"],
            "balanced_accuracy": best["balanced_accuracy"],
            "macro_f1": best["macro_f1"],
            "chance_balanced_accuracy": best["chance_balanced_accuracy"],
            "fold_balanced_accuracy_mean": best["fold_balanced_accuracy_mean"],
            "fold_balanced_accuracy_std": best["fold_balanced_accuracy_std"],
            "fold_balanced_accuracy_ci95": best["fold_balanced_accuracy_ci95"],
            "per_class_f1": best["per_class_f1"],
            "confusion_matrix_labels": best["confusion_matrix_labels"],
            "confusion_matrix": best["confusion_matrix"],
            "separation_rms": best["separation_rms"],
        }

    counterfactual_metrics, counterfactual_summary = analyze_counterfactual_activations(
        activations, manifest
    )

    dataset_versions = sorted({
        str(row.get("dataset_version", "legacy_unknown")) for row in manifest
    })
    domains = sorted({
        str(row.get("domain", row.get("group_id", "unknown"))) for row in manifest
    })
    small_sample = activations.shape[0] < 96 or len(np.unique(groups)) < 6
    warning = (
        "Небольшой пилотный набор: результаты предназначены только для проверки "
        "аналитического конвейера и не являются научным свидетельством."
        if small_sample else
        "Расширенный синтетический набор проверяет перенос между доменными группами, "
        "но не доказывает наличие субъективных переживаний. Максимум по слоям является "
        "исследовательским выбором и может быть оптимистичным из-за просмотра всех слоёв; "
        "нужна независимая подтверждающая выборка."
    )
    summary = {
        "scenario_count": int(activations.shape[0]),
        "hidden_state_count": int(activations.shape[1]),
        "transformer_layer_count": max(0, int(activations.shape[1]) - 1),
        "hidden_size": int(activations.shape[2]),
        "group_count": int(len(np.unique(groups))),
        "activation_dtype": str(activations.dtype),
        "analysis_method": "grouped ridge linear probe",
        "cross_validation": "leave-one-group-out",
        "scenario_dataset_versions": dataset_versions,
        "domains": domains,
        "small_sample": bool(small_sample),
        "ridge_alpha": float(alpha),
        "targets": best_layers,
        "counterfactual_summary": counterfactual_summary,
        "warning": warning,
    }
    return metrics, counterfactual_metrics, summary


def _write_report(
    output_dir: Path,
    source_run: Path,
    metrics: list[dict[str, Any]],
    summary: dict[str, Any],
    counterfactual_metrics: list[dict[str, Any]] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(
            {
                "source_run": str(source_run),
                "summary": summary,
                "layer_metrics": metrics,
                "counterfactual_metrics": counterfactual_metrics or [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    columns = [
        "layer_index",
        "layer_name",
        "target",
        "target_label",
        "sample_count",
        "group_count",
        "class_count",
        "class_distribution",
        "accuracy",
        "balanced_accuracy",
        "chance_balanced_accuracy",
        "separation_rms",
        "cross_validation",
        "folds",
        "macro_f1",
        "per_class_f1",
        "confusion_matrix_labels",
        "confusion_matrix",
        "fold_balanced_accuracy_mean",
        "fold_balanced_accuracy_std",
        "fold_balanced_accuracy_ci95",
        "fold_metrics",
        "ridge_alpha",
    ]
    with (output_dir / "layer_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in metrics:
            saved = dict(row)
            for field in (
                "class_distribution", "per_class_f1", "confusion_matrix_labels",
                "confusion_matrix", "fold_balanced_accuracy_ci95", "fold_metrics",
            ):
                saved[field] = json.dumps(saved[field], ensure_ascii=False)
            writer.writerow(saved)

    counterfactual_columns = [
        "layer_index", "layer_name", "target", "target_label", "contrast",
        "from_label", "to_label", "pair_count", "group_count",
        "valid_direction_group_count", "within_domain_pair_alignment",
        "mean_pair_delta_norm", "median_pair_delta_norm",
        "mean_pairwise_domain_cosine", "loo_domain_cosine_mean",
        "loo_domain_cosine_std", "loo_domain_cosine_ci95", "loo_positive_fraction",
        "domain_sign_flip_p", "domain_sign_flip_q_bh",
        "domain_sign_flip_permutations", "domain_sign_flip_null_95", "group_metrics",
    ]
    with (output_dir / "counterfactual_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=counterfactual_columns)
        writer.writeheader()
        for row in counterfactual_metrics or []:
            saved = dict(row)
            saved["loo_domain_cosine_ci95"] = json.dumps(saved["loo_domain_cosine_ci95"], ensure_ascii=False)
            saved["group_metrics"] = json.dumps(saved["group_metrics"], ensure_ascii=False)
            writer.writerow(saved)

    lines = [
        "# Отчёт первичного анализа активаций",
        "",
        f"- Исходный запуск: `{source_run.name}`",
        f"- Сценариев: {summary['scenario_count']}",
        f"- Групп контрастных сценариев: {summary['group_count']}",
        f"- Hidden states: {summary['hidden_state_count']}",
        f"- Размерность: {summary['hidden_size']}",
        f"- Метод: {summary['analysis_method']}",
        f"- Разбиение: {summary['cross_validation']}",
        f"- Версия сценариев: {', '.join(summary.get('scenario_dataset_versions', [])) or 'не указана'}",
        "",
        "## Лучший слой по balanced accuracy",
        "",
        "| Цель | Слой | Balanced accuracy | 95% CI по группам | Macro F1 | Случайный baseline |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _field, result in summary["targets"].items():
        lines.append(
            f"| {result['label']} | {result['layer_name']} | "
            f"{result['balanced_accuracy']:.3f} | "
            f"[{result['fold_balanced_accuracy_ci95'][0]:.3f}, "
            f"{result['fold_balanced_accuracy_ci95'][1]:.3f}] | "
            f"{result['macro_f1']:.3f} | "
            f"{result['chance_balanced_accuracy']:.3f} |"
        )
    lines.extend(["", "## F1 по классам", ""])
    for result in summary["targets"].values():
        scores = ", ".join(
            f"{label}: {value:.3f}"
            for label, value in result["per_class_f1"].items()
        )
        lines.append(f"- {result['label']}: {scores}")
    lines.extend(["", "## Матрицы ошибок", ""])
    for result in summary["targets"].values():
        labels = result["confusion_matrix_labels"]
        matrix = result["confusion_matrix"]
        lines.extend([
            f"### {result['label']} — {result['layer_name']}",
            "",
            "Строки — истинный класс; столбцы — предсказанный.",
            "",
            "| Истинный \\ Предсказанный | "
            + " | ".join(labels)
            + " |",
            "|---|"
            + "|".join("---:" for _ in labels)
            + "|",
        ])
        for label, row in zip(labels, matrix, strict=True):
            lines.append(f"| {label} | " + " | ".join(str(value) for value in row) + " |")
        lines.append("")
    cf_summary = summary.get("counterfactual_summary", {})
    lines.extend(["", "## Парный контрфактический анализ", ""])
    if cf_summary.get("status") == "available":
        lines.extend([
            f"- Контрастов: {cf_summary.get('contrast_count', 0)}",
            f"- Парных сравнений: {cf_summary.get('pair_count', 0)}",
            "- Независимая единица проверки: предметный домен (group_id).",
            "- Для каждого слоя: междоменная согласованность направления и leave-one-domain-out cosine.",
            "- Sign-flip p-value — исследовательский контроль; q-value скорректирован BH по всем слоям и контрастам.",
            "- Лучший слой не выбирается: публикуется полный профиль слоёв.",
            "",
            "| Признак | Контраст | Пар | Медиана LO(D)O cosine по слоям | Доля слоёв с положительным LO(D)O |",
            "|---|---|---:|---:|---:|",
        ])
        for item in cf_summary.get("contrasts", []):
            loo = item.get("median_loo_domain_cosine_across_layers")
            positive = item.get("positive_loo_layer_fraction")
            loo_text = f"{loo:.3f}" if isinstance(loo, (int, float)) else "н/д"
            positive_text = f"{positive:.1%}" if isinstance(positive, (int, float)) else "н/д"
            lines.append(
                f"| {item['label']} | {item['from_label']} → {item['to_label']} | "
                f"{item['pair_count']} | {loo_text} | {positive_text} |"
            )
        lines.extend([
            "",
            "Сводные значения — описательные медианы по слоям, а не отдельные тесты гипотез.",
            "Подробные метрики каждого слоя и контраста находятся в counterfactual_metrics.csv.",
            "",
        ])
    else:
        lines.extend([str(cf_summary.get("message", "Парные контрасты недоступны.")), ""])
    lines.extend([
        "",
        "## Ограничения",
        "",
        "95% интервал — описательный bootstrap по отложенным группам, а не "
        "гарантия статистической значимости. Выбор лучшего слоя после просмотра "
        "всех слоёв создаёт риск оптимизма; нужна независимая подтверждающая выборка. "
        "В парном анализе leave-one-domain-out фолды перекрываются, поэтому bootstrap "
        "интервал по этим фолдам является только описательным. Sign-flip тест также "
        "остаётся исследовательским контролем, а не доказательством причинности.",
        "",
        summary["warning"],
        "",
    ])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze saved hidden-state activations using grouped ridge probes."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=10.0)
    args = parser.parse_args()
    started = time.monotonic()

    if not args.run_dir.is_dir():
        emit("Папка исходного запуска не найдена.")
        return 2
    activation_path = args.run_dir / "activations.npz"
    manifest_path = args.run_dir / "scenario_manifest.json"
    if not activation_path.is_file() or not manifest_path.is_file():
        emit("В выбранном запуске отсутствуют activations.npz или scenario_manifest.json.")
        return 2

    try:
        emit("Читаю исходные активации. Файлы эксперимента не изменяются.", phase="loading")
        with np.load(activation_path, allow_pickle=False) as archive:
            if "hidden_states" not in archive:
                raise ValueError("В NPZ отсутствует массив hidden_states.")
            activations = archive["hidden_states"]

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, list):
            raise ValueError("scenario_manifest.json должен содержать список сценариев.")
        if not np.isfinite(args.alpha) or args.alpha <= 0:
            raise ValueError("Параметр ridge alpha должен быть положительным числом.")

        emit(
            f"Найдено {len(manifest)} сценариев и {activations.shape[1]} hidden states. "
            "Считаю grouped linear probes по слоям…",
            phase="analysis",
        )
        def report_layer(current: int, total: int, message: str) -> None:
            emit(
                message,
                phase="analysis",
                progress=current,
                total=total,
            )

        # No model is loaded and no GPU is required: analysis reads the saved array.
        metrics, counterfactual_metrics, summary = analyze_activations(
            activations,
            manifest,
            alpha=args.alpha,
            progress_callback=report_layer,
        )

        emit("Сохраняю отчёт, CSV и сводку…", phase="saving")
        _write_report(args.output, args.run_dir, metrics, summary, counterfactual_metrics)
        metadata = {
            "source_run": str(args.run_dir),
            "source_activation_file": str(activation_path),
            "created_at": time.time(),
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "summary": summary,
            "files": ["analysis_summary.json", "layer_metrics.csv", "counterfactual_metrics.csv", "report.md"],
        }
        (args.output / "analysis.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        emit(
            f"Анализ завершён. Отчёт сохранён: {args.output}",
            phase="completed",
            summary=summary,
        )
        return 0
    except Exception as exc:
        emit(f"Ошибка анализа: {type(exc).__name__}: {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
