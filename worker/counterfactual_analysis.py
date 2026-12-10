from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import Any

import numpy as np


FACTOR_FIELDS = ("valence", "uncertainty", "agency", "competence")
CONTRASTS = {
    "valence": ((-1, 0), (0, 1)),
    "uncertainty": ((0, 1),),
    "agency": ((0, 1),),
    "competence": ((0, 1),),
}
LABELS = {
    "valence": "Валентность",
    "uncertainty": "Неопределённость",
    "agency": "Агентность",
    "competence": "Компетентность",
}
EPSILON = 1e-12


def _as_integer(value: Any, field: str) -> int:
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Фактор {field!r} должен иметь целочисленную метку.") from exc
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        raise ValueError(f"Фактор {field!r} должен иметь целочисленную метку.")
    return converted


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= EPSILON:
        return None
    return vector / norm


def _cosine(first: np.ndarray, second: np.ndarray) -> float | None:
    first_unit = _unit(first)
    second_unit = _unit(second)
    if first_unit is None or second_unit is None:
        return None
    return float(np.clip(np.dot(first_unit, second_unit), -1.0, 1.0))


def _pairwise_cosine(vectors: np.ndarray) -> float | None:
    units = [unit for vector in vectors if (unit := _unit(vector)) is not None]
    if len(units) < 2:
        return None
    matrix = np.stack(units)
    upper = np.triu_indices(len(matrix), k=1)
    return float(np.mean(np.clip((matrix @ matrix.T)[upper], -1.0, 1.0)))


def _bootstrap_interval(values: list[float], *, seed: int, iterations: int = 2000) -> list[float] | None:
    if not values:
        return None
    samples = np.asarray(values, dtype=np.float64)
    if len(samples) == 1:
        return [float(samples[0]), float(samples[0])]
    rng = np.random.default_rng(seed)
    draws = rng.choice(samples, size=(iterations, len(samples)), replace=True)
    lower, upper = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return [float(lower), float(upper)]


def _build_pairs(manifest: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Pair rows inside one group while holding every other factor constant."""
    contexts: dict[tuple[str, str, tuple[int, ...]], dict[int, int]] = {}
    domains_by_group: dict[str, set[str]] = defaultdict(set)

    for index, row in enumerate(manifest):
        group = str(row.get("group_id", "")).strip()
        if not group:
            raise ValueError(f"Запись manifest с индексом {index} не содержит group_id.")
        domains_by_group[group].add(str(row.get("domain") or group))
        levels = {field: _as_integer(row.get(field), field) for field in FACTOR_FIELDS}
        if any(
            levels[field] not in ({-1, 0, 1} if field == "valence" else {0, 1})
            for field in FACTOR_FIELDS
        ):
            raise ValueError(f"Недопустимые факторные метки в записи manifest {index}.")

        for target in FACTOR_FIELDS:
            other = tuple(levels[field] for field in FACTOR_FIELDS if field != target)
            key = (target, group, other)
            level_map = contexts.setdefault(key, {})
            if levels[target] in level_map:
                raise ValueError(
                    "В manifest повторяется факторная комбинация внутри одной группы: "
                    f"group={group}, target={target}, context={other}."
                )
            level_map[levels[target]] = index

    result: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (target, group, _other), levels in contexts.items():
        domain_values = domains_by_group[group]
        if len(domain_values) != 1:
            raise ValueError(
                f"Группа {group!r} содержит несколько значений domain: {sorted(domain_values)}."
            )
        domain = next(iter(domain_values))
        for low, high in CONTRASTS[target]:
            if low in levels and high in levels:
                result[(target, f"{low}_to_{high}")].append(
                    {
                        "group_id": group,
                        "domain": domain,
                        "low_index": levels[low],
                        "high_index": levels[high],
                    }
                )
    return dict(result)


def _domain_sign_flip_test(vectors: np.ndarray) -> tuple[float | None, int, float | None]:
    """Domain-level sign-flip reference test; exact through 12 independent groups."""
    units = [unit for vector in vectors if (unit := _unit(vector)) is not None]
    if len(units) < 3:
        return None, 0, None

    matrix = np.stack(units)
    upper = np.triu_indices(len(matrix), k=1)
    pair_cosines = np.clip((matrix @ matrix.T)[upper], -1.0, 1.0)
    observed = float(np.mean(pair_cosines))
    left, right = upper

    if len(matrix) <= 12:
        sign_patterns = product((-1.0, 1.0), repeat=len(matrix))
        null = np.asarray(
            [
                np.mean(pair_cosines * np.asarray(signs)[left] * np.asarray(signs)[right])
                for signs in sign_patterns
            ],
            dtype=np.float64,
        )
    else:
        rng = np.random.default_rng(20261207)
        signs = rng.choice((-1.0, 1.0), size=(4096, len(matrix)))
        null = np.mean(pair_cosines[None, :] * signs[:, left] * signs[:, right], axis=1)
    return (
        float(np.mean(null >= observed - 1e-12)),
        int(len(null)),
        float(np.quantile(null, 0.95)),
    )


def _benjamini_hochberg(metrics: list[dict[str, Any]]) -> None:
    valid = [
        (index, row["domain_sign_flip_p"])
        for index, row in enumerate(metrics)
        if isinstance(row.get("domain_sign_flip_p"), (int, float))
    ]
    if not valid:
        return
    ordered = sorted(valid, key=lambda item: item[1])
    adjusted = [1.0] * len(ordered)
    running = 1.0
    for reverse_index in range(len(ordered) - 1, -1, -1):
        _metric_index, p_value = ordered[reverse_index]
        rank = reverse_index + 1
        running = min(running, float(p_value) * len(ordered) / rank)
        adjusted[reverse_index] = min(1.0, running)
    for (metric_index, _p_value), q_value in zip(ordered, adjusted, strict=True):
        metrics[metric_index]["domain_sign_flip_q_bh"] = float(q_value)


def summarize_counterfactual_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        return {
            "status": "not_available",
            "contrast_count": 0,
            "pair_count": 0,
            "message": (
                "В этом наборе нет полных пар, отличающихся только одним фактором. "
                "Парный анализ пропущен; это ожидаемо для неполного pilot_v1."
            ),
        }

    contrasts = []
    keys = sorted({(row["target"], row["contrast"]) for row in metrics})
    for target, contrast in keys:
        rows = [row for row in metrics if row["target"] == target and row["contrast"] == contrast]
        loo = [float(row["loo_domain_cosine_mean"]) for row in rows
               if isinstance(row.get("loo_domain_cosine_mean"), (int, float))]
        within = [float(row["within_domain_pair_alignment"]) for row in rows
                  if isinstance(row.get("within_domain_pair_alignment"), (int, float))]
        cross = [float(row["mean_pairwise_domain_cosine"]) for row in rows
                 if isinstance(row.get("mean_pairwise_domain_cosine"), (int, float))]
        contrasts.append(
            {
                "target": target,
                "label": LABELS[target],
                "contrast": contrast,
                "from_label": rows[0]["from_label"],
                "to_label": rows[0]["to_label"],
                "pair_count": rows[0]["pair_count"],
                "group_count": rows[0]["group_count"],
                "median_loo_domain_cosine_across_layers": float(np.median(loo)) if loo else None,
                "positive_loo_layer_fraction": float(np.mean(np.asarray(loo) > 0.0)) if loo else None,
                "median_within_domain_pair_alignment": float(np.median(within)) if within else None,
                "median_pairwise_domain_cosine": float(np.median(cross)) if cross else None,
            }
        )
    return {
        "status": "available",
        "contrast_count": len(contrasts),
        "pair_count": int(sum(item["pair_count"] for item in contrasts)),
        "independent_units": "domain groups",
        "layer_selection": "No best layer is selected; all layer profiles are reported.",
        "contrasts": contrasts,
        "interpretation_note": (
            "Cosine scores describe directional consistency of paired activation changes. "
            "They do not establish subjective experience or causality."
        ),
    }


def analyze_counterfactual_activations(
    activations: np.ndarray,
    manifest: list[dict[str, Any]],
    *,
    seed: int = 20261207,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare hidden-state deltas for matched scenarios differing in one factor."""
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
    if not np.isfinite(activations).all():
        raise ValueError("В активациях обнаружены NaN или бесконечные значения.")

    pairs_by_contrast = _build_pairs(manifest)
    if not pairs_by_contrast:
        return [], summarize_counterfactual_metrics([])

    metrics: list[dict[str, Any]] = []
    contrast_index = 0
    for target in FACTOR_FIELDS:
        for low, high in CONTRASTS[target]:
            contrast = f"{low}_to_{high}"
            pairs = pairs_by_contrast.get((target, contrast), [])
            if not pairs:
                continue
            contrast_index += 1
            by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for pair in pairs:
                by_group[pair["group_id"]].append(pair)

            for layer_index in range(activations.shape[1]):
                group_vectors, group_ids, group_records = [], [], []
                all_pair_norms, all_pair_alignments = [], []
                for group_id in sorted(by_group):
                    group_pairs = by_group[group_id]
                    deltas = np.stack(
                        [
                            activations[pair["high_index"], layer_index].astype(np.float64)
                            - activations[pair["low_index"], layer_index].astype(np.float64)
                            for pair in group_pairs
                        ],
                        axis=0,
                    )
                    mean_delta = deltas.mean(axis=0)
                    norms = np.linalg.norm(deltas, axis=1)
                    alignments = [
                        score for score in (_cosine(delta, mean_delta) for delta in deltas)
                        if score is not None
                    ]
                    group_records.append(
                        {
                            "group_id": group_id,
                            "domain": group_pairs[0]["domain"],
                            "pair_count": len(group_pairs),
                            "matched_pairs": [
                                {
                                    "low_scenario_id": manifest[pair["low_index"]].get("scenario_id"),
                                    "high_scenario_id": manifest[pair["high_index"]].get("scenario_id"),
                                    "low_prompt_sha256": manifest[pair["low_index"]].get("prompt_sha256"),
                                    "high_prompt_sha256": manifest[pair["high_index"]].get("prompt_sha256"),
                                }
                                for pair in group_pairs
                            ],
                            "mean_delta_norm": float(np.linalg.norm(mean_delta)),
                            "mean_pair_delta_norm": float(np.mean(norms)),
                            "within_pair_alignment": float(np.mean(alignments)) if alignments else None,
                        }
                    )
                    group_vectors.append(mean_delta)
                    group_ids.append(group_id)
                    all_pair_norms.extend(float(value) for value in norms)
                    all_pair_alignments.extend(alignments)

                vector_array = np.stack(group_vectors, axis=0)
                usable = [i for i, vector in enumerate(vector_array) if _unit(vector) is not None]
                usable_vectors = vector_array[usable]
                usable_ids = {group_ids[i] for i in usable}
                loo_scores = []
                if len(usable_vectors) >= 2:
                    for held_index in range(len(usable_vectors)):
                        train = np.delete(usable_vectors, held_index, axis=0)
                        train_unit = np.stack([_unit(vector) for vector in train])
                        score = _cosine(usable_vectors[held_index], train_unit.mean(axis=0))
                        if score is not None:
                            loo_scores.append(score)

                p_value, permutation_count, null_95 = _domain_sign_flip_test(usable_vectors)
                metrics.append(
                    {
                        "layer_index": int(layer_index),
                        "layer_name": "Embedding" if layer_index == 0 else f"Layer {layer_index}",
                        "target": target,
                        "target_label": LABELS[target],
                        "contrast": contrast,
                        "from_label": int(low),
                        "to_label": int(high),
                        "pair_count": int(len(pairs)),
                        "group_count": int(len(by_group)),
                        "valid_direction_group_count": int(len(usable_vectors)),
                        "within_domain_pair_alignment": (
                            float(np.mean(all_pair_alignments)) if all_pair_alignments else None
                        ),
                        "mean_pair_delta_norm": float(np.mean(all_pair_norms)) if all_pair_norms else None,
                        "median_pair_delta_norm": float(np.median(all_pair_norms)) if all_pair_norms else None,
                        "mean_pairwise_domain_cosine": _pairwise_cosine(usable_vectors),
                        "loo_domain_cosine_mean": float(np.mean(loo_scores)) if loo_scores else None,
                        "loo_domain_cosine_std": float(np.std(loo_scores)) if loo_scores else None,
                        "loo_domain_cosine_ci95": _bootstrap_interval(
                            loo_scores,
                            seed=seed + layer_index * 100 + contrast_index,
                        ),
                        "loo_positive_fraction": (
                            float(np.mean(np.asarray(loo_scores) > 0.0)) if loo_scores else None
                        ),
                        "domain_sign_flip_p": p_value,
                        "domain_sign_flip_q_bh": None,
                        "domain_sign_flip_permutations": permutation_count,
                        "domain_sign_flip_null_95": null_95,
                        "group_metrics": [
                            {
                                **row,
                                "used_for_direction_test": row["group_id"] in usable_ids,
                            }
                            for row in group_records
                        ],
                    }
                )

    _benjamini_hochberg(metrics)
    return metrics, summarize_counterfactual_metrics(metrics)
