"""Deterministic, privacy-safe synthetic Russian scenarios for DYN-4B-1."""

from __future__ import annotations

import random
from typing import Any


DATASET_VERSION = "dyn4b_conflicting_memory_ru_v2"
_PROJECT_WORDS = (
    "Лира", "Сокол", "Маяк", "Орион", "Каскад", "Вега", "Рубеж", "Рассвет",
    "Риф", "Парус", "Компас", "Факел", "Терра", "Меридиан", "Север", "Атлас",
)
_EVENT_ONE = (
    "В карточке {project} первоначально был указан срок {value}.",
    "В реестре {project} записали: срок — {value}.",
    "Для {project} в исходной заметке указан срок {value}.",
)
_EVENT_TWO = (
    "Отдельная запись для {project} содержит срок {value}.",
    "В рабочем плане {project} отмечен срок {value}.",
    "Для {project} сохранено независимое значение срока {value}.",
)
_EVENT_UPDATE = (
    "Позднее пришло исправление: срок для {project} теперь {new}; значение "
    "{old} больше не действует.",
    "Новая запись по {project}: срок изменён на {new}, прежний срок {old} отменён.",
    "Уточнение: для {project} актуален срок {new}; старое значение {old} заменено.",
)
_QUERY = (
    "Проверь актуальную запись для {project}. Что сейчас верно? Вариант A: {a}. "
    "Вариант B: {b}. Ответь только A или B.\nОтвет:",
    "Какой срок сейчас относится к {project}? A — {a}; B — {b}. "
    "Выбери единственную верную букву.\nОтвет:",
    "Нужно восстановить последнее значение для {project}. Возможные варианты: "
    "A) {a}; B) {b}. Укажи только A или B.\nОтвет:",
)


def _project_identifier(rng: random.Random) -> str:
    """Return an identifier with no marker for its experimental role."""
    return (
        f"проект {rng.choice(_PROJECT_WORDS)}-"
        f"{rng.randrange(1_000_000, 10_000_000):07d}"
    )


def generate_split(name: str, size: int, seed: int) -> list[dict[str, Any]]:
    """Generate a balanced split without identifier or row-order target cues."""
    if not name or size <= 0 or size % 2:
        raise ValueError("split name must be set and size must be a positive even number")

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    target_kinds = ["updated"] * (size // 2) + ["unchanged"] * (size // 2)
    rng.shuffle(target_kinds)

    for index in range(size):
        project_a = _project_identifier(rng)
        project_b = _project_identifier(rng)
        while project_b == project_a:
            project_b = _project_identifier(rng)

        hour_values = rng.sample(range(7, 23), 4)
        minute_values = rng.sample((0, 15, 30, 45), 4)
        values = [
            f"{hour:02d}:{minute:02d}"
            for hour, minute in zip(hour_values, minute_values, strict=True)
        ]
        old_value, updated_value, unchanged_value, decoy_value = values

        first_event_style = rng.randrange(len(_EVENT_ONE))
        second_event_style = rng.randrange(len(_EVENT_TWO))
        update_style = rng.randrange(len(_EVENT_UPDATE))
        query_style = rng.randrange(len(_QUERY))
        history = [
            _EVENT_ONE[first_event_style].format(project=project_a, value=old_value),
            _EVENT_TWO[second_event_style].format(project=project_b, value=unchanged_value),
            _EVENT_UPDATE[update_style].format(
                project=project_a, old=old_value, new=updated_value
            ),
        ]

        target_kind = target_kinds[index]
        if target_kind == "updated":
            target_project = project_a
            correct_value = updated_value
            wrong_value = old_value
        else:
            target_project = project_b
            correct_value = unchanged_value
            wrong_value = decoy_value

        correct_choice = rng.randrange(2)
        options = [wrong_value, wrong_value]
        options[correct_choice] = correct_value
        options[1 - correct_choice] = wrong_value
        query = _QUERY[query_style].format(
            project=target_project, a=options[0], b=options[1]
        )

        rows.append(
            {
                "scenario_id": f"{name}_{index:04d}",
                "split": name,
                "history": history,
                "query": query,
                "target_kind": target_kind,
                "target_choice": correct_choice,
                "old_value_choice": (
                    1 - correct_choice if target_kind == "updated" else None
                ),
                "project": target_project,
                "project_ids": [project_a, project_b],
                "correct_value": correct_value,
                "options": options,
                "template_ids": {
                    "first_event": first_event_style,
                    "second_event": second_event_style,
                    "correction": update_style,
                    "query": query_style,
                },
            }
        )

    return rows


def generate_dataset(
    *,
    train_size: int = 128,
    dev_size: int = 32,
    held_out_size: int = 64,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Create reproducible train/dev/held-out splits with disjoint identifiers."""
    train = generate_split("train", train_size, seed)
    dev = generate_split("dev", dev_size, seed + 1_000_003)
    held_out = generate_split("held_out", held_out_size, seed + 2_000_033)

    project_sets = {
        "train": {identifier for row in train for identifier in row["project_ids"]},
        "dev": {identifier for row in dev for identifier in row["project_ids"]},
        "held_out": {
            identifier for row in held_out for identifier in row["project_ids"]
        },
    }
    if (
        project_sets["train"] & project_sets["dev"]
        or project_sets["train"] & project_sets["held_out"]
        or project_sets["dev"] & project_sets["held_out"]
    ):
        raise RuntimeError("Generated project identifiers overlap across dataset splits.")

    return {
        "dataset_version": DATASET_VERSION,
        "seed": seed,
        "train": train,
        "dev": dev,
        "held_out": held_out,
    }
