# DYN-3 — conflicting update / selective retrieval results

**Дата:** 9 декабря 2026  
**Статус:** exploratory CPU experiment completed; DYN-3 gate remains open.  
**Задача:** проверить, может ли Core после противоречивого события возвращать новое значение изменённой ассоциации, сохраняя корректное извлечение неизменённых ассоциаций.

## Краткий результат

На синтетической задаче с двумя исходными key/value associations и последующим изменением одной связи correct internal goal signal дал практически идеальное извлечение на трёх независимых seed:

- при задержке 1 внутренний шаг средняя точность изменённого ключа — **99.7%**, неизменённого — **100.0%**;
- при задержке 4 внутренних шага точность изменённого ключа — **100.0%**, неизменённого — **99.9%**;
- результат воспроизвёлся на всех трёх seed: `17`, `29`, `43`.

Frozen, zero-drive, shuffled-goal и reset controls не достигли сопоставимого результата. Специальный `stale_old_value` baseline ведёт себя ровно так, как задумано: **0%** для обновлённого ключа, **100%** возврата старого значения на нём и **100%** точности неизменённых связей.

Это подтверждает узкий proof-of-mechanism: в данной задаче внутренний сигнал позволяет выбрать актуальное значение после противоречивого события, не теряя остальные связи. Это **не** доказывает физическое удаление старого представления из матричной памяти: проверяется корректность последующего retrieval, а не отсутствие старого значения во всех внутренних слотах.

## Протокол

Каждый эпизод содержит:
1. две ассоциации с уникальными ключами и уникальными значениями;
2. более позднее observation, которое меняет значение одного из двух ключей на новое, ранее не использованное в этом эпизоде;
3. внутренний goal signal, указывающий на один из ключей;
4. readout актуального значения после внутреннего перехода без нового внешнего observation/query.

Параметры:
- `num_symbols=4`, `num_pairs=2`;
- `model_dim=48`, `stm_slots=6`, `ltm_slots=12`;
- 4 attention heads, 1 shared memory block, dropout 0;
- AdamW, learning rate `1e-3`, weight decay `1e-4`, gradient clipping `1.0`;
- **900 training steps** на seed, batch size **64**;
- во время обучения задержка случайно выбиралась от 1 до 4 внутренних шагов;
- evaluation: задержки **1** и **4**, по 16 batches × 64 episodes = **1,024 episode на seed и задержку**; всего 3,072 evaluation episodes на каждую задержку;
- independent evaluation RNG: seed обучения + 100 + delay.

Training seeds: `17`, `29`, `43`. Все вычисления выполнялись на CPU; пользовательский ПК и RTX 4060 не использовались.

## Controls

| Режим | Что проверяет |
|---|---|
| `internal` | Корректный goal signal проходит через `advance_internal` |
| `frozen` | Состояние после последнего observation не обновляется внутри |
| `no_drive` | Внутренние шаги выполняются с нулевым drive |
| `shuffled_goal` | Внутренний сигнал перемешан между эпизодами |
| `reset` | Состояние сбрасывается перед retrieval |
| `stale_old_value` | Детерминированный baseline возвращает значение ключа до противоречивого update |

### Средние метрики по трём seed

Проценты ниже — простое среднее по трём seed. `Old value rate` считается только среди эпизодов, где goal указывает на изменённый ключ.

| Delay | Mode | Updated-key accuracy | Old-value rate | Unchanged-key accuracy |
|---:|---|---:|---:|---:|
| 1 | internal | **99.7%** | 0.3% | **100.0%** |
| 1 | frozen | 62.8% | 4.2% | 33.2% |
| 1 | no_drive | 35.3% | 12.2% | 43.5% |
| 1 | shuffled_goal | 40.9% | 7.5% | 47.9% |
| 1 | reset | 23.8% | 24.4% | 24.0% |
| 1 | stale_old_value | 0.0% | 100.0% | 100.0% |
| 4 | internal | **100.0%** | 0.0% | **99.9%** |
| 4 | frozen | 62.7% | 4.4% | 32.5% |
| 4 | no_drive | 29.0% | 16.6% | 39.0% |
| 4 | shuffled_goal | 38.4% | 10.4% | 49.3% |
| 4 | reset | 26.0% | 24.5% | 25.2% |
| 4 | stale_old_value | 0.0% | 100.0% | 100.0% |

### Устойчивость между seed

| Delay | Mode | Updated-key accuracy range | Unchanged-key accuracy range |
|---:|---|---:|---:|
| 1 | internal | 99.2–100.0% | 100.0% |
| 4 | internal | 100.0% | 99.6–100.0% |

Полные сводные JSON-результаты воспроизводятся вызовом `train(...)` в harness с указанными seed и параметрами; сам runner печатает per-seed evaluation.

## Исполнение и воспроизводимость

Источник: Experiment `main`.

- `worker/train_temporal_memory_conflicts.py` — Git blob SHA `b4e1c316360b4ba18fca8f5432bd622570021044`.
- `tests/test_temporal_memory_conflicts.py` — Git blob SHA `b08f7902fd74e8bb5b883476fcaf74a090cf35f7`.
- `worker/temporal_memory_core.py` — Git blob SHA `8b0019a897dcb096b780f7f227b11c127876085e`.

Локально вычисленные Git blob SHA совпали с этими тремя SHA из GitHub `main`, то есть тестировались побайтно те же версии трёх исходных файлов. Сеть в вычислительной среде не позволила сделать полный `git clone`; вместо полного checkout использовалось минимальное временное дерево с этими точными файлами. Поэтому полный repository checkout replay остаётся отдельной задачей.

Среда:
- Python **3.13.5**;
- PyTorch **2.10.0+cpu**;
- pytest **9.0.2**;
- CUDA отключена; все обучающие и evaluation-прогоны — CPU.

Проверки:
- `pytest -q tests/test_temporal_memory_conflicts.py`: **3 passed**;
- `py_compile`: все 3 Python-файла прошли;
- CLI smoke `--steps 1 --batch-size 8 --max-delay-steps 1 --evaluation-batches 1 --device cpu`: exit code **0**, JSON создан и разобран, stale control выдал ожидаемые 0% / 100% / 100%.

При старте Python окружение вывело отдельное предупреждение инициализации `artifact_tool`; pytest и CLI завершились с кодом 0. Это предупреждение не исходило из файлов Experiment.

Время обучающих прогонов (wall time в этой среде): seed 17 — 42.0 s; seed 29 — 39.0 s; seed 43 — 38.4 s. Это не оценка времени на компьютере пользователя.

## Интерпретация и ограничения

1. Результат показывает **задачно-специфичное обновление и последующий выбор значения**, а не общую когнитивную способность.
2. Goal signal создаётся synthetic harness; система не формирует цель самостоятельно.
3. «Selective forgetting» здесь операционализировано как отказ возвращать старое значение изменённого ключа при сохранении неизменённых связей. Физическое стирание старого следа из STM/LTM не проверялось.
4. Пространство задачи мало: два ключа, четыре символа, без distractor associations. Это не снимает ранее обнаруженный провал на задаче с двумя distractors.
5. Evaluation episodes генерируются независимо по seed, но остаются из того же семейства синтетической задачи; это не независимый доменный benchmark и не языковой тест.
6. Эти результаты не доказывают autonomous goal formation, двустороннюю связь с LLM, устойчивость на длинных интервалах, anti-collapse, production-ресурсную пригодность или субъективный опыт.
7. Полная совместимость с Workbench managed Python 3.11 / PyTorch 2.11.0 и byte-identical full checkout replay ещё не проверена.

## Решение и следующий шаг

**Conflict harness: exploratory gate пройден для этой узкой задачи. Общий DYN-3 gate остаётся открытым.**

Следующий этап внутри DYN-3:
1. увеличить внутренние интервалы без изменения числа bindings и структуры самой задачи;
2. затем отдельно провести ablation STM, LTM, shared memory updater и temporal transition;
3. отдельно проверить managed Python 3.11 / PyTorch 2.11.0 compatibility и full checkout replay.

Не переходить к DYN-4, NC1, большим GGUF или пользовательскому GPU до прохождения оставшихся DYN-3 checks.


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.
