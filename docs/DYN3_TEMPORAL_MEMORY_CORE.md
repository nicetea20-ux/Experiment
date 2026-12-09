# DYN-3 — Temporal Memory Core: prototype v0.1

**Дата:** 9 декабря 2026 года  
**Статус:** prototype v0.1 и CPU harness реализованы. На 4 и 6 associations внутренний goal signal улучшает retrieval при достаточном training budget; результат чувствителен к seed. Парный тест LTM 12 → 24 не дал стабильного выигрыша. Добавление двух distractor bindings привело к провалу retrieval на всех трёх seed. DYN-3 gate остаётся открытым.  
**Репозиторий:** [nicetea20-ux/Experiment](https://github.com/nicetea20-ux/Experiment)

## 1. Назначение

Это первый исполняемый прототип выбранной траектории variant B: центральная языковая модель + интегрированный temporal-memory neural circuit.

Он реализует собственную, небольшую архитектуру, вдохновлённую разделением STM/LTM в [Continuous Memory Machines](https://arxiv.org/abs/2610.07907) и явным time-dependent state transition из CfC/LTC. Код CMM не копируется и не подключается как dependency.

Прототип намеренно не является LLM, не содержит production identity/memory logic и не заявляет наличие когнитивной деятельности или сознания. Его задача сейчас — дать тестируемую основу для сохранения, продолжения и внутреннего обновления общего состояния.

## 2. Файлы

- [worker/temporal_memory_core.py](https://github.com/nicetea20-ux/Experiment/blob/main/worker/temporal_memory_core.py) — PyTorch-модуль.
- [tests/test_temporal_memory_core.py](https://github.com/nicetea20-ux/Experiment/blob/main/tests/test_temporal_memory_core.py) — CPU unit tests для состояния/динамики.
- [worker/train_temporal_memory.py](https://github.com/nicetea20-ux/Experiment/blob/main/worker/train_temporal_memory.py) — headless synthetic training/evaluation harness.
- [tests/test_temporal_memory_training.py](https://github.com/nicetea20-ux/Experiment/blob/main/tests/test_temporal_memory_training.py) — тесты генератора эпизодов и training smoke.
- [worker/train_temporal_memory_distractors.py](https://github.com/nicetea20-ux/Experiment/blob/main/worker/train_temporal_memory_distractors.py) — отдельный CPU-first runner для шести целевых и двух distractor bindings, с random / distractors-first / distractors-last ordering.
- [tests/test_temporal_memory_distractors.py](https://github.com/nicetea20-ux/Experiment/blob/main/tests/test_temporal_memory_distractors.py) — тесты уникальности связей, соответствия goal→target, позиционирования distractors и training smoke.
- [DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md](https://github.com/nicetea20-ux/Experiment/blob/main/docs/DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md) — первичный 2-binding отчёт.
- [DYN3_CAPACITY_SCALING_RESULTS.md](https://github.com/nicetea20-ux/Experiment/blob/main/docs/DYN3_CAPACITY_SCALING_RESULTS.md) — 4/6 bindings, training budget, LTM ablation и distractor robustness.
- [TRAJECTORY_NEURAL_CORE.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md) — каноническая траектория.

## 3. Состав состояния

`TemporalMemoryState` переносится между шагами и содержит:

| Поле | Форма | Назначение |
|---|---|---|
| `active` | [B, D] | Активное интегрированное состояние |
| `short_term` | [B, M, D] | Кратковременная матричная память |
| `long_term` | [B, L, D] | Долговременная матричная память |
| `elapsed` | [B, 1] | Накопленное время |
| `signature` | строка | Проверка совместимости схемы состояния с конфигурацией core |

STM и LTM совместно обрабатываются одним набором memory-transformer blocks. На каждом шаге активное состояние, LTM и обновлённая STM соединяются в общую последовательность; self-attention и feed-forward блоки обновляют все три части. Это архитектурный reference CMM, а не копирование его исходной реализации.

## 4. Два пути обновления

### 4.1 Внешнее событие

`advance_observation(state, observation, delta_t)`

Принимает embedding наблюдения, добавляет его в STM и передаёт все части состояния через общий memory updater и temporal transition.

### 4.2 Внутренний шаг без внешнего observation

`advance_internal(state, internal_drive=None, delta_t=...)`

Не принимает текст, токены или observation. Вместо них используется внутренний сигнал — например, в будущем это могут быть кодированные активные цели, неопределённость, prediction error или конфликт представлений. При отсутствии явного сигнала используется обучаемый endogenous default drive.

Временной переход реализован как learned candidate + положительная time constant:

`τ = softplus(g([h, u, log(1 + Δt)])) + τ_min`

`h_next = exp(-Δt / τ) · h + (1 - exp(-Δt / τ)) · candidate(h, u, Δt)`

Это делает зависимость от предыдущего состояния, внутреннего сигнала и elapsed time явной. Сам факт изменения `h` ещё не означает полезного мышления: параметры пока не обучены на когнитивных задачах, поэтому обновление может быть неинформативным, затухающим или сходиться к attractor.

## 5. Интеграция и checkpoint

- `read_context(state, query=None)` возвращает контекстное представление через attention к общей STM/LTM памяти. Это точка подключения будущего двустороннего языкового adapter.

### 5.1. Checkpoint динамического состояния

- `TemporalMemoryState.detached_checkpoint()` сериализует recurrent state в CPU tensors без autograd history.
- `restore_state(checkpoint)` проверяет schema signature, версии и формы.
- Этот checkpoint хранит **только динамическое состояние**, не веса модели. Signature защищает от несовместимых размеров/гиперпараметров, но не является fingerprint обученных весов.
- Для восстановления динамического состояния между процессами нужна совместимая версия весов Core отдельно.

### 5.2. Checkpoint обученных весов conflicting-update runner

В `worker/train_temporal_memory_conflicts.py` добавлен отдельный bundle для повторной оценки уже обученного Core:

- `--checkpoint-output PATH` сохраняет веса Core и readout (`state_dict`), архитектурную конфигурацию, training metadata, формат версии и Core signature.
- Тензоры сохраняются на CPU; запись выполняется через временный файл с последующей атомарной заменой.
- `--checkpoint PATH` загружает bundle, проверяет версию/конфигурацию и запускает **только evaluation**. Обучающий цикл и optimizer не создаются.
- Загрузка использует `torch.load(..., weights_only=True)`; несовместимые версии, сигнатуры и формы весов отклоняются.
- Сохранённые bundle не содержат optimizer state и поэтому **не предназначены для продолжения обучения**. Это компактная точка воспроизводимой inference/evaluation, а не полный snapshot состояния приложения.
- Checkpoint хранится локально по указанному пути и не коммитится в Git. Рекомендуемое место — локальная папка run/artifacts Workbench.
- Добавлены тесты на round-trip (метрики evaluation-only должны совпасть с исходным запуском) и отказ от неподдерживаемой версии формата.

**Ограничение истории:** веса трёх прежних conflicting-update runs не сохранялись; одних JSON-метрик недостаточно, чтобы восстановить их параметры. Первый новый checkpoint был создан в ограниченном pilot run (seed 17, 900 steps, batch 16) и остался локальным. Повторный запуск CLI в evaluation-only режиме дал полностью идентичный JSON evaluation. Бинарные веса в Git не коммитились.

SQLite остаётся источником проверяемых событий, provenance и долговременных эпизодов. Neural STM/LTM не заменяют durable application memory.

## 6. Проверки

В тестах проверяются:

1. Размеры всех частей состояния и обновление после observation.
2. Внутренний шаг без observation и сохранность исходного state.
3. Различие траекторий при разных internal drives и разных `delta_t`.
4. Внутренний шаг с learned default drive без аргумента observation.
5. Точный round-trip checkpoint/restore и rejection неизвестной версии.
6. Readout из STM/LTM и влияние query.
7. Наличие конечных градиентов через memory updater и temporal transition.
8. Отказ на некорректных формах, времени, dtype/device и несовместимой конфигурации.

**Ранее выполненные локальные проверки Core:** 14 tests passed на CPU в отдельной среде Python 3.13.5 / PyTorch 2.10.0+cpu.

**Актуальная targeted regression после добавления DYN-4A controls и direct-file launcher fix:** четыре DYN-specific test modules — **24 passed за 6.45 секунды** на Python 3.13.5 / PyTorch 2.10.0+cpu. Проверены Core, training, distractor, conflicting-update, checkpoint round-trip, rejection несовместимой версии, наличие shuffled-state/random-state controls и запуск worker как файла из посторонней рабочей папки. Все три целевых source blobs побайтно совпали с GitHub main:
- runner: `b33354eab037594a11d4895af67a2801485a8153`;
- tests: `6ff6cd4abf3e5b7cad4d43009f5990d5ca3ddc33`;
- Core: `8b0019a897dcb096b780f7f227b11c127876085e`.

Research CI на commit `4ef0949` прошёл syntax, Ruff и общий набор (31 passed), но 4 PyTorch-dependent test modules были skipped, потому что CI не устанавливает PyTorch. Supported Workbench Python 3.11 / PyTorch 2.11.0 runtime и пользовательская RTX 4060 в этих тестах не использовались. Это ограничение остаётся открытым.

## 7. Предварительный no-external-query associative retrieval

Для первого обучающего эксперимента создан отдельный harness: [train_temporal_memory.py](https://github.com/nicetea20-ux/Experiment/blob/main/worker/train_temporal_memory.py). Полный протокол и цифры: [DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md](https://github.com/nicetea20-ux/Experiment/blob/main/docs/DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md).

В задаче система получает две случайные уникальные key/value ассоциации как observations. После записи нового внешнего запроса нет. Выбор целевого ключа подаётся как endogenous one-hot drive только через `advance_internal`. Результат считывается из текущего состояния через `read_context`. Сравниваются correct internal goal, frozen, zero drive, shuffled goal и reset.

**Простая задача: 4 символа, 2 ассоциации, 3 независимых seed, 500 train steps.** На отложенных случайных эпизодах correct internal goal дал 95.9–100% при 1/4 internal steps; frozen/zero/shuffled controls — примерно 45–52%; reset — 22–26% (chance 25%).

**Усложнённая задача: 8 символов, 4 ассоциации, seed 1234, 500 steps.** Correct internal goal дал только 24–26% при chance 12.5%; frozen/zero/shuffled controls оказались в районе 21.6–24.5%, reset — 13–15%. Преимущество пока небольшое.

**Интерпретация:** это предварительное доказательство, что обученный core может использовать внутренний goal signal для выбора сохранённой ассоциации без нового внешнего query token на простой задаче. Но система не генерирует этот goal самостоятельно; сигнал создаёт harness. Результат не доказывает общую когнитивную полезность, масштабируемость, язык или сознание.

## 8. Что ещё не доказано

- Обобщение retrieval на большее число ассоциаций, distractors и сложные распределения.
- Delayed goal retention при длительных внутренних интервалах.
- Contradiction update и selective forgetting без разрушения релевантной информации.
- Несколько конкурирующих внутренних сигналов и самостоятельное формирование подцелей.
- Устойчивость длинных state trajectories и anti-collapse под разными seed.
- Причинная абляция STM, LTM, shared updater и temporal transition на отложенных задачах.
- Языковой embedding bridge и обратное влияние состояния на LLM.
- Длительная резидентность, ресурсы, энергия и coexistence с игрой.
- Совместимость с managed Workbench Python 3.11 / PyTorch 2.11.0.
- Production integration.

Следовательно, текущий результат — **прототип с предварительным proof-of-mechanism на малой synthetic task**, а не пройденный DYN-3 gate.

## 9. Текущий статус DYN-3 и переход к DYN-4A

Шесть associations дают reproducible internal-goal retrieval на трёх seed при 3,600 train steps, но с заметной чувствительностью к инициализации. Парный тест LTM 12 → 24 не показал устойчивого улучшения. Тест 6 target-eligible + 2 distractor bindings провалился на трёх seed; distractors-first/last не показали, что проблема сводится к STM recency/eviction.

Попытка ограничить порог до 6 relevant + 1 distractor не дала метрик: 3,600-step run превысил 180-секундный CPU execution limit, а 600-step smoke превысил 120-секундный limit. Это не отрицательный результат модели. Дальнейшие capacity/position sweeps на данном исполнителе остановлены; distractor robustness остаётся открытым ограничением.

Для DYN-4A в конфликтный runner добавлены shuffled-state и random-state controls. Один pilot run (seed 17, 900 steps, batch 16) показал, что замена состояния состоянием другого эпизода резко снижает retrieval, однако correct internal goal не превосходит no-drive/shuffled-goal, а unchanged-key accuracy остаётся очень низкой. Полный протокол: [DYN4A_NO_INPUT_CAUSAL_PILOT.md](DYN4A_NO_INPUT_CAUSAL_PILOT.md). **DYN-4A gate не пройден**; это partial state-dependence evidence, а не causal proof of useful internal dynamics.

Не проводить дополнительные parameter sweeps на текущем CPU исполнителе. Следующая сильная проверка требует более производительного или supported Workbench runtime. Большие модели, GGUF, production файлы и SQLite schema v2 в эти эксперименты не вовлекать.

## 10. Воспроизводимость

18 CPU tests прошли на локальном source-faithful mirror (включая 4 новых теста distractor runner). GitHub source blobs, из которых реконструирована рабочая копия:
- core: `8b0019a897dcb096b780f7f227b11c127876085e`;
- training harness: `fa764ff9a8fbad6f061aca2718bd628603b8e94d`.

Вычислительный контейнер не имел прямого доступа к GitHub, поэтому byte-identical checkout replay остаётся отдельной задачей. Отчёт о масштабировании, LTM comparison и distractor test: [DYN3_CAPACITY_SCALING_RESULTS.md](DYN3_CAPACITY_SCALING_RESULTS.md).


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.
