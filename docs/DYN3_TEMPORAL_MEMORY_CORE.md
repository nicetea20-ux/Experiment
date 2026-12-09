# DYN-3 — Temporal Memory Core: prototype v0.1

**Дата:** 9 декабря 2026 года  
**Статус:** каркас и CPU training/evaluation harness реализованы. На простой synthetic task найден сильный предварительный эффект внутреннего goal signal; на более сложной задаче результат слабый. Общий DYN-3 gate не пройден.  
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
- [DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md](https://github.com/nicetea20-ux/Experiment/blob/main/docs/DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md) — отчёт с seed/control results.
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
- `detached_checkpoint()` сериализует recurrent state в CPU tensors без autograd history.
- `restore_state(checkpoint)` проверяет schema signature и формы.
- Checkpoint хранит только динамическое состояние, не веса модели. Для полноценного восстановления нужно сохранять совместимую версию весов/Model Profile отдельно.
- Signature защищает от несовместимых размеров/гиперпараметров, но не является fingerprint обученных весов.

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

**Локальный результат:** 14 tests passed на CPU в отдельной среде Python 3.13.5 / PyTorch 2.10.0+cpu. Это не запуск в Workbench managed Python 3.11 / PyTorch 2.11.0 и не тест на пользовательской RTX 4060. GitHub Actions вручную не запускался.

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

## 9. Следующий ограниченный шаг

Углублять тот же эксперимент, не меняя архитектуру и не возобновляя поиск моделей:

1. Увеличить количество associations последовательно: 2 → 4 → 6.
2. Добавить distractor bindings и irrelevant observations.
3. Добавить contradiction/update episodes: изменить ранее записанную ассоциацию новым событием и проверить, какую версию извлекает система.
4. Увеличить длительность no-input interval и число internal steps.
5. Повторить каждую конфигурацию несколькими seed и оценивать held-out distributions.
6. Провести ablation STM/LTM/shared updater/temporal path.
7. Только после стабильного результата перейти к более сложной внутренней цели и языковому bridge.

Все следующие задачи остаются CPU-first и синтетическими. Большие модели, GGUF, GPU benchmark, production файлы и пользовательский ПК пока не требуются.
