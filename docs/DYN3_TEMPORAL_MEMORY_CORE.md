# DYN-3 — Temporal Memory Core: prototype v0.1

**Дата:** 9 декабря 2026 года  
**Статус:** каркас реализован; базовые CPU unit tests прошли локально. Обучение на задачах, no-input cognitive usefulness, causal proof и языковая интеграция ещё не выполнены.  
**Репозиторий:** [nicetea20-ux/Experiment](https://github.com/nicetea20-ux/Experiment)

## 1. Назначение

Это первый исполняемый прототип выбранной траектории variant B: центральная языковая модель + интегрированный temporal-memory neural circuit.

Он реализует собственную, небольшую архитектуру, вдохновлённую разделением STM/LTM в [Continuous Memory Machines](https://arxiv.org/abs/2610.07907) и явным time-dependent state transition из CfC/LTC. Код CMM не копируется и не подключается как dependency.

Прототип намеренно не является LLM, не содержит production identity/memory logic и не заявляет наличие когнитивной деятельности или сознания. Его задача сейчас — дать тестируемую основу для сохранения, продолжения и внутреннего обновления общего состояния.

## 2. Файлы

- [worker/temporal_memory_core.py](https://github.com/nicetea20-ux/Experiment/blob/main/worker/temporal_memory_core.py) — PyTorch-модуль.
- [tests/test_temporal_memory_core.py](https://github.com/nicetea20-ux/Experiment/blob/main/tests/test_temporal_memory_core.py) — CPU unit tests.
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

**Локальный результат:** 11 tests passed на CPU в отдельной среде Python 3.13.5 / PyTorch 2.10.0+cpu. Это не запуск в Workbench managed Python 3.11 / PyTorch 2.11.0 и не тест на пользовательской RTX 4060. GitHub Actions вручную не запускался.

## 7. Что ещё не доказано

- Нет обучения на synthetic/replayable cognitive tasks.
- Не доказано, что STM/LTM учатся сохранять и извлекать именно релевантную информацию.
- Не доказано, что no-input dynamics полезна, стабильна и не схлопывается.
- Нет causal ablation на отложенных задачах.
- Нет языкового embedding bridge и обратного влияния state на LLM.
- Не проверены длительная резидентность, ресурсы, энергопотребление или coexistence с игрой.
- Нет production integration.

Следовательно, текущий результат — **программный каркас с проверяемым no-observation API**, а не пройденный DYN-3 gate.

## 8. Следующий ограниченный шаг

Реализовать headless training/evaluation harness без GPU и без пользовательских данных:

1. Associative recall: сохранить key/value, обработать distractors, извлечь нужное значение по query.
2. Delayed goal retention: сохранить незавершённую цель через цепочку внутренних шагов без новых observations.
3. Contradiction update: изменить рабочую гипотезу после наблюдения, противоречащего предыдущей записи.
4. Selective forgetting: проверять, что незначимые элементы могут терять доступность, не разрушая важное состояние.

Сравнения: no internal update, frozen state, reset, random/shuffled state и STM/LTM/temporal-path ablations. Только после успешного обучения и held-out оценки переходить к языковому bridge.

Никакие большие модели, GGUF, GPU benchmark, production файлы или пользовательский ПК на этом шаге не требуются.
