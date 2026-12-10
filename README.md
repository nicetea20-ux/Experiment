# Experiment Workbench ♡

**Локальная исследовательская лаборатория для изучения внутренних представлений языковых моделей.**

Первый исследовательский фокус — эмоциональная значимость, appraisal, неопределённость, агентность и функциональные механизмы мотивации в базовых LLM.

> Мы проверяем внутренние вычислительные представления, а не пытаемся вывести наличие сознания из эмоциональных формулировок или самоотчётов модели.

## Единый исследовательский план

Общая методика исследования внутренних состояний и переноса подтверждённых механизмов в AI Girlfriend Next закреплена в [едином мастер-плане](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/RESEARCH_MASTER_PLAN_MODEL_STATES.md). Он является источником истины для гипотез, протоколов, критериев причинности и GGUF-переноса. Этот README и `docs/WORKBENCH_PLAN.md` описывают реализацию самой лаборатории.

Важно: текущий `balanced_factorial_v2` — диагностический синтетический benchmark декодируемости явно заданных факторов, а не доказательство настроения или субъективных переживаний. Следующий основной исследовательский протокол — outcome-based MOT-EXP2; его спецификация находится в мастер-плане.

## Статус

**Статус:** Desktop MVP в разработке

Подробный источник истины по архитектуре, этапам и критериям приёмки: **[docs/WORKBENCH_PLAN.md](docs/WORKBENCH_PLAN.md)**.

Текущая первая итерация включает:
- отдельную Windows desktop-оболочку **Velvet Lab** с тёплым тёмным интерфейсом, скрытыми дочерними консольными окнами и постоянной панелью прогресса/времени;
- системную диагностику и инспектор локального каталога модели;
- live-проверку импортов PyTorch/Transformers/Accelerate и доступности CUDA;
- отдельный managed ML Engine на Python 3.11;
- встроенный DYN-4A CUDA multi-seed runner: проверка окружения, фиксированные seed, checkpoint round-trip и общая таблица результатов прямо в Workbench — без PowerShell и без загрузки Qwen;
- **MOT-EXP0:** загрузку модели и контрольный forward pass с проверкой hidden states;
- **MOT-EXP1:** worker для сбора hidden states по трём версиям наборов: pilot_v1 (16), factorial_v2 (144) и расширенный balanced_factorial_v2 (192 синтетических сценария в 8 контекстах);
- историю запусков со сводками, логами и метаданными;
- раздел **«Анализ активаций»** с grouped ridge Linear Probes по слоям и сравнением четырёх целевых переменных;
- отдельные JSON/CSV/Markdown-отчёты без изменения исходных MOT-EXP1 файлов;
- тесты и Windows portable build через GitHub Actions без загрузки ZIP в Actions Artifacts.

Анализатор дополнен macro-F1, F1 по классам, confusion matrix, метриками по каждому отложенному домену и описательным 95% bootstrap-интервалом по группам. Добавлен парный контрфактический анализ с leave-one-domain-out cosine и отдельным counterfactual_metrics.csv. Основной набор balanced_factorial_v2 содержит 192 сценария: полный перебор четырёх факторов внутри восьми предметных областей. Прежний factorial_v2 на 144 сценария и pilot_v1 на 16 сценариев сохранены как отдельные варианты. Синтетический перенос между доменами всё ещё не заменяет независимые человеческие перефразирования и внешние задачи. Причинные вмешательства и мотивационная симуляция будут добавляться последовательно. Для следующего подэтапа DEV-6.2A подготовлен naturalistic-конвейер на crowd-enVENT: отдельный импортёр, capture с record IDs внутри NPZ и nested grouped regression analyzer с текстовым, prompt-emotion и средним baseline. См. [протокол DEV-6.2A](docs/DEV_6_2_CROWD_ENVENT_PROTOCOL.md). Реальные активации и результаты на пользовательской модели ещё не получены.

## Текущая исследовательская траектория Neural Core

**DYN-3 status:** clean-room temporal-memory core с Active state, STM/LTM, shared updater, time-dependent transition и no-input internal update реализован. Узкие conflicting-update и delay-8 subtests положительны, но общий DYN-3 gate остаётся открытым из-за известного distractor failure (6+2); не заявлять общую масштабируемость. **DYN-4A:** узкий causal gate пройден на RTX 4060 по трём seed, только в пределах synthetic conflicting-update task. **Next active step — DYN-4B-2 adapter feasibility:** DYN-4B-1 на Qwen3-1.7B-Base/HF заморожен как отрицательный pilot; новых seeds/training по старому residual-пути не проводить. Сначала выполнить read-only identity lock локального GGUF и no-training feasibility для точного llama.cpp b12811, начиная с direct C API input embedding. Полный маршрут: [TRAJECTORY_NEURAL_CORE.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md); новый протокол: [DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md](docs/DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md).

- [Единая траектория Neural Core v2.1](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/TRAJECTORY_NEURAL_CORE.md) — канонический маршрут и gates.
- [DYN-3 Temporal Memory Core](docs/DYN3_TEMPORAL_MEMORY_CORE.md) — структура прототипа.
- [DYN-3 endogenous-goal retrieval results](docs/DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md) — предварительные результаты и ограничения.
- [DYN-3 conflicting update results](docs/DYN3_CONFLICTING_UPDATE_RESULTS.md) — multi-seed проверка обновления противоречивой ассоциации и сохранения остальных связей.
- [DYN-3 long-delay results](docs/DYN3_LONG_DELAY_CONFLICT_RESULTS.md) — проверка того же сценария при восьми последовательных внутренних переходах.
- [DYN-3 component ablations](docs/DYN3_COMPONENT_ABLATION_RESULTS.md) — inference-time вмешательства в STM/LTM, обмен между компартментами и time-transition с сохранением обученных весов.
- [DYN-3 capacity/distractor results](docs/DYN3_CAPACITY_SCALING_RESULTS.md) — scaling и известный failure mode с distractors.

**DYN-3 status:** the narrow conflicting-update and delay-8 subtests remain positive, but the overall DYN-3 gate stays open because distractor robustness is unresolved. The known 6+2 distractor failure is retained; the 6+1 attempt timed out without metrics. Do not equate the DYN-4A pass with general memory scalability.

**DYN-4A:** the target RTX 4060 multi-seed run (17/29/43) passed the scoped causal gate on the synthetic conflicting-update task: internal overall accuracy averaged 99.67% at delay 1 and 99.51% at delay 4; all three checkpoint reload evaluations matched exactly. Full report: [DYN4A_CUDA_MULTI_SEED_RESULTS.md](docs/DYN4A_CUDA_MULTI_SEED_RESULTS.md).

**DYN-4B-1 status — archived negative pilot:** the Qwen3-1.7B-Base/HF final-hidden residual route did not demonstrate reliable causal use of updated memory. The initial seed-17 run hit a report-finalizer schema bug after saving metrics/checkpoint; rerun `20261209T202618539782Z` fixed technical finalization but was the same seed and same experiment, not an independent replication. Do not start more training or multi-seed on that route. See [seed-17 results](docs/DYN4B_SEED17_PILOT_RESULTS.md) and the [archived protocol](docs/DYN4B_LANGUAGE_BRIDGE_PROTOCOL.md).

**Current active stage — DYN-4B adapter feasibility:** DYN-4B-1 on Qwen3-1.7B-Base/HF is frozen as a negative pilot. The read-only GGUF inspector has now successfully parsed one first-available local file (`RUadapt Q4_K_M.gguf`); its upstream provenance is unknown and no SHA-256 was calculated. This file is only a temporary compatibility fixture, not the final model choice. Next: obtain the actual llama.cpp executable/version/build/args from the built-in AI Girlfriend Next Runtime Passport panel (no PowerShell needed), then proceed to a no-training feasibility probe. The model-adapter contract and final installed-model test runner remain model-agnostic. The exact runtime audit found no generic stable layer-write API through llama-server HTTP, but the b12811 direct C API has an input-embedding path worth testing. No new seeds, training, model downloads, or production changes until the feasibility gate passes. Protocol: [DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md](docs/DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md).

Модельные веса не входят в пакет приложения. Выбирается уже имеющаяся локальная папка Hugging Face Transformers. Каталог модели открывается только для чтения; GGUF passport поддерживается отдельным read-only инспектором с копированием отчёта в clipboard (кнопка включена в rolling Windows build), но модельные веса не загружаются автоматически.

## Windows-приложение

**Текущая Windows-сборка из main:** [Experiment Workbench — Continuous Windows Build](https://github.com/nicetea20-ux/Experiment/releases/tag/experiment-continuous). Это автоматически обновляемый rolling pre-release с последним кодом ветки `main`, включая парный контрфактический анализ DEV-6.1 и CLI-конвейер DEV-6.2A.

**Стабильный выпуск:** [Experiment Workbench v0.1.0](https://github.com/nicetea20-ux/Experiment/releases/tag/v0.1.0). Исторический снимок DEV-6.2A: [v0.2.0-dev.2](https://github.com/nicetea20-ux/Experiment/releases/tag/v0.2.0-dev.2).

DEV-6.2A остаётся CLI-конвейером: crowd-enVENT pipeline пока не подключён к кнопкам Velvet Lab; команды PowerShell описаны в [краткой инструкции](docs/CROWD_ENVENT_QUICKSTART.md). Полный capture и анализ корпуса на пользовательской модели ещё не выполнялись; label-permutation, reader agreement и GUI integration остаются открытыми задачами. Не трактовать результаты как доказательство переживаний или причинности.

Внутри:
- ExperimentWorkbench.exe;
- необходимые файлы desktop-оболочки;
- worker и стартовый набор сценариев;
- README и план разработки.

После запуска:
1. Выбери папку с локальной моделью через «Модель» или «Обзор».
2. Нажми «Проверить модель».
3. На вкладке «Обзор» выбери «Подготовить ML Engine».
4. После подготовки открой «Эксперименты» и выбери набор для MOT-EXP1:
- **Расширенный balanced_factorial_v2** — 192 сценария в восьми предметных областях (выбран по умолчанию).
- **factorial_v2** — прежние 144 сценария в шести группах.
- **pilot_v1** — быстрый запуск на 16 сценариях.

Каждый запуск создаёт новую папку. Предыдущие прогоны остаются доступными и не перезаписываются.

Когда MOT-EXP1 успешно завершится:
1. Перейди в новый раздел «Анализ».
2. Выбери завершённый набор MOT-EXP1 и нажми «Анализировать выбранный прогон».
3. Дождись построения графика и сводки. Для анализа используется NumPy и уже сохранённые активации; модель повторно не загружается.
4. Подробные файлы отчёта появятся в `%LOCALAPPDATA%\\ExperimentWorkbench\\analyses\\<analysis_id>\\`.

Исходные `runs/<run_id>` папки и файлы `activations.npz`/manifest открываются только для чтения и не изменяются.

Первичная установка ML Engine загружает отдельный Python 3.11, PyTorch с CUDA 12.8 и Transformers. Это может занять несколько гигабайт и требует интернет-доступа. Установка запускается только по явному подтверждению в приложении и не меняет системный Python.

Во время длительных операций дочерние консольные окна Windows скрыты. Постоянная панель показывает этап и прошедшее время; для задач с измеряемыми этапами она дополнительно показывает прогресс и примерную ETA.

**Важно:** CUDA-доступность проверяется на конкретной машине. Наличие RTX 4060 само по себе не гарантирует, что любой размер модели поместится в 8 GB VRAM. Для первой проверки рекомендуется Qwen3-1.7B-Base. 4-bit/bitsandbytes не включается в обязательную установку до отдельной проверки Windows/CUDA-совместимости.

## Локальные данные

По умолчанию пользовательские данные хранятся в:
- Windows: `%LOCALAPPDATA%\\ExperimentWorkbench\\`
- внутри этого каталога: настройки, managed engine, журналы и `runs/`.

В Git не коммитятся:
- веса моделей и checkpoints;
- локальные активации и массивы NPZ/NPY;
- кэши загрузки;
- результаты и большие наборы данных.

## Разработка

Требуется Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
python -m experiment_workbench
```

Сборка portable-пакета выполняется Windows GitHub Actions. ZIP создаётся во временной рабочей папке runner и сразу публикуется в rolling pre-release `experiment-continuous`; Actions Artifacts не используются для хранения сборки. Ручная диагностика выводит отчёт в job summary без отдельного artifact. ML Engine не собирается и не запускается в CI; GitHub Actions проверяет desktop-код и запускает smoke-test EXE.

## Документация

- [Подробный план Workbench](docs/WORKBENCH_PLAN.md)
- [Формат результатов экспериментов](docs/EXPERIMENT_FORMAT.md)
- [Дизайн расширенного факторного набора v2](docs/BENCHMARK_V2.md)
- [Протокол DEV-6.2A: crowd-enVENT и проверка на человеческих текстах](docs/DEV_6_2_CROWD_ENVENT_PROTOCOL.md)
- [Исследовательские этапы и методика](README.md#статус)


## Связь с AI Girlfriend Next

Experiment Workbench исследует внутренние представления и архитектурные механизмы; конечная система, для которой предназначены подтверждённые результаты, — **AI Girlfriend Next**. Workbench не является её копией и не заменяет её центральную модель.

- [Исследовательский план постоянно работающей центральной модели](docs/CONTINUOUS_CENTRAL_MODEL_RESEARCH_PLAN.md) — канонический план поиска архитектуры постоянной латентной/рекуррентной активности, критерии отбора и этапы DYN-0…DYN-7.
- [Предварительный обзор DYN-1](docs/DYN1_PRELIMINARY_ARCHITECTURE_REVIEW.md) — первый shortlist, проверенные свойства RWKV-7/CTM/Ouro/CfC-CT-LLM, несовпадения с требованием автономной латентной деятельности и дешёвые тесты.
- [DYN-3 Temporal Memory Core](docs/DYN3_TEMPORAL_MEMORY_CORE.md) — реализация STM/LTM, внутреннего перехода и checkpoint/restore.
- [DYN-3 endogenous-goal retrieval results](docs/DYN3_ENDOGENOUS_GOAL_RETRIEVAL_RESULTS.md) — синтетическая задача без внешнего query после записи, сравнение frozen/zero/shuffled/reset controls и ограничения масштаба.
- [Спецификация паспорта GGUF DYN-2](docs/DYN2_GGUF_MODEL_FINGERPRINT_SPEC.md) — read-only идентификация GGUF без загрузки весов; кодовый прототип подготовлен в отдельной ветке `feat/gguf-model-fingerprint-20261208`.
- [AI Girlfriend Next — Neural Core и постоянно работающая ЦНС](https://github.com/nicetea20-ux/AI_Research/blob/docs/continuous-neural-core-20261208/AI_Girlfriend_Next/Исследование%20%E2%80%94%20Neural%20Core%20и%20постоянно%20работающая%20%D0%A6%D0%9D%D0%A1.md) — требования Runtime и продуктовые ограничения.
- [AI Girlfriend Next — единый мастер-план внутренних состояний моделей](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/RESEARCH_MASTER_PLAN_MODEL_STATES.md) — MOT-EXP, probing, причинные проверки и перенос артефактов.

Вопрос архитектуры постоянной центральной модели и вопрос переноса конкретных activation artifacts связаны, но это разные исследовательские треки. Итоговые артефакты должны быть повторно проверены на точной модели и backend, выбранных для AI Girlfriend Next.


## Рабочий контекст ИИ-ассистента

Обязательный общий контекст для работы над конечной системой и лабораторией: [AI Girlfriend Next — Skills.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/Skills.md). В нём собраны карта обоих репозиториев, порядок чтения, общие цели, открытые архитектурные гипотезы, ограничения оборудования, правила GitHub и следующий приоритет DYN.
