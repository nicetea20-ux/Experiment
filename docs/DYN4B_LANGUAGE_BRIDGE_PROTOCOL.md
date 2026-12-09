# DYN-4B — двусторонняя интеграция Temporal Memory Core и языковой модели

**Статус (9 декабря 2026):** DYN-4B-1 seed 17 повторно выполнен в Experiment Workbench и завершился штатно (`run_id=20261209T202618539782Z`, `exit_code=0`). Архив `782.zip` содержит полный run и отчёт. Метрики и checkpoint побайтно совпали с первым seed-17 pilot; причинный gate не пройден. **Multi-seed confirmation не запускать** до redesign bridge objective, memory readout и controls. Qwen осталась frozen. 
**Лабораторная модель:** имеющаяся локальная **Qwen3-1.7B-Base** в Experiment Workbench. Это временный language probe, не production candidate.  
**Production AI Girlfriend Next:** не изменяется.

## 1. Проверяемая гипотеза

DYN-4A показал на узкой synthetic retrieval task, что episode-specific recurrent state и правильный internal drive причинно меняют результат после no-input transitions. DYN-4B проверяет, можно ли связать этот механизм с обработкой естественного русского текста в обоих направлениях:

- **Language → Core:** скрытое представление языкового события должно изменять Active/STM/LTM state.
- **Core → Language:** прочитанное состояние Core должно причинно менять последующую языковую обработку при неизменном внешнем запросе.

Обе стороны должны быть проверяемыми вмешательствами. Одного текстового пересказа памяти в prompt недостаточно.

## 2. Границы и безопасность эксперимента

- Использовать только уже имеющийся локальный каталог Qwen3-1.7B-Base, выбранный пользователем в Workbench.
- Не скачивать модель, не обращаться к сети, не использовать `trust_remote_code`.
- Qwen и tokenizer загружаются с `local_files_only=True`; веса языковой модели полностью заморожены.
- Обучаются только новый Temporal Memory Core и небольшие bridge/adapters.
- Не смешивать Base и Instruct, не переносить веса/активации из другой модели и не использовать production Qwen3-4B Q4 Ruadapt как замену.
- Не загружать и не изменять AI Girlfriend Next v0.2.1, SQLite schema v2, Production Engine или production release.
- Никаких пользовательских переписок: только версионированные синтетические русские сценарии.
- GPU run начинается только после preflight и явного подтверждения в интерфейсе Workbench.
- До тяжёлого запуска показать модельный профиль, dtype, прогнозируемое использование VRAM/RAM, объём кэша активаций и предполагаемую продолжительность; при нехватке безопасного резерва — отказать до загрузки модели.

## 3. DYN-4B-1 — первый ограниченный proof-of-bridge

Первый эксперимент должен проверить одну функцию надёжно, а не пытаться сразу обучить универсальную когнитивную систему.

### Сценарий

Синтетическая история содержит две связанные записи, затем корректирующее событие, меняющее только одну из них. История поступает в Core как последовательность отдельных языковых событий. Сам запрос к языковой модели не содержит исходной истории — только текущий вопрос и два варианта ответа. Поэтому для правильного ответа нужна информация, переданная через Core.

Запросы балансируются между:
- вопросом об обновлённой связи;
- вопросом о неизменённой связи.

Тип целевой связи случайно перемешивается между сценариями, поэтому не кодируется индексом строки. Оба project identifier создаются независимыми случайными шаблонами одинакового формата без суффиксов или иных маркеров экспериментальной роли. Held-out split использует непересекающиеся identifiers и новые комбинации значений. Формулировки варьируются внутри общей версионированной группы шаблонов; это пока не тест на полностью невиданные синтаксические перефразирования, и такой набор остаётся отдельной последующей проверкой.

### Language → Core

1. Замороженная Qwen3 кодирует каждое отдельное событие истории.
2. Извлекается последнее непустое token representation после transformer и финальной нормализации модели.
3. Вектор поступает в `TemporalMemoryCore.advance_observation`; `input_dim` задаётся точным hidden_size выбранной модели.
4. Core обновляет Active, STM и LTM; в отчёте сохраняются порядок событий, hash набора, профиль модели и конфигурация Core.

### Core → Language

1. Тот же внешний query отдельно кодируется замороженной Qwen3 без исходной истории.
2. Query representation проецируется в размерность Core для адресного `read_context`.
3. Обучаемый adapter преобразует Core context в residual для query hidden representation.
4. Полученный hidden representation проходит через неизменённую output head исходной модели; оценивается выбор ответа по token ID, проверенному tokenizer preflight.
5. Если exact model output path не удаётся подтвердить сравнением обычного logits с ручным base-model + output-head path, эксперимент останавливается; не использовать архитектурно случайный hook.

**Граница первого bridge:** Core residual добавляется к последнему normalized hidden vector непосредственно перед `lm_head`. Это минимально проверяемый Core-conditioned next-token prediction path. Он не демонстрирует modulation внутренних attention layers, изменение hidden states ранних слоёв или полноценную свободную multi-token генерацию; такие варианты не следует заявлять по итогам DYN-4B-1.

Qwen weights остаются frozen. Adapter/Core обучаются на train split; base model не дообучается и не модифицируется.

## 4. Контроли

Одинаковые query и held-out примеры оцениваются во всех режимах:

- **correct state:** состояние после правильной последовательности языковых событий;
- **no-Core baseline:** исходные logits без memory residual;
- **frozen/empty:** Core не получает историю;
- **reset:** состояние сбрасывается перед чтением query;
- **shuffled state:** состояние от другого эпизода;
- **random state:** случайно заменённые recurrent tensors;
- **shuffled history:** языковые observation vectors переставлены между эпизодами;
- **stale pre-update:** состояние после начальных записей, но до корректирующего события.

Контроли проверяют оба направления: корректность языковых observation vectors и причинное использование Core state языковой output path.

## 5. Метрики и критерии

Основные метрики:
- accuracy по обновлённому ключу;
- accuracy по неизменённому ключу;
- общая accuracy и balanced accuracy;
- old-value rate для обновлённой связи;
- разница Core-conditioned vs no-Core baseline на тех же примерах;
- парный разрыв между correct state и каждым state/history control;
- breakdown по template IDs и типу целевой связи;
- runtime, peak VRAM/RAM, cache size и время кодирования/обучения/оценки.

**DYN-4B-1 pilot не закрывает DYN-4B.** До основного multi-seed прогона проверить, что:
1. baseline без Core не видит скрытую историю и не решает задачу через query leakage;
2. обе языковые стороны технически подключены;
3. обучение не меняет веса Qwen;
4. correct state даёт измеримый paired gain над no-Core и controls;
5. эффект сохраняется на held-out комбинациях объектов и значений; unseen paraphrases проверяются отдельным последующим набором.

Если pilot показывает сигнал, preregister отдельный multi-seed confirmation с неизменными hyperparameters и immutable held-out set. Не подбирать параметры по test split.

## 6. Следующие уровни после DYN-4B-1

После успешного pilot и multi-seed confirmation расширять scenario family по одному фактору за раз:
- атрибуция источника и различение утверждения/факта;
- неоднозначные русскоязычные сообщения;
- противоречивые свидетельства и confidence;
- незавершённые цели, сохраняемые после отсутствия новых сообщений.

Каждый дополнительный класс получает собственный train/dev/held-out manifest и отдельные controls. Не объединять результаты в одну метрику до анализа каждого класса.

## 7. Артефакты воспроизводимости

Каждый run должен сохранять:
- immutable scenario manifest и SHA-256;
- точный model profile: `config.json`, tokenizer files, model architecture, hidden_size, layers, vocab, dtype, local file inventory и sizes;
- runtime: Python, PyTorch, Transformers, CUDA, GPU;
- Core/adapter architecture and training hyperparameters;
- seed, train/dev/held-out IDs and evaluation manifest;
- checkpoint только Core + adapters, без копии языковых весов;
- train log, evaluation-only replay, paired-control report;
- memory and latency profile.

Checkpoint reload должен давать exact evaluation metric match. Автоматизация не выставляет gate passed самостоятельно.


## 9. Реализация pilot в Experiment Workbench

**Статус:** первый GPU pilot seed 17 завершил обучение и оценку; ошибка произошла только при создании validation_report.md из-за отсутствующего training.seed в summary schema. Summary/checkpoint сохранены. Исправление report finalizer и regression tests подготовлены в Workbench main.

Текущая конфигурация первого pilot:
- train/dev/held-out: **128 / 32 / 64** synthetic episodes (dataset v2);
- training seed **17**, **300 steps**, batch **16**, AdamW learning rate **0.001**;
- Core: input_dim = selected model hidden_size, model_dim **48**, STM **6**, LTM **12**, 4 attention heads;
- bridge: query projection to 48 dimensions, residual adapter bottleneck **128**;
- Qwen load dtype: FP16; Core и adapters обучаются отдельно в FP32;
- answer options проходят tokenizer check: каждый из двух answer labels обязан добавлять ровно один distinct token.

Вкладка «Эксперименты» содержит действие **DYN-4B-1**. Оно сначала запускает preflight: проверяет локальный Qwen3 config/tokenizer, model file inventory, CUDA, свободную VRAM и системную RAM без загрузки model weights. При недостатке ресурсов запуск блокируется. После успешного preflight приложение отдельно показывает профиль и запрашивает подтверждение на фактическую загрузку Qwen и pilot.

Worker использует `local_files_only=True`, `trust_remote_code=False`, получает Qwen3 decoder body через атрибут model, замораживает все параметры Qwen и проверяет эквивалентность стандартного logits path и base-model → final hidden → output-head path. Если output path не подтверждается, pilot завершается без применения несовместимого hook. Checkpoint содержит только Core и bridge; языковые веса не копируются и не меняются.

Это одно-seed pilot для проверки работоспособности обеих сторон моста. Даже успешный результат не закрывает DYN-4B: после review потребуется неизменный multi-seed confirmation и дополнительные русскоязычные scenario families. Не подбирать параметры по held-out split.


### 9.1 Результат первого pilot — seed 17

Run ID: 20261209T200424857653Z. Dataset: dyn4b_conflicting_memory_ru_v2; SHA-256: f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8. Qwen3-1.7B-Base была загружена локально в FP16 и оставалась frozen; qwen_weights_changed=false. Выполнены 300 шагов обучения (128 train, 32 dev, 64 held-out); checkpoint Core+adapter сохранён, evaluation-only round-trip exact.

Held-out (64 эпизода):

| Режим | Overall | Updated key | Unchanged key | Old-value rate |
|---|---:|---:|---:|---:|
| correct state | 56.25% | 50.00% | 62.50% | 50.00% |
| no-Core | 51.56% | 56.25% | 46.88% | 43.75% |
| frozen | 56.25% | 53.13% | 59.38% | 46.88% |
| reset | 46.88% | 43.75% | 50.00% | 56.25% |
| shuffled state | 42.19% | 40.63% | 43.75% | 59.38% |
| random state | 46.88% | 40.63% | 53.13% | 59.38% |
| shuffled history | 42.19% | 40.63% | 43.75% | 59.38% |
| stale pre-update | 56.25% | 50.00% | 62.50% | 50.00% |

Interpretation: correct state превосходит no-Core только на 3 из 64 ответов overall (+4.69 п.п.), причём updated-key accuracy ниже baseline (50.00% против 56.25%). Correct и stale pre-update имеют одинаковые aggregate metrics во всех четырёх столбцах. На dev correct state дал 50.00%, тогда как reset и random state — по 65.63%. Эти результаты не показывают надёжного причинного использования обновлённой памяти. Не переходить к multi-seed confirmation; сначала пересмотреть bridge objective, readout и controls на отдельном pilot design. DYN-4B gate остаётся OPEN.

Техническая ошибка: summary.json и checkpoint были записаны до вызова report writer. Затем report writer обратился к summary.training.seed, которого не было в той версии summary (seed находился в summary.seed); из-за этого worker возвратил exit code 2, а app записала run status=failed. Это ошибка финализации отчёта, а не ошибка CUDA, Qwen loading или training. Report finalizer исправляется отдельным regression test; текущий результат можно анализировать по summary.json и dataset manifest без повторного GPU запуска.
## 10. Решения, которые пока не принимаются

- Не выбирать production language model (NC1).
- Не переносить DYN-4B adapter на Qwen3-4B Q4 Ruadapt или другую модель без отдельной точной проверки.
- Не реализовывать Background Cognitive Runtime и не интегрировать Core в production.
- Не добавлять Prediction Error, multi-timescale LTM cadence, online learning или sleep runtime в этот узкий эксперимент.
- Не считать положительную классификацию в маленькой synthetic task доказательством самостоятельного понимания или субъективного опыта.


### 9.2 Успешный повторный запуск — архив 782.zip

Run ID: `20261209T202618539782Z`; UTC: `2026-12-09T20:26:18.540779Z` — `2026-12-09T20:26:43.813213Z`; status `completed`; exit code `0`.

- Модель: локальная `Qwen3-1.7B-Base`, `Qwen3ForCausalLM`, FP16, hidden size 2048, 28 слоёв.
- Qwen weights changed: `false`; обучались только Temporal Memory Core и bridge adapters.
- Dataset: `dyn4b_conflicting_memory_ru_v2`, SHA-256 `f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8`.
- Training: seed 17, 300 steps, batch 16, learning rate 0.001; train/dev/held-out = 128/32/64.
- Checkpoint round-trip: exact match.
- Archive SHA-256: `11b6310492a76189a7931a60b63801f229fbec72a57ae61dcfbd232bb60fdbcd`.
- Checkpoint SHA-256: `a8deba59eaefe0dfbf599a27ca41b2d0bdfcf5a52ab0502c8da8a04dea1f38d2`.
- `language_features.npz` SHA-256: `9696db36e6dbce3f046e35a846e7aee98bfbe77b8e45235a77a5c4760c3efe4a`.

Сравнение с восстановленным первым запуском `20261209T200424857653Z`: checkpoint, `language_features.npz` и `dataset_manifest.json` совпадают побайтно. Новый архив — успешный повторный запуск того же seed/config/dataset, а не новый независимый seed и не улучшение метрик. Первый запуск завершился ошибкой только на финализации Markdown-отчёта; новый прошёл весь путь с `exit_code=0`.

Held-out метрики повторились без изменений:

| Режим | Overall | Updated key | Unchanged key | Old-value rate |
|---|---:|---:|---:|---:|
| correct state | 56.25% | 50.00% | 62.50% | 50.00% |
| no-Core | 51.56% | 56.25% | 46.88% | 43.75% |
| frozen | 56.25% | 53.12% | 59.38% | 46.88% |
| reset | 46.88% | 43.75% | 50.00% | 56.25% |
| shuffled state | 42.19% | 40.62% | 43.75% | 59.38% |
| random state | 46.88% | 40.62% | 53.12% | 59.38% |
| shuffled history | 42.19% | 40.62% | 43.75% | 59.38% |
| stale pre-update | 56.25% | 50.00% | 62.50% | 50.00% |

**Вывод не меняется:** correct state даёт лишь +4.69 п.п. overall против no-Core, но уступает ему по updated-key accuracy; correct и stale pre-update имеют одинаковые aggregate metrics. На dev correct state (50.00%) уступает reset/random (65.63%). Exact checkpoint replay подтверждает воспроизводимость сохранения/оценки, но не эффективность causal bridge.

**Решение:** DYN-4B остаётся OPEN. Не запускать multi-seed confirmation, не выбирать production model (NC1), не переносить adapter на Qwen3-4B Q4 Ruadapt, не менять AI Girlfriend Next v0.2.1 / SQLite schema v2 / Production Engine. Следующий ограниченный шаг — анализировать и менять bridge objective, memory readout и intervention controls, затем повторно проверить pilot-gate на фиксированном held-out set.
