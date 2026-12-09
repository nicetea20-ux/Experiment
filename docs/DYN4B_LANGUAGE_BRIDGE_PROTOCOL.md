# DYN-4B — двусторонняя интеграция Temporal Memory Core и языковой модели

**Статус:** первый запуск DYN-4B-1 остановился после загрузки frozen Qwen из-за несовместимого вызова get_base_model(); метрик обучения нет, веса Qwen не менялись. Код исправлен, повторный запуск ждёт новой сборки.  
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

**Статус:** DYN-4B-1 worker, deterministic dataset generator и GUI integration добавлены в Workbench main; фактический GPU pilot ещё не запускался.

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

## 10. Решения, которые пока не принимаются

- Не выбирать production language model (NC1).
- Не переносить DYN-4B adapter на Qwen3-4B Q4 Ruadapt или другую модель без отдельной точной проверки.
- Не реализовывать Background Cognitive Runtime и не интегрировать Core в production.
- Не добавлять Prediction Error, multi-timescale LTM cadence, online learning или sleep runtime в этот узкий эксперимент.
- Не считать положительную классификацию в маленькой synthetic task доказательством самостоятельного понимания или субъективного опыта.
