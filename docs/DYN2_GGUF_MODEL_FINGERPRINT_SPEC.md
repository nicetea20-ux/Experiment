# DYN-2 — спецификация паспорта GGUF и идентификации production-модели

**Дата:** 8 декабря 2026 года  
**Статус на 10 декабря 2026:** read-only parser и UI находятся в `main` (`src/experiment_workbench/core/gguf_inspector.py`, `tests/test_gguf_inspector.py`, `src/experiment_workbench/app.py`). 10 декабря пользователь успешно запустил инспектор на Windows с реальным локальным файлом `RUadapt Q4_K_M.gguf`; заголовок, метаданные и tensor descriptors прочитаны. Это подтверждает работу parser/UI на одном реальном файле, но не проверяет целостность tensor payload, точное upstream-происхождение, загрузку в runtime или совместимость с llama.cpp. SHA-256 этого файла не вычислялся; source/checkpoint/converted-repository и license metadata отсутствуют. Этот файл — только первый compatibility fixture, не финальный выбор production-модели. Исторический отчёт фиксирует 10/10 синтетических parser-тестов на временной копии под CPython 3.13.5. После добавления clipboard-кнопки автоматический Research CI (run #155) и Windows portable build (run #106, включая test/lint и smoke-test packaged executable) завершились успешно; rolling pre-release опубликован. Само действие копирования ещё не проверено пользователем в запущенном UI. Инспектор не открывает runtime hidden-state access и не заменяет b12811 no-training feasibility.  
**Назначение:** подготовить точный профиль текущей модели AI Girlfriend Next без загрузки весов в GPU/RAM и без изменения production-приложения.

## 1. Почему это нужно

AI Girlfriend Next сейчас использует GGUF через llama.cpp. Experiment Workbench изначально умеет проверять только каталоги Hugging Face Transformers. Из-за этого мы не можем надёжно зафиксировать, что именно представляет собой используемый в production GGUF-файл.

Название вроде «Qwen3-4B Q4 Ruadapt» недостаточно. Нам нужно установить:
- architecture / model family;
- размер и основные гиперпараметры;
- фактический тип квантования по метаданным и типам тензоров;
- tokenizer metadata и наличие chat template;
- ссылки на исходный/base checkpoint и отдельную ссылку на репозиторий конвертированного GGUF, если они записаны в метаданных;
- fine-tune / language / license metadata, если они присутствуют;
- точный размер и SHA-256 файла;
- split/shard layout, если модель состоит из нескольких GGUF-файлов.

Метаданные могут отсутствовать, быть неполными или неверными. Поэтому паспорт — первая ступень Model Identity Lock, а не окончательное доказательство происхождения.

## 2. Ограничения и безопасность

GGUF inspector должен:
- работать локально;
- открывать файл только для чтения;
- не загружать tensor payload в RAM или VRAM;
- не запускать inference;
- не менять и не перекодировать файл;
- не отправлять файл, метаданные или хэши на внешние сервисы;
- ограничивать длины строк, число полей, число элементов массивов и число тензоров;
- валидировать все границы чтения до чтения/перемещения указателя;
- по умолчанию не вычислять SHA-256 всего файла, поскольку это может означать чтение нескольких гигабайт с SATA-диска.

Опциональный SHA-256 запускается только по отдельному действию пользователя после явного подтверждения. Он выполняется в фоновом потоке, чтобы не блокировать UI; полный файл последовательно читается с диска.

## 3. Извлекаемые поля

### 3.1. Идентичность и происхождение

- `general.architecture`
- `general.name`
- `general.basename`
- `general.size_label`
- `general.version`
- `general.finetune`
- `general.source.url`
- `general.source.repo_url` — исходная модель/checkpoint
- `general.repo_url` — репозиторий конвертированного GGUF-артефакта
- `general.quantized_by` — инструмент/автор квантования, если указано
- `general.base_model.count`
- `general.base_model.{id}.name/repo_url` (в первой реализации — base model id 0)
- `general.url`
- `general.author`
- `general.organization`
- `general.license`, `general.license.name`, `general.license.link`
- `general.languages` (ограниченный список значений)

### 3.2. Архитектура

Для префикса, определённого через `general.architecture`:
- `block_count`
- `embedding_length`
- `context_length`
- `vocab_size`
- `attention.head_count`
- `attention.head_count_kv`

Наличие отдельных полей зависит от архитектуры. Отсутствие поля означает «не записано», а не нулевое значение.

### 3.3. Квантизация и тензоры

- `general.file_type` и его известная метка;
- `general.quantization_version`;
- `general.alignment` (default GGUF alignment is 32 bytes when metadata is absent);
- количество тензоров;
- histogram фактических tensor type codes (например Q4_K, Q5_K, Q6_K, F16 и т.п.).

`general.file_type` — это описательная метка большинства тензоров, а не гарантия, что все тензоры имеют один тип. Для профиля показывается histogram tensor types.

### 3.4. Токенизатор и сериализация

- `tokenizer.ggml.model`
- `tokenizer.ggml.pre`
- число элементов `tokenizer.ggml.tokens`, если оно доступно;
- наличие `tokenizer.chat_template` и длина шаблона, но не полный текст шаблона в UI/logs.

Это не заменяет проверки chat template и tokenizer parity с upstream checkpoint.

### 3.5. Файл

- абсолютный путь;
- размер в байтах и GiB;
- GGUF version и byte order;
- tensor count / metadata key count;
- split number/count, если указано;
- optional SHA-256.

## 4. Что паспорт НЕ доказывает

Нельзя считать метаданные доказательством:
- того, что GGUF точно происходит от указанного upstream checkpoint;
- того, что модель Base, Instruct или Thinking;
- того, что Ruadapt — это только квантование или определённый fine-tune;
- того, что tokenizer/chat template эквивалентны HF;
- того, что GGUF совместим с установленной версией llama.cpp;
- того, что модель подходит по русскому языку, качеству или ресурсам;
- того, что состояние или Control Vector переносимы из Transformers;
- того, что модель способна к автономной внутренней активности или сознанию.

Нужно связать паспорт с внешней карточкой/репозиторием исходного checkpoint, отдельным репозиторием конвертации, release notes, hashes исходных файлов и конкретным llama.cpp binary. `general.repo_url` — это репозиторий GGUF-артефакта, а `general.source.repo_url` / `general.base_model.*.repo_url` — ссылки на исходную модельную линию; эти значения нельзя взаимозаменять.

## 5. Первый прототип

В `main` сейчас находятся следующие файлы (первоначальная реализация разрабатывалась в `feat/gguf-model-fingerprint-20261208`):
- `src/experiment_workbench/core/gguf_inspector.py` — read-only parser GGUF v2/v3;
- `tests/test_gguf_inspector.py` — synthetic fixtures и проверки структуры;
- UI для выбора GGUF-файла и просмотра метаданных в разделе «Модели», включая кнопку копирования сформированного отчёта в буфер обмена.

Инспектор сканирует header, metadata и tensor descriptors. Он не читает данные самих тензоров, поэтому результат `valid` означает, что заголовок/метаданные/описания тензоров удалось разобрать, но **не** означает полную проверку целостности GGUF или tensor payload. В UI это предупреждение отображается явно. Паспорт также не включает GGUF в текущий MOT-EXP1 capture worker: тот по-прежнему использует HF Transformers.

### Ограничения первой реализации

- Поддерживаются GGUF v2/v3.
- Полный SHA-256 доступен отдельной UI-кнопкой с подтверждением; по умолчанию он не вычисляется и запускается в фоновом потоке.
- В первой версии отображаются метаданные base model id 0; multi-parent lineage может требовать расширения.
- Split/shard определяется по метаданным; полный набор shard-файлов пока не проверяется.
- Структурный synthetic test не заменяет проверку на реальном production GGUF.
- 10 синтетических parser-тестов исполнены на временной копии и прошли под CPython 3.13.5; исходный Workbench target — Python 3.11. Это не заменяет тестирование Windows build и не проверяет реальный production GGUF.

## 6. План проверки на Windows

1. Установить/подготовить Workbench build из этой ветки только после того, как ветка пройдёт автоматические проверки в согласованном workflow.
2. Выбрать имеющийся локальный GGUF через UI. Первый выполненный пример `RUadapt Q4_K_M.gguf` — временный compatibility fixture, не выбор конечной модели.
3. Прочитать metadata и зафиксировать отчёт. **Выполнено 10 декабря 2026** на первом локальном compatibility fixture `RUadapt Q4_K_M.gguf`.
4. SHA-256 не вычислялся; полный проход по файлу остаётся отдельной необязательной операцией.
5. Сравнение хэша с внешним источником конвертации остаётся открытым, поскольку хэш не вычислялся и исходный repository в metadata не указан.
6. Сверить architecture, layers, hidden size, vocab, context, tokenizer/chat template, fine-tune metadata, source/base metadata.
7. Сверить runtime: фактический llama.cpp b12811 binary hash, build flags, CUDA runtime, args и chat template configuration.
8. Зафиксировать, какие сведения подтверждены внешним источником, какие выведены только из GGUF metadata и какие неизвестны.

Пользователь не должен вручную редактировать код или разбирать GGUF формат. Его роль — выбрать файл и запустить готовый inspector build, когда он будет доступен.

## 7. Критерии приёмки

- Невалидный magic, truncated header/metadata/descriptors, неизвестная версия, oversized counts/strings и выход за EOF приводят к понятной ошибке без падения UI.
- В отчёте явно указано, что tensor payload не читается и не проверяется; успешный разбор header не является полным file-integrity validation.
- Валидные GGUF v2/v3 возвращают основные метаданные и tensor type histogram.
- Большие tensor payload не читаются.
- Файл остаётся неизменным.
- Стандартный выбор HF-модели и MOT-EXP0/MOT-EXP1 не меняют поведения.
- Результат явно отделяет metadata-derived facts от неизвестного provenance.
- На реальном GGUF вывод совпадает с независимым просмотрщиком/официальным GGUF reader.

**Результат DYN-2 / первичный Gate 1:** read-only паспорт первого доступного локального GGUF успешно получен 10 декабря 2026; детали и границы результата зафиксированы в разделе 8. Это закрывает запуск инспектора и чтение metadata/tensor descriptors на одном реальном файле, но не полный Model Identity Lock: upstream checkpoint/converted repository и license остаются `unknown`, SHA-256 не рассчитан, а runtime не проверялся. Не делать из этого GGUF постоянную целевую модель. Следующий шаг — зафиксировать фактический llama.cpp executable/build/args и продолжить общий model-adapter feasibility; тот же протокол позднее повторяется на модели, выбранной для конечной системы. Stable v0.2.1 не трогать.

## 8. Первый реальный пользовательский запуск (10 декабря 2026)

Пользователь запустил GGUF inspector через Windows UI на файле `RUadapt Q4_K_M.gguf`. Результат в интерфейсе: `ЗАГОЛОВОК И МЕТАДАННЫЕ ПРОЧИТАНЫ`; веса модели не загружались.

Зафиксированные значения из отчёта:

| Поле | Значение |
|---|---|
| Размер файла | 2.316 GiB (2,486,509,344 bytes) |
| GGUF | v3, little-endian |
| Архитектура | `qwen3` |
| Имя в metadata | `RuadaptQwen3 4B Instruct` |
| Base name / size label | `RuadaptQwen3` / `4B` |
| File type | `MOSTLY_Q4_K_M` (15) |
| Quantization version | 2 |
| Blocks | 36 |
| Embedding length | 2560 |
| Context length | 40960 |
| Vocabulary | 146260 |
| Attention / KV heads | 32 / 8 |
| Tensor count | 398 |
| Tensor histogram | Q4_K: 216; F32: 145; Q6_K: 37 |
| Tokenizer metadata | model `gpt2`; pre-tokenizer `qwen2` |
| Chat template | присутствует, 4116 символов |
| Fine-tune metadata | `Instruct` |
| Language metadata | не указаны |
| Source/checkpoint repository | не указан |
| Source/publication URL | не указан |
| Converted GGUF repository | не указан |
| License metadata | не указана |
| SHA-256 | не вычислялся |

**Интерпретация:** это подтверждает, что inspector разобрал заголовок, metadata и tensor descriptors данного реального файла. Это не проверка tensor payload integrity, реальной загрузки модели, upstream checkpoint/revision, происхождения адаптации, tokenizer parity или runtime compatibility. Base/Instruct/adapter происхождение нельзя считать доказанным только по строке metadata.

Этот GGUF — первый доступный локальный compatibility fixture, а не утверждённая или конечная production-модель. Полный Model Identity Lock для будущего выбранного кандидата потребуется выполнить отдельно.

После обнаружения неудобства, что отчёт нельзя скопировать из UI, в `app.py` добавлена кнопка **«Копировать отчёт»**. Изменение прошло автоматический Research CI (run #155) и Windows portable build (run #106, включая smoke-test упакованного приложения); rolling pre-release опубликован. Само нажатие кнопки ещё не проверялось пользователем вручную.

