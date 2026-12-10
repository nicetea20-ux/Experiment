# DYN-4B — переход к model-adapter-neutral protocol

**Дата:** 10 декабря 2026 года  
**Статус:** no-training Gate 2 выполняется. 10 декабря 2026 первый локальный single-token BOS/input-embedding smoke на Qwen3 GGUF + llama.cpp b12811 прошёл, но полный Gate 2 остаётся OPEN. Старый DYN-4B-1 на Qwen3-1.7B-Base архивирован и не продолжается. Новое обучение запрещено до прохождения no-training integration gate.  
**Связанный разбор:** [DYN-4B model-interface postmortem](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/RESEARCH_POSTMORTEM_DYN4B_MODEL_INTERFACE.md).  
**Цель:** сделать исследование переносимым на разные семейства моделей и runtime без притворства, будто все GGUF-модели имеют одинаковый интерфейс внутренних состояний.

## 1. Что мы исправляем

DYN-4B-1 проверял узкий маршрут на локальной HF-модели Qwen3-1.7B-Base FP16 через Transformers:

- вход Language → Core: последнее непустое представление токена после Transformer и final norm;
- выход Core → Language: adapter residual к последнему normalized query vector непосредственно перед `lm_head`;
- качество ответа: выбор между двумя проверенными single-token labels.

Это не было тестом production GGUF, llama.cpp или универсального интерфейса. Модель, веса, tokenizer/runtime, способ извлечения признаков и точка внедрения являлись частью конкретного эксперимента. Его checkpoint, adapter и координаты hidden state нельзя автоматически переносить на Qwen3-4B Q4 Ruadapt, другие размеры, Base/Instruct, backend или семейства моделей.

Старый DYN-4B-1 закрыт как исторический пилот с отрицательным causal result. Мы сохраняем его артефакты и выводы, но не запускаем ещё seeds и не тюним его по held-out данным.

## 2. Главный методический принцип

**Core отделён от модели по архитектуре; связь с каждой моделью реализуется и проверяется отдельным Model Adapter.**

«Универсальный» означает общий контракт взаимодействия, а не идентичные hidden states, размеры тензоров, tokenizer, recurrent state или переносимые веса.

Повторно использовать можно:
- форму Temporal Memory Core и её чистые model-independent тесты;
- определения событий, temporal updates, state persistence и causal controls;
- формат отчётности, provenance, paired evaluation и checkpoint round-trip;
- интерфейсные схемы и инструменты preflight.

Не считать автоматически переносимыми:
- веса обученного Core, если его входная проекция обучалась на конкретных активациях;
- bridge adapter, projections, hidden states и layer mappings;
- tokenizer IDs, label tokens, thresholds, training results и калибровку;
- вывод о том, что один путь интеграции подходит другому backend.

Для переноса Core на новую модель адаптер должен отобразить представления в заранее определённый контракт либо пройти отдельное обучение проекции. Сходство размерности не доказывает семантическую эквивалентность.

## 3. Обязательный Model Adapter contract

Каждый adapter реализует явные методы/возможности. Поля могут быть `unsupported` или `unknown`; запрещено молча подменять отсутствие возможности приблизительным сигналом.

### 3.1 Identity и runtime

Adapter manifest фиксирует:

- model family / architecture и точное имя checkpoint;
- upstream source/revision, если доказаны; иначе `unknown`;
- Base/Instruct/Thinking/adapted/fine-tuned и происхождение адаптации, если известно;
- формат и реальную quantization tensor histogram;
- SHA-256 файлов, размер, shard layout;
- tokenizer/vocabulary/special tokens/chat template или serializer и их hashes;
- conversion tool/version, если GGUF получен конвертацией;
- точный runtime binary hash, release/commit, build flags, backend/CUDA/driver;
- входной API, context configuration, batch/sequence behaviour;
- аппаратный профиль и измеренные RAM/VRAM, latency и resource overhead.

GGUF passport — только identity/metadata preflight. Он не подтверждает upstream provenance, tokenizer parity, доступ к активациям, возможность вмешательства в граф или causal integration.

### 3.2 Capability manifest

Для каждой точной пары model + runtime записывать отдельно:

- `input_token_embeddings_read`;
- `input_token_embeddings_write`;
- `final_output_representation_read`;
- `layer_input_read` с указанием конкретных слоёв;
- `layer_input_write` с указанием конкретных слоёв;
- `pre_output_head_write`;
- `recurrent_state_read/write`;
- `state_persistence_restore`;
- `multi_sequence_safe`;
- `chat_template_control`;
- `custom_graph_required`;
- точный вызов/API, dtype, shape, device и ограничения каждой возможности.

Для каждого поля допустимы только `verified`, `unsupported`, `unknown`, плюс доказательство и тест. Возможность, которую нашли только в заголовке API, но не вызвали на целевой модели, остаётся `unknown`, а не `verified`.

### 3.3 Функциональный контракт

Минимальные операции:

1. `inspect_identity()` — вернуть проверенный паспорт модели и runtime.
2. `inspect_capabilities()` — вернуть manifest возможностей.
3. `serialize_and_tokenize(event)` — использовать точный serializer/tokenizer этой модели.
4. `encode_observation(event)` — вернуть observation representation и происхождение: API, слой/позиция, dtype, shape.
5. `condition_query(query, core_state)` — применить Core state через явно названный механизм; сообщить, где именно он входит в model path.
6. `score_or_generate(query)` — получить ответы/логиты нативным output path модели; не полагаться на случайные single-token labels без tokenization audit.
7. `baseline_parity()` — доказать, что выключенный adapter/нулевое воздействие воспроизводит базовый путь.
8. `save_restore_state()` и `cancel_and_health_check()`.
9. `measure_resources()` — измерить peak/steady RAM/VRAM, latency и накладные расходы.

Контракт задаёт поведение, а не конкретный Python-класс или способ реализации. Для каждого backend допускается собственная реализация.

### 3.4 Автоматическое обнаружение и проверка установленной модели в конечной системе

DYN-4B feasibility — первый конкретный профиль, но не шаблон с зашитым Qwen3 checkpoint. Конечная AI Girlfriend должна обнаруживать фактически загруженную модель и runtime, строить `InstalledModelProfile`, выбирать adapter из registry и запускать общий test orchestrator по capability manifest.

Общие runtime/conformance tests не должны требовать `architecture == qwen3` или конкретное имя GGUF. Архитектурно специфические операции реализуются в adapter modules и подключаются по обнаруженной паре family + backend. Неизвестная архитектура должна давать понятный `unknown/unsupported` report, а не false green и не автоматическое переключение на другую модель.

CI contract tests проверяют orchestrator, fake runtimes и зарегистрированные adapters на synthetic profiles. Отдельный installed-model acceptance run на машине пользователя использует фактическую модель, которую Engine действительно загружает. Эти два вида тестов не подменяют друг друга.

После изменения model/shards/tokenizer/chat template/runtime binary/build/adapter version старые результаты соответствующего профиля инвалидируются. Startup preflight должен оставаться лёгким; глубокие causal и resource tests выполняются отдельными этапами. Никаких автоматических загрузок моделей, training, изменения production config или SQLite ради тестов.

Полная спецификация конечного продукта: [MODEL_AGNOSTIC_RUNTIME_TESTING_REQUIREMENTS.md](https://github.com/nicetea20-ux/AI_Research/blob/main/AI_Girlfriend_Next/MODEL_AGNOSTIC_RUNTIME_TESTING_REQUIREMENTS.md).



## 4. Аудит целевого llama.cpp b12811

Текущий production app v0.2.1 загружает GGUF не напрямую в Python: `app/engines/llama_server.py` управляет отдельным `llama-server.exe` и посылает ему OpenAI-compatible HTTP запросы на `/v1/chat/completions`. Это подтверждено чтением исходника приложения. Обычный HTTP вызов не даёт Workbench доступ к произвольным скрытым слоям.

Проверен исходный код llama.cpp именно на tag `b12811`, а не предположительно на «текущем llama.cpp»:

- [tools/server/README-dev.md at b12811](https://github.com/ggml-org/llama.cpp/blob/b12811/tools/server/README-dev.md) прямо относит expose intermediate activations via API к out-of-scope; документ предупреждает, что `eval_callback` не является стабильным решением и не предназначен для multi-sequence setup.
- [include/llama.h at b12811](https://github.com/ggml-org/llama.cpp/blob/b12811/include/llama.h) предоставляет `llama_set_embeddings_layer_inp(ctx, layer, true)` и `llama_get_embeddings_layer_inp(ctx, layer)`. Это путь захвата layer input для диагностики; setter включает capture, а не записывает произвольный новый hidden state обратно в слой.
- Тот же C API предоставляет `llama_batch_ext_add_embd(...)`: входной элемент может быть задан внешним input embedding вместо обычного token ID. [llama-graph.cpp at b12811](https://github.com/ggml-org/llama.cpp/blob/b12811/src/llama-graph.cpp) показывает, как такой embedding подаётся в начальный embedding input графа. Это кандидат на soft-prefix / virtual-token conditioning, а не arbitrary layer injection.
- `llama_batch_ext_set_embd_state(...)` — отдельный architecture/context-specific дополнительный state input, а не произвольный общий hook. Заголовок b12811 перечисляет примеры контекстов, которые его используют: MTP, Qwen3-VL deepstack и LiliCorr; реальный граф задаёт ожидаемую ширину state. Для обычной Qwen3 causal context этот путь не считать доступным, пока прямой тест не докажет обратное.
- Не путать его с `llama_batch_ext_set_embd_state_row(...)` + `llama_set_ctx_state_src(...)`: это иной механизм, читающий state rows из `h_nextn` device buffer. В [llama-context.cpp at b12811](https://github.com/ggml-org/llama.cpp/blob/b12811/src/llama-context.cpp) `supports_state_row()` возвращает false вне `LLAMA_CONTEXT_TYPE_MTP`, и дополнительно проверяет размер буфера и backend compatibility.
- Отдельно `llama_batch_ext_add_embd_row(...)` берёт строки layer-input device buffer другого контекста; header требует DFlash/DSpark decoder context и соответствующий layer-input buffer. Это тоже не general-purpose Qwen3 hook.
- `llama_get_embeddings_ith` выдаёт выходные token embeddings; это не равнозначно доступу к любому промежуточному слою.

**Вывод по b12811:** стабильного универсального публичного API для произвольного read/write внутреннего слоя или residual перед `lm_head` мы не подтвердили. При этом имеется реальный низкоуровневый input-embedding path для внешнего вектора; его работоспособность для конкретного GGUF/Qwen3 ещё нужно проверить. Нельзя объявлять ни «интеграция невозможна», ни «всё уже поддерживается».

Прямой C API требует native binding / C++ shim / отдельного экспериментального host. Нынешний production `llama-server.exe` HTTP интерфейс сам по себе такого вмешательства не предоставляет. Это не повод сейчас менять production runtime или форкать приложение.

## 5. Первые два возможных пути интеграции

### Path A — virtual input / soft-prefix через direct C API

Первый кандидат для дешёвой feasibility проверки:

- подать один или несколько внешних embedding rows через `llama_batch_ext_add_embd`;
- проверить, что точный shape/dtype/position/sequence контракт соответствует выбранной Qwen3 GGUF;
- сравнить baseline без вектора, нулевой вектор, неизменный внешний вектор и контрольные векторы;
- установить, что влияние проходит через штатные слои модели, а не только добавляет текст в prompt.

Это conditioning на входе модели, не модификация внутренних attention activations. Если этот путь причинно полезен, он может стать достаточно простым адаптером. Но результат нельзя называть эквивалентом DYN-4B-1 residual перед `lm_head`.

### Path B — custom graph intervention

Если научное требование действительно нуждается во вмешательстве на промежуточном слое или перед output head, потребуется отдельное исследование custom ggml graph/hook.

- Сначала определить один точный tensor site и архитектуру.
- Оценить, можно ли реализовать точку вмешательства как минимальное расширение, не создавая общий fork ради одного пилота.
- Зафиксировать поведение batching, multiple sequence, KV state, CUDA/CPU backend, save/restore и cancellation.
- Проверить, что intervention остаётся корректным при prompt reuse и повторном вызове.
- Отдельно оценить стоимость поддержки при смене модели или версии llama.cpp.

Path B не начинать, пока Path A не оценён и не показано, что он недостаточен для научного вопроса. `eval_callback` не назначать скрытым универсальным решением.

## 6. Обязательный порядок работ

### Gate 0 — freeze исторического эксперимента

- Не запускать новые seeds и не обучать дальше адаптер DYN-4B-1 на Qwen3-1.7B.
- Сохранить seed17 run, summary, dataset manifest, hashes и checkpoint как negative/reproducibility baseline.
- Отдельно записать report-writer error и успешный rerun; не смешивать техническую ошибку с научным результатом.

### Gate 1 — target Model Identity Lock

**Переиспользовать существующий инспектор, не писать новый GGUF parser.** В Workbench main уже есть `src/experiment_workbench/core/gguf_inspector.py` и UI для выбора GGUF:
- читает GGUF v2/v3 header, metadata и tensor descriptors;
- собирает histogram tensor type codes;
- извлекает архитектуру, dimensions, tokenizer metadata, наличие/длину chat template, source/base/converted repository metadata, quantizer, license/language, shard hints;
- может отдельно посчитать полный SHA-256 по явному действию;
- не читает и не загружает tensor payload в RAM/VRAM.

Его ограничения обязательны к сохранению в отчёте: `valid=true` означает, что parser разобрал header/metadata/tensor descriptors, а не что payload цел, модель загрузится или provenance истинно. Metadata links — только заявленные значения. Инспектор не устанавливает Base/Instruct/adapter происхождение без внешних источников, не проверяет tokenizer parity с HF, не подтверждает совместимость с llama.cpp и ничего не говорит о доступе к hidden states.

Первый доступный локальный GGUF использовать только как временный compatibility fixture, а не как выбранную конечную модель. **Первый реальный паспорт получен 10 декабря 2026** для `RUadapt Q4_K_M.gguf`: GGUF v3, заявленная архитектура `qwen3`, имя в metadata `RuadaptQwen3 4B Instruct`, 36 блоков, embedding length 2560, context 40960, vocab 146260, 32 attention heads / 8 KV heads, 398 тензоров; histogram `Q4_K: 216`, `F32: 145`, `Q6_K: 37`; tokenizer metadata `gpt2` / `qwen2`, chat template 4116 символов. Source/checkpoint/converted-repository и license metadata не указаны; SHA-256 не вычислялся. Неподтверждённое происхождение остаётся `unknown/unverified`.

Это закрывает подзадачу запуска read-only инспектора и чтения metadata/tensor descriptors на одном реальном файле, но **не** весь Model Identity Lock: upstream checkpoint/revision, точная линия конвертации, hash и фактический runtime ещё не зафиксированы. Не делать из этого GGUF постоянную целевую модель; тот же общий протокол позднее применить к фактической модели, выбранной для конечной системы.

Точный runtime build уже закреплён в production build script `AI_Girlfriend_Next/packaging/prepare_llama_runtime.py`: upstream tag `b12811`, release engine asset SHA-256 `60987baab09c8f7ed6858bc85cd068ab03e9b6b2e181e27ceb043273bdb0ccfb`, CUDA runtime asset SHA-256 `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6`. Это hashes архивов, а не отдельного `llama-server.exe`; фактический runtime executable hash и `--version` должны быть считаны с установленной сборки. Скрипт извлекает `llama-server.exe`, DLL и license files; он не поставляет C API headers/import libraries. Поэтому нельзя считать, что в готовом runtime package уже есть готовый SDK для native binding.

**Практический способ обнаружения на Windows:** runtime-паспорт теперь формируется внутри AI Girlfriend Next, поскольку именно это приложение создаёт и контролирует процесс `llama-server.exe`. Когда модель запущена, открой правую панель **«Журнал»** и нажми **«Копировать паспорт»** в секции «Паспорт Runtime». По явному нажатию Engine получает полный путь и SHA-256 исполняемого файла, запускает отдельный короткий вызов `llama-server.exe --version`, показывает PID, фактически удерживаемую модель, backend, порт и сохранённую безопасную копию параметров старта. UI копирует сформированный текст в буфер обмена, с fallback для WebView.

Значение временного секрета после `--api-key` заменяется на `<REDACTED>` ещё в Engine до передачи данных в API/UI. Сам секрет, сырая командная строка и ключ не попадают в отчёт или журнал. Вычисление SHA-256 и запрос версии не выполняются фоновым опросом — только по нажатию пользователя. PowerShell и ручное обращение к системному списку процессов не требуются.

Это fingerprint реально управляемого runtime процесса, а не доказательство upstream checkpoint, целостности весов, tokenizer parity или model/Core compatibility. Фактический отчёт с пользовательской установки будет получен после установки rolling pre-release и запуска модели.

Этот локальный профиль — только первый тестовый fixture для проверки инструментария и runtime-пути. Он не выбирает production-модель и не должен превращаться в скрытую зависимость общего adapter contract, Installed Model Discovery или test runner.

### Gate 2 — no-training runtime feasibility

Без обучения Core/adapter и без изменения production app:

1. Собрать минимальный экспериментальный native host/adapter для точного llama.cpp b12811 C API или иного доказанного пути.
2. Проверить tokenizer/chat-template equivalence и baseline logits/output parity с обычным путём.
3. Выполнить пробный input embedding injection; проверить no-op parity через повторную подачу точного captured layer-0 token embedding. Нулевой и ненулевой внешние векторы — отдельные perturbation controls; zero vector не является no-op.
4. Проверить, что модельные веса не меняются.
5. Проверить checkpoint/state handling, error/cancel path и отсутствие cross-sequence contamination.
6. Измерить overhead RAM/VRAM/latency без тяжёлого обучения.
7. Если требуется layer input capture, проверить только read-only capture и точную семантику tensor.

**Stop condition:** если нельзя воспроизвести базовые logits или однозначно определить tensor contract, никаких тренировок и «попробуем на удачу» не проводить.

### Подготовлен первый target-specific native probe

10 декабря 2026 в `Experiment/main/native/dyn4b2_probe/` добавлен изолированный Windows/MSVC host для фактической пары `RUadapt Q4_K_M.gguf` + llama.cpp b12811 (commit `48235f9e588d734f088e08026bcf8787763e8ca2`). В комплект входят source, launcher/preflight, точные публичные headers b12811 и upstream MIT license.

Проба ограничена Qwen3 и single-sequence BOS smoke:
- читает вход Qwen3 transformer block 0 через `llama_get_embeddings_layer_inp(ctx, 0)` после read-only capture;
- подаёт этот же вектор через `llama_batch_ext_add_embd` и сравнивает полный logits-вектор с token baseline — это корректный no-op replay;
- дополнительно подаёт zero и deterministic non-zero vectors как perturbation controls, проверяет повторяемость и baseline после memory reset;
- проверяет hashes GGUF, `llama.dll` и `llama-server.exe` до/после, запрашивает версию b12811, пишет RAM/VRAM telemetry и строку actual GPU offload, если она доступна.

Launcher требует остановленного `llama-server.exe`, не менее 5 000 MB свободной VRAM и 4 096 MB свободной RAM, `nvidia-smi`, MSVC x64 и локальные runtime DLL. Он не убивает процессы, ничего не скачивает и не изменяет модель. Requested GPU layers = 99; если модель не помещается, загрузка должна завершиться ошибкой и тест нельзя обходить снижением preflight без отдельного пересмотра.

**Фактический статус (10 декабря 2026):** локальный native host собран и запущен. Для пары `RUadapt Q4_K_M.gguf` + llama.cpp b12811 / commit `00d5c142c` CUDA backend обнаружен, offload составил `37/37`. Replay точного captured входа Qwen3 block 0 через `llama_batch_ext_add_embd` воспроизвёл весь BOS logits-вектор с нулевым отличием; repeatability, reset, finite controls и non-zero perturbation прошли. SHA-256 GGUF, `llama.dll` и `llama-server.exe` до/после совпали; обучения и записи модели не было. Детальные hashes/ресурсы и caveats внесены в [native probe protocol](DYN4B2_NATIVE_PROBE_PROTOCOL.md).

**Это только single-token smoke PASS; Gate 2 не закрыт.** Не проверены tokenizer/chat-template parity, несколько токенов и их позиции, независимые sequence states, save/restore, error/cancel и per-process VRAM. `n_ctx=64` requested при фактическом размере `256` — ожидаемый padding в b12811 (`GGML_PAD(cparams.n_ctx, 256)`; [исходник](https://github.com/ggml-org/llama.cpp/blob/b12811/src/llama-context.cpp#L423-L430)), а не дефект. Пустое поле `process_exit_code` остаётся диагностической неопределённостью: текущий tracked launcher считывает `$proc.ExitCode` после `WaitForExit`, поэтому сначала сравнить версию скрипта в архиве с версией в Git, а затем решать, нужен ли кодовый патч. Следующий run должен проверять новую функциональность, а не повторять прежний BOS тест.

### Gate 3 — adapter contract and Core handshake

- Зафиксировать schema adapter manifest и feature provenance.
- Подключить синтетический event/query через целевой adapter.
- Проверить Core input/output shapes, normalization, dtype, device, timing и serialization.
- Убедиться, что Core state реально проходит к выбранной точке conditioning и меняет native model output.
- Прогнать no-Core, zero/frozen, reset, shuffled-state, random-state и correct-state interventions.
- На этом этапе допустимы только smoke/synthetic deterministic vectors; это ещё не обучение и не causal success.

### Gate 4 — preregistered causal pilot

Только после прохождения Gate 2 и Gate 3:
- зафиксировать новую задачу и неизменяемые train/dev/held-out manifests;
- проверить, что baseline не видит скрытую историю через query/template/token leakage;
- использовать native output scoring, корректный multi-token scoring если требуется;
- оценивать paired effect correct state относительно no-Core и каждого контроля отдельно;
- измерять обновлённую и неизменённую связи раздельно;
- не тюнить по held-out/test;
- если pilot не проходит заранее заданный causal threshold — остановиться и изменить одну конкретную гипотезу, не запускать multi-seed;
- multi-seed confirmation (например, seeds 17/29/43) разрешается только после валидного pilot и preregistration.

### Gate 5 — representative candidate portability

После первичного адаптера проверить контракт на ограниченном наборе из максимум 3–5 обоснованных представителей разных архитектур/backend, включая один recurrent/SSM вариант, если он релевантен. Не скачивать большие модели до проверки лицензии, исходников, памяти, I/O и локальной ресурсной feasibility. Смысл — проверить границы контракта, а не провести бесконечный конкурс моделей.

## 7. Что считается успешным результатом

Отдельно сообщать пять уровней:

1. **Identity:** модель и runtime однозначно идентифицированы настолько, насколько доступны доказательства.
2. **Access:** адаптер читает именно тот feature/state, который заявляет.
3. **Conditioning:** Core state реально проходит к описанной точке model computation.
4. **Causal function:** correct state reproducibly improves held-out target behaviour versus no-Core и controls.
5. **Operational viability:** нужный механизм работает в безопасном RAM/VRAM/latency budget и сохраняет модель резидентной.

Положительный input injection smoke test закрывает только техническую часть доступа/conditioning. Он не доказывает полезную память, cognition, generality или consciousness.

## 8. Запреты после исправления

- Не начинать training before exact target runtime/access feasibility.
- Не использовать лабораторную модель как substitute for production model без явно ограниченного research question и declared portability scope.
- Не переносить adapters, hidden states, projections, layer sites, token IDs или thresholds между профилями без exact validation.
- Не считать GGUF passport достаточным для adapter compatibility.
- Не считать HTTP embeddings endpoint arbitrary layer access.
- Не использовать architecture-specific state inputs, MTP-only state-row API или DFlash/DSpark embedding-row API как general-purpose Core hook.
- Не встраивать Core в production и не менять v0.2.1, SQLite schema v2, llama-server runtime, release assets или workflows без отдельного ADR и явного решения владельца.

## 9. Следующий конкретный шаг

GGUF inspector и metadata/tensor descriptor review первого локального compatibility fixture выполнены, но полный Identity Lock остаётся открытым: upstream provenance/license и SHA-256 самого GGUF неизвестны. Runtime Passport получен: `llama-server.exe` — b12811 / commit `00d5c142c`, executable SHA-256 `a8ea7129882e77a29d014cfbb746092276b47fe2bdf04b7ffe5e6a5562d565e7`; `RUadapt Q4_K_M.gguf` загружена, runtime сообщает backend `cuda`, обычный запрос успешно обработан. Это не подтверждает точное число GPU-offloaded layers или расход VRAM.
Следующий шаг — пользовательский запуск подготовленного native probe по инструкции `native/dyn4b2_probe/README.md`. Локальная компиляция и первый BOS smoke уже завершены. Не повторять их без причины. Следующая работа — сверить launcher для объяснения пустого `process_exit_code`, затем расширить no-training probe на multi-token/positions, sequence isolation, save/restore, cancel/error, tokenizer/chat-template parity и process-level ресурсы. Padding `n_ctx=64` → actual `256` в b12811 штатный. Не начинать обучение, не менять production app/runtime и не повторять старый HF residual experiment.
