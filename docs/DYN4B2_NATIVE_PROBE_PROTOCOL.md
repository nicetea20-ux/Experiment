# DYN-4B-2 — native no-training feasibility probe

**Статус:** 10 декабря после исправления PowerShell capture и запуска native host с `-WorkingDirectory $RuntimeDir` локальная компиляция и запуск прошли. Ограниченный BOS/single-sequence probe завершился `overall_gate=PASS`. Это подтверждает input-embedding replay только для одного токена; полный DYN-4B Gate 2 остаётся OPEN. `n_ctx=64` → `actual=256` объясняется штатным padding в b12811; пустой `process_exit_code` требует сверки версии launcher, использованной для запуска.  
**Fixture:** локальный `RUadapt Q4_K_M.gguf`, metadata сообщают `qwen3`.  
**Runtime:** установленный llama.cpp b12811 из Runtime Passport.  
**Область:** только input-embedding path. Без обучения и production-интеграции.

## Результат первого локального запуска — 10 декабря 2026

Пара: `RUadapt Q4_K_M.gguf` + llama.cpp b12811 / commit `00d5c142c`. CUDA backend обнаружен; GPU offload — `37/37`.

| Проверка | Результат |
|---|---|
| Обычный BOS token path vs replay captured layer-0 embedding | PASS; все logits совпали точно |
| Максимальная / средняя абсолютная разница | `0` / `0` |
| RMSE / cosine similarity | `0` / `1.0` |
| Repeatability / reset | PASS |
| Конечность control outputs | PASS |
| Ненулевой perturbation меняет logits | PASS |
| SHA-256 GGUF, `llama.dll`, `llama-server.exe` до/после | совпали |
| Обучение / запись файлов модели | не выполнялись |

SHA-256:
- GGUF: `e98b746c020b867bbd1786f53e496aa17a453548683f120f14c56451373de5db`
- `llama.dll`: `5ae087976895aa804664af4f617d0b1dd3a3fe1d826f0fa244d1af4220384cda`
- `llama-server.exe`: `a8ea7129882e77a29d014cfbb746092276b47fe2bdf04b7ffe5e6a5562d565e7`

| Ресурс / время | Измерение |
|---|---:|
| Свободная VRAM до / после | 6971 / 7021 MB |
| Свободная RAM до старта | 9824 MB |
| Занятость всего GPU до / пик | 987 / 3437 MB |
| CUDA model buffer | 2364.54 MiB |
| CPU-mapped model buffer | 292.92 MiB |
| Peak Working Set / Private Bytes | 2756 / 2972 MB |
| Загрузка модели / создание контекста | 1641 / 140 ms |
| Baseline forward | около 203 ms |

**Ограничения телеметрии и отчёта:** per-process VRAM sample отсутствует (`probe_gpu_memory_samples=0`), поэтому общий GPU peak не является измерением потребления одного probe. В отчёте запрошен `n_ctx=64`, а фактический `llama_n_ctx(c)` равен `256`. Это ожидаемо: исходник b12811 выполняет `GGML_PAD(cparams.n_ctx, 256)` перед созданием context ([строки 423–430](https://github.com/ggml-org/llama.cpp/blob/b12811/src/llama-context.cpp#L423-L430)). `process_exit_code` в `run-summary.txt` пуст, несмотря на `overall_gate=PASS` в native report. При этом текущий tracked `run.ps1` считывает `$proc.ExitCode` после `WaitForExit`; нужно установить, совпадает ли версия launcher в архиве с текущим исходником, прежде чем вносить исправление. `stderr.log` содержит подробный обычный вывод llama.cpp (около 380 KB); сам факт наличия stderr не означает ошибку. Provenance/source и license GGUF остаются `unknown`.

Пакет результата: `20261210-191125.rar` (локальный архив отчёта и логов; не включать бинарный архив в Git).

**Интерпретация:** это узкий single-token BOS/input-embedding smoke PASS, а не закрытие полного Gate 2. Не проверены tokenizer/chat-template parity, последовательность из нескольких токенов и позиции, изоляция нескольких sequence, save/restore, error/cancel и полноценная per-process/длительная ресурсная телеметрия.


## Вопрос и решение

Может ли точная установленная пара Qwen3 GGUF/runtime принять внешний embedding через C API b12811 и при этом сохранить исходное поведение, если передать в неё точный embedding обычного токена?

Если replay не сохраняет baseline logits, исследование останавливается для анализа расхождения. К обучению или произвольному hidden-layer hook не переходим.

## Что подтверждено исходниками b12811

Публичный header определяет `llama_embd` как указатель на float-данные, число строк и ширину и предоставляет `llama_batch_ext_add_embd`. Реализация проверяет общую ширину вектора относительно ширины входа модели.

Граф Qwen3 записывает вход transformer block 0 в `t_layer_inp[0]`. Публичные функции `llama_set_embeddings_layer_inp(ctx, 0, true)` и `llama_get_embeddings_layer_inp(ctx, 0)` дают read-only доступ к этому значению.

В loader Qwen3 из b12811 не задаётся embedding scale. Probe также не добавляет LoRA. Поэтому для данного fixture снятый вход block 0 используется как точный контрольный вектор исходного token lookup. Это утверждение относится к этой архитектуре и конфигурации, а не ко всем моделям.

## Последовательность

1. **Preflight:** проверить версию/commit server, нужные DLL, наличие GPU-инструментов, отсутствие работающего llama-server, свободные RAM/VRAM и MSVC x64. При невыполнении условия — остановка.
2. **Build:** собрать отдельный native host по публичным заголовкам b12811 и динамически загрузить уже установленный `llama.dll`. Import library и пересборка runtime не нужны.
3. **Baseline + capture:** загрузить локальный GGUF, создать маленький context, вычислить logits одного BOS-токена и захватить вход layer 0.
4. **No-op replay:** передать тот же вектор через `llama_batch_ext_add_embd`; сравнить все logits с token baseline.
5. **Controls:** проверить нулевой и детерминированный ненулевой вектор с таким же RMS. Оба должны давать конечные logits; ненулевой должен измеримо изменить logits. Нулевой вектор не считается no-op.
6. **Repeatability/state reset:** повторить replay и вычислить baseline заново после очистки sequence memory.
7. **Integrity/resources:** сравнить SHA-256 GGUF, `llama.dll` и `llama-server.exe` до/после; измерить RAM/VRAM и сохранить строку фактического GPU offload, если llama.cpp её выведет.

## Backend discovery в отдельном host

Вторая попытка подтвердила preflight и компиляцию, но `llama_supports_gpu_offload()` вернул false до загрузки GGUF. В b12811 `llama_backend_init()` вызывает `ggml_backend_load_all()`, а поиск backend DLL использует каталог исполняемого файла и текущий рабочий каталог (если отдельный GGML_BACKEND_DIR не задан). Native EXE хранится в LocalAppData, тогда как `ggml-cuda.dll` находится в установленном RuntimeDir. Поэтому launcher теперь задаёт RuntimeDir как рабочий каталог native host через `Start-Process -WorkingDirectory`; это позволяет штатному loader обнаружить `ggml-cuda.dll`, не копируя DLL и не изменяя runtime. Это обоснованная причина предыдущего false, но результат исправления должен подтвердить следующий запуск.

## Диагностика launcher

- Вывод `llama-server.exe --version` сохраняется в `version.stdout.txt` и `version.stderr.txt`; текст из stderr не должен трактоваться как ошибка сам по себе.
- Вывод MSVC сохраняется в `compile.stdout.txt`, `compile.stderr.txt` и объединённом для чтения `compile.log`.
- `preflight.log` и начальный `run-summary.txt` создаются до проверок, поэтому ранняя остановка не должна оставлять пустую папку.
- Первая ошибка была обнаружена до компиляции; она не даёт оснований повторять сам эксперимент или менять модель/runtime.

## Ограничения безопасности

- Скрипт не останавливает процессы. При любом работающем `llama-server.exe` он откажется продолжать.
- Минимум 5 000 MB свободной VRAM и 4 096 MB свободной RAM.
- Не скачивает модель или runtime.
- Загружает GGUF для чтения; не сохраняет и не обучает веса.
- Создаёт только отдельный EXE в LocalAppData и текстовые отчёты в отдельной папке LocalAppData.
- При отказе preflight или компиляции не следует запускать повторно без диагностики.

## Интерпретация

Локальный `overall_gate=PASS` подтверждает только следующее: **данная пара Qwen3 GGUF/runtime принимает внешний input embedding и сохраняет BOS baseline, когда ей передан точный captured вход layer 0.**

Это не доказывает полезную семантику памяти, возможность произвольной записи в скрытые слои, причинную пользу Temporal Memory Core или готовность adapter. Полный Gate 2 остаётся открытым. Следующие no-training проверки: multi-token replay с позициями/порядком, изоляция нескольких sequence, save/restore, error/cancel, tokenizer/chat-template parity с обычным server path и per-process resource telemetry. Считать `n_ctx=64` → actual `256` штатным padding; проверить происхождение пустого `process_exit_code` по точной версии launcher. Не повторять тот же BOS smoke без изменения кода/гипотезы.

## Версии и происхождение

Публичные headers и upstream MIT license в `native/dyn4b2_probe/vendor/llama-b12811` скопированы из тега `b12811`. Пакет приложения отдельно закрепляет Windows CUDA 12.4 engine archive и CUDA runtime archive своими SHA-256. Probe хеширует локальные DLL и GGUF; имя файла не используется как доказательство происхождения checkpoint.
