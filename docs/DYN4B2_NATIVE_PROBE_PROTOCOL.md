# DYN-4B-2 — native no-training feasibility probe

**Статус:** первая попытка 10 декабря остановилась на PowerShell NativeCommandError при чтении `llama-server.exe --version`; компиляция не начиналась. После исправления stdout/stderr и ранней диагностики вторая попытка прошла preflight и успешно собрала C++ host. На шаге `llama_supports_gpu_offload()` probe получил `false` и остановился до загрузки модели/logits. GGUF и runtime hashes до/после совпали. Это не доказывает отсутствие CUDA в runtime: аудит b12811 показывает, что `llama_backend_init()` вызывает `ggml_backend_load_all()`, который ищет backend DLL в каталоге EXE и текущем рабочем каталоге. Наш EXE лежит в LocalAppData build, а `ggml-cuda.dll` — в RuntimeDir; старый launcher не задавал рабочий каталог. Исправление: запуск native host с `-WorkingDirectory $RuntimeDir`, плюс явное обновление ExitCode после WaitForExit. Следующий запуск должен проверить backend discovery; он ещё не выполнен.  
**Fixture:** локальный `RUadapt Q4_K_M.gguf`, metadata сообщают `qwen3`.  
**Runtime:** установленный llama.cpp b12811 из Runtime Passport.  
**Область:** только input-embedding path. Без обучения и production-интеграции.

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

PASS подтверждает только следующее: **данная пара Qwen3 GGUF/runtime принимает внешний input embedding и сохраняет baseline, когда ей передан точный исходный вход layer 0.**

Это не доказывает полезную семантику памяти, возможность произвольной записи в скрытые слои или причинную пользу Temporal Memory Core. Изучение более глубоких layer inputs — отдельный необязательный этап.

## Версии и происхождение

Публичные headers и upstream MIT license в `native/dyn4b2_probe/vendor/llama-b12811` скопированы из тега `b12811`. Пакет приложения отдельно закрепляет Windows CUDA 12.4 engine archive и CUDA runtime archive своими SHA-256. Probe хеширует локальные DLL и GGUF; имя файла не используется как доказательство происхождения checkpoint.
