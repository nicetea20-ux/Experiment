# DYN-4B-2 — native no-training feasibility probe

**Статус на 12 декабря 2026:** single-token native smoke **PASS** на фактической временной паре `RUadapt Q4_K_M.gguf` + llama.cpp b12811 / commit `00d5c142c`. Результат подтверждён архивом `20261210-191125.rar`: preflight начался 10 декабря в 19:11:25 (+03), probe завершился с `overall_gate=PASS`. Первая попытка в 18:24 (+03) действительно остановилась с `gpu_offload_supported=false`; после запуска native host с рабочим каталогом `RuntimeDir` backend CUDA был обнаружен, и вторая попытка прошла.

**Что именно прошло во второй попытке:**
- CUDA backend обнаружен; фактический offload — 37/37 слоёв.
- Для одного BOS-токена захвачен вход block 0 и повторно подан через `llama_batch_ext_add_embd`; полный logits-вектор совпал с token baseline: max abs = 0, mean abs = 0, RMSE = 0, cosine = 1.
- Повторяемость и baseline после очистки sequence memory прошли с точным совпадением.
- Zero и deterministic non-zero perturbation controls дали конечные logits; ненулевой вектор изменил logits.
- SHA-256 GGUF, `llama.dll` и `llama-server.exe` до/после совпали; обучение не выполнялось, попытки записи весов не было.

Это закрывает только **single-token BOS input-embedding smoke**. Полный no-training Gate 2 остаётся открытым: multi-token/position parity, interleaved sequence isolation, save/restore, error/cancel, tokenizer/chat-template parity и per-process resource telemetry ещё не проверены.

**Отдельная неисправность отчётности диагностирована: `run.ps1` использует `Start-Process -NoNewWindow` и позднее читает `$proc.ExitCode`, но не кэширует `$proc.Handle` до завершения процесса. Это совпадает с известным PowerShell defect [#20400](https://github.com/PowerShell/PowerShell/issues/20400): в такой конфигурации `.ExitCode` может вернуться `$null`; workaround — обратиться к `.Handle` сразу после старта. Присланный владельцем `run.ps1` побайтно совпадает с текущим tracked-файлом (`git blob SHA c1f4f66...`). Архив не содержит сам launcher, поэтому точную копию запуска восстановить нельзя; однако симптом и код совпадают с известным дефектом. Исправление влито в `Experiment/main` коммитом `84a8fbc`: кэширование handle, preflight self-test с ожидаемым exit code 23, отдельный `TEST_EXITCODE.bat` / `-ExitCodeSelfTestOnly` (без загрузки модели) и явное `unknown` вместо пустого поля при остаточном сбое. **Проверка исправления на пользовательском Windows — PASS, 12 декабря 2026, 11:52:37 (+03):** `expected_exit_code=23`, `actual_exit_code=23`, `process_handle_cached=true`, `status=passed`. Отчёт: `%LOCALAPPDATA%\\AI-Girlfriend-DYN4B2\\exitcode-selftest\\20261212-115237-report.txt`. Это подтверждает работу исправленного Start-Process/Handle пути в текущей среде Windows и отдельный self-test без загрузки модели, без llama.cpp и без GPU. Исторический фактический exit code прошлой native-пробы остаётся `unknown`; задним числом восстановить его нельзя.

**Resource caveat:** в архиве `probe_gpu_memory_samples=0`, поэтому per-process VRAM неизвестна. `peak_total_vram_used_mb=3437` — общий показатель GPU, его нельзя целиком приписать probe. Исторический peak Working Set — 2756 MB, Private Bytes — 2972 MB; эти значения относятся только к этому b12811 smoke, не к текущему b13146 runtime и не являются полным resource acceptance.  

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

**Два отдельных этапа запуска обязательны.** Обычный `RUN_DYN4B2.bat` без флагов выполняет только preflight и завершается до компиляции native host и загрузки модели. Полный запуск требует отдельного явного `-RunProbe` и согласия после проверки preflight-отчёта.

1. **Static preflight:** если пути не переданы параметрами, пользователь выбирает GGUF-файл и папку runtime через Windows dialogs. Launcher проверяет необходимые файлы, точную версию `llama-server.exe` (**build 12811 / commit 00d5c142c**), наличие CUDA DLLs и MSVC x64, отсутствие работающего `llama-server.exe`, свободную RAM/VRAM. Этот этап не хеширует многогигабайтную модель, не компилирует native host, не загружает модель и не запускает CUDA inference. При неверной версии или нехватке ресурсов — остановка. Результат записывается в `run-summary.txt`.
2. **Explicit native run:** только `RUN_DYN4B2.bat -RunProbe` после отдельного согласия повторяет preflight, вычисляет исходные SHA-256 и собирает отдельный native host по публичным заголовкам b12811. Import library и пересборка runtime не нужны.
3. **Baseline + capture:** загрузить локальный GGUF, создать маленький context, вычислить logits одного BOS-токена и захватить вход layer 0.
4. **No-op replay:** передать тот же вектор через `llama_batch_ext_add_embd`; сравнить все logits с token baseline.
5. **Controls:** проверить нулевой и детерминированный ненулевой вектор с таким же RMS. Оба должны давать конечные logits; ненулевой должен измеримо изменить logits. Нулевой вектор не считается no-op.
6. **Repeatability/state reset:** повторить replay и вычислить baseline заново после очистки sequence memory.
7. **Integrity/resources:** сравнить SHA-256 GGUF, `llama.dll` и `llama-server.exe` до/после; измерить RAM/VRAM и сохранить строку фактического GPU offload, если llama.cpp её выведет.

Параметры `-ModelPath` и `-RuntimeDir` позволяют передать оба пути явно. Если путь не задан, открывается соответствующий file/folder picker. Путь runtime не определяется по имени установленного приложения: решающим является реальный вывод `llama-server.exe --version`. Актуальный b13146 не является допустимой заменой b12811 в этом fixture.

## Backend discovery в отдельном host

Первая попытка остановилась до загрузки модели: `llama_supports_gpu_offload()` вернул false. Причина — native EXE находился в LocalAppData, а `ggml-cuda.dll` в RuntimeDir; b12811 ищет backend DLL с учётом каталога EXE и текущего рабочего каталога. Commit `7f14c91` добавил `Start-Process -WorkingDirectory $RuntimeDir`. Вторая попытка 19:11 (+03) подтвердила исправление: `gpu_offload_supported=true`, фактический offload 37/37. Backend discovery для этого точного b12811 fixture теперь подтверждён.

## Диагностика launcher

- Launcher больше не содержит жёсткого пути в старую папку ReadyToExtract: пути к GGUF и runtime передаются явно или выбираются через Windows dialogs.
- Обычный запуск безопасен по умолчанию и завершает только static preflight. Для компиляции и загрузки модели требуется явный `-RunProbe`; этот режим нельзя использовать до просмотра preflight-отчёта и отдельного согласия.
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
