# DYN-4B-2 native feasibility probe (llama.cpp b12811)

Изолированный no-training тест для текущего локального Qwen3 GGUF. Он не меняет AI Girlfriend Next, Production Engine, GGUF, SQLite или настройки модели.

## Запуск

1. В AI Girlfriend Next выгрузи модель или закрой приложение. Скрипт откажется работать, пока запущен любой `llama-server.exe`; он никогда не завершает процессы самостоятельно.
2. Закрой игры и другие тяжёлые GPU-приложения. Preflight требует не менее 5 000 MB свободной VRAM и 4 096 MB свободной RAM.
3. Распакуй папку и запусти `RUN_DYN4B2.bat`.
4. Скрипт соберёт небольшой native host установленным MSVC x64, затем загрузит уже имеющийся `llama.dll` и локальный GGUF. Native host запускается с рабочим каталогом, равным RuntimeDir, чтобы штатный механизм b12811 обнаружил `ggml-cuda.dll`. Ничего не скачивает.
5. Текстовые отчёты будут в `%LOCALAPPDATA%\AI-Girlfriend-DYN4B2\reports\<timestamp>\`. Даже при остановке на preflight там останутся `preflight.log` и `run-summary.txt`.
6. Если компиляция не началась или завершилась ошибкой, сохрани `compile.log`; stdout/stderr версии и компилятора записываются раздельно.

Для разбора успешного запуска понадобятся `probe-report.txt`, `run-summary.txt` и `stderr.log`. При ранней остановке — прежде всего `preflight.log` и `run-summary.txt`. Передавай текстом, без скриншотов.

## Проверки

- Наличие нужных экспортов установленного b12811 DLL.
- Реальная архитектура и размерность модели; первая версия probe намеренно принимает только metadata `qwen3`.
- Baseline logits для одного BOS-токена.
- Read-only захват входа первого блока Qwen3.
- Подача того же самого вектора через `llama_batch_ext_add_embd` и сравнение logits с baseline.
- Повторяемость, очистка состояния и конечность logits для нулевого и детерминированного ненулевого контрольных векторов.
- Хеши модели и runtime до/после; измерение RAM/VRAM.

Нулевой вектор — это perturbation control, **не no-op**. Настоящий no-op — повторная подача снятого входа первого слоя.

## Границы результата

PASS подтвердит только работоспособность input-embedding conditioning для этой конкретной пары GGUF/runtime. Это не доказывает полезную семантику памяти, произвольную запись в hidden layers или эквивалентность residual injection перед `lm_head`. Обучение не производится.

## Фактический статус — 10 декабря 2026

Native host скомпилирован MSVC и запущен на локальной паре `RUadapt Q4_K_M.gguf` + llama.cpp b12811. Ограниченный BOS/single-sequence probe прошёл: CUDA backend обнаружен, offload `37/37`; replay captured layer-0 embedding через `llama_batch_ext_add_embd` совпал с обычным BOS path по всем logits (max abs diff `0`, RMSE `0`, cosine `1.0`). Repeatability, reset, finite controls и non-zero perturbation прошли. Обучение не проводилось, hashes модели и runtime до/после не изменились.

**Важно:** этот результат закрывает только локальный single-token smoke. Полный Gate 2 остаётся OPEN: multi-token/position parity, sequence isolation, save/restore, cancel/error, tokenizer/chat-template parity и per-process VRAM ещё не проверены. Размер `n_ctx=64` → actual `256` объясняется штатным padding llama.cpp b12811 (`GGML_PAD(cparams.n_ctx, 256)`; [исходник](https://github.com/ggml-org/llama.cpp/blob/b12811/src/llama-context.cpp#L423-L430)). Пустое поле `process_exit_code` требует сверки версии launcher: текущий tracked `run.ps1` уже читает `$proc.ExitCode` после `WaitForExit`. Не запускай тот же BOS тест повторно без изменения проверки.
