# DYN-4B-2 native feasibility probe (llama.cpp b12811)

Изолированный no-training тест для текущего локального Qwen3 GGUF. Он не меняет AI Girlfriend Next, Production Engine, GGUF, SQLite или настройки модели.

## Запуск

1. Распакуй автономный пакет и запусти `RUN_DYN4B2.bat`. **Обычный запуск выполняет только статический preflight** — модель не загружается, native host не компилируется, CUDA inference не начинается.
2. Выбери точный файл `RUadapt Q4_K_M.gguf` и папку runtime, в которой лежат `llama.dll`, `llama-server.exe`, `ggml-cuda.dll` и CUDA runtime DLLs. Путь можно также передать явно: `RUN_DYN4B2.bat -ModelPath "C:\\...\\RUadapt Q4_K_M.gguf" -RuntimeDir "C:\\...\\Engine\\runtime"`.
3. Preflight проверит версию сервера и остановится, если это не **llama.cpp b12811 / commit 00d5c142c**. Не выбирай обновлённый b13146 runtime. Стабильная AI Girlfriend v0.2.1 была собрана с b12811; если её runtime сохранился на ПК, выбирай её папку `Engine\\runtime`.
4. Также проверяются отсутствие работающего `llama-server.exe`, запас не менее 5 000 MB свободной VRAM и 4 096 MB свободной RAM, а также MSVC x64. Отчёт preflight сохраняется в `%LOCALAPPDATA%\\AI-Girlfriend-DYN4B2\\reports\\<timestamp>\\run-summary.txt`.
5. **Не запускай native probe до проверки отчёта и отдельного согласия.** Только после этого запускается `RUN_DYN4B2.bat -RunProbe`; preflight будет выполнен повторно перед компиляцией и загрузкой модели.
6. Для отдельной проверки исправления PowerShell можно по-прежнему запускать `TEST_EXITCODE.bat` или `RUN_DYN4B2.bat -ExitCodeSelfTestOnly`. Это не загружает модель и не использует GPU.

Пакет автономен: он содержит собственные исходники probe и заголовки b12811. Experiment Workbench и его Python-среда для этого native запуска не нужны.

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

Исходник собран установленным MSVC x64 и локальный запуск на Windows уже выполнен 10 декабря 2026. Архив `20261210-191125.rar` содержит успешный single-token BOS smoke: CUDA backend обнаружен, offload 37/37, captured embedding replay совпал с token baseline по полному logits-вектору (max abs = 0, RMSE = 0, cosine = 1), repeatability/reset и perturbation controls прошли. Модель и runtime-файлы не изменились; обучение не выполнялось.

Это **не** означает прохождение полного no-training Gate 2. Пока не проверены multi-token/position parity, interleaved sequence isolation, save/restore, error/cancel, tokenizer/chat-template parity и per-process resource telemetry. Поле `process_exit_code` в историческом `run-summary.txt` осталось пустым из-за известного PowerShell defect при сочетании `Start-Process -NoNewWindow` и чтения `.ExitCode` без предварительного кэширования `.Handle` ([PowerShell #20400](https://github.com/PowerShell/PowerShell/issues/20400)). Исправление с кэшированием handle и дешёвым self-test перед загрузкой модели влито в `Experiment/main` коммитом `84a8fbc`. Windows self-test фактически пройден 12 декабря 2026 в 11:52:37 (+03): ожидаемый и полученный exit code — 23, `process_handle_cached=true`, `status=passed`. Отчёт: `%LOCALAPPDATA%\\AI-Girlfriend-DYN4B2\\exitcode-selftest\\20261212-115237-report.txt`. Проверка не загружала GGUF и не использовала GPU. Исторический exit code старого native run остаётся unknown. До полного native probe можно запустить `TEST_EXITCODE.bat`: он проверяет только возврат кода 23 и не загружает GGUF, не запускает CUDA-модель и не выполняет тяжёлый тест.
