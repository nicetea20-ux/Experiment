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

Исходник собран установленным MSVC x64 и локальный запуск на Windows уже выполнен 10 декабря 2026. Архив `20261210-191125.rar` содержит успешный single-token BOS smoke: CUDA backend обнаружен, offload 37/37, captured embedding replay совпал с token baseline по полному logits-вектору (max abs = 0, RMSE = 0, cosine = 1), repeatability/reset и perturbation controls прошли. Модель и runtime-файлы не изменились; обучение не выполнялось.

Это **не** означает прохождение полного no-training Gate 2. Пока не проверены multi-token/position parity, interleaved sequence isolation, save/restore, error/cancel, tokenizer/chat-template parity и per-process resource telemetry. Поле `process_exit_code` в историческом `run-summary.txt` осталось пустым из-за известного PowerShell defect при сочетании `Start-Process -NoNewWindow` и чтения `.ExitCode` без предварительного кэширования `.Handle` ([PowerShell #20400](https://github.com/PowerShell/PowerShell/issues/20400)). Исправление с кэшированием handle и дешёвым self-test перед загрузкой модели влито в `Experiment/main` коммитом `84a8fbc`. Windows self-test фактически пройден 12 декабря 2026 в 11:52:37 (+03): ожидаемый и полученный exit code — 23, `process_handle_cached=true`, `status=passed`. Отчёт: `%LOCALAPPDATA%\\AI-Girlfriend-DYN4B2\\exitcode-selftest\\20261212-115237-report.txt`. Проверка не загружала GGUF и не использовала GPU. Исторический exit code старого native run остаётся unknown. До полного native probe можно запустить `TEST_EXITCODE.bat`: он проверяет только возврат кода 23 и не загружает GGUF, не запускает CUDA-модель и не выполняет тяжёлый тест.
