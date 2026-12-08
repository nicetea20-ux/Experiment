# Запуск crowd-enVENT — краткая инструкция

Это экспериментальный CLI-путь DEV-6.2A. Он использует реальные описания событий из crowd-enVENT и сохраняет пользовательские данные только локально.

**Важно:** в версии 0.2.0-dev.2 новый pipeline запускается командами PowerShell. Он ещё не подключён к кнопкам Velvet Lab. Существующий MOT-EXP1 и его старые результаты не изменяются.

## 1. Подготовка

1. Скачай и распакуй ExperimentWorkbench-Windows-x64-v0.2.0-dev.2.zip в отдельную папку.
2. Запусти ExperimentWorkbench.exe.
3. Выбери папку своей локальной модели Transformers.
4. На вкладке обзора подготовь ML Engine и проверь диагностику. Для нового pipeline нужен рабочий managed Python с PyTorch, Transformers, Accelerate и NumPy.
5. Положи исходный crowd-enVent2023.zip локально, например сюда:

    %LOCALAPPDATA%\ExperimentWorkbench\datasets\crowd-enVent2023.zip

Не распаковывай и не редактируй архив перед проверкой: importer сверяет SHA-256 исходного ZIP и двух TSV.

## 2. Открой PowerShell в папке приложения

В проводнике открой папку, куда распаковал приложение. В адресной строке набери powershell и нажми Enter.

Вставь блок ниже. Измени только $app и $model, если у тебя другие пути.

    $app = "C:\Tools\ExperimentWorkbench"
    $model = "D:\Models\Qwen3-4B-Base"
    $root = "$env:LOCALAPPDATA\ExperimentWorkbench"
    $python = "$root\engine\Scripts\python.exe"
    $archive = "$root\datasets\crowd-enVent2023.zip"
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $dataset = "$root\datasets\crowd_envent_naturalistic_v1_$stamp"
    $run = "$root\runs\crowd_envent_$stamp"
    $analysis = "$root\analyses\crowd_envent_$stamp"

    Set-Location $app

    if (-not (Test-Path $python)) { throw "Managed Python не найден. Сначала подготовь ML Engine в приложении." }
    if (-not (Test-Path $model)) { throw "Папка локальной модели не найдена." }
    if (-not (Test-Path $archive)) { throw "Архив crowd-enVENT не найден." }

    & $python -c "import torch, transformers, accelerate, numpy; print('torch', torch.__version__); print('transformers', transformers.__version__); print('CUDA', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "Проверка ML Engine завершилась ошибкой." }

## 3. Проверь и подготовь набор

    & $python worker\crowd_envent_dataset.py --archive $archive --output $dataset
    if ($LASTEXITCODE -ne 0) { throw "Проверка и подготовка набора завершились ошибкой." }

На выходе ожидаются dataset_audit.json, dataset_manifest.json, fold_assignments.csv, prepared_records.tsv и reader_aggregates.tsv.

В prepared_records.tsv есть исходные человеческие тексты. Не отправляй этот файл в GitHub и не публикуй его.

## 4. Собери активации выбранной модели

    & $python worker\capture_crowd_envent.py --model $model --dataset-dir $dataset --output $run
    if ($LASTEXITCODE -ne 0) { throw "Сбор активаций завершился ошибкой." }

Worker не обрезает длинные тексты молча: если запись выходит за контекст модели, он остановится с указанием record ID. В NPZ будут записаны hidden_states, record_ids, source_text_sha256 и fold_ids. После сохранения worker повторно откроет архив и проверит выравнивание.

## 5. Выполни анализ

    & $python worker\analyze_crowd_envent.py --run-dir $run --dataset-dir $dataset --output $analysis
    if ($LASTEXITCODE -ne 0) { throw "Анализ завершился ошибкой." }

Результаты появятся в отдельной папке анализа:

- analysis_summary.json
- target_metrics.csv
- oof_predictions.csv
- report.md

Основная оценка проводится на последнем Transformer-блоке. Остальные слои идут как исследовательский профиль. В отчёте сравниваются hidden-state прогнозы, текстовый TF-IDF, baseline по заданной в исходном задании эмоции и baseline по среднему значению обучающей части.

## Что важно знать до запуска

- Это независимая проверка на человеческих текстах, а не парный факторный эксперимент из MOT-EXP1.
- Компетентность в нашем строгом определении корпус не измеряет.
- Полный запуск на твоей модели и Windows-машине ещё не проверялся. Сначала лучше проверить, что ML Engine видит модель и CUDA.
- Результаты показывают предсказуемость человеческих оценок по тексту/активациям. Они не доказывают субъективные ощущения или сознание модели.
- Старые запуски не перезаписываются. Каждый запуск выше получает новую папку с timestamp.
