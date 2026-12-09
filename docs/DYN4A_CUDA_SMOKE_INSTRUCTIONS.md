# DYN-4A — однократная CUDA-проверка на RTX 4060

## Скачай именно эту сборку

**[Скачать актуальный rolling ZIP](https://github.com/nicetea20-ux/Experiment/releases/download/experiment-continuous/ExperimentWorkbench-Windows-x64.zip)**

Имя архива: `ExperimentWorkbench-Windows-x64.zip`, без номера версии. Не используй `ExperimentWorkbench-Windows-x64-v0.2.0-dev.2.zip`: это старый архив от 8 декабря 2026 года, в нём ещё нет DYN runner и Temporal Memory Core. Из-за него возникла предыдущая ошибка.

Распакуй правильный ZIP в новую папку. Старую папку не удаляй.

## Запуск — по шагам

1. Открой новую папку и проверь, что в ней есть `ExperimentWorkbench.exe`.
2. [Скачай русский PowerShell-скрипт](https://raw.githubusercontent.com/nicetea20-ux/Experiment/main/scripts/run_dyn4a_cuda.ps1) и положи его рядом с EXE, сохранив имя `run_dyn4a_cuda.ps1`.
3. Открой Workbench из новой папки. На вкладке «Обзор» ML Engine должен иметь статус «готов». Повторно устанавливать его не нужно: он хранится отдельно в `%LOCALAPPDATA%/ExperimentWorkbench/engine` и используется разными portable-сборками.
4. Закрой игры и другие тяжёлые GPU-программы.
5. Открой PowerShell именно в папке с EXE и PS1. В Проводнике открой эту папку, щёлкни по адресной строкке, напечатай `powershell` и нажми Enter.
6. Выполни одну команду:

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "run_dyn4a_cuda.ps1"
~~~

Это разрешает запуск только в отдельном процессе PowerShell; постоянные системные настройки не меняются.

## Что сделает скрипт

Сначала он найдёт DYN runner во всём каталоге приложения (включая внутреннюю папку `_internal`) и проверит Python 3.11, PyTorch 2.11.0, CUDA 12.8 и RTX 4060. Если проверка не пройдёт, обучение не начнётся.

Затем будет **ровно один запуск**: seed 17, 900 шагов, batch 64, 4 символа, 2 ассоциации, задержки до 4, по 1 024 контрольных эпизода на каждую задержку. Qwen не загружается и не изменяется.

В конце checkpoint будет сохранён и загружен повторно без обучения. Успешная проверка напечатает `Checkpoint round-trip: EXACT MATCH`, затем покажет таблицы для задержек 1 и 4.

## Результаты

Результаты сохраняются в `%LOCALAPPDATA%/ExperimentWorkbench/runs/`. Пришли сюда вывод проверки GPU и две таблицы результатов. Файл `.pt` отправлять не нужно.

Если проверка остановится, ничего вручную не устанавливай. Пришли полный текст ошибки. До прохождения проверки обучение не начинается.

DYN-4A gate не будет автоматически считаться пройденным даже при успешном запуске: нам отдельно нужны приемлемая точность updated и unchanged keys, преимущество правильного внутреннего сигнала и контрольные сравнения.

---

## Предыдущая английская версия

Ниже сохранён прежний подробный текст. Для текущего запуска используй русские шаги выше и приложенный PowerShell-скрипт.

---

# DYN-4A — one-time CUDA smoke run on the target PC

**Purpose:** one bounded conflicting-update pilot on the RTX 4060 using the Workbench managed ML Engine. No Qwen load/download, no language-model weight changes, no production or SQLite changes, no administrator rights.

## 1. Portable Workbench

Use the current rolling pre-release ZIP if your local copy is older:

https://github.com/nicetea20-ux/Experiment/releases/download/experiment-continuous/ExperimentWorkbench-Windows-x64.zip

Extract the complete ZIP to a normal folder, for example D:\Tools\ExperimentWorkbench. Do not run the EXE from inside the ZIP.

## 2. Managed ML Engine

Open Workbench → Overview. The status must say **ML Engine: готов**.

If it is not ready, stop and tell me. Preparing it downloads several gigabytes (Python 3.11, PyTorch 2.11.0 with CUDA 12.8 and Transformers). Do not use system Python or install packages manually.

Close games and other GPU-heavy model workloads before running. Administrator privileges are not required.

## 3. Run the preflight and the single training job

Open PowerShell in the folder containing ExperimentWorkbench.exe. In File Explorer, open that folder, then type powershell in its address bar and press Enter.

Paste the full script. It checks Python/PyTorch/CUDA and performs a tiny CUDA matrix multiplication first. If the check fails, training does not start.

~~~powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

$appRoot = (Get-Location).Path
if (-not (Test-Path (Join-Path $appRoot "ExperimentWorkbench.exe"))) {
    throw "Open PowerShell in the folder containing ExperimentWorkbench.exe. Current folder: $appRoot"
}

$python = Join-Path $env:LOCALAPPDATA "ExperimentWorkbench\engine\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Managed Engine Python not found. Do not use system Python; prepare/check ML Engine in Workbench."
}

$workerCandidates = @(
    (Join-Path $appRoot "_internal\worker\train_temporal_memory_conflicts.py"),
    (Join-Path $appRoot "worker\train_temporal_memory_conflicts.py")
)
$worker = $workerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $worker) {
    throw "DYN runner not found. Re-extract the latest rolling pre-release ZIP."
}

$probeCode = @'
import json
import sys
import torch

ok = torch.cuda.is_available()
info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": ok,
    "device_name": None,
    "vram_mib": None,
    "cuda_kernel_test": "not_run",
}
if ok:
    props = torch.cuda.get_device_properties(0)
    info["device_name"] = props.name
    info["vram_mib"] = int(props.total_memory // (1024 * 1024))
    x = torch.ones((64, 64), device="cuda")
    _ = x @ x
    torch.cuda.synchronize()
    info["cuda_kernel_test"] = "passed"
print(json.dumps(info))
'@

$probeText = & $python -c $probeCode
if ($LASTEXITCODE -ne 0) { throw "CUDA preflight failed. Training was not started." }
$probe = ($probeText | Select-Object -Last 1) | ConvertFrom-Json
$probe | Format-List

if ($probe.python -notlike "3.11.*") { throw "Expected Python 3.11.x; detected $($probe.python). No training started." }
if ($probe.torch -notlike "2.11.0*") { throw "Expected PyTorch 2.11.0; detected $($probe.torch). No training started." }
if ($probe.cuda_version -ne "12.8") { throw "Expected CUDA 12.8; detected $($probe.cuda_version). No training started." }
if (-not $probe.cuda_available -or $probe.cuda_kernel_test -ne "passed") { throw "CUDA is not usable. No training started." }
if ($probe.device_name -notmatch "RTX 4060") { throw "Expected RTX 4060; detected $($probe.device_name). No training started." }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path $env:LOCALAPPDATA "ExperimentWorkbench\runs\DYN4A_CUDA_$stamp"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$checkpoint = Join-Path $runDir "dyn4a_seed17.pt"
$summaryPath = Join-Path $runDir "summary.json"
$trainLog = Join-Path $runDir "training.log"

$runArgs = @(
    "--steps", "900",
    "--batch-size", "64",
    "--num-symbols", "4",
    "--num-pairs", "2",
    "--max-delay-steps", "4",
    "--seed", "17",
    "--device", "cuda",
    "--learning-rate", "0.001",
    "--evaluation-batches", "16",
    "--checkpoint-output", $checkpoint,
    "--output", $summaryPath
)

Write-Host "Starting the single DYN-4A CUDA training run..."
& $python $worker @runArgs 2>&1 | Tee-Object -FilePath $trainLog
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) { throw "Training failed with exit code $exitCode. See $trainLog" }
if (-not (Test-Path $checkpoint) -or -not (Test-Path $summaryPath)) { throw "Checkpoint or summary missing. Inspect $runDir" }

$summary = Get-Content $summaryPath -Raw | ConvertFrom-Json
if ($summary.device -ne "cuda") { throw "Unexpected device in result: $($summary.device)" }

# Reload the saved checkpoint and evaluate without retraining.
$repeatPath = Join-Path $runDir "evaluation_only.json"
$repeatLog = Join-Path $runDir "evaluation_only.log"
& $python $worker --checkpoint $checkpoint --device cuda --output $repeatPath 2>&1 |
    Tee-Object -FilePath $repeatLog
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $repeatPath)) { throw "Checkpoint reload/evaluation failed. Inspect $repeatLog" }

$repeat = Get-Content $repeatPath -Raw | ConvertFrom-Json
$a = ConvertTo-Json -InputObject $summary.evaluation -Depth 20 -Compress
$b = ConvertTo-Json -InputObject $repeat.evaluation -Depth 20 -Compress
if ($a -ne $b) { throw "Checkpoint round-trip mismatch: evaluation metrics differ." }
Write-Host "Checkpoint round-trip: EXACT MATCH" -ForegroundColor Green

$summary | Select-Object experiment, device, seed, steps, batch_size, elapsed_seconds, checkpoint_path | Format-List

$rows = foreach ($delay in @("delay_1", "delay_4")) {
    $modes = $summary.evaluation.$delay
    foreach ($modeName in @("internal", "frozen", "no_drive", "shuffled_goal", "shuffled_state", "random_state", "reset", "stale_old_value")) {
        $m = $modes.$modeName
        [pscustomobject]@{
            Delay = $delay
            Mode = $modeName
            UpdatedKey = "{0:P1}" -f [double]$m.updated_key_accuracy
            UnchangedKey = "{0:P1}" -f [double]$m.unchanged_key_accuracy
            OldValueRate = "{0:P1}" -f [double]$m.updated_key_old_value_rate
            Overall = "{0:P1}" -f [double]$m.overall_accuracy
        }
    }
}
$rows | Format-Table -AutoSize

Write-Host "Run files: $runDir"
Write-Host "Send the CUDA probe details and the result table back in chat."
Write-Host "Keep the .pt checkpoint local; do not upload it."
~~~

## 4. Fixed run parameters

- Python 3.11.x, PyTorch 2.11.0, CUDA wheel runtime 12.8.
- GPU must identify as RTX 4060.
- 900 optimizer steps, batch 64, one seed (17).
- 4 symbols, 2 associations, internal delay range 1–4.
- 16 evaluation batches × 64 episodes = 1,024 held-out episodes per delay.
- One checkpoint save and one evaluation-only reload; no second training run.

The model is the compact 48-dimensional temporal-memory Core. There is no Qwen load, language-model download or production-app change.

## 5. What to send back

A successful run ends with device = cuda and **Checkpoint round-trip: EXACT MATCH**, followed by two result tables for delays 1 and 4.

Send the CUDA probe summary and the displayed result table in chat. Do not send the binary .pt checkpoint; keep it in the local run folder. The JSON summary and logs contain synthetic experiment results only.

If preflight stops, do not install or change anything manually. Send the exact PowerShell error and probe output; the experiment itself will not have started.
