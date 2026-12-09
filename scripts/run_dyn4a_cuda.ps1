$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false

# Place this script beside ExperimentWorkbench.exe.
$appRoot = $PSScriptRoot
if (-not (Test-Path (Join-Path $appRoot "ExperimentWorkbench.exe"))) {
    throw "Не найден ExperimentWorkbench.exe. Помести этот .ps1 рядом с EXE актуальной rolling-сборки."
}

# The managed Engine is installed separately and shared between portable builds.
$python = Join-Path $env:LOCALAPPDATA "ExperimentWorkbench\engine\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Не найден ML Engine. Открой Workbench и проверь его статус на вкладке Обзор."
}

# Search recursively because PyInstaller stores bundled data under _internal.
$runner = Get-ChildItem -Path $appRoot -Filter "train_temporal_memory_conflicts.py" -File -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not $runner) {
    throw "В этой сборке нет DYN runner. Вероятно, это старая v0.2.0-dev.2. Скачай архив ExperimentWorkbench-Windows-x64.zip из rolling pre-release и распакуй в новую папку."
}
$worker = $runner.FullName
$core = Join-Path $runner.DirectoryName "temporal_memory_core.py"
if (-not (Test-Path $core)) {
    throw "Рядом с DYN runner отсутствует temporal_memory_core.py. Проверь целостность ZIP."
}

Write-Host "Папка Workbench: $appRoot"
Write-Host "Python ML Engine: $python"
Write-Host "DYN runner: $worker"
Write-Host ""
Write-Host "ШАГ 1/3. Проверка Python, PyTorch и CUDA..."

$probeCode = @'
import json
import sys
import torch

available = torch.cuda.is_available()
info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_available": available,
    "gpu": None,
    "vram_mib": None,
    "cuda_test": "не выполнялся",
}
if available:
    props = torch.cuda.get_device_properties(0)
    info["gpu"] = props.name
    info["vram_mib"] = int(props.total_memory // (1024 * 1024))
    x = torch.ones((64, 64), device="cuda")
    _ = x @ x
    torch.cuda.synchronize()
    info["cuda_test"] = "успешно"
print(json.dumps(info, ensure_ascii=False))
'@

# Write the probe to a UTF-8 file instead of passing multiline code through
# PowerShell's native-command argument parser (Windows PowerShell 5.1 is fragile here).
$probeFile = Join-Path $env:TEMP "experiment_workbench_cuda_probe.py"
[System.IO.File]::WriteAllText(
    $probeFile,
    $probeCode,
    [System.Text.UTF8Encoding]::new($false)
)
$probeOutput = & $python $probeFile 2>&1
$probeExitCode = $LASTEXITCODE
if ($probeExitCode -ne 0) {
    $probeOutput | ForEach-Object { Write-Host $_ }
    throw "Проверка CUDA завершилась ошибкой (код $probeExitCode). Обучение НЕ запускалось."
}
$probeLine = $probeOutput | Where-Object { "$_".Trim().StartsWith("{") } | Select-Object -Last 1
if (-not $probeLine) {
    $probeOutput | ForEach-Object { Write-Host $_ }
    throw "Python не вернул JSON с результатом проверки. Обучение НЕ запускалось."
}
$probe = "$probeLine" | ConvertFrom-Json
$probe | Format-List

if ($probe.python -notlike "3.11.*") { throw "Ожидался Python 3.11.x, найден $($probe.python). Обучение не запускалось." }
if ($probe.torch -notlike "2.11.0*") { throw "Ожидался PyTorch 2.11.0, найден $($probe.torch). Обучение не запускалось." }
if ($probe.cuda_version -ne "12.8") { throw "Ожидалась CUDA 12.8, найдена $($probe.cuda_version). Обучение не запускалось." }
if (-not $probe.cuda_available -or $probe.cuda_test -ne "успешно") { throw "CUDA недоступна для ML Engine. Обучение не запускалось." }
if ($probe.gpu -notmatch "RTX 4060") { throw "Ожидалась RTX 4060, обнаружена $($probe.gpu). Обучение не запускалось." }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path $env:LOCALAPPDATA "ExperimentWorkbench\runs\DYN4A_CUDA_$stamp"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$checkpoint = Join-Path $runDir "dyn4a_seed17.pt"
$summaryPath = Join-Path $runDir "summary.json"
$trainLog = Join-Path $runDir "training.log"

Write-Host ""
Write-Host "ШАГ 2/3. Один эксперимент: seed 17, 900 шагов, batch 64."
Write-Host "Qwen не загружается. Обучается только Temporal Memory Core."

$argsForTraining = @(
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

& $python $worker @argsForTraining 2>&1 | Tee-Object -FilePath $trainLog
if ($LASTEXITCODE -ne 0) { throw "Обучение завершилось с ошибкой. Журнал: $trainLog" }
if (-not (Test-Path $checkpoint) -or -not (Test-Path $summaryPath)) { throw "Checkpoint или summary не найден. Папка: $runDir" }

$summary = Get-Content $summaryPath -Raw | ConvertFrom-Json
if ($summary.device -ne "cuda") { throw "В summary указано неожиданное устройство: $($summary.device)" }

Write-Host ""
Write-Host "ШАГ 3/3. Повторно загружаю checkpoint без обучения..."
$repeatPath = Join-Path $runDir "evaluation_only.json"
$repeatLog = Join-Path $runDir "evaluation_only.log"
& $python $worker --checkpoint $checkpoint --device cuda --output $repeatPath 2>&1 |
    Tee-Object -FilePath $repeatLog
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $repeatPath)) { throw "Повторная проверка checkpoint не удалась. Журнал: $repeatLog" }

$repeat = Get-Content $repeatPath -Raw | ConvertFrom-Json
$a = ConvertTo-Json -InputObject $summary.evaluation -Depth 20 -Compress
$b = ConvertTo-Json -InputObject $repeat.evaluation -Depth 20 -Compress
if ($a -ne $b) { throw "Метрики после повторной загрузки checkpoint отличаются." }
Write-Host "Checkpoint round-trip: EXACT MATCH" -ForegroundColor Green

Write-Host ""
Write-Host "СВОДКА ЗАПУСКА:"
$summary | Select-Object experiment, device, seed, steps, batch_size, elapsed_seconds, checkpoint_path | Format-List

$rows = foreach ($delay in @("delay_1", "delay_4")) {
    $modes = $summary.evaluation.$delay
    foreach ($modeName in @("internal", "frozen", "no_drive", "shuffled_goal", "shuffled_state", "random_state", "reset", "stale_old_value")) {
        $m = $modes.$modeName
        [pscustomobject]@{
            Задержка = $delay
            Режим = $modeName
            ТочностьИзмененнойСвязи = "{0:P1}" -f [double]$m.updated_key_accuracy
            ТочностьНеизмененнойСвязи = "{0:P1}" -f [double]$m.unchanged_key_accuracy
            ДоляСтарогоЗначения = "{0:P1}" -f [double]$m.updated_key_old_value_rate
            ОбщаяТочность = "{0:P1}" -f [double]$m.overall_accuracy
        }
    }
}
$rows | Format-Table -AutoSize

Write-Host ""
Write-Host "ГОТОВО. Результаты лежат в папке:"
Write-Host $runDir -ForegroundColor Green
Write-Host "Пришли сведения о GPU и таблицу результатов из этого окна."
Write-Host "Файл .pt не отправляй — оставь его на компьютере."
