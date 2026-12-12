[CmdletBinding()]
param(
  [string]$ModelPath,
  [string]$RuntimeDir,
  [switch]$RunProbe,
  [switch]$ExitCodeSelfTestOnly
)
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
function Stop-Safely([string]$Message){Write-Host ([Environment]::NewLine+"STOP: $Message") -ForegroundColor Red;throw $Message}
function Find-NvidiaSmi{
  $cmd=Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue;if($cmd){return $cmd.Source}
  $candidates=@((Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'),(Join-Path $env:windir 'System32\nvidia-smi.exe'),(Join-Path ${env:ProgramFiles(x86)} 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'))
  foreach($p in $candidates){if(Test-Path -LiteralPath $p -PathType Leaf){return $p}};return $null
}
function Get-GpuSnapshot([string]$Smi){
  $raw=& $Smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits 2>$null
  if($LASTEXITCODE -ne 0 -or -not $raw){return $null};$line=($raw|Select-Object -First 1).Trim()
  if($line -match '^\s*(\d+)\s*,\s*(\d+)\s*$'){return [pscustomobject]@{UsedMB=[int]$Matches[1];FreeMB=[int]$Matches[2]}};return $null
}
function Get-ProcessGpuMemory([string]$Smi,[int]$TargetProcessId){
  $raw=& $Smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>$null
  if($LASTEXITCODE -ne 0 -or -not $raw){return $null}
  foreach($line in $raw){if($line -match '^\s*(\d+)\s*,\s*(\d+)\s*$' -and [int]$Matches[1] -eq $TargetProcessId){return [int]$Matches[2]}};return $null
}
$root=Split-Path -Parent $PSScriptRoot
$source=Join-Path $root 'src\probe.cpp'
$include=Join-Path $root 'vendor\llama-b12811\include'
$ggmlInclude=Join-Path $root 'vendor\llama-b12811\ggml\include'
$reportRoot=Join-Path $env:LOCALAPPDATA 'AI-Girlfriend-DYN4B2\reports'
$buildRoot=Join-Path $env:LOCALAPPDATA 'AI-Girlfriend-DYN4B2\build'
New-Item -ItemType Directory -Force -Path $reportRoot,$buildRoot|Out-Null
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss';$reportDir=Join-Path $reportRoot $stamp
New-Item -ItemType Directory -Force -Path $reportDir|Out-Null
$probeExe=Join-Path $buildRoot 'dyn4b2-llama-b12811-probe.exe'
$probeReport=Join-Path $reportDir 'probe-report.txt'
$stdoutLog=Join-Path $reportDir 'stdout.log';$stderrLog=Join-Path $reportDir 'stderr.log'
$compileLog=Join-Path $reportDir 'compile.log';$summary=Join-Path $reportDir 'run-summary.txt'
$preflightLog=Join-Path $reportDir 'preflight.log'
$versionStdout=Join-Path $reportDir 'version.stdout.txt'
$versionStderr=Join-Path $reportDir 'version.stderr.txt'
$compileStdout=Join-Path $reportDir 'compile.stdout.txt'
$compileStderr=Join-Path $reportDir 'compile.stderr.txt'
function Write-PreflightLog([string]$Message){
  $line="[$((Get-Date).ToString('o'))] $Message"
  Add-Content -LiteralPath $preflightLog -Value $line -Encoding UTF8
  Write-Host $Message
}
@('DYN4B2_NATIVE_PROBE_RUN',"timestamp=$((Get-Date).ToString('o'))","status=started","report_dir=$reportDir")|Set-Content -LiteralPath $summary -Encoding UTF8
try{
  Write-PreflightLog 'Preflight started.'

  # Regression test for PowerShell/PowerShell#20400:
  # Start-Process -NoNewWindow can leave Process.ExitCode null unless Handle
  # is accessed and cached while the child is still running.
  $exitTestStdout=Join-Path $reportDir 'exit-code-selftest.stdout.txt'
  $exitTestStderr=Join-Path $reportDir 'exit-code-selftest.stderr.txt'
  $exitTest=Start-Process -FilePath $env:ComSpec -ArgumentList '/d /c exit 23' -PassThru -NoNewWindow -RedirectStandardOutput $exitTestStdout -RedirectStandardError $exitTestStderr
  $exitTestHandle=$exitTest.Handle
  if($null -eq $exitTestHandle -or $exitTestHandle -eq [IntPtr]::Zero){Stop-Safely 'Could not cache the process handle in the exit-code self-test.'}
  $exitTest.WaitForExit();$exitTest.Refresh()
  $exitTestCode=$exitTest.ExitCode
  if($null -eq $exitTestCode -or [int]$exitTestCode -ne 23){Stop-Safely "Start-Process exit-code self-test failed; expected 23, got '$exitTestCode'. Native probe was not started."}
  Write-PreflightLog 'Start-Process exit-code self-test: PASS (expected 23, received 23).'

  if($ExitCodeSelfTestOnly){
    @(
      'DYN4B2_EXITCODE_SELF_TEST',
      "timestamp=$((Get-Date).ToString('o'))",
      'expected_exit_code=23',
      "actual_exit_code=$exitTestCode",
      'process_handle_cached=true',
      'status=passed'
    )|Set-Content -LiteralPath $summary -Encoding UTF8
    Write-PreflightLog 'Self-test-only mode requested; stopping before model/runtime validation or model loading.'
    Write-Host 'Exit-code self-test PASSED (expected 23, received 23). No model was loaded.'
    Write-Host "Report saved to: $summary"
    return
  }

  # Resolve only the two external inputs. The probe package itself contains
  # its b12811 headers/source; it does not depend on an installed Workbench.
  if([string]::IsNullOrWhiteSpace($ModelPath) -or [string]::IsNullOrWhiteSpace($RuntimeDir)){
    Add-Type -AssemblyName System.Windows.Forms
  }
  if([string]::IsNullOrWhiteSpace($ModelPath)){
    $modelPicker=New-Object System.Windows.Forms.OpenFileDialog
    try{
      $modelPicker.Title='Выбери точный файл RUadapt Q4_K_M.gguf'
      $modelPicker.Filter='GGUF model (*.gguf)|*.gguf|All files (*.*)|*.*'
      $modelPicker.Multiselect=$false
      $modelPicker.CheckFileExists=$true
      $modelPicker.InitialDirectory=[Environment]::GetFolderPath('UserProfile')
      if($modelPicker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK){Stop-Safely 'Model selection was cancelled. No model was loaded.'}
      $ModelPath=$modelPicker.FileName
    }finally{$modelPicker.Dispose()}
  }
  if([string]::IsNullOrWhiteSpace($RuntimeDir)){
    $runtimePicker=New-Object System.Windows.Forms.FolderBrowserDialog
    try{
      $runtimePicker.Description='Выбери папку llama.cpp b12811 runtime с llama.dll, llama-server.exe и ggml-cuda.dll'
      $runtimePicker.ShowNewFolderButton=$false
      $runtimePicker.SelectedPath=$env:LOCALAPPDATA
      if($runtimePicker.ShowDialog() -ne [System.Windows.Forms.DialogResult]::OK){Stop-Safely 'Runtime selection was cancelled. No model was loaded.'}
      $RuntimeDir=$runtimePicker.SelectedPath
    }finally{$runtimePicker.Dispose()}
  }
  $dll=Join-Path $RuntimeDir 'llama.dll';$server=Join-Path $RuntimeDir 'llama-server.exe'
  Write-PreflightLog "Selected GGUF: $ModelPath"
  Write-PreflightLog "Selected runtime folder: $RuntimeDir"
  if(-not(Test-Path -LiteralPath $ModelPath -PathType Leaf)){Stop-Safely "Model not found: $ModelPath"}
  if(-not(Test-Path -LiteralPath $RuntimeDir -PathType Container)){Stop-Safely "Runtime folder not found: $RuntimeDir"}
  foreach($p in @($source,(Join-Path $include 'llama.h'),(Join-Path $ggmlInclude 'ggml.h'),(Join-Path $ggmlInclude 'ggml-alloc.h'),$dll,$server,(Join-Path $RuntimeDir 'ggml-cuda.dll'))){
    if(-not(Test-Path -LiteralPath $p -PathType Leaf)){Stop-Safely "Required file not found: $p"}
  }
  $cudaDlls=@(Get-ChildItem -LiteralPath $RuntimeDir -Filter '*.dll'|Where-Object{$_.Name -match '^(cudart64_|cublas64_|cublasLt64_)'})
  if($cudaDlls.Count -eq 0){Stop-Safely 'No CUDA runtime DLLs from the verified runtime package were found.'}
  Write-PreflightLog 'Checking llama-server version using separate stdout/stderr files.'
  $versionProcess=Start-Process -FilePath $server -ArgumentList '--version' -PassThru -Wait -NoNewWindow -RedirectStandardOutput $versionStdout -RedirectStandardError $versionStderr
  $versionExit=$versionProcess.ExitCode
  $versionOutText=if(Test-Path -LiteralPath $versionStdout){[System.IO.File]::ReadAllText($versionStdout)}else{''}
  $versionErrText=if(Test-Path -LiteralPath $versionStderr){[System.IO.File]::ReadAllText($versionStderr)}else{''}
  $versionText=($versionOutText+[Environment]::NewLine+$versionErrText).Trim()
  Write-PreflightLog "llama-server --version exit code: $versionExit"
  Write-PreflightLog "llama-server version output: $versionText"
  if($versionExit -ne 0 -or $versionText -notmatch 'build 12811' -or $versionText -notmatch '00d5c142c'){Stop-Safely "Expected b12811/00d5c142c server; got: $versionText"}
  Write-PreflightLog 'Checking that no llama-server.exe process is running.'
  $running=Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue
  if($running){Stop-Safely 'llama-server.exe is still running. Unload the model or close AI Girlfriend Next first. No process will be killed.'}
  Write-PreflightLog 'Checking NVIDIA GPU telemetry and free VRAM.'
  $smi=Find-NvidiaSmi;if(-not $smi){Stop-Safely 'nvidia-smi.exe not found; GPU availability cannot be measured safely.'}
  $gpuBefore=Get-GpuSnapshot $smi;if(-not $gpuBefore){Stop-Safely 'Could not query free VRAM.'}
  if($gpuBefore.FreeMB -lt 5000){Stop-Safely "Only $($gpuBefore.FreeMB) MB VRAM is free; need at least 5000 MB."}
  $os=Get-CimInstance Win32_OperatingSystem;$freeRamMB=[math]::Floor($os.FreePhysicalMemory/1024)
  Write-PreflightLog "Available memory: VRAM=$($gpuBefore.FreeMB) MB; RAM=$freeRamMB MB."
  if($freeRamMB -lt 4096){Stop-Safely "Only $freeRamMB MB RAM is free; need at least 4096 MB."}
  $vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
  if(-not(Test-Path -LiteralPath $vswhere -PathType Leaf)){Stop-Safely 'Visual Studio Installer vswhere.exe not found.'}
  $vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
  if($LASTEXITCODE -ne 0 -or -not $vs){Stop-Safely 'MSVC x64 C++ toolchain not found.'}
  $vsDevCmd=Join-Path $vs 'Common7\Tools\VsDevCmd.bat'
  if(-not(Test-Path -LiteralPath $vsDevCmd -PathType Leaf)){Stop-Safely 'VsDevCmd.bat not found.'}
  if(-not $RunProbe){
    @(
      'DYN4B2_NATIVE_PROBE_PREFLIGHT',
      "timestamp=$((Get-Date).ToString('o'))",
      "model_path=$ModelPath",
      "runtime_dir=$RuntimeDir",
      "llama_server_version=$($versionText -replace '[\r\n]+',' ')",
      "free_vram_before_mb=$($gpuBefore.FreeMB)",
      "free_ram_before_mb=$freeRamMB",
      'msvc_x64=available',
      'native_probe_started=false',
      'model_loaded=false',
      'compile_started=false',
      'status=preflight_passed'
    )|Set-Content -LiteralPath $summary -Encoding UTF8
    Write-PreflightLog 'Static preflight PASSED. No model was loaded, no native probe was compiled, and no CUDA inference was started.'
    Write-Host "STATIC PREFLIGHT PASSED. Report: $summary" -ForegroundColor Green
    Write-Host 'Do not add -RunProbe until the report and exact model/runtime pair have been reviewed and separate approval is given.'
    return
  }
  Write-PreflightLog 'Explicit -RunProbe flag detected; continuing to the bounded native probe.'
  $modelHash0=(Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
  $dllHash0=(Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash.ToLowerInvariant()
  $serverHash0=(Get-FileHash -LiteralPath $server -Algorithm SHA256).Hash.ToLowerInvariant()
  $compileCmd=Join-Path $buildRoot 'compile-probe.cmd'
  @"
@echo off
call "$vsDevCmd" -no_logo -arch=x64
if errorlevel 1 exit /b %errorlevel%
cd /d "$buildRoot"
if errorlevel 1 exit /b %errorlevel%
cl.exe /nologo /std:c++17 /EHsc /O2 /MD /I"$include" /I"$ggmlInclude" "$source" /Fe:"$probeExe"
exit /b %errorlevel%
"@|Set-Content -LiteralPath $compileCmd -Encoding ASCII
  Write-PreflightLog 'Compiling isolated b12811 native probe with MSVC x64.'
  $compileArguments='/d /c call "'+$compileCmd+'"'
  $compileProcess=Start-Process -FilePath $env:ComSpec -ArgumentList $compileArguments -PassThru -Wait -NoNewWindow -RedirectStandardOutput $compileStdout -RedirectStandardError $compileStderr
  $compileExit=$compileProcess.ExitCode
  $compileText=''
  if(Test-Path -LiteralPath $compileStdout){$compileText+=[System.IO.File]::ReadAllText($compileStdout)}
  if(Test-Path -LiteralPath $compileStderr){$compileText+=[Environment]::NewLine+'[stderr]'+[Environment]::NewLine+[System.IO.File]::ReadAllText($compileStderr)}
  [System.IO.File]::WriteAllText($compileLog,$compileText,[System.Text.Encoding]::UTF8)
  Get-Content -LiteralPath $compileLog | ForEach-Object { Write-Host $_ }
  if($compileExit -ne 0 -or -not(Test-Path -LiteralPath $probeExe -PathType Leaf)){Stop-Safely "Probe compilation failed (exit $compileExit). See compile.log. No model/runtime files changed."}
  Write-PreflightLog "Starting bounded CUDA probe. Free VRAM before load: $($gpuBefore.FreeMB) MB."
  $argLine='--runtime-dir "'+$RuntimeDir+'" --model "'+$ModelPath+'" --report "'+$probeReport+'"'
  Write-PreflightLog "Launching native probe with working directory set to runtime folder: $RuntimeDir"
  $proc=Start-Process -FilePath $probeExe -ArgumentList $argLine -WorkingDirectory $RuntimeDir -PassThru -NoNewWindow -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog
  # Cache the OS handle immediately. This is required for reliable ExitCode
  # retrieval with Start-Process -NoNewWindow on affected PowerShell versions.
  $procHandle=$proc.Handle
  if($null -eq $procHandle -or $procHandle -eq [IntPtr]::Zero){Stop-Safely 'Could not cache the native probe process handle.'}
  $peakWorkingMB=0;$peakPrivateMB=0;$peakProcessGpuMB=0;$gpuSamples=0;$peakTotalGpuUsedMB=$gpuBefore.UsedMB
  while(-not $proc.HasExited){
    $proc.Refresh();$p=Get-Process -Id $proc.Id -ErrorAction SilentlyContinue
    if($p){$peakWorkingMB=[math]::Max($peakWorkingMB,[math]::Ceiling($p.WorkingSet64/1MB));$peakPrivateMB=[math]::Max($peakPrivateMB,[math]::Ceiling($p.PrivateMemorySize64/1MB))}
    $now=Get-GpuSnapshot $smi;if($now){$peakTotalGpuUsedMB=[math]::Max($peakTotalGpuUsedMB,$now.UsedMB)}
    $pg=Get-ProcessGpuMemory $smi $proc.Id;if($null -ne $pg){$gpuSamples++;$peakProcessGpuMB=[math]::Max($peakProcessGpuMB,$pg)}
    Start-Sleep -Milliseconds 750
  }
  $proc.WaitForExit();$proc.Refresh()
  $probeExitCodeRaw=$proc.ExitCode
  $probeExitCode=$null
  $probeExitCodeText='unknown'
  if($null -ne $probeExitCodeRaw){
    try{$probeExitCode=[int]$probeExitCodeRaw;$probeExitCodeText=[string]$probeExitCode}catch{}
  }
  $modelHash1=(Get-FileHash -LiteralPath $ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
  $dllHash1=(Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash.ToLowerInvariant()
  $serverHash1=(Get-FileHash -LiteralPath $server -Algorithm SHA256).Hash.ToLowerInvariant()
  $gpuAfter=Get-GpuSnapshot $smi;$offloadLine=''
  if(Test-Path -LiteralPath $stderrLog){$hit=Select-String -LiteralPath $stderrLog -Pattern 'offloaded\s+\d+/\d+\s+layers to GPU'|Select-Object -First 1;if($hit){$offloadLine=$hit.Line.Trim()}}
  @(
    'DYN4B2_NATIVE_PROBE_RUN',"timestamp=$((Get-Date).ToString('o'))","model_path=$ModelPath",
    "model_sha256_before=$modelHash0","model_sha256_after=$modelHash1","model_file_unchanged=$($modelHash0 -eq $modelHash1)",
    "llama_dll_sha256_before=$dllHash0","llama_dll_sha256_after=$dllHash1","llama_dll_unchanged=$($dllHash0 -eq $dllHash1)",
    "llama_server_sha256_before=$serverHash0","llama_server_sha256_after=$serverHash1","llama_server_unchanged=$($serverHash0 -eq $serverHash1)",
    "llama_server_version=$versionText","probe_working_directory=$RuntimeDir","probe_process_id=$($proc.Id)",
    "probe_process_handle_cached=true","process_exit_code=$probeExitCodeText",
    "process_exit_code_status=$(if($null -ne $probeExitCode){'captured'}else{'unknown'})",
    "free_vram_before_mb=$($gpuBefore.FreeMB)","total_vram_used_before_mb=$($gpuBefore.UsedMB)","peak_total_vram_used_mb=$peakTotalGpuUsedMB",
    "free_vram_after_mb=$(if($gpuAfter){$gpuAfter.FreeMB}else{'unknown'})",
    "peak_probe_process_vram_mb=$(if($gpuSamples -gt 0){$peakProcessGpuMB}else{'unknown'})","probe_gpu_memory_samples=$gpuSamples",
    "peak_probe_working_set_mb=$peakWorkingMB","peak_probe_private_bytes_mb=$peakPrivateMB","free_ram_before_mb=$freeRamMB",
    "requested_gpu_layers=99","actual_gpu_offload_log=$offloadLine","compile_log=$compileLog",
    "probe_report=$probeReport","stdout_log=$stdoutLog","stderr_log=$stderrLog"
  )|Set-Content -LiteralPath $summary -Encoding UTF8
  if($modelHash0 -ne $modelHash1 -or $dllHash0 -ne $dllHash1 -or $serverHash0 -ne $serverHash1){Stop-Safely 'A model/runtime file hash changed. Treat run as invalid; preserve reports.'}
  $runStatus=if($null -ne $probeExitCode){'completed'}else{'completed_exit_code_unknown'}
  Add-Content -LiteralPath $summary -Value "status=$runStatus" -Encoding UTF8
  if($null -eq $probeExitCode){
    Write-Host 'Native probe process ended, but its exit code could not be captured. Inspect overall_gate in probe-report.txt; do not infer an exit code.' -ForegroundColor Yellow
  }elseif($probeExitCode -eq 0){
    Write-Host 'Native probe completed: exit code 0.' -ForegroundColor Green
  }else{
    Write-Host "Native probe exit code $probeExitCode. Inspect report; do not retry blindly." -ForegroundColor Yellow
  }
  Write-Host ([Environment]::NewLine+"Reports saved to: $reportDir")
  Write-Host 'Send probe-report.txt, run-summary.txt and stderr.log as text. compile.log is useful if compilation fails.'
}catch{
  $caughtError=$_
  $errorText=$caughtError|Out-String
  $errorText|Write-Host
  if($preflightLog){
    try{
      Add-Content -LiteralPath $preflightLog -Value ("[$((Get-Date).ToString('o'))] ERROR: "+$errorText) -Encoding UTF8
      Add-Content -LiteralPath $summary -Value @("status=stopped","error=$($caughtError.Exception.Message)") -Encoding UTF8
    }catch{}
  }
  if($reportDir){Write-Host ('Diagnostics folder: '+$reportDir)}
  Write-Host 'Stopped safely. No process was killed and no model/runtime file was intentionally changed.' -ForegroundColor Yellow
  exit 1
}
