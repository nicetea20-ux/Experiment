[CmdletBinding()]
param(
    [string]$OutputPath
)

$ErrorActionPreference = "Stop"

function Convert-BytesToGiB {
    param([double]$Bytes)

    if ($Bytes -le 0) {
        return $null
    }

    return [math]::Round($Bytes / 1GB, 2)
}

function Convert-KBToGiB {
    param([double]$Kilobytes)

    if ($Kilobytes -le 0) {
        return $null
    }

    return [math]::Round($Kilobytes / 1MB, 2)
}

$os = Get-CimInstance -ClassName Win32_OperatingSystem
$computer = Get-CimInstance -ClassName Win32_ComputerSystem
$processors = @(Get-CimInstance -ClassName Win32_Processor)
$memoryModules = @(Get-CimInstance -ClassName Win32_PhysicalMemory)

$installedMemoryBytes = 0.0
foreach ($module in $memoryModules) {
    if ($null -ne $module.Capacity) {
        $installedMemoryBytes += [double]$module.Capacity
    }
}

$cpuInfo = @(
    foreach ($processor in $processors) {
        [pscustomobject][ordered]@{
            model = [string]$processor.Name
            physicalCores = [int]$processor.NumberOfCores
            logicalProcessors = [int]$processor.NumberOfLogicalProcessors
            maxClockMHz = [int]$processor.MaxClockSpeed
        }
    }
)

$gpuInfo = @()
$nvidiaSmi = Get-Command -Name "nvidia-smi" -ErrorAction SilentlyContinue
if ($null -ne $nvidiaSmi) {
    $nvidiaSmiPath = $nvidiaSmi.Source
    $gpuLines = @(& $nvidiaSmiPath "--query-gpu=name,memory.total,memory.used,memory.free,driver_version" "--format=csv,noheader,nounits" 2>$null)

    if ($LASTEXITCODE -eq 0) {
        foreach ($line in $gpuLines) {
            $parts = @($line -split "," | ForEach-Object { $_.Trim() })
            if ($parts.Count -ge 5) {
                $gpuInfo += [pscustomobject][ordered]@{
                    model = $parts[0]
                    memoryTotalMiB = [int]$parts[1]
                    memoryUsedMiB = [int]$parts[2]
                    memoryFreeMiB = [int]$parts[3]
                    driverVersion = $parts[4]
                }
            }
        }
    }
}

$volumeInfo = @(
    Get-CimInstance -ClassName Win32_LogicalDisk -Filter "DriveType=3" |
        ForEach-Object {
            [pscustomobject][ordered]@{
                drive = [string]$_.DeviceID
                sizeGiB = Convert-BytesToGiB ([double]$_.Size)
                freeGiB = Convert-BytesToGiB ([double]$_.FreeSpace)
            }
        }
)

$physicalDiskInfo = @()
try {
    $physicalDiskInfo = @(
        Get-PhysicalDisk -ErrorAction Stop |
            ForEach-Object {
                [pscustomobject][ordered]@{
                    model = [string]$_.FriendlyName
                    mediaType = [string]$_.MediaType
                    busType = [string]$_.BusType
                    sizeGiB = Convert-BytesToGiB ([double]$_.Size)
                }
            }
    )
} catch {
    $physicalDiskInfo = @(
        Get-CimInstance -ClassName Win32_DiskDrive |
            ForEach-Object {
                [pscustomobject][ordered]@{
                    model = [string]$_.Model
                    mediaType = [string]$_.MediaType
                    busType = [string]$_.InterfaceType
                    sizeGiB = Convert-BytesToGiB ([double]$_.Size)
                }
            }
    )
}

$pageFileEntries = @(Get-CimInstance -ClassName Win32_PageFileUsage)
$pageFileInfo = [pscustomobject][ordered]@{
    automaticallyManaged = [bool]$computer.AutomaticManagedPagefile
    allocatedMiB = [int](($pageFileEntries | Measure-Object -Property AllocatedBaseSize -Sum).Sum)
    currentUsageMiB = [int](($pageFileEntries | Measure-Object -Property CurrentUsage -Sum).Sum)
    peakUsageMiB = [int](($pageFileEntries | Measure-Object -Property PeakUsage -Sum).Sum)
}

$report = [pscustomobject][ordered]@{
    schemaVersion = "1.0"
    capturedAtUtc = (Get-Date).ToUniversalTime().ToString("o")
    operatingSystem = [pscustomobject][ordered]@{
        name = [string]$os.Caption
        version = [string]$os.Version
        build = [string]$os.BuildNumber
    }
    memory = [pscustomobject][ordered]@{
        installedGiB = Convert-BytesToGiB $installedMemoryBytes
        osVisibleGiB = Convert-KBToGiB ([double]$os.TotalVisibleMemorySize)
        currentlyAvailableGiB = Convert-KBToGiB ([double]$os.FreePhysicalMemory)
    }
    cpu = $cpuInfo
    gpu = $gpuInfo
    storage = [pscustomobject][ordered]@{
        fixedVolumes = $volumeInfo
        physicalDisks = $physicalDiskInfo
    }
    pageFile = $pageFileInfo
}

$json = $report | ConvertTo-Json -Depth 6

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $outputDirectory = Join-Path ([System.IO.Path]::GetTempPath()) "AI_Girlfriend_Next"
    if (-not (Test-Path -LiteralPath $outputDirectory)) {
        New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    }
    $OutputPath = Join-Path $outputDirectory "neural_core_snapshot_$timestamp.json"
} else {
    $outputDirectory = Split-Path -Parent $OutputPath
    if (-not [string]::IsNullOrWhiteSpace($outputDirectory) -and -not (Test-Path -LiteralPath $outputDirectory)) {
        New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    }
}

[System.IO.File]::WriteAllText($OutputPath, $json, [System.Text.Encoding]::UTF8)

Write-Output "Snapshot saved to: $OutputPath"
Write-Output "Read-only inventory completed. No benchmark, model load, or stress test was started."
Write-Output "Collected: CPU, installed/available RAM, GPU VRAM/driver (when nvidia-smi is available), fixed-volume free space, disk model/interface, and page-file usage."
Write-Output "Not collected: computer/user name, IP addresses, serial numbers, process list, file contents, or model data."
