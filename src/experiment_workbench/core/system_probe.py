from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

from experiment_workbench.core.process import hidden_process_options


@dataclass
class GpuInfo:
    name: str
    memory_total_mb: int | None = None
    memory_free_mb: int | None = None
    driver_version: str | None = None


@dataclass
class SystemInfo:
    operating_system: str
    architecture: str
    processor: str
    ram_total_gb: float | None
    ram_available_gb: float | None
    gpus: list[GpuInfo]
    nvidia_smi_available: bool
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _windows_memory() -> tuple[float | None, float | None]:
    if os.name != "nt":
        return None, None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                round(status.ullTotalPhys / (1024**3), 1),
                round(status.ullAvailPhys / (1024**3), 1),
            )
    except (AttributeError, OSError):
        pass
    return None, None


def _nvidia_gpus() -> tuple[list[GpuInfo], bool, list[str]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return [], False, ["nvidia-smi не найден; сведения о GPU могут быть неполными."]

    command = [
        executable,
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
            **hidden_process_options(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], True, [f"Не удалось опросить NVIDIA GPU: {exc}"]

    if completed.returncode != 0:
        note = completed.stderr.strip() or "nvidia-smi завершился с ошибкой."
        return [], True, [note]

    gpus: list[GpuInfo] = []
    for line in completed.stdout.splitlines():
        columns = [column.strip() for column in line.split(",")]
        if not columns or not columns[0]:
            continue
        try:
            total = int(float(columns[1])) if len(columns) > 1 else None
            free = int(float(columns[2])) if len(columns) > 2 else None
        except ValueError:
            total, free = None, None
        driver = columns[3] if len(columns) > 3 and columns[3] else None
        gpus.append(GpuInfo(columns[0], total, free, driver))
    return gpus, True, []


def collect_system_info() -> SystemInfo:
    total_ram, free_ram = _windows_memory()
    gpus, smi_available, notes = _nvidia_gpus()
    return SystemInfo(
        operating_system=f"{platform.system()} {platform.release()}",
        architecture=platform.machine(),
        processor=platform.processor() or platform.machine(),
        ram_total_gb=total_ram,
        ram_available_gb=free_ram,
        gpus=gpus,
        nvidia_smi_available=smi_available,
        notes=notes,
    )
