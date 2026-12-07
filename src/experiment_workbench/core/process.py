from __future__ import annotations

import os
import subprocess
from typing import Any


def hidden_process_options(platform_name: str | None = None) -> dict[str, Any]:
    """Return subprocess options that prevent child console windows on Windows."""
    selected_platform = platform_name or os.name
    if selected_platform != "nt":
        return {}

    startup_info = subprocess.STARTUPINFO()
    startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup_info.wShowWindow = subprocess.SW_HIDE
    return {
        "startupinfo": startup_info,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }
