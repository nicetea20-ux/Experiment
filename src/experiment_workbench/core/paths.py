from __future__ import annotations

import os
import sys
from pathlib import Path


APP_NAME = "ExperimentWorkbench"


def app_data_dir() -> Path:
    """Return a per-user writable directory without touching the model directory."""
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = root / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def resource_path(relative: str) -> Path:
    """Resolve bundled resources in source and PyInstaller onedir modes."""
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        return Path(bundle_root) / relative
    repository_root = Path(__file__).resolve().parents[3]
    return repository_root / relative
