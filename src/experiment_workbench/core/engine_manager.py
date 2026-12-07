from __future__ import annotations

from collections.abc import Callable

import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
import zipfile

from experiment_workbench.core.paths import app_data_dir
from experiment_workbench.core.process import hidden_process_options


UV_VERSION = "0.13.13"
UV_ARCHIVE_URL = (
    "https://releases.astral.sh/github/uv/releases/download/"
    f"{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
)
UV_ARCHIVE_SHA256 = "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu128"


class EngineSetupError(RuntimeError):
    pass


class EngineManager:
    """Creates an isolated ML runtime; never installs into the user's system Python."""

    def __init__(self) -> None:
        self.root = app_data_dir() / "engine"
        self.tools_dir = app_data_dir() / "tools"
        self.uv_path = self.tools_dir / "uv.exe"
        self.python_path = self.root / "Scripts" / "python.exe"
        self.ready_marker = self.root / "engine-ready.json"

    def is_ready(self) -> bool:
        # Keep GUI startup fast: full imports are verified once during setup.
        return self.python_path.is_file() and self.ready_marker.is_file()

    def prepare(self, emit: Callable[[str], None]) -> None:
        if os.name != "nt":
            raise EngineSetupError("Автоматическая подготовка runtime пока поддерживает Windows x64.")
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.root.parent.mkdir(parents=True, exist_ok=True)
        self.ready_marker.unlink(missing_ok=True)

        self._ensure_uv(emit)
        if not self.python_path.exists():
            emit("Создаю изолированное окружение Python 3.11…")
            self._run(
                [str(self.uv_path), "venv", "--python", "3.11", str(self.root)],
                emit,
            )

        if not self.python_path.exists():
            raise EngineSetupError("uv завершился, но python.exe в managed runtime не найден.")

        emit("Устанавливаю PyTorch с CUDA 12.8…")
        self._run(
            [
                str(self.uv_path),
                "pip",
                "install",
                "--python",
                str(self.python_path),
                "torch==2.11.0",
                "--index-url",
                TORCH_INDEX_URL,
            ],
            emit,
        )

        emit("Устанавливаю Transformers и инструменты анализа…")
        self._run(
            [
                str(self.uv_path),
                "pip",
                "install",
                "--python",
                str(self.python_path),
                "transformers==5.24.1",
                "accelerate>=1.13,<2",
                "safetensors>=0.7,<1",
                "numpy>=2.2,<3",
            ],
            emit,
        )

        emit("Проверяю ML Engine и CUDA…")
        code = (
            "import json, torch, transformers, accelerate, safetensors; "
            "print(json.dumps({"
            "'torch': torch.__version__, "
            "'transformers': transformers.__version__, "
            "'cuda_available': torch.cuda.is_available(), "
            "'cuda_version': torch.version.cuda, "
            "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None"
            "}))"
        )
        self._run([str(self.python_path), "-c", code], emit)
        self.ready_marker.write_text(
            json.dumps(
                {
                    "uv_version": UV_VERSION,
                    "python": "3.11",
                    "torch": "2.11.0",
                    "transformers": "5.24.1",
                    "torch_index": TORCH_INDEX_URL,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        emit("ML Engine готов. Системный Python не изменялся.")

    def diagnose(self) -> dict[str, object]:
        """Run a real import/CUDA probe inside the managed environment."""
        if not self.python_path.is_file() or not self.ready_marker.is_file():
            return {
                "ready": False,
                "cuda_available": False,
                "message": "Managed ML Engine ещё не подготовлен.",
            }

        code = (
            "import json, torch, transformers, accelerate, safetensors; "
            "print(json.dumps({"
            "'torch': torch.__version__, "
            "'transformers': transformers.__version__, "
            "'accelerate': accelerate.__version__, "
            "'cuda_available': torch.cuda.is_available(), "
            "'cuda_version': torch.version.cuda, "
            "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None"
            "}))"
        )
        try:
            completed = subprocess.run(
                [str(self.python_path), "-c", code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
                **hidden_process_options(),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {
                "ready": False,
                "cuda_available": False,
                "message": f"Не удалось проверить ML Engine: {exc}",
            }

        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout).strip()
            return {
                "ready": False,
                "cuda_available": False,
                "message": details[-2000:] or "Проверка ML Engine завершилась с ошибкой.",
            }

        try:
            report = json.loads(completed.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return {
                "ready": False,
                "cuda_available": False,
                "message": "ML Engine вернул некорректный диагностический ответ.",
            }

        report["ready"] = True
        report["message"] = (
            "ML Engine готов; CUDA доступна."
            if report.get("cuda_available")
            else "ML Engine готов, но CUDA недоступна. Эксперименты будут работать на CPU."
        )
        return report

    def _ensure_uv(self, emit: Callable[[str], None]) -> None:
        if self.uv_path.is_file():
            return
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        archive = self.tools_dir / "uv-windows-x64.zip"
        emit(f"Скачиваю uv {UV_VERSION}…")
        try:
            request = urllib.request.Request(
                UV_ARCHIVE_URL,
                headers={"User-Agent": "ExperimentWorkbench/0.1"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                with archive.open("wb") as target:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
            actual_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
            if actual_sha256 != UV_ARCHIVE_SHA256:
                raise EngineSetupError(
                    "Контрольная сумма архива uv не совпала. "
                    "Архив удалён, установка остановлена."
                )
            emit("Контрольная сумма uv подтверждена.")
            with zipfile.ZipFile(archive) as bundle:
                members = bundle.namelist()
                candidate = self._find_uv_executable(members)
                if candidate is None:
                    executable_members = [
                        name for name in members if name.casefold().endswith(".exe")
                    ]
                    available = ", ".join(executable_members[:8]) or "нет EXE-файлов"
                    raise EngineSetupError(
                        "В архиве uv не найден uv.exe. "
                        f"Обнаруженные исполняемые файлы: {available}."
                    )
                self.uv_path.write_bytes(bundle.read(candidate))
        except (OSError, urllib.error.URLError, zipfile.BadZipFile) as exc:
            self.uv_path.unlink(missing_ok=True)
            raise EngineSetupError(f"Не удалось подготовить uv: {exc}") from exc
        finally:
            archive.unlink(missing_ok=True)

    @staticmethod
    def _find_uv_executable(names: list[str]) -> str | None:
        """Find uv.exe whether the ZIP stores it at its root or in a subdirectory."""
        for name in names:
            normalized = name.replace("\\", "/").rstrip("/")
            if normalized.rsplit("/", 1)[-1].casefold() == "uv.exe":
                return name
        return None

    @staticmethod
    def _run(command: list[str], emit: Callable[[str], None]) -> None:
        runtime_home = app_data_dir()
        uv_cache = runtime_home / "uv-cache"
        uv_python = runtime_home / "uv-python"
        uv_cache.mkdir(parents=True, exist_ok=True)
        uv_python.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["UV_CACHE_DIR"] = str(uv_cache)
        environment["UV_PYTHON_INSTALL_DIR"] = str(uv_python)
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=environment,
                **hidden_process_options(),
            )
        except OSError as exc:
            raise EngineSetupError(f"Не удалось запустить команду подготовки: {exc}") from exc

        output_tail: list[str] = []
        assert process.stdout is not None
        for line in process.stdout:
            clean = line.rstrip()
            if clean:
                emit(clean)
                output_tail.append(clean)
                output_tail = output_tail[-20:]
        return_code = process.wait()
        if return_code != 0:
            details = "\n".join(output_tail)
            raise EngineSetupError(
                f"Команда завершилась с кодом {return_code}.\n{details}"
            )
