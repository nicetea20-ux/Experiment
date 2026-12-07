from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelInspection:
    path: str
    valid: bool
    model_type: str | None = None
    architectures: list[str] = field(default_factory=list)
    hidden_size: int | None = None
    num_hidden_layers: int | None = None
    vocab_size: int | None = None
    weight_files: list[str] = field(default_factory=list)
    weight_size_gb: float = 0.0
    tokenizer_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_model_directory(model_path: str | Path) -> ModelInspection:
    root = Path(model_path).expanduser()
    result = ModelInspection(path=str(root), valid=False)

    if not root.exists() or not root.is_dir():
        result.errors.append("Указанный каталог модели не существует.")
        return result

    config_path = root / "config.json"
    if not config_path.is_file():
        result.errors.append("Не найден config.json. Нужен каталог модели Hugging Face.")
        return result

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result.errors.append(f"Не удалось прочитать config.json: {exc}")
        return result

    if not isinstance(config, dict):
        result.errors.append("config.json должен содержать JSON-объект.")
        return result

    result.model_type = str(config.get("model_type") or "")
    architectures = config.get("architectures") or []
    if isinstance(architectures, list):
        result.architectures = [str(item) for item in architectures]
    result.hidden_size = _positive_int(config.get("hidden_size"))
    result.num_hidden_layers = _positive_int(config.get("num_hidden_layers"))
    result.vocab_size = _positive_int(config.get("vocab_size"))

    if result.model_type.lower() != "qwen3":
        result.warnings.append(
            f"Модель имеет model_type={result.model_type or 'не указан'}. "
            "Эксперименты первой версии ориентированы на Qwen3."
        )
    if result.hidden_size is None or result.num_hidden_layers is None:
        result.warnings.append("В config.json не найдены hidden_size или num_hidden_layers.")

    weight_patterns = ("*.safetensors", "pytorch_model*.bin")
    weight_files: list[Path] = []
    for pattern in weight_patterns:
        weight_files.extend(root.glob(pattern))
    weight_files = sorted({path.resolve() for path in weight_files if path.is_file()})
    result.weight_files = [path.name for path in weight_files]
    total_bytes = sum(path.stat().st_size for path in weight_files)
    result.weight_size_gb = round(total_bytes / (1024**3), 2)

    tokenizer_names = (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    )
    result.tokenizer_files = [name for name in tokenizer_names if (root / name).is_file()]

    index_present = (
        (root / "model.safetensors.index.json").is_file()
        or (root / "pytorch_model.bin.index.json").is_file()
    )
    if not result.weight_files:
        if index_present:
            result.errors.append(
                "Найден индекс весов, но сами файлы весов отсутствуют в корне каталога."
            )
        else:
            result.errors.append("Не найдены веса .safetensors или pytorch_model*.bin.")
    if not any(
        name in result.tokenizer_files
        for name in ("tokenizer.json", "tokenizer.model", "vocab.json")
    ):
        result.errors.append("Не найдены основные файлы токенизатора.")

    if result.weight_size_gb:
        result.warnings.append(
            "Размер файлов весов на диске не равен пиковому потреблению VRAM/RAM."
        )

    result.valid = not result.errors
    return result


def _positive_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None
