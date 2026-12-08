from __future__ import annotations

import hashlib
import struct
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO


# GGUF metadata value types from ggml/gguf.h.
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("B", 1),   # UINT8
    1: ("b", 1),   # INT8
    2: ("H", 2),   # UINT16
    3: ("h", 2),   # INT16
    4: ("I", 4),   # UINT32
    5: ("i", 4),   # INT32
    6: ("f", 4),   # FLOAT32
    7: ("?", 1),   # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
_STRING = 8
_ARRAY = 9

# GGML tensor encoding IDs. Unknown IDs are retained as UNKNOWN_<id>.
_TENSOR_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
}

_FILE_TYPES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
    39: "MOSTLY_NVFP4",
    40: "MOSTLY_Q1_0",
    41: "MOSTLY_Q2_0",
    42: "MOSTLY_F8_E4M3",
}

_KEEP_KEYS = {
    "general.architecture",
    "general.name",
    "general.basename",
    "general.size_label",
    "general.file_type",
    "general.quantization_version",
    "general.alignment",
    "general.source.url",
    "general.source.repo_url",
    "general.repo_url",
    "general.quantized_by",
    "general.base_model.count",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "general.languages",
    "general.tags",
    "general.url",
    "general.license",
    "general.license.name",
    "general.license.link",
    "general.author",
    "general.organization",
    "general.finetune",
    "general.version",
    "general.description",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.chat_template",
    "tokenizer.ggml.tokens",
    "split.no",
    "split.count",
    "split.tensors.count",
}
_KEEP_SUFFIXES = (
    ".block_count",
    ".embedding_length",
    ".context_length",
    ".vocab_size",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".rope.dimension_count",
    ".ssm.conv_kernel",
    ".ssm.state_size",
)
_MAX_STRING_BYTES = 8 * 1024 * 1024
_MAX_METADATA_ITEMS = 100_000
_MAX_ARRAY_ITEMS = 1_000_000
_MAX_TENSOR_COUNT = 1_000_000


@dataclass
class GGUFInspection:
    path: str
    valid: bool
    file_size_bytes: int
    version: int | None = None
    byte_order: str = "little"
    tensor_count: int = 0
    metadata_kv_count: int = 0
    architecture: str | None = None
    name: str | None = None
    basename: str | None = None
    size_label: str | None = None
    file_type: int | None = None
    file_type_label: str | None = None
    quantization_version: int | None = None
    alignment: int = 32
    block_count: int | None = None
    embedding_length: int | None = None
    context_length: int | None = None
    vocab_size: int | None = None
    attention_head_count: int | None = None
    attention_head_count_kv: int | None = None
    tokenizer_model: str | None = None
    tokenizer_pre: str | None = None
    tokenizer_token_count: int | None = None
    chat_template_present: bool = False
    chat_template_length: int = 0
    source_url: str | None = None
    source_repo_url: str | None = None
    converted_repo_url: str | None = None
    quantized_by: str | None = None
    model_url: str | None = None
    license: str | None = None
    license_name: str | None = None
    base_model_count: int | None = None
    base_model_name: str | None = None
    base_model_repo_url: str | None = None
    languages: list[str] = field(default_factory=list)
    author: str | None = None
    organization: str | None = None
    finetune: str | None = None
    split_number: int | None = None
    split_count: int | None = None
    tensor_type_counts: dict[str, int] = field(default_factory=dict)
    sha256: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def file_size_gb(self) -> float:
        return round(self.file_size_bytes / (1024**3), 3)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["file_size_gb"] = self.file_size_gb
        return result


class _GGUFReader:
    def __init__(self, stream: BinaryIO, file_size: int, endian: str) -> None:
        self.stream = stream
        self.file_size = file_size
        self.endian = endian

    def _read_exact(self, size: int) -> bytes:
        if size < 0 or size > self.file_size:
            raise ValueError(f"Недопустимый размер чтения GGUF: {size}.")
        current = self.stream.tell()
        if current + size > self.file_size:
            raise ValueError("GGUF обрезан: данные выходят за пределы файла.")
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("GGUF обрезан: не удалось прочитать полный блок.")
        return data

    def _unpack(self, fmt: str) -> Any:
        size = struct.calcsize(self.endian + fmt)
        return struct.unpack(self.endian + fmt, self._read_exact(size))[0]

    def read_string(self) -> str:
        length = self._unpack("Q")
        if length > _MAX_STRING_BYTES:
            raise ValueError(
                f"Строка GGUF слишком велика ({length} байт; лимит {_MAX_STRING_BYTES})."
            )
        return self._read_exact(length).decode("utf-8", errors="replace")

    def skip_string(self) -> None:
        length = self._unpack("Q")
        if length > _MAX_STRING_BYTES:
            raise ValueError(
                f"Строка GGUF слишком велика ({length} байт; лимит {_MAX_STRING_BYTES})."
            )
        self.skip(length)

    def skip(self, size: int) -> None:
        if size < 0:
            raise ValueError("Отрицательное смещение в GGUF.")
        current = self.stream.tell()
        if current + size > self.file_size:
            raise ValueError("GGUF обрезан: объявленная длина выходит за пределы файла.")
        self.stream.seek(size, 1)

    def read_scalar(self, value_type: int) -> Any:
        if value_type == _STRING:
            return self.read_string()
        item = _SCALAR_FORMATS.get(value_type)
        if item is None:
            raise ValueError(f"Неизвестный тип значения GGUF: {value_type}.")
        fmt, _ = item
        return self._unpack(fmt)

    def skip_value(self, value_type: int, *, depth: int = 0) -> None:
        if depth > 16:
            raise ValueError("Слишком глубокая вложенность массивов GGUF (лимит 16).")
        if value_type == _STRING:
            self.skip_string()
            return
        if value_type == _ARRAY:
            element_type = self._unpack("I")
            count = self._unpack("Q")
            if count > _MAX_ARRAY_ITEMS:
                raise ValueError(f"Массив GGUF слишком велик: {count} элементов.")
            if element_type == _STRING:
                for _ in range(count):
                    self.skip_string()
                return
            item = _SCALAR_FORMATS.get(element_type)
            if item is not None:
                _, width = item
                self.skip(count * width)
                return
            if element_type == _ARRAY:
                for _ in range(count):
                    self.skip_value(_ARRAY, depth=depth + 1)
                return
            raise ValueError(f"Неизвестный тип массива GGUF: {element_type}.")
        item = _SCALAR_FORMATS.get(value_type)
        if item is None:
            raise ValueError(f"Неизвестный тип значения GGUF: {value_type}.")
        _, width = item
        self.skip(width)

    def read_string_array(self, *, max_items: int = 32) -> tuple[list[str], int]:
        element_type = self._unpack("I")
        count = self._unpack("Q")
        if count > _MAX_ARRAY_ITEMS:
            raise ValueError(f"Массив GGUF слишком велик: {count} элементов.")
        if element_type != _STRING:
            item = _SCALAR_FORMATS.get(element_type)
            if item is None:
                raise ValueError(f"Неизвестный тип массива GGUF: {element_type}.")
            _, width = item
            self.skip(count * width)
            return [], count
        values: list[str] = []
        for index in range(count):
            if index < max_items:
                values.append(self.read_string())
            else:
                self.skip_string()
        return values, count

    def read_array_count(self) -> int:
        element_type = self._unpack("I")
        count = self._unpack("Q")
        if count > _MAX_ARRAY_ITEMS:
            raise ValueError(f"Массив GGUF слишком велик: {count} элементов.")
        if element_type == _STRING:
            for _ in range(count):
                self.skip_string()
            return count
        item = _SCALAR_FORMATS.get(element_type)
        if item is None:
            raise ValueError(f"Неизвестный тип массива GGUF: {element_type}.")
        _, width = item
        self.skip(count * width)
        return count


def inspect_gguf_file(
    model_path: str | Path,
    *,
    calculate_sha256: bool = False,
) -> GGUFInspection:
    """Read GGUF header and metadata without loading tensor weights into memory.

    Tensor descriptors are scanned to count quantization types. Tensor payloads are
    never read or mapped. SHA-256 is optional because hashing multi-gigabyte files
    can take noticeable time on a SATA drive.
    """
    path = Path(model_path).expanduser()
    try:
        if not path.is_file():
            return GGUFInspection(
                path=str(path),
                valid=False,
                file_size_bytes=0,
                errors=["Указанный файл не существует или не является файлом."],
            )
        file_size = path.stat().st_size
    except OSError as exc:
        return GGUFInspection(
            path=str(path),
            valid=False,
            file_size_bytes=0,
            errors=[f"Не удалось получить сведения о файле: {exc}"],
        )
        resolved_path = str(path.resolve())
    except (OSError, RuntimeError) as exc:
        return GGUFInspection(
            path=str(path),
            valid=False,
            file_size_bytes=0,
            errors=[f"Не удалось получить путь к файлу: {exc}"],
        )
    result = GGUFInspection(path=resolved_path, valid=False, file_size_bytes=file_size)

    try:
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Неверная сигнатура файла: ожидается GGUF.")

            version_bytes = stream.read(4)
            if len(version_bytes) != 4:
                raise ValueError("GGUF обрезан: отсутствует версия формата.")
            little_version = struct.unpack("<I", version_bytes)[0]
            big_version = struct.unpack(">I", version_bytes)[0]
            if little_version in (2, 3):
                endian = "<"
                version = little_version
            elif big_version in (2, 3):
                endian = ">"
                version = big_version
            else:
                raise ValueError(f"Неподдерживаемая версия GGUF: {little_version}.")

            result.version = version
            result.byte_order = "little" if endian == "<" else "big"
            reader = _GGUFReader(stream, file_size, endian)
            tensor_count = reader._unpack("Q")
            metadata_count = reader._unpack("Q")
            if tensor_count > _MAX_TENSOR_COUNT:
                raise ValueError(f"Слишком много тензоров в заголовке GGUF: {tensor_count}.")
            if metadata_count > _MAX_METADATA_ITEMS:
                raise ValueError(f"Слишком много полей метаданных GGUF: {metadata_count}.")
            result.tensor_count = tensor_count
            result.metadata_kv_count = metadata_count

            metadata: dict[str, Any] = {}
            metadata_keys: set[str] = set()
            for _ in range(metadata_count):
                key = reader.read_string()
                if "\\x00" in key:
                    raise ValueError("Ключ metadata GGUF содержит NUL byte.")
                if key in metadata_keys:
                    raise ValueError(f"Дублирующийся ключ metadata GGUF: {key}.")
                metadata_keys.add(key)
                value_type = reader._unpack("I")
                keep = (
                    key in _KEEP_KEYS
                    or key.endswith(_KEEP_SUFFIXES)
                    or key.startswith("general.base_model.")
                )

                if key == "tokenizer.ggml.tokens" and value_type == _ARRAY:
                    metadata[key] = {"array_count": reader.read_array_count()}
                elif key == "general.languages" and value_type == _ARRAY:
                    values, count = reader.read_string_array(max_items=32)
                    metadata[key] = {"values": values, "array_count": count}
                elif keep and value_type != _ARRAY:
                    metadata[key] = reader.read_scalar(value_type)
                else:
                    reader.skip_value(value_type)

            tensor_types: Counter[str] = Counter()
            tensor_names: set[str] = set()
            for _ in range(tensor_count):
                tensor_name = reader.read_string()
                if "\\x00" in tensor_name:
                    raise ValueError("Имя тензора GGUF содержит NUL byte.")
                if tensor_name in tensor_names:
                    raise ValueError(f"Дублирующееся имя тензора GGUF: {tensor_name}.")
                tensor_names.add(tensor_name)
                dimensions = reader._unpack("I")
                if dimensions > 4:
                    raise ValueError(f"Недопустимое число измерений тензора: {dimensions}.")
                reader.skip(dimensions * 8)
                tensor_type = reader._unpack("I")
                reader.skip(8)  # tensor data offset
                tensor_types[_TENSOR_TYPES.get(tensor_type, f"UNKNOWN_{tensor_type}")] += 1

            architecture = metadata.get("general.architecture")
            result.architecture = str(architecture) if architecture is not None else None
            result.name = _as_optional_string(metadata.get("general.name"))
            result.basename = _as_optional_string(metadata.get("general.basename"))
            result.size_label = _as_optional_string(metadata.get("general.size_label"))
            result.file_type = _as_optional_int(metadata.get("general.file_type"))
            result.file_type_label = (
                _FILE_TYPES.get(result.file_type, f"UNKNOWN_{result.file_type}")
                if result.file_type is not None
                else None
            )
            result.quantization_version = _as_optional_int(
                metadata.get("general.quantization_version")
            )
            alignment = _as_optional_int(metadata.get("general.alignment"))
            if alignment is not None:
                result.alignment = alignment
                if alignment <= 0 or alignment & (alignment - 1):
                    result.warnings.append(
                        "general.alignment имеет некорректное значение; ожидалась степень двойки."
                    )
            prefix = f"{result.architecture}." if result.architecture else ""
            result.block_count = _as_optional_int(metadata.get(prefix + "block_count"))
            result.embedding_length = _as_optional_int(
                metadata.get(prefix + "embedding_length")
            )
            result.context_length = _as_optional_int(metadata.get(prefix + "context_length"))
            result.vocab_size = _as_optional_int(metadata.get(prefix + "vocab_size"))
            if result.vocab_size is None:
                token_info = metadata.get("tokenizer.ggml.tokens")
                if isinstance(token_info, dict):
                    result.tokenizer_token_count = token_info["array_count"]
                    result.vocab_size = result.tokenizer_token_count
            else:
                token_info = metadata.get("tokenizer.ggml.tokens")
                if isinstance(token_info, dict):
                    result.tokenizer_token_count = token_info["array_count"]

            result.attention_head_count = _as_optional_int(
                metadata.get(prefix + "attention.head_count")
            )
            result.attention_head_count_kv = _as_optional_int(
                metadata.get(prefix + "attention.head_count_kv")
            )
            result.tokenizer_model = _as_optional_string(metadata.get("tokenizer.ggml.model"))
            result.tokenizer_pre = _as_optional_string(metadata.get("tokenizer.ggml.pre"))
            template = metadata.get("tokenizer.chat_template")
            result.chat_template_present = isinstance(template, str) and bool(template)
            result.chat_template_length = len(template) if isinstance(template, str) else 0
            result.source_url = _as_optional_string(metadata.get("general.source.url"))
            result.source_repo_url = _as_optional_string(
                metadata.get("general.source.repo_url")
            )
            result.converted_repo_url = _as_optional_string(metadata.get("general.repo_url"))
            result.quantized_by = _as_optional_string(metadata.get("general.quantized_by"))
            result.model_url = _as_optional_string(metadata.get("general.url"))
            result.license = _as_optional_string(metadata.get("general.license"))
            result.license_name = _as_optional_string(metadata.get("general.license.name"))
            result.author = _as_optional_string(metadata.get("general.author"))
            result.organization = _as_optional_string(metadata.get("general.organization"))
            result.finetune = _as_optional_string(metadata.get("general.finetune"))
            result.base_model_count = _as_optional_int(metadata.get("general.base_model.count"))
            result.base_model_name = _as_optional_string(metadata.get("general.base_model.0.name"))
            result.base_model_repo_url = _as_optional_string(
                metadata.get("general.base_model.0.repo_url")
            )
            language_info = metadata.get("general.languages")
            if isinstance(language_info, dict):
                result.languages = [
                    str(value) for value in language_info.get("values", [])
                ]
            result.split_number = _as_optional_int(metadata.get("split.no"))
            result.split_count = _as_optional_int(metadata.get("split.count"))
            result.tensor_type_counts = dict(tensor_types.most_common())

        if not result.architecture:
            result.warnings.append("В GGUF не указано general.architecture.")
        if not result.name:
            result.warnings.append("В GGUF не указано general.name; точное имя checkpoint не подтверждено.")
        if not result.source_repo_url and not result.source_url and not result.converted_repo_url:
            result.warnings.append(
                "В метаданных нет ссылки на исходный checkpoint; происхождение нужно подтвердить отдельно."
            )
        if result.base_model_count and result.base_model_count > 1:
            result.warnings.append(
                f"В GGUF указано несколько base models ({result.base_model_count}); "
                "в первом паспорте отображается только источник с индексом 0."
            )
        if not result.tokenizer_model:
            result.warnings.append("В GGUF не указана модель токенизатора.")
        if not result.chat_template_present:
            result.warnings.append("В GGUF не найден tokenizer.chat_template.")
        if result.split_count and result.split_count > 1:
            result.warnings.append(
                f"Это часть набора GGUF ({result.split_number}/{result.split_count}); "
                "нужно проверить остальные shard-файлы."
            )
        result.warnings.append(
            "Метаданные GGUF не доказывают Base/Instruct/адаптацию и происхождение checkpoint. "
            "Нужны hash и внешние источники конвертации."
        )
        result.warnings.append(
            "Инспектор разбирает заголовок, метаданные и descriptors тензоров, но не "
            "проверяет наличие или целостность tensor payload и не выполняет runtime load."
        )

        if calculate_sha256:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            result.sha256 = digest.hexdigest()

        result.valid = True
    except (OSError, ValueError, struct.error) as exc:
        result.errors.append(f"Не удалось прочитать GGUF: {exc}")

    return result


def _as_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _as_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
