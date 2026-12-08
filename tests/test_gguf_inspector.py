from __future__ import annotations

import hashlib
import struct

from experiment_workbench.core.gguf_inspector import inspect_gguf_file


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _metadata_string(key: str, value: str) -> bytes:
    return _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)


def _metadata_u32(key: str, value: int) -> bytes:
    return _gguf_string(key) + struct.pack("<II", 4, value)


def _metadata_string_array(key: str, values: list[str]) -> bytes:
    result = _gguf_string(key) + struct.pack("<IIQ", 9, 8, len(values))
    return result + b"".join(_gguf_string(value) for value in values)


def _make_gguf(path):
    metadata = b"".join(
        [
            _metadata_string("general.architecture", "qwen3"),
            _metadata_string("general.name", "Qwen3 4B Q4 Ruadapt"),
            _metadata_u32("general.file_type", 15),
            _metadata_u32("general.quantization_version", 2),
            _metadata_u32("general.alignment", 64),
            _metadata_u32("qwen3.block_count", 36),
            _metadata_u32("qwen3.embedding_length", 2560),
            _metadata_u32("qwen3.context_length", 32768),
            _metadata_u32("qwen3.vocab_size", 151936),
            _metadata_string("tokenizer.ggml.model", "gpt2"),
            _metadata_string("tokenizer.ggml.pre", "qwen2"),
            _metadata_string("tokenizer.chat_template", "{{ messages }}"),
            _metadata_string_array("tokenizer.ggml.tokens", ["<pad>", "<bos>", "<eos>"]),
            _metadata_string("general.source.repo_url", "https://huggingface.co/example/model"),
            _metadata_string("general.repo_url", "https://huggingface.co/example/model-GGUF"),
            _metadata_string("general.quantized_by", "llama.cpp quantize"),
            _metadata_u32("general.base_model.count", 1),
            _metadata_string("general.base_model.0.name", "Qwen3-4B-Base"),
            _metadata_string("general.base_model.0.repo_url", "https://huggingface.co/Qwen/Qwen3-4B-Base"),
            _metadata_string_array("general.languages", ["en", "ru"]),
        ]
    )
    tensor_info = (
        _gguf_string("blk.0.attn_q.weight")
        + struct.pack("<IQQIQ", 2, 2560, 2560, 12, 0)
    )
    header = (
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 20)
        + metadata
        + tensor_info
    )
    path.write_bytes(header)
    return header


def test_inspector_reads_metadata_without_loading_tensor_payload(tmp_path):
    model_path = tmp_path / "model.gguf"
    payload = _make_gguf(model_path)

    result = inspect_gguf_file(model_path)

    assert result.valid is True
    assert result.version == 3
    assert result.architecture == "qwen3"
    assert result.name == "Qwen3 4B Q4 Ruadapt"
    assert result.file_type == 15
    assert result.file_type_label == "MOSTLY_Q4_K_M"
    assert result.alignment == 64
    assert result.block_count == 36
    assert result.embedding_length == 2560
    assert result.context_length == 32768
    assert result.vocab_size == 151936
    assert result.tokenizer_token_count == 3
    assert result.chat_template_present is True
    assert result.converted_repo_url.endswith("/model-GGUF")
    assert result.quantized_by == "llama.cpp quantize"
    assert result.base_model_count == 1
    assert result.base_model_name == "Qwen3-4B-Base"
    assert result.base_model_repo_url.endswith("/Qwen3-4B-Base")
    assert result.languages == ["en", "ru"]
    assert result.tensor_type_counts == {"Q4_K": 1}
    assert result.file_size_bytes == len(payload)
    assert result.sha256 is None


def test_inspector_can_calculate_sha256_when_explicitly_requested(tmp_path):
    model_path = tmp_path / "model.gguf"
    payload = _make_gguf(model_path)

    result = inspect_gguf_file(model_path, calculate_sha256=True)

    assert result.valid is True
    assert result.sha256 == hashlib.sha256(payload).hexdigest()


def test_inspector_rejects_non_gguf_file(tmp_path):
    model_path = tmp_path / "not-model.gguf"
    model_path.write_bytes(b"not a gguf")

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert any("сигнатура" in error.lower() for error in result.errors)


def test_inspector_rejects_truncated_file(tmp_path):
    model_path = tmp_path / "truncated.gguf"
    model_path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert any("обрезан" in error.lower() for error in result.errors)


def test_inspector_rejects_unreasonable_metadata_count(tmp_path):
    model_path = tmp_path / "oversized.gguf"
    model_path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 10**9))

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert any("слишком много" in error.lower() for error in result.errors)


def _big_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack(">Q", len(encoded)) + encoded


def test_inspector_accepts_big_endian_gguf(tmp_path):
    model_path = tmp_path / "big-endian.gguf"
    metadata = (
        _big_gguf_string("general.architecture")
        + struct.pack(">I", 8)
        + _big_gguf_string("qwen3")
    )
    model_path.write_bytes(b"GGUF" + struct.pack(">IQQ", 3, 0, 1) + metadata)

    result = inspect_gguf_file(model_path)

    assert result.valid is True
    assert result.byte_order == "big"
    assert result.architecture == "qwen3"


def test_inspector_skips_nested_metadata_arrays(tmp_path):
    model_path = tmp_path / "nested-array.gguf"
    architecture = _metadata_string("general.architecture", "qwen3")
    nested_array = (
        _gguf_string("general.tags")
        + struct.pack("<IIQ", 9, 9, 1)
        + struct.pack("<IQ", 8, 1)
        + _gguf_string("research")
    )
    model_path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + architecture + nested_array
    )

    result = inspect_gguf_file(model_path)

    assert result.valid is True
    assert result.architecture == "qwen3"


def test_inspector_rejects_duplicate_metadata_keys(tmp_path):
    model_path = tmp_path / "duplicate-metadata.gguf"
    metadata = (
        _metadata_string("general.architecture", "qwen3")
        + _metadata_string("general.architecture", "llama")
    )
    model_path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + metadata)

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert any("дублирующийся ключ" in error.lower() for error in result.errors)


def test_inspector_rejects_duplicate_tensor_names(tmp_path):
    model_path = tmp_path / "duplicate-tensors.gguf"
    metadata = _metadata_string("general.architecture", "qwen3")
    tensor = (
        _gguf_string("layer.weight")
        + struct.pack("<IQIQ", 1, 1, 0, 0)
    )
    model_path.write_bytes(
        b"GGUF" + struct.pack("<IQQ", 3, 2, 1) + metadata + tensor + tensor
    )

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert result.errors and "Дублирующееся имя тензора GGUF" in result.errors[0]



def test_inspector_rejects_invalid_utf8_metadata(tmp_path):
    model_path = tmp_path / "invalid-utf8.gguf"
    bad_value = (
        _gguf_string("general.architecture")
        + struct.pack("<I", 8)
        + struct.pack("<Q", 1)
        + b"\xff"
    )
    model_path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + bad_value)

    result = inspect_gguf_file(model_path)

    assert result.valid is False
    assert result.errors and "utf-8" in result.errors[0].lower()
