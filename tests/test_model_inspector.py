import json

from experiment_workbench.core.model_inspector import inspect_model_directory


def test_inspector_accepts_qwen3_directory(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 2560,
            "num_hidden_layers": 36,
            "vocab_size": 151936,
        }),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    result = inspect_model_directory(tmp_path)

    assert result.valid is True
    assert result.model_type == "qwen3"
    assert result.num_hidden_layers == 36
    assert result.weight_files == ["model.safetensors"]


def test_inspector_rejects_missing_config(tmp_path):
    result = inspect_model_directory(tmp_path)

    assert result.valid is False
    assert any("config.json" in error for error in result.errors)


def test_inspector_does_not_accept_random_folder(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama"}),
        encoding="utf-8",
    )

    result = inspect_model_directory(tmp_path)

    assert result.valid is False
    assert any("веса" in error.lower() for error in result.errors)
    assert any("токенизатора" in error.lower() for error in result.errors)
