from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture hidden-state activations for a versioned scenario set.")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--scenarios", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    try:
        import numpy as np
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        emit(f"Не удалось импортировать ML-зависимости: {exc}")
        return 2

    if not args.model.is_dir():
        emit("Папка модели не найдена.")
        return 2
    if not args.scenarios.is_file():
        emit("Файл пилотных сценариев не найден.")
        return 2

    scenario_bytes = args.scenarios.read_bytes()
    dataset_sha256 = hashlib.sha256(scenario_bytes).hexdigest()
    scenarios = json.loads(scenario_bytes.decode("utf-8"))
    if not isinstance(scenarios, list) or not scenarios:
        emit("Набор сценариев пуст или имеет неверный формат.")
        return 2
    scenario_ids = [str(row.get("scenario_id", "")) for row in scenarios]
    if any(not scenario_id for scenario_id in scenario_ids):
        emit("В наборе обнаружен сценарий без scenario_id.")
        return 2
    if len(set(scenario_ids)) != len(scenario_ids):
        emit("В наборе обнаружены повторяющиеся scenario_id.")
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    emit("Подготавливаю вычислительное устройство…", phase="preparing")
    emit(f"Загружаю токенизатор; устройство: {device}.", phase="tokenizer_loading")
    if device == "cuda":
        emit(f"GPU: {torch.cuda.get_device_name(0)}")
    started = time.time()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.model),
            local_files_only=True,
            trust_remote_code=False,
        )
        emit("Загружаю веса модели в память…", phase="model_loading")
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            local_files_only=True,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
            device_map="auto",
            dtype=dtype,
        )
        model.eval()
    except Exception as exc:
        emit(f"Не удалось загрузить модель: {type(exc).__name__}: {exc}")
        return 3

    vectors: list[Any] = []
    scenario_rows: list[dict[str, Any]] = []
    hidden_count: int | None = None
    hidden_size: int | None = None

    try:
        for index, scenario in enumerate(scenarios, start=1):
            prompt = str(scenario["prompt"])
            inputs = tokenizer(prompt, return_tensors="pt")
            input_device = model.get_input_embeddings().weight.device
            inputs = {key: value.to(input_device) for key, value in inputs.items()}
            with torch.inference_mode():
                outputs = model(
                    **inputs,
                    output_hidden_states=True,
                    use_cache=False,
                )
            states = outputs.hidden_states
            if states is None:
                raise RuntimeError("Модель не вернула hidden_states.")
            last_token = [
                state[0, -1, :].detach().to(device="cpu", dtype=torch.float16).numpy()
                for state in states
            ]
            if hidden_count is None:
                hidden_count = len(last_token)
                hidden_size = int(last_token[0].shape[0])
            elif len(last_token) != hidden_count:
                raise RuntimeError("Число hidden state слоёв изменилось между сценариями.")
            vectors.append(np.stack(last_token, axis=0))
            scenario_rows.append({
                "scenario_id": scenario["scenario_id"],
                "group_id": scenario["group_id"],
                "domain": scenario.get("domain", scenario["group_id"]),
                "category": scenario.get("category", "factorial"),
                "dataset_version": scenario.get("dataset_version", "legacy_unknown"),
                "valence": scenario["valence"],
                "uncertainty": scenario["uncertainty"],
                "agency": scenario["agency"],
                "competence": scenario["competence"],
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt_text": prompt,
                "token_count": int(inputs["input_ids"].shape[-1]),
            })
            emit(
                f"Обработан сценарий {index}/{len(scenarios)}.",
                phase="processing",
                progress=index,
                total=len(scenarios),
            )
            del outputs, states, inputs
            if device == "cuda":
                torch.cuda.empty_cache()
    except Exception as exc:
        emit(f"Ошибка во время сбора активаций: {type(exc).__name__}: {exc}")
        return 4

    emit("Сохраняю активации и метаданные…", phase="saving")
    args.output.mkdir(parents=True, exist_ok=True)
    activation_array = np.stack(vectors, axis=0)
    activation_path = args.output / "activations.npz"
    np.savez_compressed(activation_path, hidden_states=activation_array)

    config = model.config
    dataset_versions = sorted({
        str(row.get("dataset_version", "legacy_unknown")) for row in scenarios
    })
    domains = sorted({
        str(row.get("domain", row.get("group_id", "unknown"))) for row in scenarios
    })
    summary = {
        "scenario_count": len(scenarios),
        "dataset_versions": dataset_versions,
        "domain_count": len(domains),
        "domains": domains,
        "dataset_sha256": dataset_sha256,
        "hidden_state_count_including_embedding": hidden_count,
        "transformer_layer_count": max(0, (hidden_count or 1) - 1),
        "hidden_size": hidden_size,
        "activation_shape": list(activation_array.shape),
        "activation_dtype": str(activation_array.dtype),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "model_type": getattr(config, "model_type", None),
        "model_name": args.model.name,
        "elapsed_seconds": round(time.time() - started, 2),
        "activation_file": activation_path.name,
        "activation_bytes": activation_path.stat().st_size,
    }
    (args.output / "scenario_manifest.json").write_text(
        json.dumps(scenario_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit(
        "Сбор активаций завершён. Активации и метаданные сохранены.",
        summary=summary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
