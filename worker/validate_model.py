from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Load a local Transformers model and execute one verification forward pass."
    )
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if not args.model.is_dir():
        emit("Каталог модели не найден.")
        return 2

    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        emit(f"Не удалось импортировать ML-зависимости: {type(exc).__name__}: {exc}")
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    started = time.time()
    emit("Проверяю вычислительное устройство…", phase="preparing")
    emit("Загружаю токенизатор…", phase="tokenizer_loading")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(args.model),
            local_files_only=True,
            trust_remote_code=False,
        )
        emit("Загружаю веса модели в память. Это может занять некоторое время…", phase="model_loading")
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
        emit(f"Ошибка загрузки модели: {type(exc).__name__}: {exc}")
        return 3

    prompt = (
        "Это короткая техническая проверка модели. "
        "Верни краткое нейтральное описание того, что система готова к тестированию."
    )
    try:
        inputs = tokenizer(prompt, return_tensors="pt")
        input_device = model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        emit("Выполняю контрольный forward pass с извлечением hidden states…", phase="forward_pass")
        with torch.inference_mode():
            outputs = model(
                **inputs,
                output_hidden_states=True,
                use_cache=False,
            )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Модель не вернула hidden_states.")
        hidden_state_count = len(hidden_states)
        hidden_size = int(hidden_states[-1].shape[-1])
        logits_shape = list(outputs.logits.shape)
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024**2), 1)
            if device == "cuda"
            else None
        )
        del outputs, hidden_states, inputs
        if device == "cuda":
            torch.cuda.empty_cache()
    except Exception as exc:
        emit(f"Ошибка контрольного forward pass: {type(exc).__name__}: {exc}")
        return 4

    emit("Сохраняю отчёт MOT-EXP0…", phase="saving")
    summary = {
        "experiment": "MOT-EXP0",
        "model_type": getattr(model.config, "model_type", None),
        "model_name": args.model.name,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "token_count": int(tokenizer(prompt, return_tensors="pt")["input_ids"].shape[-1]),
        "hidden_state_count_including_embedding": hidden_state_count,
        "transformer_layer_count": max(0, hidden_state_count - 1),
        "hidden_size": hidden_size,
        "logits_shape": logits_shape,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_seconds": round(time.time() - started, 2),
        "forward_pass": "success",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    emit(
        "MOT-EXP0 завершён: модель загружена, forward pass успешен, hidden states получены.",
        summary=summary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
