from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dyn4b_dataset import DATASET_VERSION, generate_dataset
from dyn4b_reporting import training_label
from qwen3_model_access import get_qwen3_transformer_body
from temporal_memory_core import TemporalMemoryCore, TemporalMemoryState


FORMAT_VERSION = 1
CORE_CONFIG = {
    "model_dim": 48,
    "stm_slots": 6,
    "ltm_slots": 12,
    "num_heads": 4,
    "memory_layers": 1,
    "dropout": 0.0,
    "min_time_constant": 1e-3,
}
BRIDGE_HIDDEN_DIM = 128
TRAIN_SIZE = 128
DEV_SIZE = 32
HELD_OUT_SIZE = 64
TRAIN_STEPS = 300
BATCH_SIZE = 16


def emit(message: str, **details: Any) -> None:
    print(json.dumps({"message": message, **details}, ensure_ascii=False), flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _available_ram_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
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

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys)
        return None
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError):
            return None
    return None


def _weight_files(model_path: Path) -> list[Path]:
    patterns = ("*.safetensors", "pytorch_model*.bin")
    found: set[Path] = set()
    for pattern in patterns:
        found.update(path.resolve() for path in model_path.glob(pattern) if path.is_file())
    return sorted(found)


def _choice_suffixes(tokenizer: Any, query: str) -> tuple[str, str, int, int]:
    prefix = tokenizer(query, add_special_tokens=True)["input_ids"]
    for first, second in ((" A", " B"), (" 1", " 2"), (" А", " Б")):
        first_ids = tokenizer(query + first, add_special_tokens=True)["input_ids"]
        second_ids = tokenizer(query + second, add_special_tokens=True)["input_ids"]
        if (
            len(first_ids) == len(prefix) + 1
            and len(second_ids) == len(prefix) + 1
            and first_ids[:-1] == prefix
            and second_ids[:-1] == prefix
            and first_ids[-1] != second_ids[-1]
        ):
            return first, second, int(first_ids[-1]), int(second_ids[-1])
    raise RuntimeError(
        "Tokenizer не поддерживает проверяемую однотокенную пару ответов A/B, 1/2 или А/Б."
    )


def preflight_model(model_path: Path, output: Path) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoTokenizer

    output.mkdir(parents=True, exist_ok=True)
    config_path = model_path / "config.json"
    if not model_path.is_dir() or not config_path.is_file():
        raise FileNotFoundError("Нужен существующий локальный каталог модели с config.json.")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or str(config.get("model_type", "")).lower() != "qwen3":
        raise ValueError("DYN-4B-1 принимает только локальную модель с model_type=qwen3.")

    hidden_size = int(config.get("hidden_size") or 0)
    layer_count = int(config.get("num_hidden_layers") or 0)
    vocab_size = int(config.get("vocab_size") or 0)
    if min(hidden_size, layer_count, vocab_size) <= 0:
        raise ValueError("В config.json отсутствуют hidden_size, num_hidden_layers или vocab_size.")

    weights = _weight_files(model_path)
    if not weights:
        raise FileNotFoundError("В каталоге модели не найдены веса safetensors или pytorch_model*.bin.")
    tokenizer_files = [
        model_path / name
        for name in (
            "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
            "vocab.json", "merges.txt",
        )
        if (model_path / name).is_file()
    ]
    if not any(path.name in {"tokenizer.json", "tokenizer.model", "vocab.json"} for path in tokenizer_files):
        raise FileNotFoundError("Не найдены основные файлы локального токенизатора.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. DYN-4B-1 не будет запускаться на CPU.")

    try:
        free_vram, total_vram = torch.cuda.mem_get_info(0)
        gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        raise RuntimeError(f"Не удалось получить состояние CUDA GPU: {exc}") from exc

    weight_bytes = sum(path.stat().st_size for path in weights)
    # Reserve additional room for CUDA context, activations and the small trainable bridge.
    required_vram = int(weight_bytes * 1.25 + 1.25 * (1024**3))
    available_ram = _available_ram_bytes()
    required_ram = 2 * (1024**3)

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("У токенизатора нет ни pad_token_id, ни eos_token_id.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = generate_dataset(train_size=2, dev_size=2, held_out_size=2)
    suffix_a, suffix_b, token_a, token_b = _choice_suffixes(
        tokenizer, dataset["held_out"][0]["query"]
    )

    profile = {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "hidden_size": hidden_size,
        "num_hidden_layers": layer_count,
        "vocab_size": vocab_size,
        "config_sha256": _sha256(config_path),
        "tokenizer_files": [
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in tokenizer_files
        ],
        "weight_files": [
            {"name": path.name, "size_bytes": path.stat().st_size}
            for path in weights
        ],
        "weight_bytes_total": weight_bytes,
        "dtype_requested": "float16",
        "tokenizer_choice_suffixes": [suffix_a, suffix_b],
        "choice_token_ids": [token_a, token_b],
    }
    can_run = free_vram >= required_vram and (
        available_ram is not None and available_ram >= required_ram
    )
    result = {
        "status": "ready" if can_run else "insufficient_resources",
        "can_run": can_run,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu_name,
        "free_vram_bytes": int(free_vram),
        "total_vram_bytes": int(total_vram),
        "estimated_required_vram_bytes": required_vram,
        "available_ram_bytes": available_ram,
        "required_ram_bytes": required_ram,
        "model_path": str(model_path),
        "model_profile": profile,
        "weights_loaded": False,
        "qwen_weights_changed": False,
    }
    (output / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _encode_features(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    *,
    batch_size: int = 4,
) -> dict[str, np.ndarray]:
    import torch

    base_model = get_qwen3_transformer_body(model)
    unique_texts = list(dict.fromkeys(texts))
    features: dict[str, np.ndarray] = {}
    base_model.eval()

    with torch.inference_mode():
        for offset in range(0, len(unique_texts), batch_size):
            batch_texts = unique_texts[offset : offset + batch_size]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            attention_mask = inputs["attention_mask"].to(device)
            input_ids = inputs["input_ids"].to(device)
            output = base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
            lengths = attention_mask.sum(dim=1) - 1
            rows = torch.arange(len(batch_texts), device=device)
            vectors = output.last_hidden_state[rows, lengths]
            values = vectors.detach().to(device="cpu", dtype=torch.float16).numpy()
            for text_value, vector in zip(batch_texts, values, strict=True):
                features[text_value] = vector
            emit(
                "Закодированы языковые observations и queries.",
                phase="encoding",
                progress=min(offset + len(batch_texts), len(unique_texts)),
                total=len(unique_texts),
            )
            del output, input_ids, attention_mask, inputs, vectors, values
            torch.cuda.empty_cache()
    return features


def _array_split(rows: list[dict[str, Any]], features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    events = np.stack(
        [[features[event] for event in row["history"]] for row in rows]
    ).astype(np.float16, copy=False)
    queries = np.stack([features[row["query"]] for row in rows]).astype(
        np.float16, copy=False
    )
    return {
        "events": events,
        "queries": queries,
        "labels": np.asarray([row["target_choice"] for row in rows], dtype=np.int64),
        "kinds": np.asarray(
            [1 if row["target_kind"] == "updated" else 0 for row in rows],
            dtype=np.int64,
        ),
        "old_choices": np.asarray(
            [-1 if row["old_value_choice"] is None else row["old_value_choice"] for row in rows],
            dtype=np.int64,
        ),
    }


class LanguageMemoryBridge(torch.nn.Module):
    def __init__(self, hidden_size: int, model_dim: int = 48) -> None:
        super().__init__()
        self.query_projection = torch.nn.Linear(hidden_size, model_dim)
        self.context_adapter = torch.nn.Sequential(
            torch.nn.LayerNorm(model_dim),
            torch.nn.Linear(model_dim, BRIDGE_HIDDEN_DIM),
            torch.nn.GELU(),
            torch.nn.Linear(BRIDGE_HIDDEN_DIM, hidden_size),
        )
        self.scale = torch.nn.Parameter(torch.tensor(0.01, dtype=torch.float32))


def _build_state(
    core: TemporalMemoryCore,
    events: torch.Tensor,
    event_count: int,
) -> TemporalMemoryState:
    state = core.initialize_state(batch_size=events.shape[0], device=events.device)
    for index in range(event_count):
        state = core.advance_observation(state, events[:, index, :])
    return state


def _shuffled_state(state: TemporalMemoryState) -> TemporalMemoryState:
    indices = torch.arange(state.active.shape[0], device=state.active.device).roll(1)
    return TemporalMemoryState(
        active=state.active.index_select(0, indices),
        short_term=state.short_term.index_select(0, indices),
        long_term=state.long_term.index_select(0, indices),
        elapsed=state.elapsed.index_select(0, indices),
        signature=state.signature,
    )


def _random_state(
    state: TemporalMemoryState,
    generator: torch.Generator,
) -> TemporalMemoryState:
    def random_like(value: torch.Tensor) -> torch.Tensor:
        return torch.randn(
            value.shape,
            generator=generator,
            device=value.device,
            dtype=value.dtype,
        )

    return TemporalMemoryState(
        active=random_like(state.active),
        short_term=random_like(state.short_term),
        long_term=random_like(state.long_term),
        elapsed=state.elapsed.clone(),
        signature=state.signature,
    )


def _selected_logits(
    query: torch.Tensor,
    state: TemporalMemoryState,
    bridge: LanguageMemoryBridge,
    core: TemporalMemoryCore,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor | None,
    choice_ids: torch.Tensor,
) -> torch.Tensor:
    query_vector = bridge.query_projection(query.float())
    context = core.read_context(state, query=query_vector)
    residual = bridge.context_adapter(context)
    conditioned = query.float() + torch.tanh(bridge.scale) * residual
    bias = None if head_bias is None else head_bias.index_select(0, choice_ids)
    return torch.nn.functional.linear(
        conditioned.to(dtype=head_weight.dtype),
        head_weight.index_select(0, choice_ids),
        bias,
    ).float()


def _base_logits(
    query: torch.Tensor,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor | None,
    choice_ids: torch.Tensor,
) -> torch.Tensor:
    bias = None if head_bias is None else head_bias.index_select(0, choice_ids)
    return torch.nn.functional.linear(
        query.to(dtype=head_weight.dtype),
        head_weight.index_select(0, choice_ids),
        bias,
    ).float()


def _metric_pack(
    predictions: np.ndarray,
    labels: np.ndarray,
    kinds: np.ndarray,
    old_choices: np.ndarray,
) -> dict[str, float | int]:
    correct = predictions == labels
    updated = kinds == 1
    unchanged = ~updated
    updated_count = int(updated.sum())
    unchanged_count = int(unchanged.sum())
    old_mask = updated & (old_choices >= 0)
    return {
        "count": int(len(labels)),
        "overall_accuracy": float(correct.mean()),
        "updated_key_accuracy": float(correct[updated].mean()) if updated_count else 0.0,
        "unchanged_key_accuracy": float(correct[unchanged].mean()) if unchanged_count else 0.0,
        "old_value_rate": (
            float((predictions[old_mask] == old_choices[old_mask]).mean())
            if old_mask.any() else 0.0
        ),
    }


def evaluate_split(
    arrays: dict[str, np.ndarray],
    core: TemporalMemoryCore,
    bridge: LanguageMemoryBridge,
    head_weight: torch.Tensor,
    head_bias: torch.Tensor | None,
    choice_ids: torch.Tensor,
    *,
    batch_size: int = 16,
    seed: int = 5017,
) -> dict[str, dict[str, float | int]]:
    device = head_weight.device
    metrics: dict[str, list[np.ndarray]] = {
        name: [] for name in (
            "correct", "no_core", "frozen", "reset", "shuffled_state",
            "random_state", "shuffled_history", "stale_pre_update",
        )
    }
    label_parts: list[np.ndarray] = []
    kind_parts: list[np.ndarray] = []
    old_parts: list[np.ndarray] = []
    generator = torch.Generator(device=device).manual_seed(seed)

    core.eval()
    bridge.eval()
    with torch.inference_mode():
        for offset in range(0, len(arrays["labels"]), batch_size):
            stop = min(offset + batch_size, len(arrays["labels"]))
            events = torch.as_tensor(
                arrays["events"][offset:stop], device=device, dtype=torch.float32
            )
            query = torch.as_tensor(
                arrays["queries"][offset:stop], device=device, dtype=torch.float32
            )
            correct_state = _build_state(core, events, 3)
            frozen_state = _build_state(core, events, 1)
            stale_state = _build_state(core, events, 2)
            reset_state = core.initialize_state(batch_size=len(query), device=device)
            random_state = _random_state(correct_state, generator)
            history_state = _build_state(core, events.roll(1, dims=0), 3)
            states = {
                "correct": correct_state,
                "frozen": frozen_state,
                "reset": reset_state,
                "shuffled_state": _shuffled_state(correct_state),
                "random_state": random_state,
                "shuffled_history": history_state,
                "stale_pre_update": stale_state,
            }
            for name, state in states.items():
                logits = _selected_logits(
                    query, state, bridge, core, head_weight, head_bias, choice_ids
                )
                metrics[name].append(logits.argmax(dim=-1).cpu().numpy())
            metrics["no_core"].append(
                _base_logits(query, head_weight, head_bias, choice_ids)
                .argmax(dim=-1).cpu().numpy()
            )
            label_parts.append(arrays["labels"][offset:stop])
            kind_parts.append(arrays["kinds"][offset:stop])
            old_parts.append(arrays["old_choices"][offset:stop])

    labels = np.concatenate(label_parts)
    kinds = np.concatenate(kind_parts)
    old_choices = np.concatenate(old_parts)
    return {
        name: _metric_pack(np.concatenate(predictions), labels, kinds, old_choices)
        for name, predictions in metrics.items()
    }


def _write_report(path: Path, preflight: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = [
        "# DYN-4B-1 — language bridge pilot",
        "",
        f"- Status: {summary['status']}",
        f"- Model: {preflight['model_profile']['architectures']}",
        f"- GPU: {preflight['gpu']}",
        f"- Training: {training_label(summary)}",
        f"- Dataset SHA-256: `{summary['dataset_sha256']}`",
        "",
        "The Qwen checkpoint was frozen. Only the new Temporal Memory Core and bridge adapters were trained.",
        "The query prompt did not contain the history messages; history was passed to the Core as separate language observations.",
        "Core context is added as a residual to the final normalized hidden vector before lm_head; this pilot tests next-token choice, not transformer attention-layer modulation or free-form generation.",
        "",
        "## Held-out evaluation",
        "",
        "| Mode | Overall | Updated-key | Unchanged-key | Old-value rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, metrics in summary["held_out"].items():
        lines.append(
            f"| {name} | {metrics['overall_accuracy'] * 100:.2f}% | "
            f"{metrics['updated_key_accuracy'] * 100:.2f}% | "
            f"{metrics['unchanged_key_accuracy'] * 100:.2f}% | "
            f"{metrics['old_value_rate'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            f"Checkpoint round-trip exact: **{summary['checkpoint_round_trip_exact']}**",
            "",
            "## Interpretation boundary",
            "",
            "This is a constrained synthetic Russian forced-choice retrieval pilot, not a general dialogue or consciousness test.",
            "A positive pilot does not close DYN-4B; multi-seed confirmation and additional Russian scenario families remain necessary.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(model_path: Path, output: Path, seed: int = 17) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output.mkdir(parents=True, exist_ok=True)
    preflight = preflight_model(model_path, output)
    if not preflight["can_run"]:
        raise RuntimeError(
            "Preflight остановил запуск: недостаточно свободной системной памяти или VRAM. "
            "Весы Qwen не загружались."
        )

    model_profile = preflight["model_profile"]
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    emit("Загружаю выбранную Qwen3 как frozen language probe.", phase="model_loading")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        low_cpu_mem_usage=True,
        dtype=torch.float16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    base_model = get_qwen3_transformer_body(model)
    output_head = model.get_output_embeddings()
    if output_head is None or not hasattr(output_head, "weight"):
        raise RuntimeError("У модели не найден совместимый output embedding / lm_head.")
    device = output_head.weight.device
    if device.type != "cuda":
        raise RuntimeError("Output head Qwen не размещён на CUDA; безопасный DYN-4B run отменён.")

    dataset = generate_dataset()
    first_query = dataset["held_out"][0]["query"]
    suffix_a, suffix_b, token_a, token_b = _choice_suffixes(tokenizer, first_query)
    for split_name in ("train", "dev", "held_out"):
        for row in dataset[split_name]:
            if _choice_suffixes(tokenizer, row["query"])[2:] != (token_a, token_b):
                raise RuntimeError("Tokenizer candidate-token IDs changed across query prompts.")

    probe = tokenizer(first_query, return_tensors="pt")
    probe_inputs = {
        key: value.to(device)
        for key, value in probe.items()
        if key in {"input_ids", "attention_mask"}
    }
    with torch.inference_mode():
        full_logits = model(**probe_inputs, use_cache=False).logits[:, -1, :]
        base_output = base_model(**probe_inputs, use_cache=False, return_dict=True)
        manual_logits = output_head(base_output.last_hidden_state[:, -1, :])
    if not torch.allclose(full_logits, manual_logits, rtol=2e-3, atol=2e-3):
        raise RuntimeError(
            "Не удалось подтвердить точный base-model → final hidden → lm_head path; "
            "DYN-4B injection не будет выполнять архитектурно случайный hook."
        )
    del probe, probe_inputs, full_logits, base_output, manual_logits
    torch.cuda.empty_cache()

    all_texts: list[str] = []
    for split_name in ("train", "dev", "held_out"):
        for row in dataset[split_name]:
            all_texts.extend(row["history"])
            all_texts.append(row["query"])
    scenario_bytes = json.dumps(dataset, ensure_ascii=False, sort_keys=True).encode("utf-8")
    dataset_sha = hashlib.sha256(scenario_bytes).hexdigest()
    (output / "dataset_manifest.json").write_bytes(scenario_bytes)

    emit("Извлекаю frozen hidden representations для языковых событий и запросов.", phase="encoding")
    features = _encode_features(model, tokenizer, all_texts, device)
    arrays = {
        split_name: _array_split(dataset[split_name], features)
        for split_name in ("train", "dev", "held_out")
    }
    np.savez_compressed(
        output / "language_features.npz",
        **{
            f"{split_name}_{name}": value
            for split_name, split_arrays in arrays.items()
            for name, value in split_arrays.items()
        },
    )
    del features

    hidden_size = int(model_profile["hidden_size"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    core_config = {
        "input_dim": hidden_size,
        "drive_dim": 1,
        **CORE_CONFIG,
    }
    core = TemporalMemoryCore(**core_config).to(device=device, dtype=torch.float32)
    bridge = LanguageMemoryBridge(hidden_size, model_dim=CORE_CONFIG["model_dim"]).to(
        device=device, dtype=torch.float32
    )
    head_weight = output_head.weight.detach()
    head_bias = output_head.bias.detach() if output_head.bias is not None else None
    choice_ids = torch.tensor([token_a, token_b], device=device, dtype=torch.long)
    generator = torch.Generator(device=device).manual_seed(seed + 500)
    optimizer = torch.optim.AdamW(
        list(core.parameters()) + list(bridge.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    train_events = torch.as_tensor(
        arrays["train"]["events"], device=device, dtype=torch.float32
    )
    train_queries = torch.as_tensor(
        arrays["train"]["queries"], device=device, dtype=torch.float32
    )
    train_labels = torch.as_tensor(
        arrays["train"]["labels"], device=device, dtype=torch.long
    )

    emit(
        "Обучаю только Temporal Memory Core и небольшой language bridge; Qwen остаётся frozen.",
        phase="training",
    )
    started = time.perf_counter()
    history: list[dict[str, float]] = []
    core.train()
    bridge.train()
    for step in range(1, TRAIN_STEPS + 1):
        indices = torch.randint(
            len(train_labels), (BATCH_SIZE,), generator=generator, device=device
        )
        events = train_events.index_select(0, indices)
        queries = train_queries.index_select(0, indices)
        labels = train_labels.index_select(0, indices)
        state = _build_state(core, events, 3)
        logits = _selected_logits(
            queries, state, bridge, core, head_weight, head_bias, choice_ids
        )
        loss = torch.nn.functional.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(core.parameters()) + list(bridge.parameters()), 1.0
        )
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == TRAIN_STEPS:
            history.append(
                {
                    "step": float(step),
                    "loss": float(loss.detach().item()),
                    "train_batch_accuracy": float(
                        (logits.detach().argmax(dim=-1) == labels).float().mean().item()
                    ),
                }
            )
            emit(
                f"Обучение bridge: шаг {step}/{TRAIN_STEPS}.",
                phase="training",
                progress=step,
                total=TRAIN_STEPS,
            )
    elapsed = time.perf_counter() - started

    dev_metrics = evaluate_split(
        arrays["dev"], core, bridge, head_weight, head_bias, choice_ids, seed=seed + 1000
    )
    held_out_metrics = evaluate_split(
        arrays["held_out"], core, bridge, head_weight, head_bias, choice_ids, seed=seed + 2000
    )

    checkpoint_path = output / f"dyn4b_seed{seed}.pt"
    checkpoint = {
        "format_version": FORMAT_VERSION,
        "core_config": core_config,
        "bridge_config": {
            "hidden_size": hidden_size,
            "model_dim": CORE_CONFIG["model_dim"],
            "adapter_hidden_dim": BRIDGE_HIDDEN_DIM,
        },
        "core_state_dict": core.state_dict(),
        "bridge_state_dict": bridge.state_dict(),
        "model_profile": model_profile,
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": dataset_sha,
        "training": {
            "seed": seed,
            "steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": 1e-3,
            "optimizer": "AdamW",
        },
    }
    torch.save(checkpoint, checkpoint_path)

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    restored_core = TemporalMemoryCore(**payload["core_config"]).to(device=device, dtype=torch.float32)
    restored_bridge = LanguageMemoryBridge(
        hidden_size,
        model_dim=CORE_CONFIG["model_dim"],
    ).to(device=device, dtype=torch.float32)
    restored_core.load_state_dict(payload["core_state_dict"], strict=True)
    restored_bridge.load_state_dict(payload["bridge_state_dict"], strict=True)
    restored_core.eval()
    restored_bridge.eval()
    replay_metrics = evaluate_split(
        arrays["held_out"],
        restored_core,
        restored_bridge,
        head_weight,
        head_bias,
        choice_ids,
        seed=seed + 2000,
    )
    round_trip_exact = replay_metrics == held_out_metrics

    summary = {
        "experiment": "DYN-4B-1 frozen-language bidirectional bridge pilot",
        "status": "completed_for_review",
        "seed": seed,
        "training": {
            "seed": seed,
            "steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": 1e-3,
            "elapsed_seconds": round(elapsed, 3),
            "train_count": len(arrays["train"]["labels"]),
            "dev_count": len(arrays["dev"]["labels"]),
            "held_out_count": len(arrays["held_out"]["labels"]),
            "history": history,
        },
        "dataset_version": DATASET_VERSION,
        "dataset_sha256": dataset_sha,
        "model_profile": model_profile,
        "qwen_weights_changed": False,
        "qwen_loaded_from_local_only": True,
        "choice_suffixes": [suffix_a, suffix_b],
        "choice_token_ids": [token_a, token_b],
        "dev": dev_metrics,
        "held_out": held_out_metrics,
        "checkpoint_path": checkpoint_path.name,
        "checkpoint_round_trip_exact": round_trip_exact,
        "gate_status": "OPEN — pilot only; multi-seed confirmation required",
        "limitations": [
            "Synthetic Russian forced-choice retrieval task; not open-ended dialogue.",
            "Only one training seed; this pilot cannot close DYN-4B.",
            "The query omits history, which is provided to Core as separate language observations.",
            "Qwen remains frozen; only the new Core and bridge adapters are trained.",
            "The known DYN-3 distractor limitation remains unresolved.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_report(output / "validation_report.md", preflight, summary)
    emit(
        "DYN-4B-1 pilot завершён. Gate остаётся открытым до научной оценки и multi-seed confirmation.",
        phase="completed",
        progress=1,
        total=1,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="DYN-4B-1 frozen-language bridge pilot")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    try:
        if args.preflight_only:
            result = preflight_model(args.model, args.output)
            emit(
                "Preflight завершён: " + ("ресурсов достаточно." if result["can_run"] else "ресурсов недостаточно."),
                phase="preflight",
            )
            return 0 if result["can_run"] else 3
        run_experiment(args.model, args.output, seed=args.seed)
        return 0
    except Exception as exc:
        emit(
            f"Ошибка DYN-4B-1: {type(exc).__name__}: {exc}",
            phase="error",
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
