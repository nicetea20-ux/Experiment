"""CPU-first contradictory-update and selective-forgetting experiments for DYN-3.

Each episode stores unique key/value bindings, then presents one later event that
revises the value of one existing key. After the update, a goal signal is supplied
only through internal transitions. This is a synthetic mechanism test, not a
language or consciousness benchmark.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in {None, ""}:
    # The Workbench launches workers by file path; add the bundle/repo root so
    # package imports work both for "python -m worker..." and direct execution.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from worker.temporal_memory_core import TemporalMemoryCore, TemporalMemoryState


EVALUATION_MODES = (
    "internal", "frozen", "no_drive", "shuffled_goal", "reset",
    "stale_old_value", "shuffled_state", "random_state",
)


def make_episode_batch(
    batch_size: int,
    num_symbols: int,
    num_pairs: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[list[Tensor], Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return observations, goal, final targets, old values, updated-goal mask and updated keys."""
    if batch_size <= 0 or num_symbols <= 2:
        raise ValueError("batch_size must be positive and num_symbols must exceed two")
    if num_pairs < 2 or num_pairs >= num_symbols:
        raise ValueError("num_pairs must be at least two and less than num_symbols")

    key_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    keys = key_scores.argsort(dim=1)[:, :num_pairs]
    value_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    initial_values = value_scores.argsort(dim=1)[:, :num_pairs]

    initial_order = torch.rand(
        batch_size, num_pairs, generator=generator, device=device
    ).argsort(dim=1)
    keys = keys.gather(1, initial_order)
    initial_values = initial_values.gather(1, initial_order)

    update_slot = torch.randint(num_pairs, (batch_size,), generator=generator, device=device)
    batch_index = torch.arange(batch_size, device=device)
    updated_keys = keys[batch_index, update_slot]

    available_mask = torch.ones(batch_size, num_symbols, dtype=torch.bool, device=device)
    available_mask.scatter_(1, initial_values, False)
    available_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    available_scores = available_scores.masked_fill(~available_mask, 2.0)
    new_values = available_scores.argmin(dim=1)

    goal_slot = torch.randint(num_pairs, (batch_size,), generator=generator, device=device)
    goal_keys = keys[batch_index, goal_slot]
    old_goal_values = initial_values[batch_index, goal_slot]
    updated_goal_mask = goal_keys == updated_keys
    targets = torch.where(updated_goal_mask, new_values, old_goal_values)
    goal_drive = F.one_hot(goal_keys, num_classes=num_symbols).float()

    observations: list[Tensor] = []
    for slot in range(num_pairs):
        key_code = F.one_hot(keys[:, slot], num_classes=num_symbols).float()
        value_code = F.one_hot(initial_values[:, slot], num_classes=num_symbols).float()
        event_flag = torch.zeros(batch_size, 1, device=device)
        observations.append(torch.cat((key_code, value_code, event_flag), dim=-1))

    update_key_code = F.one_hot(updated_keys, num_classes=num_symbols).float()
    update_value_code = F.one_hot(new_values, num_classes=num_symbols).float()
    update_flag = torch.zeros(batch_size, 1, device=device)
    observations.append(torch.cat((update_key_code, update_value_code, update_flag), dim=-1))

    return observations, goal_drive, targets, old_goal_values, updated_goal_mask, updated_keys


def run_episode(
    core: TemporalMemoryCore,
    readout: nn.Module,
    observations: list[Tensor],
    goal_drive: Tensor,
    *,
    delay_steps: int,
    mode: str,
    generator: torch.Generator,
    state_generator: torch.Generator | None = None,
) -> Tensor:
    state = core.initialize_state(batch_size=goal_drive.shape[0])
    for observation in observations:
        state = core.advance_observation(state, observation)

    if mode == "internal":
        drive = goal_drive
    elif mode == "no_drive":
        drive = torch.zeros_like(goal_drive)
    elif mode == "shuffled_goal":
        indices = torch.randperm(
            goal_drive.shape[0], generator=generator, device=goal_drive.device
        )
        drive = goal_drive.index_select(0, indices)
    elif mode in {"frozen", "reset"}:
        drive = None
    elif mode in {"shuffled_state", "random_state"}:
        drive = goal_drive
    else:
        raise ValueError(f"Unsupported evaluation mode: {mode}")

    if mode == "reset":
        state = core.initialize_state(batch_size=goal_drive.shape[0])
    elif mode == "shuffled_state":
        if goal_drive.shape[0] < 2:
            raise ValueError("shuffled_state requires a batch size of at least two")
        indices = torch.arange(goal_drive.shape[0], device=goal_drive.device).roll(1)
        state = TemporalMemoryState(
            active=state.active.index_select(0, indices),
            short_term=state.short_term.index_select(0, indices),
            long_term=state.long_term.index_select(0, indices),
            elapsed=state.elapsed.index_select(0, indices),
            signature=state.signature,
        )
    elif mode == "random_state":
        random_source = generator if state_generator is None else state_generator

        def random_tensor_like(value: Tensor) -> Tensor:
            return torch.randn(
                value.shape,
                generator=random_source,
                device=value.device,
                dtype=value.dtype,
            )

        state = TemporalMemoryState(
            active=random_tensor_like(state.active),
            short_term=random_tensor_like(state.short_term),
            long_term=random_tensor_like(state.long_term),
            elapsed=state.elapsed.clone(),
            signature=state.signature,
        )

    if drive is not None:
        for _ in range(delay_steps):
            state = core.advance_internal(state, internal_drive=drive, delta_t=1.0)

    return readout(core.read_context(state))


def evaluate(
    core: TemporalMemoryCore,
    readout: nn.Module,
    *,
    num_batches: int,
    batch_size: int,
    num_symbols: int,
    num_pairs: int,
    delay_steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    generator = torch.Generator(device=device).manual_seed(seed)
    state_generator = torch.Generator(device=device).manual_seed(seed + 50_000)
    counts = {
        mode: {
            "overall_correct": 0,
            "updated_correct": 0,
            "updated_old_value": 0,
            "updated_total": 0,
            "unchanged_correct": 0,
            "unchanged_total": 0,
        }
        for mode in EVALUATION_MODES
    }
    core.eval()
    readout.eval()

    with torch.inference_mode():
        for _ in range(num_batches):
            observations, goal, targets, old_values, updated_mask, _ = make_episode_batch(
                batch_size, num_symbols, num_pairs, generator=generator, device=device
            )
            for mode in EVALUATION_MODES:
                if mode == "stale_old_value":
                    # Deliberately stale baseline: always return the value that
                    # was associated with the goal key before the contradictory event.
                    predictions = old_values
                else:
                    logits = run_episode(
                        core, readout, observations, goal,
                        delay_steps=delay_steps,
                        mode=mode,
                        generator=generator,
                        state_generator=state_generator,
                    )
                    predictions = logits.argmax(dim=-1)
                item = counts[mode]
                item["overall_correct"] += int((predictions == targets).sum().item())
                if updated_mask.any():
                    item["updated_correct"] += int(
                        ((predictions == targets) & updated_mask).sum().item()
                    )
                    item["updated_old_value"] += int(
                        ((predictions == old_values) & updated_mask).sum().item()
                    )
                    item["updated_total"] += int(updated_mask.sum().item())
                unchanged_mask = ~updated_mask
                if unchanged_mask.any():
                    item["unchanged_correct"] += int(
                        ((predictions == targets) & unchanged_mask).sum().item()
                    )
                    item["unchanged_total"] += int(unchanged_mask.sum().item())

    total = num_batches * batch_size
    result: dict[str, dict[str, float]] = {}
    for mode, item in counts.items():
        updated_total = max(1, item["updated_total"])
        unchanged_total = max(1, item["unchanged_total"])
        result[mode] = {
            "overall_accuracy": item["overall_correct"] / total,
            "updated_key_accuracy": item["updated_correct"] / updated_total,
            "updated_key_old_value_rate": item["updated_old_value"] / updated_total,
            "unchanged_key_accuracy": item["unchanged_correct"] / unchanged_total,
        }
    return result



CHECKPOINT_FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    core: TemporalMemoryCore,
    readout: nn.Module,
    *,
    architecture: dict[str, Any],
    training: dict[str, Any],
) -> str:
    """Save trained weights and their reconstruction metadata as a portable bundle.

    Optimizer state and training history are intentionally omitted: this checkpoint
    is for repeatable inference/evaluation, not for resuming optimizer momentum.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": dict(architecture),
        "training": dict(training),
        "core_signature": core.initialize_state(batch_size=1).signature,
        "core_state_dict": {
            name: value.detach().to(device="cpu", copy=True)
            for name, value in core.state_dict().items()
        },
        "readout_state_dict": {
            name: value.detach().to(device="cpu", copy=True)
            for name, value in readout.state_dict().items()
        },
    }
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return str(destination)


def load_checkpoint(
    path: str | Path,
    *,
    device_name: str = "cpu",
) -> tuple[TemporalMemoryCore, nn.Module, dict[str, Any]]:
    """Load a checkpoint without executing arbitrary pickle objects."""
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(device_name)
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint root must be a mapping")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported conflict-runner checkpoint format_version")

    architecture = payload.get("architecture")
    training = payload.get("training")
    if not isinstance(architecture, dict) or not isinstance(training, dict):
        raise ValueError("Checkpoint is missing architecture or training metadata")

    expected_architecture_keys = {
        "num_symbols", "input_dim", "drive_dim", "model_dim", "stm_slots",
        "ltm_slots", "num_heads", "memory_layers", "dropout", "min_time_constant",
    }
    if set(architecture) != expected_architecture_keys:
        raise ValueError("Checkpoint architecture metadata is incomplete or unknown")
    integer_fields = (
        "num_symbols", "input_dim", "drive_dim", "model_dim", "stm_slots",
        "ltm_slots", "num_heads", "memory_layers",
    )
    if any(
        not isinstance(architecture[name], int) or architecture[name] <= 0
        for name in integer_fields
    ):
        raise ValueError("Checkpoint architecture contains invalid dimensions")
    if architecture["input_dim"] != architecture["num_symbols"] * 2 + 1:
        raise ValueError("Checkpoint input_dim does not match num_symbols")
    if architecture["drive_dim"] != architecture["num_symbols"]:
        raise ValueError("Checkpoint drive_dim does not match num_symbols")

    required_training_fields = {
        "seed", "steps", "batch_size", "num_pairs", "max_delay_steps",
        "learning_rate", "evaluation_batches", "optimizer", "weight_decay",
    }
    if not required_training_fields.issubset(training):
        raise ValueError("Checkpoint training metadata is incomplete")
    for name in ("steps", "batch_size", "num_pairs", "max_delay_steps", "evaluation_batches"):
        if not isinstance(training[name], int) or training[name] <= 0:
            raise ValueError(f"Checkpoint training field {name} is invalid")
    if training["num_pairs"] >= architecture["num_symbols"]:
        raise ValueError("Checkpoint num_pairs is incompatible with num_symbols")

    core_config = {
        name: architecture[name]
        for name in (
            "input_dim", "drive_dim", "model_dim", "stm_slots", "ltm_slots",
            "num_heads", "memory_layers", "dropout", "min_time_constant",
        )
    }
    core = TemporalMemoryCore(**core_config).to(device)
    if payload.get("core_signature") != core.initialize_state(batch_size=1).signature:
        raise ValueError("Checkpoint core signature does not match its architecture")
    readout = nn.Linear(architecture["model_dim"], architecture["num_symbols"]).to(device)

    try:
        core.load_state_dict(payload["core_state_dict"], strict=True)
        readout.load_state_dict(payload["readout_state_dict"], strict=True)
    except (KeyError, RuntimeError, TypeError) as error:
        raise ValueError("Checkpoint weights do not match the declared architecture") from error

    core.eval()
    readout.eval()
    metadata = {
        "format_version": payload["format_version"],
        "architecture": architecture,
        "training": training,
        "core_signature": payload["core_signature"],
    }
    return core, readout, metadata


def evaluate_checkpoint(
    path: str | Path,
    *,
    num_batches: int | None = None,
    batch_size: int | None = None,
    device_name: str = "cpu",
) -> dict[str, Any]:
    """Run the saved model in evaluation-only mode; no optimizer or training loop."""
    core, readout, metadata = load_checkpoint(path, device_name=device_name)
    architecture = metadata["architecture"]
    training = metadata["training"]
    evaluation_batch_count = (
        training["evaluation_batches"] if num_batches is None else num_batches
    )
    evaluation_batch_size = training["batch_size"] if batch_size is None else batch_size
    if evaluation_batch_count <= 0 or evaluation_batch_size <= 0:
        raise ValueError("num_batches and batch_size must be positive")

    device = torch.device(device_name)
    delays = sorted({1, training["max_delay_steps"]})
    evaluation = {
        f"delay_{delay}": evaluate(
            core,
            readout,
            num_batches=evaluation_batch_count,
            batch_size=evaluation_batch_size,
            num_symbols=architecture["num_symbols"],
            num_pairs=training["num_pairs"],
            delay_steps=delay,
            seed=training["seed"] + 100 + delay,
            device=device,
        )
        for delay in delays
    }
    return {
        "experiment": "DYN-3 contradictory update and selective forgetting",
        "mode": "evaluation_only",
        "checkpoint_path": str(Path(path)),
        "seed": training["seed"],
        "device": str(device),
        "batch_size": evaluation_batch_size,
        "evaluation_batches": evaluation_batch_count,
        "evaluation": evaluation,
    }


def train(
    *,
    steps: int = 1200,
    batch_size: int = 64,
    num_symbols: int = 4,
    num_pairs: int = 2,
    max_delay_steps: int = 4,
    seed: int = 1234,
    device_name: str = "cpu",
    learning_rate: float = 1e-3,
    evaluation_batches: int = 16,
    checkpoint_output: str | Path | None = None,
) -> dict[str, Any]:
    if steps <= 0 or batch_size <= 0 or evaluation_batches <= 0:
        raise ValueError("steps, batch_size and evaluation_batches must be positive")
    if max_delay_steps <= 0 or learning_rate <= 0:
        raise ValueError("max_delay_steps and learning_rate must be positive")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    device = torch.device(device_name)
    random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed + 1)

    architecture = {
        "num_symbols": num_symbols,
        "input_dim": num_symbols * 2 + 1,
        "drive_dim": num_symbols,
        "model_dim": 48,
        "stm_slots": 6,
        "ltm_slots": 12,
        "num_heads": 4,
        "memory_layers": 1,
        "dropout": 0.0,
        "min_time_constant": 1e-3,
    }
    core = TemporalMemoryCore(
        input_dim=architecture["input_dim"],
        drive_dim=architecture["drive_dim"],
        model_dim=architecture["model_dim"],
        stm_slots=architecture["stm_slots"],
        ltm_slots=architecture["ltm_slots"],
        num_heads=architecture["num_heads"],
        memory_layers=architecture["memory_layers"],
        dropout=architecture["dropout"],
        min_time_constant=architecture["min_time_constant"],
    ).to(device)
    readout = nn.Linear(core.model_dim, num_symbols).to(device)
    parameters = list(core.parameters()) + list(readout.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)

    started = time.perf_counter()
    history: list[dict[str, float]] = []
    core.train()
    readout.train()

    for step in range(1, steps + 1):
        observations, goal, targets, _, _, _ = make_episode_batch(
            batch_size, num_symbols, num_pairs, generator=generator, device=device
        )
        delay_steps = int(
            torch.randint(
                1, max_delay_steps + 1, (1,), generator=generator, device=device
            ).item()
        )
        state = core.initialize_state(batch_size=batch_size)
        for observation in observations:
            state = core.advance_observation(state, observation)
        for _ in range(delay_steps):
            state = core.advance_internal(state, internal_drive=goal, delta_t=1.0)

        logits = readout(core.read_context(state))
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

        interval = max(1, steps // 10)
        if step == 1 or step % interval == 0:
            accuracy = float((logits.argmax(dim=-1) == targets).float().mean().item())
            history.append({"step": float(step), "loss": float(loss.item()), "accuracy": accuracy})

    elapsed = time.perf_counter() - started
    evaluation = {
        f"delay_{delay}": evaluate(
            core,
            readout,
            num_batches=evaluation_batches,
            batch_size=batch_size,
            num_symbols=num_symbols,
            num_pairs=num_pairs,
            delay_steps=delay,
            seed=seed + 100 + delay,
            device=device,
        )
        for delay in (1, max_delay_steps)
    }
    result = {
        "experiment": "DYN-3 contradictory update and selective forgetting",
        "seed": seed,
        "device": str(device),
        "steps": steps,
        "batch_size": batch_size,
        "num_symbols": num_symbols,
        "num_pairs": num_pairs,
        "max_delay_steps": max_delay_steps,
        "elapsed_seconds": round(elapsed, 3),
        "history": history,
        "evaluation": evaluation,
        "limitations": [
            "Synthetic associative update task only; not a language or consciousness test.",
            "The goal is supplied by the harness and is not autonomously generated.",
            "A successful result would not by itself establish general cognitive function.",
        ],
    }
    if checkpoint_output is not None:
        checkpoint_training = {
            "seed": seed,
            "steps": steps,
            "batch_size": batch_size,
            "num_pairs": num_pairs,
            "max_delay_steps": max_delay_steps,
            "learning_rate": learning_rate,
            "evaluation_batches": evaluation_batches,
            "optimizer": "AdamW",
            "weight_decay": 1e-4,
        }
        result["checkpoint_path"] = save_checkpoint(
            checkpoint_output,
            core,
            readout,
            architecture=architecture,
            training=checkpoint_training,
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-symbols", type=int, default=4)
    parser.add_argument("--num-pairs", type=int, default=2)
    parser.add_argument("--max-delay-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--evaluation-batches", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--checkpoint-output", type=str, default=None)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Evaluate a saved checkpoint without running training.",
    )
    args = parser.parse_args()

    if args.checkpoint and args.checkpoint_output:
        parser.error("--checkpoint and --checkpoint-output cannot be used together")

    if args.checkpoint:
        result = evaluate_checkpoint(
            args.checkpoint,
            num_batches=args.evaluation_batches,
            batch_size=args.batch_size,
            device_name=args.device,
        )
    else:
        result = train(
            steps=args.steps,
            batch_size=64 if args.batch_size is None else args.batch_size,
            num_symbols=args.num_symbols,
            num_pairs=args.num_pairs,
            max_delay_steps=args.max_delay_steps,
            seed=args.seed,
            device_name=args.device,
            learning_rate=args.learning_rate,
            evaluation_batches=(
                16 if args.evaluation_batches is None else args.evaluation_batches
            ),
            checkpoint_output=args.checkpoint_output,
        )
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        from pathlib import Path
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
