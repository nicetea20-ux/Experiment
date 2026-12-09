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
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from worker.temporal_memory_core import TemporalMemoryCore


EVALUATION_MODES = ("internal", "frozen", "no_drive", "shuffled_goal", "reset", "stale_old_value")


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
    old_updated_values = initial_values[batch_index, update_slot]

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
    else:
        raise ValueError(f"Unsupported evaluation mode: {mode}")

    if mode == "reset":
        state = core.initialize_state(batch_size=goal_drive.shape[0])
    elif drive is not None:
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
                        delay_steps=delay_steps, mode=mode, generator=generator,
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

    core = TemporalMemoryCore(
        input_dim=num_symbols * 2 + 1,
        drive_dim=num_symbols,
        model_dim=48,
        stm_slots=6,
        ltm_slots=12,
        num_heads=4,
        memory_layers=1,
        dropout=0.0,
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
    return {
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-symbols", type=int, default=4)
    parser.add_argument("--num-pairs", type=int, default=2)
    parser.add_argument("--max-delay-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--evaluation-batches", type=int, default=16)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    result = train(
        steps=args.steps,
        batch_size=args.batch_size,
        num_symbols=args.num_symbols,
        num_pairs=args.num_pairs,
        max_delay_steps=args.max_delay_steps,
        seed=args.seed,
        device_name=args.device,
        learning_rate=args.learning_rate,
        evaluation_batches=args.evaluation_batches,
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
