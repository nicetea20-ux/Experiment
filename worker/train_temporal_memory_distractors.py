"""CPU-first distractor and recency experiments for the DYN-3 temporal-memory core.

Each episode contains target-eligible key/value bindings plus distractor bindings.
Every binding uses the same observation encoding; the goal signal selects only
among target-eligible keys. The script is synthetic and uses no user data or LLM.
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


PLACEMENTS = ("random", "distractors_first", "distractors_last")
EVALUATION_MODES = ("internal", "frozen", "no_drive", "shuffled_goal", "reset")


def make_episode_batch(
    batch_size: int,
    num_symbols: int,
    relevant_pairs: int,
    total_pairs: int,
    *,
    generator: torch.Generator,
    device: torch.device,
    placement: str = "random",
) -> tuple[list[Tensor], Tensor, Tensor, Tensor]:
    """Generate an episode and return observations, goal, target and eligible keys."""
    if batch_size <= 0 or num_symbols <= 1:
        raise ValueError("batch_size must be positive and num_symbols must exceed one")
    if total_pairs <= 0 or total_pairs > num_symbols:
        raise ValueError("total_pairs must be between one and num_symbols")
    if relevant_pairs <= 0 or relevant_pairs > total_pairs:
        raise ValueError("relevant_pairs must be between one and total_pairs")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")

    key_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    keys = key_scores.argsort(dim=1)[:, :total_pairs]
    value_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    values = value_scores.argsort(dim=1)[:, :total_pairs]

    eligible_keys = keys[:, :relevant_pairs].clone()
    goal_slot = torch.randint(
        relevant_pairs, (batch_size,), generator=generator, device=device
    )
    batch_index = torch.arange(batch_size, device=device)
    goal_keys = keys[batch_index, goal_slot]
    targets = values[batch_index, goal_slot]

    if placement == "random":
        order = torch.rand(
            batch_size, total_pairs, generator=generator, device=device
        ).argsort(dim=1)
    else:
        distractor_count = total_pairs - relevant_pairs
        relevant_order = torch.rand(
            batch_size, relevant_pairs, generator=generator, device=device
        ).argsort(dim=1)
        if distractor_count:
            distractor_order = torch.rand(
                batch_size, distractor_count, generator=generator, device=device
            ).argsort(dim=1) + relevant_pairs
        else:
            distractor_order = torch.empty(
                batch_size, 0, dtype=torch.long, device=device
            )

        if placement == "distractors_first":
            order = torch.cat((distractor_order, relevant_order), dim=1)
        else:
            order = torch.cat((relevant_order, distractor_order), dim=1)

    keys = keys.gather(1, order)
    values = values.gather(1, order)

    observations: list[Tensor] = []
    for slot in range(total_pairs):
        key_code = F.one_hot(keys[:, slot], num_classes=num_symbols).float()
        value_code = F.one_hot(values[:, slot], num_classes=num_symbols).float()
        # The final field stays zero for every binding: no distractor marker.
        event_flag = torch.zeros(batch_size, 1, device=device)
        observations.append(torch.cat((key_code, value_code, event_flag), dim=-1))

    goal_drive = F.one_hot(goal_keys, num_classes=num_symbols).float()
    return observations, goal_drive, targets, eligible_keys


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
    relevant_pairs: int,
    total_pairs: int,
    delay_steps: int,
    seed: int,
    device: torch.device,
    placement: str,
) -> dict[str, float]:
    generator = torch.Generator(device=device).manual_seed(seed)
    correct = {mode: 0 for mode in EVALUATION_MODES}
    total = 0
    core.eval()
    readout.eval()

    with torch.inference_mode():
        for _ in range(num_batches):
            observations, goal_drive, targets, _ = make_episode_batch(
                batch_size,
                num_symbols,
                relevant_pairs,
                total_pairs,
                generator=generator,
                device=device,
                placement=placement,
            )
            for mode in EVALUATION_MODES:
                logits = run_episode(
                    core,
                    readout,
                    observations,
                    goal_drive,
                    delay_steps=delay_steps,
                    mode=mode,
                    generator=generator,
                )
                correct[mode] += int(
                    (logits.argmax(dim=-1) == targets).sum().item()
                )
            total += int(targets.numel())

    return {f"{mode}_accuracy": count / total for mode, count in correct.items()}


def train(
    *,
    steps: int = 3600,
    batch_size: int = 64,
    num_symbols: int = 8,
    relevant_pairs: int = 6,
    total_pairs: int = 8,
    max_delay_steps: int = 4,
    seed: int = 1234,
    device_name: str = "cpu",
    learning_rate: float = 1e-3,
    stm_slots: int = 6,
    ltm_slots: int = 12,
    placement: str = "random",
    evaluation_batches: int = 16,
) -> dict[str, Any]:
    if steps <= 0 or batch_size <= 0 or evaluation_batches <= 0:
        raise ValueError("steps, batch_size and evaluation_batches must be positive")
    if max_delay_steps <= 0:
        raise ValueError("max_delay_steps must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}")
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
        stm_slots=stm_slots,
        ltm_slots=ltm_slots,
        num_heads=4,
        memory_layers=1,
        dropout=0.0,
    ).to(device)
    readout = nn.Linear(core.model_dim, num_symbols).to(device)
    parameters = list(core.parameters()) + list(readout.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=1e-4
    )

    started = time.perf_counter()
    history: list[dict[str, float]] = []
    core.train()
    readout.train()

    for step in range(1, steps + 1):
        observations, goal_drive, targets, _ = make_episode_batch(
            batch_size,
            num_symbols,
            relevant_pairs,
            total_pairs,
            generator=generator,
            device=device,
            placement=placement,
        )
        delay_steps = int(
            torch.randint(
                1,
                max_delay_steps + 1,
                (1,),
                generator=generator,
                device=device,
            ).item()
        )
        state = core.initialize_state(batch_size=batch_size)
        for observation in observations:
            state = core.advance_observation(state, observation)
        for _ in range(delay_steps):
            state = core.advance_internal(
                state, internal_drive=goal_drive, delta_t=1.0
            )

        logits = readout(core.read_context(state))
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

        interval = max(1, steps // 10)
        if step == 1 or step % interval == 0:
            accuracy = float(
                (logits.argmax(dim=-1) == targets).float().mean().item()
            )
            history.append(
                {"step": float(step), "loss": float(loss.item()), "accuracy": accuracy}
            )

    elapsed = time.perf_counter() - started
    evaluation = {
        f"delay_{delay}": evaluate(
            core,
            readout,
            num_batches=evaluation_batches,
            batch_size=batch_size,
            num_symbols=num_symbols,
            relevant_pairs=relevant_pairs,
            total_pairs=total_pairs,
            delay_steps=delay,
            seed=seed + 100 + delay,
            device=device,
            placement=placement,
        )
        for delay in (1, max_delay_steps)
    }

    return {
        "experiment": "DYN-3 distractor and recency retrieval",
        "seed": seed,
        "device": str(device),
        "steps": steps,
        "batch_size": batch_size,
        "num_symbols": num_symbols,
        "relevant_pairs": relevant_pairs,
        "total_pairs": total_pairs,
        "distractor_pairs": total_pairs - relevant_pairs,
        "placement": placement,
        "stm_slots": stm_slots,
        "ltm_slots": ltm_slots,
        "max_delay_steps": max_delay_steps,
        "elapsed_seconds": round(elapsed, 3),
        "uniform_reference_accuracy": 1.0 / num_symbols,
        "training_history": history,
        "evaluation": evaluation,
        "limitations": [
            "Synthetic associative task only; not a language or consciousness test.",
            "The goal is supplied by the harness and is not autonomously generated.",
            "A successful result would not by itself establish general cognitive function.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-symbols", type=int, default=8)
    parser.add_argument("--relevant-pairs", type=int, default=6)
    parser.add_argument("--total-pairs", type=int, default=8)
    parser.add_argument("--max-delay-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--stm-slots", type=int, default=6)
    parser.add_argument("--ltm-slots", type=int, default=12)
    parser.add_argument("--placement", choices=PLACEMENTS, default="random")
    parser.add_argument("--evaluation-batches", type=int, default=16)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    result = train(
        steps=args.steps,
        batch_size=args.batch_size,
        num_symbols=args.num_symbols,
        relevant_pairs=args.relevant_pairs,
        total_pairs=args.total_pairs,
        max_delay_steps=args.max_delay_steps,
        seed=args.seed,
        device_name=args.device,
        learning_rate=args.learning_rate,
        stm_slots=args.stm_slots,
        ltm_slots=args.ltm_slots,
        placement=args.placement,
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
