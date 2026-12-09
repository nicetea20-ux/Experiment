"""CPU-first synthetic training/evaluation for the DYN-3 temporal-memory core.

Task: bind random keys to random values, then retrieve the value selected by an
endogenous goal signal through internal updates without a new observation/token.
No user data or language model is used. This is an experiment harness, not a
production training tool or a test of consciousness.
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

from worker.temporal_memory_core import TemporalMemoryCore, TemporalMemoryState


def make_episode_batch(
    batch_size: int,
    num_symbols: int,
    pairs_per_episode: int,
    *,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[list[Tensor], Tensor, Tensor]:
    """Generate random key/value bindings and an endogenous goal-key signal."""
    if batch_size <= 0 or num_symbols <= 1:
        raise ValueError("batch_size must be positive and num_symbols must exceed one")
    if pairs_per_episode <= 0 or pairs_per_episode > num_symbols:
        raise ValueError("pairs_per_episode must be between one and num_symbols")
    random_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    keys = random_scores.argsort(dim=1)[:, :pairs_per_episode]
    value_scores = torch.rand(batch_size, num_symbols, generator=generator, device=device)
    values = value_scores.argsort(dim=1)[:, :pairs_per_episode]
    order = torch.rand(
        batch_size, pairs_per_episode, generator=generator, device=device
    ).argsort(dim=1)
    keys = keys.gather(1, order)
    values = values.gather(1, order)

    goal_slot = torch.randint(
        pairs_per_episode, (batch_size,), generator=generator, device=device
    )
    batch_index = torch.arange(batch_size, device=device)
    goal_keys = keys[batch_index, goal_slot]
    targets = values[batch_index, goal_slot]
    goal_drive = F.one_hot(goal_keys, num_classes=num_symbols).float()

    observations: list[Tensor] = []
    for slot in range(pairs_per_episode):
        key_code = F.one_hot(keys[:, slot], num_classes=num_symbols).float()
        value_code = F.one_hot(values[:, slot], num_classes=num_symbols).float()
        is_query = torch.zeros(batch_size, 1, device=device)
        observations.append(torch.cat((key_code, value_code, is_query), dim=-1))
    return observations, goal_drive, targets


def select_state(state: TemporalMemoryState, indices: Tensor) -> TemporalMemoryState:
    return TemporalMemoryState(
        active=state.active.index_select(0, indices),
        short_term=state.short_term.index_select(0, indices),
        long_term=state.long_term.index_select(0, indices),
        elapsed=state.elapsed.index_select(0, indices),
        signature=state.signature,
    )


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
        indices = torch.randperm(goal_drive.shape[0], generator=generator, device=goal_drive.device)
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

    # No external query/observation is supplied here. Retrieval depends on the
    # endogenous goal signal having been integrated during advance_internal.
    return readout(core.read_context(state))


def evaluate(
    core: TemporalMemoryCore,
    readout: nn.Module,
    *,
    num_batches: int,
    batch_size: int,
    num_symbols: int,
    pairs_per_episode: int,
    delay_steps: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    generator = torch.Generator(device=device).manual_seed(seed)
    modes = ("internal", "frozen", "no_drive", "shuffled_goal", "reset")
    correct = {mode: 0 for mode in modes}
    total = 0
    core.eval()
    readout.eval()
    with torch.inference_mode():
        for _ in range(num_batches):
            observations, goal_drive, targets = make_episode_batch(
                batch_size,
                num_symbols,
                pairs_per_episode,
                generator=generator,
                device=device,
            )
            for mode in modes:
                logits = run_episode(
                    core, readout, observations, goal_drive,
                    delay_steps=delay_steps, mode=mode, generator=generator,
                )
                correct[mode] += int((logits.argmax(dim=-1) == targets).sum().item())
            total += int(targets.numel())
    return {f"{mode}_accuracy": count / total for mode, count in correct.items()}


def train(
    *,
    steps: int = 600,
    batch_size: int = 64,
    num_symbols: int = 8,
    pairs_per_episode: int = 4,
    max_delay_steps: int = 4,
    seed: int = 1234,
    device_name: str = "cpu",
    learning_rate: float = 1e-3,
) -> dict[str, Any]:
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    if num_symbols <= 1 or pairs_per_episode <= 0 or pairs_per_episode > num_symbols:
        raise ValueError("invalid num_symbols/pairs_per_episode configuration")
    if max_delay_steps <= 0:
        raise ValueError("max_delay_steps must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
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
        observations, goal_drive, targets = make_episode_batch(
            batch_size,
            num_symbols,
            pairs_per_episode,
            generator=generator,
            device=device,
        )
        delay_steps = int(torch.randint(
            1, max_delay_steps + 1, (1,), generator=generator, device=device
        ).item())

        state = core.initialize_state(batch_size=batch_size)
        for observation in observations:
            state = core.advance_observation(state, observation)
        for _ in range(delay_steps):
            state = core.advance_internal(state, internal_drive=goal_drive, delta_t=1.0)
        logits = readout(core.read_context(state))
        loss = F.cross_entropy(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()

        if step == 1 or step % max(1, steps // 10) == 0:
            accuracy = float((logits.argmax(dim=-1) == targets).float().mean().item())
            history.append({"step": float(step), "loss": float(loss.item()), "accuracy": accuracy})

    duration = time.perf_counter() - started
    evaluations = {
        f"delay_{delay}": evaluate(
            core,
            readout,
            num_batches=16,
            batch_size=batch_size,
            num_symbols=num_symbols,
            pairs_per_episode=pairs_per_episode,
            delay_steps=delay,
            seed=seed + 100 + delay,
            device=device,
        )
        for delay in (1, max_delay_steps)
    }
    return {
        "experiment": "DYN-3 endogenous-goal associative recall",
        "seed": seed,
        "device": str(device),
        "steps": steps,
        "batch_size": batch_size,
        "num_symbols": num_symbols,
        "pairs_per_episode": pairs_per_episode,
        "max_delay_steps": max_delay_steps,
        "elapsed_seconds": round(duration, 3),
        "chance_accuracy": 1.0 / num_symbols,
        "training_history": history,
        "evaluation": evaluations,
        "limitations": [
            "Synthetic task only; not a language or consciousness test.",
            "The endogenous goal is a toy one-hot signal, not an implemented goal system.",
            "A successful score would not by itself establish useful autonomous cognition.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-symbols", type=int, default=8)
    parser.add_argument("--pairs-per-episode", type=int, default=4)
    parser.add_argument("--max-delay-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    result = train(
        steps=args.steps,
        batch_size=args.batch_size,
        num_symbols=args.num_symbols,
        pairs_per_episode=args.pairs_per_episode,
        max_delay_steps=args.max_delay_steps,
        seed=args.seed,
        device_name=args.device,
        learning_rate=args.learning_rate,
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
