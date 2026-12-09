# DYN-4A — no-input dynamics and state-intervention pilot

**Date:** 9 December 2026  
**Status:** partial exploratory pilot; DYN-4A gate remains open.  
**Purpose:** test whether the same held-out episode produces a different retrieval result when its recurrent state is retained, frozen, replaced by another episode's state, or randomized.

## 1. Scope and interpretation boundary

This is a narrow causal-intervention pilot on the existing DYN-3 conflicting-update task. Each held-out episode contains two key/value associations and one later contradictory update. No new observation is supplied during retrieval; the synthetic harness supplies a goal signal through internal transitions.

The pilot does **not** test autonomous goal formation, language integration, semantic understanding or subjective experience. It does not by itself establish useful internal cognition. It asks a smaller question: does the saved episode-specific state affect subsequent retrieval, and does the correct internal drive contribute beyond controls?

## 2. Implementation

The existing runner `worker/train_temporal_memory_conflicts.py` gained two evaluation-only controls:

- `shuffled_state`: after processing the episode's observations, replace all recurrent state tensors with the state from another episode in the same batch, then apply the current episode's correct goal drive. This preserves a state produced by the same Core but breaks its correspondence to the current episode.
- `random_state`: replace active, STM and LTM tensors with random normal tensors, preserve elapsed time, then apply the current episode's correct goal drive. This is an intentionally out-of-distribution perturbation and is weaker evidence than the shuffled-state control.

Existing controls remain: `internal`, `frozen`, `no_drive`, `shuffled_goal`, `reset` and `stale_old_value`.

The random-state intervention uses a separate deterministic RNG stream so adding these controls does not change the episode or shuffled-goal RNG sequence for the existing controls.

## 3. Execution protocol

- Training seed: **17**.
- Training steps: **900**.
- Batch size: **16**.
- Vocabulary: 4 symbols; 2 unique key/value bindings.
- One contradictory update per episode.
- Training delay: randomly sampled from 1 to 4 internal transitions.
- Evaluation delays: 1 and 4.
- Evaluation: 16 batches × 16 episodes = **256 held-out episodes per delay**.
- Device: CPU.
- Runtime: Python **3.13.5**, PyTorch **2.10.0+cpu**.
- Training wall time: **16.597 seconds** in this execution environment.

Batch size 16 was selected because a batch-64 run exceeded the 180-second execution limit in this CPU container. This changes the optimization regime from the earlier batch-64 DYN-3 experiment and is therefore a pilot, not a strict reproduction of the earlier trained checkpoint.

## 4. Results

Percentages are calculated on the same held-out episodes for all modes. Updated-key accuracy measures episodes where the goal points to the key changed by the contradictory event. Unchanged-key accuracy measures episodes where the goal points to the other key.

### Delay 1

| Mode | Overall accuracy | Updated-key accuracy | Unchanged-key accuracy | Updated key: old-value rate |
|---|---:|---:|---:|---:|
| internal | 41.80% | 64.89% | 17.60% | 15.27% |
| frozen | 35.16% | 33.59% | 36.80% | 37.40% |
| no_drive | 44.14% | 68.70% | 18.40% | 16.03% |
| shuffled_goal | 42.19% | 66.41% | 16.80% | 16.79% |
| reset | 24.61% | 23.66% | 25.60% | 29.01% |
| shuffled_state | 28.52% | 22.90% | 34.40% | 23.66% |
| random_state | 20.70% | 20.61% | 20.80% | 24.43% |
| stale_old_value | 48.83% | 0.00% | 100.00% | 100.00% |

### Delay 4

| Mode | Overall accuracy | Updated-key accuracy | Unchanged-key accuracy | Updated key: old-value rate |
|---|---:|---:|---:|---:|
| internal | 46.88% | 85.83% | 8.53% | 6.30% |
| frozen | 37.11% | 39.37% | 34.88% | 34.65% |
| no_drive | 46.09% | 81.89% | 10.85% | 9.45% |
| shuffled_goal | 45.70% | 82.68% | 9.30% | 8.66% |
| reset | 25.00% | 27.56% | 22.48% | 29.13% |
| shuffled_state | 24.61% | 19.69% | 29.46% | 25.98% |
| random_state | 27.73% | 31.50% | 24.03% | 23.62% |
| stale_old_value | 50.39% | 0.00% | 100.00% | 100.00% |

## 5. Interpretation

1. **Episode-specific state matters.** Replacing it with another episode's state sharply reduces retrieval, especially for the updated key. The result is consistent with the readout depending on the correspondence between stored state and the current episode.
2. **The correct internal goal is not yet isolated as the cause of the improvement.** The `no_drive` and `shuffled_goal` controls are similar to, and sometimes slightly better than, `internal`. This pilot does not show a reliable advantage from the correctly aligned internal goal signal.
3. **Unchanged associations are not retained reliably.** The model strongly favours the updated key/value path and performs poorly when retrieval should return the unchanged value. At delay 4, unchanged-key accuracy in internal mode is only 8.53%.
4. **The stale-old-value baseline is a useful sanity check.** It reaches approximately 50% overall by being perfect on unchanged-key episodes and deliberately wrong on updated-key episodes. The trained model's overall accuracy is below that baseline in this pilot.
5. **Random-state is an out-of-distribution control.** Its degradation is consistent with state sensitivity, but should not be treated as standalone causal proof. The shuffled-state comparison is the stronger control.
6. Only one training seed was evaluated. Batch size 16 differs from the earlier batch-64 protocol, and there is no multi-seed confirmation.

## 6. Checkpoint reproducibility

The checkpoint generated by the training run was reloaded through the CLI evaluation-only path (`--checkpoint`). The resulting evaluation JSON was exactly equal to the evaluation produced immediately after training, including both new state-intervention modes.

The checkpoint was kept local and was not committed to Git.

## 7. Tests and source provenance

After adding the two state-intervention modes and fixing direct-file execution for the Workbench worker launcher, the four targeted DYN test modules passed:

**24 passed in 6.45 seconds** on Python 3.13.5 / PyTorch 2.10.0+cpu.

The new direct-launch test executes the worker by file path from a working directory outside the repository root and verifies that the checkpoint CLI flags are available. The locally tested source files matched the following Git blob hashes:

- `worker/train_temporal_memory_conflicts.py` — `b33354eab037594a11d4895af67a2801485a8153`;
- `tests/test_temporal_memory_conflicts.py` — `6ff6cd4abf3e5b7cad4d43009f5990d5ca3ddc33`;
- `worker/temporal_memory_core.py` — `8b0019a897dcb096b780f7f227b11c127876085e`.

Research CI does not install PyTorch, so its four DYN modules are skipped there. The targeted local run above is the executed PyTorch-dependent test result. The supported Workbench runtime (Python 3.11 / PyTorch 2.11.0) has not yet been tested in this execution environment.

## 8. Resource-limited attempts that produced no result

These attempts were stopped by the execution limit and must not be interpreted as model failures:

- 900 steps, batch 64, one seed: exceeded 180 seconds.
- 1,800 steps, batch 32, one seed: exceeded 180 seconds.
- DYN-3 distractor pilot with 6 relevant + 1 distractor: 3,600-step run exceeded 180 seconds; 600-step smoke exceeded 120 seconds.

No metrics were produced for these attempts. Further parameter sweeps are not justified in this environment.

## 9. Target-workstation CUDA replay — seed 17

**Date:** 9 December 2026  
**Status:** one successful target-workstation CUDA replication; multi-seed confirmation pending.

The user ran the fixed 900-step protocol on the Workbench managed runtime:

- Windows 10; Python **3.11.18**; PyTorch **2.11.0+cu128**.
- CUDA **12.8**; NVIDIA GeForce RTX 4060, **8187 MiB** reported VRAM.
- Training seed **17**, 900 steps, batch size **64**, 4 symbols, 2 bindings, maximum delay 4.
- Evaluation: 16 batches × 64 episodes = **1,024 held-out episodes per delay**.
- Training time: **27.414 seconds**.
- No language model was loaded.

### Results

| Delay | Mode | Updated-key accuracy | Unchanged-key accuracy | Updated key: old-value rate |
|---|---|---:|---:|---:|
| 1 | internal | **100.00%** | **100.00%** | **0.00%** |
| 1 | no_drive | 43.06% | 48.27% | 5.16% |
| 1 | shuffled_goal | 45.44% | 51.54% | 8.93% |
| 1 | shuffled_state | 26.79% | 25.38% | 25.00% |
| 1 | stale_old_value | 0.00% | 100.00% | 100.00% |
| 4 | internal | **100.00%** | **100.00%** | **0.00%** |
| 4 | no_drive | 39.77% | 50.99% | 6.95% |
| 4 | shuffled_goal | 35.33% | 50.00% | 10.62% |
| 4 | shuffled_state | 23.17% | 22.92% | 26.83% |
| 4 | stale_old_value | 0.00% | 100.00% | 100.00% |

The trained checkpoint was reloaded in evaluation-only mode. The evaluation metrics matched the training-time metrics exactly (**Checkpoint round-trip: EXACT MATCH**).

This is strong positive evidence for seed 17 on the supported target runtime. It is not multi-seed evidence and does not by itself close DYN-4A.

## 10. Decision and next step

**DYN-4A gate: still open.** The original CPU pilot remains a documented failed/partial pilot at batch size 16; the target-workstation CUDA run materially improves the result for seed 17 at batch size 64. The remaining confirmation is to repeat the identical fixed protocol with seeds **29** and **43** and inspect whether the advantage is stable across all three seeds.

Do not change architecture, batch size, learning rate, training steps, vocabulary or evaluation protocol during this confirmation. Keep Qwen unloaded. Preserve every checkpoint and JSON result locally; do not commit binary checkpoints.

The follow-up is being integrated into Experiment Workbench as a built-in DYN-4A run: automatic CUDA preflight, sequential seed runs, checkpoint reload checks, and one consolidated JSON/Markdown report. Once delivered in the rolling Windows package, it replaces the manual PowerShell procedure for this repeated validation.


## 11. Target CUDA multi-seed confirmation — 9 December 2026

Исторический CPU pilot выше остаётся отрицательным/частичным результатом для reduced batch 16 и не переписывается. Последующая supported-runtime проверка на RTX 4060 выполнена тем же DYN-4A protocol на seed 17, 29 и 43. Она дала воспроизводимый causal advantage correct internal drive на обеих связях и обеих задержках; три checkpoint round-trip оказались exact.

Полные метрики, контрольные режимы, аномалия frozen на seed 43 и границы интерпретации зафиксированы отдельно: [DYN4A_CUDA_MULTI_SEED_RESULTS.md](DYN4A_CUDA_MULTI_SEED_RESULTS.md).

**Решение:** scoped DYN-4A gate пройден для synthetic conflicting-update retrieval task. Общий DYN-3 gate остаётся открытым из-за distractor robustness и других ограничений. Следующий активный этап — DYN-4B; DYN-4A не доказывает двустороннюю языковую интеграцию или автономное формирование целей.
