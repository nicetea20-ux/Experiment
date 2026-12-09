# DYN-4B-1 — seed 17 pilot results

**Run ID:** 20261209T200424857653Z  
**Dataset:** dyn4b_conflicting_memory_ru_v2  
**Dataset SHA-256:** f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8  
**Model:** local Qwen3-1.7B-Base, Qwen3ForCausalLM, hidden size 2048, FP16  
**Runtime:** Python 3.11.18, PyTorch 2.11.0+cu128, Transformers 5.24.1, CUDA 12.8, RTX 4060  
**Weights:** frozen; qwen_weights_changed=false  
**Training:** seed 17, 300 steps, batch 16, AdamW LR 0.001, 128 train / 32 dev / 64 held-out  
**Checkpoint round-trip:** exact

## Held-out evaluation

| Mode | Overall | Updated key | Unchanged key | Old-value rate |
|---|---:|---:|---:|---:|
| correct state | 56.25% | 50.00% | 62.50% | 50.00% |
| no-Core | 51.56% | 56.25% | 46.88% | 43.75% |
| frozen | 56.25% | 53.13% | 59.38% | 46.88% |
| reset | 46.88% | 43.75% | 50.00% | 56.25% |
| shuffled state | 42.19% | 40.63% | 43.75% | 59.38% |
| random state | 46.88% | 40.63% | 53.13% | 59.38% |
| shuffled history | 42.19% | 40.63% | 43.75% | 59.38% |
| stale pre-update | 56.25% | 50.00% | 62.50% | 50.00% |

## Interpretation

- Correct-state accuracy is 36/64; no-Core is 33/64: a gain of only 3 examples (+4.69 percentage points).
- Updated-key accuracy is 16/32 for correct state, below no-Core at 18/32. The changed association is not recovered better by the integrated path.
- Unchanged-key accuracy is 20/32 for correct state versus 15/32 for no-Core.
- Correct and stale-pre-update controls have identical aggregate metrics in all reported columns. This is not evidence that the final correction event is being used causally.
- On dev, correct state is 16/32 (50.00%), while reset and random state each reach 21/32 (65.63%).
- Training batch accuracy is unstable and ends at 7/16 (43.75%); the pilot is not showing a stable learned mapping.
- Checkpoint round-trip exact confirms serialization/replay consistency, not task validity.

**Decision:** DYN-4B gate remains OPEN. This pilot does not justify multi-seed confirmation. First revise the learning objective, memory readout and intervention controls, then preregister a new pilot before spending another GPU run.

## Technical finalization error

The worker encoded all observations, completed 300 optimizer steps, evaluated dev and held-out splits, wrote the checkpoint and wrote summary.json. It then failed while writing validation_report.md because the report formatter expected summary.training.seed, but the produced summary stored seed at summary.seed. The application therefore marked run.json as failed with exit code 2, even though metrics and checkpoint are present. This is a report-finalization bug, not a CUDA/model-loading/training failure. The code fix adds a backward-compatible formatter and puts seed into nested training metadata for future summaries.


## Rerun 782 — same seed, same experiment, no independent replication

**Run ID:** `20261209T202618539782Z`  
**Artifact:** `782.zip`  
**Artifact SHA-256:** `11b6310492a76189a7931a60b63801f229fbec72a57ae61dcfbd232bb60fdbcd`  
**Dataset SHA-256:** `f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8` (unchanged)  
**Checkpoint SHA-256:** `a8deba59eaefe0dfbf599a27ca41b2d0bdfcf5a52ab0502c8da8a04dea1f38d2`  
**Language features SHA-256:** `9696db36e6dbce3f046e35a846e7aee98bfbe77b8e45235a77a5c4760c3efe4a`  
**Exit code:** `0`; exact checkpoint evaluation round-trip.

This was a successful technical rerun/finalization of the same seed-17 pilot, not a new independent seed or replication. It retained the same dataset, configuration and weak causal metrics above. The rerun confirms the report-finalizer fix and reproducible artifact handling; it does **not** improve the scientific result, pass DYN-4B, or justify multi-seed confirmation.

## Consolidated decision — 10 December 2026

DYN-4B-1 is archived as a negative pilot for the specific Qwen3-1.7B-Base/HF final-hidden-to-`lm_head` residual route. The pilot did not show reliable causal use of the updated association. The initial run's report-finalizer failure and the successful same-seed rerun are separate technical events; neither changes the evaluation metrics.

No additional Qwen3-1.7B training or seeds are authorized by this protocol. The next step is a no-training feasibility check on an exact target model/runtime pair, followed by a model-adapter contract. See [DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md](DYN4B_MODEL_ADAPTER_NEUTRAL_REDESIGN.md).
