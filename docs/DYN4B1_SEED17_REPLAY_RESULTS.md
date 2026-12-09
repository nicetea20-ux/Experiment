# DYN-4B-1 — seed 17 successful rerun and review

**Date:** 9 December 2026  
**Status:** completed technically; DYN-4B causal gate remains OPEN  
**Source archive:** user-provided `782.zip`  
**Archive SHA-256:** `11b6310492a76189a7931a60b63801f229fbec72a57ae61dcfbd232bb60fdbcd`  
**Run ID:** `20261209T202618539782Z`  
**Run status:** `completed`; `exit_code=0`

## Purpose and scope

This is the seed-17 DYN-4B-1 pilot: a narrow test of bidirectional integration between the frozen local Qwen3-1.7B-Base language model and a trainable Temporal Memory Core + bridge adapters. It is not a general dialogue test, not a production model evaluation and not a test of subjective experience.

The synthetic Russian task stores two associations, then applies a correction to one association. The query omits the prior history; language observations are streamed separately into the Core. The test asks whether the Core-conditioned language path can retrieve the corrected association while preserving the unchanged association.

## Verified execution

| Item | Recorded value |
|---|---|
| Model | local Qwen3-1.7B-Base |
| Architecture | Qwen3ForCausalLM |
| Dtype | FP16 |
| Hidden size / layers | 2048 / 28 |
| Qwen weights changed | false |
| Trainable components | Temporal Memory Core + bridge adapters only |
| Seed / steps / batch | 17 / 300 / 16 |
| Learning rate | 0.001 |
| Train / dev / held-out | 128 / 32 / 64 |
| Dataset | dyn4b_conflicting_memory_ru_v2 |
| Dataset SHA-256 | `f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8` |
| Checkpoint round-trip | exact match |

Execution window (UTC): `20:26:18.540779`–`20:26:43.813213` on 9 December 2026. Training time recorded in summary: 5.464 seconds.

The preflight recorded Python 3.11.18, PyTorch 2.11.0+cu128, Transformers 5.24.1, CUDA 12.8, NVIDIA RTX 4060, 7.45 GB free VRAM and an estimated 5.64 GB VRAM requirement.

## Held-out results

| Mode | Overall | Updated key | Unchanged key | Old-value rate |
|---|---:|---:|---:|---:|
| correct state | 56.25% | 50.00% | 62.50% | 50.00% |
| no-Core | 51.56% | 56.25% | 46.88% | 43.75% |
| frozen | 56.25% | 53.12% | 59.38% | 46.88% |
| reset | 46.88% | 43.75% | 50.00% | 56.25% |
| shuffled state | 42.19% | 40.62% | 43.75% | 59.38% |
| random state | 46.88% | 40.62% | 53.12% | 59.38% |
| shuffled history | 42.19% | 40.62% | 43.75% | 59.38% |
| stale pre-update | 56.25% | 50.00% | 62.50% | 50.00% |

## Interpretation

- Correct state improves overall accuracy over no-Core by only 4.69 percentage points (+3 answers out of 64).
- On the target updated key, correct state is worse than no-Core: 50.00% vs 56.25%.
- Correct state and stale pre-update have identical aggregate metrics across all four reported measures. The test therefore does not show reliable causal use of the final correction event.
- On dev, correct state scores 50.00%; reset and random state each score 65.63%.
- Exact checkpoint round-trip demonstrates serialization/evaluation reproducibility, not task effectiveness.
- The task is a synthetic forced-choice retrieval benchmark. It does not show open-ended Russian dialogue, free multi-token generation, modulation of internal attention layers, autonomous goal formation or consciousness.

## Comparison with the first seed-17 run

The recovered first run had ID `20261209T200424857653Z` and was marked failed because the report finalizer looked for `summary.training.seed` although the summary stored the seed at its top level. Training, evaluation and checkpoint writing had completed.

The successful rerun in `782.zip` has the same seed, training configuration and dataset. These files match byte-for-byte between the recovered first run and `782.zip`:

| Artifact | SHA-256 |
|---|---|
| `dyn4b_seed17.pt` | `a8deba59eaefe0dfbf599a27ca41b2d0bdfcf5a52ab0502c8da8a04dea1f38d2` |
| `language_features.npz` | `9696db36e6dbce3f046e35a846e7aee98bfbe77b8e45235a77a5c4760c3efe4a` |
| `dataset_manifest.json` | `f3bd6dab391364d6948e2d4c85e313e6141f0a7aade48f6a11e0d329ca1337b8` |

Thus `782.zip` is a successfully completed, deterministic rerun of the same pilot, not an independent seed or an improvement in the metrics.

## Decision and next step

**DYN-4B gate remains OPEN. Do not start multi-seed confirmation.**

First redesign and isolate:
1. the bridge objective, so the final correction event has a measurable effect;
2. the memory readout, so the updated association is selectively retrieved without damaging unchanged associations;
3. intervention controls, so correct state can be distinguished causally from stale, shuffled, reset and random states.

Then repeat a bounded pilot against the fixed held-out set. Multi-seed confirmation is permitted only after the pilot demonstrates a meaningful paired gain over no-Core and relevant controls.

Do not start NC1 model selection, download a new model, port the adapter to Qwen3-4B Q4 Ruadapt, build a new production runtime or change AI Girlfriend Next v0.2.1 / SQLite schema v2 as part of this work.

## Provenance

- User archive: `782.zip`
- Reported run ID: `20261209T202618539782Z`
- Dataset version/hash and checkpoint/features hashes are recorded above.
- Source protocol: [DYN4B_LANGUAGE_BRIDGE_PROTOCOL.md](DYN4B_LANGUAGE_BRIDGE_PROTOCOL.md)
