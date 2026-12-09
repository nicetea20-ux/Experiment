# DYN-3 — component ablation results (inference-time interventions)

**Date:** 9 December 2026  
**Status:** exploratory component-dependence check completed; overall DYN-3 gate remains open.  
**Purpose:** determine whether the already trained conflicting-update solution depends on persistent STM, persistent LTM, cross-compartment memory exchange and the explicit time-dependent transition.

## Summary

The trained full Core was evaluated normally and under four inference-time interventions. The same trained weights, evaluation episodes and random seeds were used for each paired comparison.

At delay 8, the baseline reached 98.46% updated-key accuracy and 92.47% unchanged-key accuracy. Removing persistent STM or LTM reduced both metrics to approximately chance-level performance. Preventing cross-compartment information exchange also caused a large drop. Replacing the explicit continuous-time transition with an identity operation reduced performance but did not eliminate it; the shared memory updater still received the internal-drive token and continued updating the memory state.

This is evidence that the tested solution functionally depends on persistent STM/LTM and communication between memory compartments. It does not show that the model could not relearn the task under a separately trained ablated architecture.

## Experimental design

The source task, training configuration and checkpoints are from the delay-8 conflicting-update run:

- 2 initial key/value associations, 4 symbols;
- one later contradictory update to one key;
- the goal is supplied by the synthetic harness and passed through internal transitions;
- 900 training steps per seed, batch size 64;
- training delay randomly sampled from 1 to 8 internal transitions;
- seeds 17, 29 and 43;
- evaluation delays 1 and 8;
- 16 batches × 64 episodes = 1,024 episodes per seed and delay;
- CPU only.

For every seed, a single trained Core was cloned into each ablation arm. No weights were retrained or modified. Each arm saw the same held-out episodes and the same shuffled-goal permutations. Metrics were aggregated over all evaluation episodes rather than averaging per-batch percentages.

### Interventions

| Arm | Inference-time intervention | What remains active |
|---|---|---|
| Baseline | No change | Full Core |
| No STM persistence | After every observation/internal transition, the returned STM state is zeroed | Active state, LTM and shared update block remain active; current event may still affect Active/LTM before STM is cleared |
| No LTM persistence | After every transition, the returned LTM state is zeroed | Active state, STM and shared update block remain active |
| No cross-compartment exchange | The same memory block weights process Active, LTM and STM groups independently; self-attention cannot cross group boundaries | Each group still updates internally; parameter weights are shared |
| No explicit time transition | The continuous transition function is replaced with identity | Observation/internal tokens still pass through the shared memory updater; this does not remove all recurrent state updates |

The existing evaluation controls were retained in each arm: frozen, zero-drive, shuffled-goal, reset and stale-old-value. They are reported in the full baseline results; the main ablation table below focuses on the correctly supplied internal goal.

## Results

Percentages are simple means across the three seeds. Old-value rate is calculated only on episodes where the target is the changed key.

### Delay 1

| Arm | Updated-key accuracy | Old-value rate | Unchanged-key accuracy |
|---|---:|---:|---:|
| Baseline | **95.84%** | **1.92%** | **87.61%** |
| No STM persistence | 36.58% | 30.26% | 36.98% |
| No LTM persistence | 68.15% | 15.18% | 45.62% |
| No cross-compartment exchange | 79.07% | 10.54% | 55.90% |
| No explicit time transition | 69.26% | 11.27% | 54.78% |

### Delay 8

| Arm | Updated-key accuracy | Old-value rate | Unchanged-key accuracy |
|---|---:|---:|---:|
| Baseline | **98.46%** | **1.47%** | **92.47%** |
| No STM persistence | 31.89% | 27.23% | 27.99% |
| No LTM persistence | 31.58% | 21.09% | 25.07% |
| No cross-compartment exchange | 37.61% | 21.25% | 31.43% |
| No explicit time transition | 79.44% | 11.99% | 64.92% |

### Delay-8 ranges between seeds

| Arm | Updated-key accuracy range | Unchanged-key accuracy range |
|---|---:|---:|
| Baseline | 95.76–100.00% | 77.62–100.00% |
| No STM persistence | 27.58–38.41% | 26.48–30.69% |
| No LTM persistence | 21.77–46.14% | 23.01–28.62% |
| No cross-compartment exchange | 23.51–51.98% | 23.76–38.35% |
| No explicit time transition | 59.92–90.61% | 54.06–75.56% |

## Interpretation

1. **STM persistence contributes materially.** Removing it collapses both updated and unchanged retrieval at delay 8. This does not mean STM alone stores all information: the shared updater can still transform the current observation into Active/LTM before STM is cleared.
2. **LTM persistence contributes materially at longer delays.** Removing LTM is especially damaging at delay 8, where unchanged-key accuracy falls to 25.07%.
3. **Cross-compartment exchange matters.** When Active, STM and LTM cannot attend to one another, delay-8 accuracy falls sharply. This supports retaining an integrated update path rather than treating the three state groups as isolated buffers.
4. **The explicit continuous-time transition helps, but is not the only update mechanism.** Its removal causes a substantial drop at both delays, yet the task remains partly solvable because the shared memory updater still processes internal-drive tokens and changes memory state.
5. Seed sensitivity remains. The intervention effects are large and directionally consistent, but only three seeds and one small synthetic task family have been tested.

## Critical limitations

- These are post-training causal interventions. The Core was trained with all components enabled; ablated arms were not separately retrained. Results measure dependence of the learned solution, not the best achievable performance of an architecture designed without that component.
- The task has only two keys and four symbols, with no distractor associations. The known distractor failure remains unresolved.
- The goal is supplied by the harness. Autonomous goal formation is not tested.
- Correct retrieval is measured; physical erasure of old representations from all memory slots is not tested.
- The experiment does not test Prediction Error, differentiated LTM write cadence, bidirectional LLM integration, production resource suitability or subjective experience.
- The complete repository checkout replay and managed Python 3.11 / PyTorch 2.11 compatibility checks remain pending.

## Reproducibility

Source files from Experiment main were byte-identical to the files used for the runs:

- worker/train_temporal_memory_conflicts.py — b4e1c316360b4ba18fca8f5432bd622570021044;
- tests/test_temporal_memory_conflicts.py — b08f7902fd74e8bb5b883476fcaf74a090cf35f7;
- worker/temporal_memory_core.py — 8b0019a897dcb096b780f7f227b11c127876085e.

Environment:
- Python 3.13.5;
- PyTorch 2.10.0+cpu;
- pytest 9.0.2;
- CPU only, one PyTorch thread;
- unit tests: 3 passed.

The full checkout was not available in the execution environment; only the three byte-verified source files were used.

## Decision and next step

**Exploratory component-dependence gate:** passed for this task family. The result supports keeping STM, LTM and cross-compartment exchange in the prototype. The explicit time transition also contributes, but the memory updater provides a second recurrent update path.

**Overall DYN-3 gate:** remains open due to distractor robustness, the inference-only nature of this ablation, full checkout replay and managed Python compatibility.

Next:
1. Preserve these results as a first causal-dependence pass; do not describe them as architecture-wide proof.
2. If the distinction is needed, run separately trained ablated architectures for a fair capacity/performance comparison.
3. Complete full checkout replay and managed Python compatibility.
4. Then return to the distractor failure with a targeted hypothesis.

Do not mix Prediction Error or multi-timescale LTM write scheduling into this ablation series.


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.


## Targeted DYN regression suite — 9 December 2026

A focused source/test tree was reconstructed from files fetched from Experiment main. Git blob hashes were computed locally and matched all eight GitHub blobs:

- worker/temporal_memory_core.py — 8b0019a897dcb096b780f7f227b11c127876085e;
- worker/train_temporal_memory.py — fa764ff9a8fbad6f061aca2718bd628603b8e94d;
- worker/train_temporal_memory_distractors.py — 5fe26a0e7964ab88d885bb6bcc519dbb63f5e702;
- worker/train_temporal_memory_conflicts.py — b4e1c316360b4ba18fca8f5432bd622570021044;
- tests/test_temporal_memory_core.py — 47c990c8a29c41c18bad0d8c6287aafc23dddb73;
- tests/test_temporal_memory_training.py — 1b1fd41742e7e19e07127c6ec8aaaa9951e0cec6;
- tests/test_temporal_memory_distractors.py — bc9dabf4bef5a1e11ce97b73fec02174fca4bf45;
- tests/test_temporal_memory_conflicts.py — b08f7902fd74e8bb5b883476fcaf74a090cf35f7.

Command scope: the four DYN-specific test modules above. Result: **21 passed in 3.82 seconds** (pytest process exit code 0). A spreadsheet-runtime warmup warning was emitted during Python startup by the surrounding environment; it did not originate from Experiment files and did not fail pytest.

This is a byte-verified, targeted DYN source/test replay. It is **not** a full repository checkout or full Workbench test suite. UI/application modules, workflows, all scenarios and packaging were not reconstructed or tested. The supported Python 3.11 / PyTorch 2.11.0 environment remains unverified; see the compatibility caveat above.
