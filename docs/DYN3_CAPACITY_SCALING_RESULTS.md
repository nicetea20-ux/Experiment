# DYN-3 — capacity scaling pilot

**Date:** 9 December 2026  
**Status:** exploratory CPU pilot; DYN-3 gate remains open.  
**Architecture:** unchanged temporal-memory core v0.1, variant B.  
**Purpose:** determine whether the weak 4-binding result was mainly under-training and whether the same mechanism scales to 6 bindings.

## 1. Protocol

The task stores random, unique key/value bindings as external observations. After storage, no new observation or query token is provided. A one-hot key goal is supplied only through repeated internal updates; the readout must retrieve the corresponding value from the resulting shared state.

Common configuration:
- vocabulary: 8 keys and 8 values;
- model dimension 48, 4 attention heads, 1 shared memory-transformer layer;
- STM 6 slots, LTM 12 slots, dropout 0;
- batch 64, AdamW, learning rate 0.001, weight decay 0.0001;
- training delay randomly sampled from 1 to 4 internal steps;
- CPU, Python 3.13.5, PyTorch 2.10.0+cpu, 2 CPU threads.

Evaluation uses new random episodes and compares correct internal goal, frozen state, zero drive, shuffled goal and reset state. For 4 bindings, the no-goal system can choose one of four stored values, so its task-aware reference level is about 25%, not the vocabulary chance of 12.5%. For 6 bindings that reference is about 16.7%.

**Execution qualification:** this pilot was run in a separate CPU research session using an equation-level reproduction of the checked-in core and training procedure. It preserved the same parameter dimensions and initialization order, memory update, time-constant transition, episode generator, optimizer, loss and controls. Defensive state validation and checkpoint signature checks were not part of this inline reproduction. The checked-in files were not imported directly in that session. Treat these numbers as a focused research pilot that still requires replay with the repository harness before being promoted to a definitive reproducibility result.

## 2. Four bindings — longer training

All runs use 8 symbols, 4 unique bindings, 1,200 training steps and 512 held-out episodes per delay.

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1 | **57.23%** | 25.39% | 24.22% | 26.17% | 14.06% |
| 42 | 4 | **54.88%** | 26.37% | 25.20% | 26.37% | 13.67% |
| 1234 | 1 | **77.15%** | 22.46% | 21.88% | 23.83% | 10.74% |
| 1234 | 4 | **84.57%** | 21.48% | 26.76% | 23.05% | 11.72% |
| 2026 | 1 | **45.90%** | 27.34% | 25.98% | 24.22% | 10.94% |
| 2026 | 4 | **48.05%** | 24.41% | 25.59% | 23.83% | 13.87% |

The correct internal signal beats the strongest non-correct control in all six seed/delay evaluations. The absolute score varies substantially between seeds (45.9–84.6%), so this is evidence of a learned functional effect, not yet a stable performance level.

At 600 steps, the same 4-binding task was weak or inconsistent: seed 1234 reached 31.25% at delay 1 and 28.32% at delay 4; seed 42 reached 25.0% at both delays. The 1,200-step results indicate that the earlier weak 4-binding result was at least partly an under-training artifact.

## 3. Six bindings — scaling check

All runs use 8 symbols. The task-aware no-goal reference is about 16.7%.

| Seed | Steps | STM slots | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 900 | 6 | 1 | 16.21% | 14.84% | 15.23% | 16.60% | 11.72% |
| 1234 | 900 | 6 | 4 | 17.19% | 18.16% | 16.02% | 17.58% | 10.94% |
| 42 | 1,100 | 6 | 1 | 16.41% | 19.14% | 16.02% | 16.80% | 12.11% |
| 42 | 1,100 | 6 | 4 | 17.58% | 21.48% | 16.80% | 16.41% | 8.59% |

No reproducible advantage appears at six bindings. At delay 4, frozen state is better than correct internal drive in both shown runs.

### STM capacity probe

At six bindings, seed 1234 was also tested for 600 steps with STM increased from 6 to 12 slots while LTM remained at 12. Evaluation used 256 episodes per delay.

| Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|
| 1 | 18.75% | 18.75% | 16.80% | 17.97% | 14.06% |
| 4 | 12.50% | 16.41% | 11.72% | 13.28% | 12.50% |

Simply doubling STM did not fix the six-binding failure. This does not yet isolate the cause; LTM capacity, optimization and representation interference remain open hypotheses.

## 4. Updated interpretation

Supported:
- Four-binding retrieval is clearly improved by the correct internal signal at 1,200 steps across three seeds.
- Six-binding retrieval can be learned with the same core at 3,600 steps and beats frozen, zero-drive and shuffled-goal controls across three seeds.
- Training budget and initialization materially affect the result; seed 42 is consistently weaker than seeds 1234 and 2026.
- Increasing LTM from 12 to 24 does not reliably improve six-binding retrieval when initialization and training data are controlled.

Not supported:
- Robustness to two additional distractor bindings.
- Contradiction update and selective forgetting.
- Reliable retrieval over substantially longer no-input intervals.
- Autonomous generation of the goal signal.
- Semantic language integration, autonomous cognitive planning or consciousness.

The overall DYN-3 gate remains **open**.

## 5. Follow-up replay and training-budget study (9 December 2026)

### Execution provenance and qualification

The GitHub source files inspected for this replay were:

- `worker/temporal_memory_core.py` — blob `8b0019a897dcb096b780f7f227b11c127876085e`.
- `worker/train_temporal_memory.py` — blob `fa764ff9a8fbad6f061aca2718bd628603b8e94d`.

The isolated CPU workspace used a local source-faithful mirror of the fetched implementation: same model construction order and dimensions, episode generation, optimizer, loss, gradient clipping, observation/internal update sequence and evaluation controls. The 14 unit tests were run against that workspace and passed. Training was executed in Python 3.13.5 / PyTorch 2.10.0+cpu with two CPU threads.

**Important reproducibility limitation:** outbound GitHub access from the research Python container was unavailable, so the repository could not be cloned as a byte-identical checkout. The local mirror was reconstructed from the inspected GitHub source; it is not claimed to be a byte-for-byte checkout. Treat the results below as a source-faithful local replay. A strict execution against the exact repository files remains a separate reproducibility check. No GitHub Actions, user PC, GPU, GGUF or production runtime was used.

### 5.1 Four bindings at 1,200 steps

8 symbols, 4 unique bindings, batch 64, 1,200 optimizer steps, 1,024 held-out episodes per delay. Accuracy is percentage.

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | **76.27** | 22.75 | 21.19 | 24.71 | 10.64 |
| 1234 | 4 | **82.62** | 23.83 | 23.83 | 23.73 | 12.50 |
| 42 | 1 | **57.32** | 25.78 | 23.44 | 24.90 | 13.48 |
| 42 | 4 | **54.39** | 24.61 | 23.24 | 24.22 | 12.21 |
| 2026 | 1 | **43.85** | 25.20 | 26.17 | 23.73 | 11.82 |
| 2026 | 4 | **48.34** | 25.20 | 25.20 | 24.41 | 13.67 |

The correct internal goal beats the strongest non-correct control in all six evaluations. The seed spread remains substantial.

### 5.2 Six bindings: training budget matters

The goal is selected among six unique associations in an eight-symbol vocabulary. The task-aware no-goal reference is approximately 16.7%; reset is evaluated over the full vocabulary and is near 12.5%.

At 1,200 steps:

| Seed | Delay | Correct internal | Strongest control |
|---:|---:|---:|---:|
| 1234 | 1 | 19.82 | 20.02 |
| 1234 | 4 | 22.85 | 19.04 |
| 42 | 1 | 19.04 | 19.14 |
| 42 | 4 | 16.31 | 16.31 |

At 2,400 steps:

| Seed | Delay | Correct internal | Strongest control |
|---:|---:|---:|---:|
| 1234 | 1 | 32.03 | 16.70 |
| 1234 | 4 | 30.37 | 16.99 |
| 42 | 1 | 16.99 | 16.99 |
| 42 | 4 | 18.55 | 19.34 |
| 2026 | 1 | 46.19 | 16.70 |
| 2026 | 4 | 46.68 | 17.48 |

All three seeds were then continued to 3,600 steps without resetting model weights or optimizer state. At 3,600 steps:

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | **61.62** | 14.55 | 17.68 | 17.77 | 12.40 |
| 1234 | 4 | **65.82** | 13.38 | 17.38 | 18.55 | 12.30 |
| 42 | 1 | **30.47** | 15.33 | 15.72 | 16.80 | 12.79 |
| 42 | 4 | **33.59** | 17.97 | 16.70 | 16.41 | 12.10 |
| 2026 | 1 | **75.49** | 16.70 | 16.99 | 16.31 | 14.65 |
| 2026 | 4 | **80.37** | 17.87 | 14.36 | 17.38 | 10.74 |

The correct internal goal beats all tested non-correct controls on both delays for all three seeds. Seed sensitivity remains substantial: seed 42 is markedly weaker.

### 5.3 Matched LTM capacity comparison: 12 versus 24

A paired comparison was run for six bindings at 1,200 steps on three seeds. The two models started from matched shared parameter values and received the same minibatches, goal signals, delay sequence, optimizer settings and evaluation episodes. STM remained 6; only LTM changed from 12 to 24.

| Seed | Delay | LTM=12 internal | LTM=24 internal |
|---:|---:|---:|---:|
| 1234 | 1 | 19.82 | 17.97 |
| 1234 | 4 | 22.85 | 17.19 |
| 42 | 1 | 19.04 | 17.68 |
| 42 | 4 | 16.31 | 19.63 |
| 2026 | 1 | 17.68 | 17.58 |
| 2026 | 4 | 19.04 | 15.33 |

The larger LTM does not produce a consistent gain and is worse in most paired comparisons. Retain LTM=12. The earlier unpaired LTM=24 result must not be used as evidence that extra slots help; it was confounded by a different random initialization.

### 5.4 Conclusion

The six-binding task is learnable by the current core at a higher training budget, but performance is initialization-sensitive. Increasing LTM does not reliably improve it. The next unresolved question is whether the current memory update can tolerate irrelevant/distractor input without losing the association needed for internal retrieval.

## 6. Distractor robustness test (9 December 2026)

### Protocol

- Vocabulary: 8 keys and 8 values.
- Each episode contains 8 unique key/value bindings: 6 target-eligible bindings and 2 distractor bindings.
- Every observation uses the same encoding. There is no distractor flag or marker.
- The goal key is selected only among the 6 target-eligible bindings before all 8 observations are shuffled together.
- The correct target value is determined by the unique binding paired with the goal key.
- Core configuration is unchanged: model dimension 48, STM=6, LTM=12, 4 heads, 1 memory layer, batch 64, AdamW, learning rate 0.001, weight decay 0.0001, gradient clipping 1.0, delay sampled from 1–4.
- Training budget: 3,600 optimizer steps for each of seeds 1234, 42 and 2026.
- Evaluation: 1,024 held-out episodes per seed and delay; correct internal goal, frozen, zero drive, shuffled goal and reset controls.
- Device: CPU, Python 3.13.5, PyTorch 2.10.0+cpu, two CPU threads.

The generator was sanity-checked on 512 episodes: all 8 keys and all 8 values were unique, and the goal key always mapped to the labelled target value.

### Results

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | 12.60% | 12.60% | 12.60% | 12.60% | 13.28% |
| 1234 | 4 | 13.38% | 13.38% | 13.38% | 13.38% | 14.75% |
| 42 | 1 | 12.21% | 12.21% | 12.21% | 12.21% | 14.16% |
| 42 | 4 | 12.99% | 12.99% | 12.99% | 12.99% | 11.62% |
| 2026 | 1 | 13.18% | 13.18% | 13.18% | 13.18% | 13.48% |
| 2026 | 4 | 13.38% | 13.38% | 13.38% | 13.38% | 12.30% |

The task's uniform eight-class reference is 12.5%. Across all three seeds the correct internal goal produces no measurable gain over frozen, zero-drive or shuffled-goal controls. The near-identical control scores indicate that the trained model has not learned useful goal-conditioned retrieval in this configuration. Training loss stayed around 2.08 (approximately the eight-class uniform cross-entropy level) throughout the 3,600-step budget.

This is a negative result for the current six-target-plus-two-distractor configuration; it is not evidence that every form of distractor handling is impossible.

**Interpretation boundary:** this experiment tested internal selection among eight stored associations after eight sequential observations. It did not test language, self-generated goals or consciousness. DYN-3 remains open.

## 7. Position-only distractor diagnostic (9 December 2026)

### Question

Does the six-target + two-distractor failure mainly result from STM recency/eviction, or does it persist even when all target-eligible bindings remain in the six most recent observations?

### Protocol

The exact repository runner inspected was `worker/train_temporal_memory_distractors.py` (blob `5fe26a0e7964ab88d885bb6bcc519dbb63f5e702`). The source-faithful local mirror preserved its episode generator, model construction, optimizer, loss, gradient clipping, observation/internal update sequence and evaluation controls.

Two conditions were compared:

1. **Distractors first:** two distractor bindings are presented before the six target-eligible bindings. The final six observations are all target-eligible and occupy the six STM slots.
2. **Distractors last:** six target-eligible bindings are presented first, then two distractors. Two target bindings are displaced from the six-slot STM and must remain retrievable through the shared longer-term state.

Unchanged settings:
- 8 symbols; 6 relevant bindings + 2 distractor bindings; unique keys and values.
- model dimension 48, STM=6, LTM=12, 4 attention heads, 1 memory layer, dropout 0.
- batch 64; AdamW, learning rate 0.001, weight decay 0.0001; gradient clipping 1.0.
- 3,600 optimizer steps per seed and condition; seeds 1234, 42, 2026.
- evaluation: 1,024 held-out episodes per delay; delays 1 and 4; correct internal, frozen, zero drive, shuffled goal and reset controls.
- CPU, Python 3.13.5, PyTorch 2.10.0+cpu, two CPU threads.

The generator was sanity-checked for both placements: all eight keys and values were unique, goal keys belonged to the eligible set, goal→target mapping was preserved after permutation, and the two placement masks were correct. A two-step CPU training/evaluation smoke test also completed.

### Results — distractors first

Accuracy is percentage.

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | 15.63 | 15.43 | 15.33 | 15.63 | 13.28 |
| 1234 | 4 | 17.09 | 17.38 | 17.19 | 16.80 | 14.75 |
| 42 | 1 | 16.41 | 15.43 | 16.21 | 16.11 | 11.43 |
| 42 | 4 | 16.99 | 18.26 | 17.48 | 17.48 | 11.91 |
| 2026 | 1 | 18.36 | 18.16 | 18.07 | 17.97 | 11.33 |
| 2026 | 4 | 14.45 | 16.31 | 14.75 | 15.04 | 11.91 |

Mean across six seed/delay evaluations: correct internal 16.49%, frozen 16.83%, zero drive 16.50%, shuffled goal 16.50%. No consistent internal-goal advantage.

### Results — distractors last

| Seed | Delay | Correct internal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | 16.11 | 14.75 | 16.02 | 16.11 | 11.04 |
| 1234 | 4 | 16.41 | 17.97 | 15.92 | 16.60 | 12.11 |
| 42 | 1 | 16.02 | 16.31 | 15.23 | 15.33 | 12.11 |
| 42 | 4 | 18.36 | 16.11 | 17.68 | 17.29 | 14.06 |
| 2026 | 1 | 15.82 | 16.41 | 16.60 | 15.53 | 11.33 |
| 2026 | 4 | 15.33 | 17.48 | 14.75 | 15.33 | 11.91 |

Mean across six seed/delay evaluations: correct internal 16.34%, frozen 16.50%, zero drive 16.03%, shuffled goal 16.03%. Again, no consistent internal-goal advantage.

### Interpretation

- **STM recency/eviction alone is not sufficient to explain the failure.** In the distractors-first condition, all six target bindings occupy the final six observations and therefore the six STM slots, yet the correct internal signal does not outperform controls.
- Placing distractors last also fails, but does not produce a clear additional penalty relative to distractors first.
- The current evidence points toward interference in the shared memory update / representation or a broader task-learning limitation. It does not isolate which of these is responsible.
- Do not increase STM/LTM, model width, or change the architecture on the basis of this result. The paired LTM=12/24 comparison in section 5.3 remains the controlling capacity test; it found no reliable benefit from LTM=24.
- DYN-3 remains **open**. The synthetic goal is still supplied by the harness; this is not autonomous goal generation or language integration.

### Execution provenance

The runner and core were read from the exact GitHub source blobs, then reconstructed as a source-faithful mirror in the CPU research session. The research Python container could not clone/import the repository as a byte-identical checkout. Therefore this is not claimed as a strict checkout replay. The full protocol and mathematical operations were preserved; generator invariants and smoke training were checked in the mirror. No GitHub Actions, user PC, GPU, GGUF, production runtime or SQLite schema was used.

## 8. Next constrained step

Move to **conflicting update / selective forgetting** on a clean associative task before adding longer internal delays:

1. Store a small set of unique key/value bindings.
2. Present a later contradictory event that changes the value associated with one key.
3. After the contradiction, provide no new observation; use the internal goal signal to retrieve the current value for either the revised key or an unchanged key.
4. Measure whether the revised value is retrieved and whether the old value is suppressed without destroying unrelated bindings.
5. Compare correct internal goal, frozen state, zero drive, shuffled goal, reset and a deliberately stale/old-value control.
6. Keep the existing core and CPU-first protocol. Start with a small number of bindings and several seeds; do not combine this with distractors, memory-size changes, model-width changes or longer delays.

After a stable contradiction/update result, test longer no-input intervals, then perform the planned STM/LTM/shared-updater/temporal-transition ablations. Strict byte-identical checkout replay remains a separate reproducibility task.


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.
