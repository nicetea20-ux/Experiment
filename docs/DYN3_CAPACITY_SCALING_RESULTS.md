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

## 4. Interpretation

Supported:
- With 4 bindings, a correct internal signal can causally improve retrieval without a new external query token, after sufficient training.
- The effect appears across three independent seeds and both short and longer internal delays.
- Training budget materially affects the apparent result.

Not supported:
- Reliable scaling to 6 bindings.
- Autonomous creation of goals; the goal vector is constructed by the synthetic task.
- Semantic understanding, language integration, autonomous cognitive planning, long-term autobiographical memory or consciousness.

The DYN-3 gate remains **open**. These results do not authorize DYN-4 language integration, NC1 model selection or production changes.

## 5. Next constrained step

1. Replay the 4- and 6-binding configurations using the checked-in repository harness, keeping the seed list and controls fixed. Use the same CPU-only environment; do not use GitHub Actions or the user's PC.
2. If the replay confirms the four-binding effect, isolate the six-binding bottleneck with one-variable-at-a-time probes. Since STM 6→12 did not help, test LTM capacity 12→24 before changing model width or adding distractors.
3. Do not add distractor and contradiction tasks until the six-binding retrieval control is understood. Do not start the language bridge or model search yet.

No user PC, GPU, GGUF, production runtime, SQLite schema, release asset or workflow was used or changed.
