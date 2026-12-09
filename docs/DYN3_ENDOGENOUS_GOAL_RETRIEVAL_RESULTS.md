# DYN-3 — preliminary endogenous-goal retrieval results

**Date:** 9 December 2026  
**Status:** preliminary proof-of-mechanism on a small synthetic task; overall DYN-3 gate remains open.  
**Code:** [temporal_memory_core.py](../worker/temporal_memory_core.py), [train_temporal_memory.py](../worker/train_temporal_memory.py)  
**Tests:** [test_temporal_memory_core.py](../tests/test_temporal_memory_core.py), [test_temporal_memory_training.py](../tests/test_temporal_memory_training.py)

## 1. Question

Can the same trainable temporal-memory state use an endogenous goal signal to select information from STM/LTM and change the next readout, **without receiving a new external observation or query token**?

This is narrower than autonomous cognition. It tests one functional building block: internally driven retrieval from a shared recurrent state.

## 2. Task design

Each episode contains two random key/value bindings. Keys and values are sampled without replacement from a four-symbol vocabulary. The episode writes the two bindings through `advance_observation`.

After storage, the system receives no new observation. An endogenous goal signal encodes one key as a one-hot vector and is supplied only through repeated calls to `advance_internal`. The output is read from the resulting internal state using `read_context` and a small linear readout. There is no external query token after storage.

Training uses newly generated random episodes, so key/value mappings are not fixed across batches.

### Controls

- **Correct internal goal:** apply the right goal signal through the internal transition.
- **Frozen:** perform no internal transition after storing the bindings.
- **No drive:** perform internal transitions with a zero goal vector.
- **Shuffled goal:** apply another episode's goal signal.
- **Reset:** discard stored state before readout.

With two distinct values stored in each episode, a no-goal system can at best choose between the two stored values without knowing which key is currently relevant. Reset is expected near the 25% chance level over the full four-symbol vocabulary.

## 3. Training setup

| Parameter | Value |
|---|---:|
| Model dimension | 48 |
| STM slots | 6 |
| LTM slots | 12 |
| Memory transformer layers | 1 |
| Attention heads | 4 |
| Batch size | 64 |
| Training steps | 500 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Internal delay | 1–4 update steps, sampled during training |
| Evaluation | 1,024 unseen episodes per delay |
| Device | CPU |

Three independent initialization seeds were tested: 1234, 42 and 2026.

## 4. Results: simple task (4 symbols, 2 bindings)

Accuracy on new random episodes after training:

| Seed | Delay | Correct internal goal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|---:|
| 1234 | 1 | **100.0%** | 50.3% | 50.3% | 49.7% | 24.9% |
| 1234 | 4 | **100.0%** | 50.4% | 44.7% | 46.7% | 25.8% |
| 42 | 1 | **99.0%** | 46.9% | 44.7% | 49.1% | 23.7% |
| 42 | 4 | **95.9%** | 49.0% | 49.6% | 46.3% | 22.1% |
| 2026 | 1 | **100.0%** | 51.3% | 52.3% | 51.9% | 26.0% |
| 2026 | 4 | **100.0%** | 50.6% | 51.2% | 47.5% | 23.7% |

The correct internal goal signal gives a large, repeatable improvement over all no-goal and incorrect-goal controls on this small task. The result persists across one and four internal updates.

## 5. Complexity check: 8 symbols, 4 bindings

One 500-step run (seed 1234) was also performed with a larger memory-selection problem. Chance accuracy is 12.5%.

| Delay | Correct internal goal | Frozen | Zero drive | Shuffled goal | Reset |
|---:|---:|---:|---:|---:|---:|
| 1 | 24.4% | 23.3% | 22.7% | 21.6% | 14.7% |
| 4 | 26.5% | 23.6% | 22.5% | 24.5% | 13.2% |

This is only a small advantage above controls and remains far from a strong result. The simple task does not yet scale to a larger number of associations with the same training budget.

## 6. Interpretation

**What this supports:**

- The model can learn to use a goal-like signal through `advance_internal`, rather than through an observation/query token.
- The correct internal signal changes the shared STM/LTM-driven state in a way that improves retrieval.
- Frozen, zero-drive, shuffled-goal and reset controls help distinguish the effect from merely retaining stored information.
- The result is not just that tensors change: on the small task, the updated state yields a large difference in task accuracy.

**What it does not support:**

- It does not show that the system autonomously invents its own goals; the goal signal is externally constructed by the synthetic task generator.
- It does not show semantic understanding, language integration, autobiographical memory, long-term learning, or general autonomous thought.
- It does not demonstrate scalability beyond a very small associative task.
- It does not prove consciousness or subjective experience.

The first version of the task allowed repeated values, which created a majority-value shortcut. That version was discarded. The reported results use unique values per episode, so a model cannot solve the task simply by selecting the most frequent value.

## 7. Execution environment and limits

The runs were executed in a CPU-only research container with Python 3.13.5 and PyTorch 2.10.0+cpu. They were not run on the user's PC, not on RTX 4060, and not in the exact Workbench managed Python 3.11 / PyTorch 2.11.0 environment. No GPU or game-coexistence load test was performed.

The tests currently cover module invariants and harness behavior. The training figures above are preliminary exploratory results, not an independently preregistered benchmark.

## 8. Next experiment

Keep the same architecture and raise task difficulty in a controlled way:

1. Increase associations from 2 to 4, then 6, while keeping keys and values unique.
2. Add distractor bindings and delayed contradictory signals.
3. Increase the number and duration of internal steps.
4. Repeat each configuration over multiple seeds.
5. Compare correct, frozen, zero, shuffled and reset controls on held-out episodes.
6. Only after stable retrieval, test selective retention/forgetting and multiple interacting internal drives.

Do not reopen broad model search. Do not select a production LLM from these results. The language bridge and production model selection remain later gates.


## Compatibility caveat — 9 December 2026

The repository declares Python support as **>=3.11,<3.13** in pyproject.toml. The isolated managed ML environment pins **torch==2.11.0** in requirements-engine.txt. The exploratory runs documented here used **Python 3.13.5 + PyTorch 2.10.0+cpu**, which is outside the declared Python range and does not match the managed engine's PyTorch pin.

These results demonstrate behavior in the available CPU research environment only. They do **not** certify compatibility with the supported Workbench configuration. The current compute container has no Python 3.11 interpreter installed, so a supported-environment replay remains pending.
