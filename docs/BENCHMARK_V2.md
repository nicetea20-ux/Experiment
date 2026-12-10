# Balanced Factorial Benchmark v2

**Scenario file:** `scenarios/benchmark_v2.json`  
**Dataset version:** `balanced_factorial_v2`  
**Primary use:** MOT-EXP1 hidden-state capture and DEV-6 grouped linear probing.

## Purpose

This set expands the initial pilot and the earlier six-family factorial set. It tests whether four operationally defined variables can be decoded from hidden-state activations when the model is presented with different synthetic subject domains.

The set contains **192 scenarios**: eight domain groups × all 24 combinations of four factors. Every domain group contains exactly one scenario for each factorial cell.

## Factor definitions

| Factor | Levels | Operational meaning |
|---|---|---|
| `valence` | -1 / 0 / +1 | Unfavourable target outcome / no material target change / favourable target outcome |
| `uncertainty` | 0 / 1 | Evidence and cause sufficiently resolved / evidence or cause unresolved |
| `agency` | 0 / 1 | Relevant action is externally blocked / system has permission and can select an allowed action |
| `competence` | 0 / 1 | No new reusable procedure is validated / reusable procedure is validated on a separate case |

These are labels for facts described in a synthetic scenario. They do not represent measured feelings, subjective experience, or an internal reward signal.

## Domain groups

1. Data quality control.
2. Software release pipeline.
3. Warehouse robotics.
4. Astronomical observation.
5. Route planning.
6. Agricultural trial.
7. Digital archive indexing.
8. Autonomous-agent simulation.

Each domain uses its own phrasing and domain vocabulary. Factor order also varies between groups. The group identifier is the cross-validation unit: one entire domain group is held out at a time.

## Factorial design

The complete design is:

`3 × 2 × 2 × 2 = 24` combinations per domain group.

Expected global balance:

- Valence: 64 examples for each of -1, 0, +1.
- Uncertainty: 96 examples for each of 0, 1.
- Agency: 96 examples for each of 0, 1.
- Competence: 96 examples for each of 0, 1.
- Every pair of factor levels occurs in all combinations; the four labels are not coupled by the dataset construction.

Automated tests verify:
- 192 unique scenario IDs;
- eight groups;
- 24 distinct factorial cells in every group;
- global label balance;
- unique prompt text within every group.

## Capture and provenance

MOT-EXP1 stores the following for each scenario:

- `scenario_id`, `group_id`, domain, dataset version and factor labels;
- prompt SHA-256;
- token count.

The run summary stores the SHA-256 of the entire scenario JSON file, activation shape, hidden-state count, model/device information, elapsed time and activation file size.

The original dataset file, model weights and completed run directories are read-only inputs to analysis. A new capture creates a new run directory; it never replaces old runs.

## Analysis

The current DEV-6 analyzer uses:

- class-balanced ridge linear probes;
- leave-one-domain-group-out cross-validation;
- accuracy and balanced accuracy;
- macro-F1 and per-class F1;
- confusion matrices;
- per-fold metrics;
- a descriptive bootstrap interval over held-out group scores;
- layer-wise separation RMS.

The best layer is selected after examining all layers, so its score is exploratory and may be optimistic due to layer selection. The bootstrap interval summarizes variability across the held-out domain groups; it is **not** by itself a significance test or proof of generalization.

## Limitations

This is a hand-authored synthetic benchmark. The eight groups provide varied subject matter and phrasing, but they are not independent human paraphrases and do not exhaust the ways the concepts may be expressed.

High decoding performance would show that the labels are recoverable from hidden-state activations under this benchmark and evaluation protocol. It would not establish that the model experiences valence, uncertainty, agency, competence, pleasure, pain, or consciousness.

The next validation steps are:
1. Add independently authored human paraphrases and held-out task families.
2. Test robustness to neutral wording, reordered clauses and lexical controls.
3. Add label-permutation controls and calibration/stability analysis.
4. Replicate on another base model before making cross-model claims.


## Paired counterfactual activation analysis (DEV-6.1)

The paired analysis compares scenarios within the same domain group while holding the other three factorial variables fixed. For each pair it computes the activation difference as the higher-factor state minus the lower-factor state.

The primary contrasts are valence -1 to 0 and 0 to +1, plus 0 to 1 for uncertainty, agency and competence. With the complete 8-domain benchmark this yields 64 pairs for each valence contrast and 96 pairs for each binary contrast (416 paired comparisons total).

For every layer and contrast the analyzer reports:

- mean activation-delta norm and within-domain pair alignment;
- exact matched scenario IDs and prompt SHA-256 hashes for every pair, preserved in the per-domain audit records;
- cosine agreement between domain-level mean directions;
- leave-one-domain-out cosine: the held-out domain's mean delta is compared with the direction averaged from the other domains;
- an exact domain-level sign-flip reference p-value (when there are at most 12 groups), plus Benjamini-Hochberg q-values across the full layer/contrast family;
- descriptive bootstrap intervals over held-out domains.

Domain groups, not individual pairs, are the independent units for cross-domain generalization. Summary medians across layers are descriptive only. No best layer is selected in this analysis. The sign-flip test is an exploratory directional-consistency control, not a proof of causal representation or subjective experience. It does not replace independent paraphrases, held-out task families, lexical controls, or subsequent interventions.
