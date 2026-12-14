# Measurement definitions

## Metric

`logit_diff = logit(target) − logit(alternative)` at the **final** token position of the run being
measured. Both target and alternative must tokenise to exactly one token (v1); multi-token strings are
rejected with the pieces they split into.

For a sweep, every cell reports the **raw** delta

`Δ = logit_diff(intervened corrupted run) − logit_diff(unmodified corrupted run)`

No normalisation by the clean/corrupt gap is applied, because that division is unstable when the gap is
near zero. The clean metric, corrupted metric and their gap are shown next to the heatmap so readers can
normalise themselves when it is meaningful.

## Interventions

| Hook | TransformerLens name | Grid |
|---|---|---|
| `resid_pre` | `blocks.L.hook_resid_pre` | layer × position |
| `attn_out` | `blocks.L.hook_attn_out` | layer × position |
| `mlp_out` | `blocks.L.hook_mlp_out` | layer × position |
| `z` | `blocks.L.attn.hook_z` | layer × head (selected positions replaced) |

*Activation patching* copies the activation of one cell from the clean run into the corrupted run.
*Zero ablation* writes zeros instead. Clean and corrupted prompts must tokenise to the same length; the
UI shows the position-by-position alignment and highlights positions whose tokens differ.

## Circuit exploration (A10)

A `circuit` experiment runs four steps on one clean/corrupted pair and labels each result as either
descriptive or a single intervention:

| Step | What it computes | Kind |
|---|---|---|
| Head patching | Δ when one head's `hook_z` (all positions) takes its clean value in the corrupted run | intervention |
| Direct logit attribution | each head's `z·W_O` through the final LN (run's own scale) projected on `W_U[:,target] − W_U[:,alt]` | descriptive |
| Joint intervention | metric with all selected heads patched (or zeroed in the clean run) together, plus leave-one-out runs; *joint − leave-one-out* is a head's contribution **within that set** | intervention |
| Candidate paths | sender→receiver pairs among the selected heads ranked by weight Q/K/V composition score, each tested by adding `(z_clean − z_corrupt)[sender]·W_O` only to the receiver's query, key or value input | descriptive ranking + intervention |

Heads are the user's choice or the top *k* by |head patching Δ|. Path patching changes exactly one
direct edge; everything downstream of the receiver is recomputed. Composition scores follow
TransformerLens's definition but are computed in d_head space (tested equal, ~150× faster on GPT-2).

None of this establishes a circuit. Effects are specific to the prompt pair, metric, model revision and
dtype, interactions between paths are not captured, and DLA ignores everything downstream of a head.
Annotations are human notes, stored and exported with the experiment and always displayed as such.

Tests: per-head DLA sums to the layer's attention-output attribution; a one-head joint intervention
equals that head's patching cell; zero mode equals the zero-ablation sweep; joint patching equals
hand-written hooks; identical runs give zero path effect; path patching equals a hand-written
split-QKV hook and leaves the model unchanged afterwards; backward edges are rejected.

## Prompt suites (A9)

Each case is a normal experiment. Per case the suite records the corrupted metric (baseline), the clean
metric and their gap, the largest single-cell patching Δ, and an optional sanity check
(`clean_gt_corrupt`: is the clean metric above the corrupted one). Aggregates are mean, median, min,
max and 10th/90th percentiles over completed cases only; errored and cancelled cases are counted, never
averaged in. A passing check says the prompts behave as intended for this model, nothing about mechanisms.

## Logit lens

Row *i* (< n_layers) decodes `blocks.i.hook_resid_pre` through `ln_final` and the unembedding. The last
row decodes the final `resid_post` and is identical to the model's own logits (tested).

## What these numbers do and do not mean

Attention weights describe where a head reads from; they are not evidence that the model uses that
information. A patching delta measures the effect of one specific intervention under one prompt pair,
model revision, dtype and device. It is not a universal causal explanation of model behaviour.

## Numerical checks (tests)

* top-k ids/logits/probabilities equal a direct `HookedTransformer` call;
* logit-lens final row equals model logits (atol 1e-5);
* attention rows sum to 1 and future positions are exactly 0;
* identity patch (source = target) gives |Δ| < 1e-5 for every hook;
* patching `resid_pre` at the only differing position recovers the clean metric;
* zero ablation equals a hand-written `run_with_hooks` hook;
* batched sweeps equal unbatched sweeps.

CPU/GPU and library-version differences are reported with tolerances (default atol = rtol = 1e-4), not as
bitwise guarantees.
