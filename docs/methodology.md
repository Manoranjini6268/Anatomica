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
