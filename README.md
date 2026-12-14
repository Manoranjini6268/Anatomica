# Anatomica

A local-first workbench for inspecting a small language model's internal computation and
intervening on it reproducibly. Load GPT-2 small on a CPU laptop, look at the residual-stream logit
lens and attention patterns, then patch activations from a clean prompt into a corrupted one and
measure exactly how the target-vs-alternative logit difference moves.

Anatomica does not introduce a new interpretability technique. It packages
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) hooks into an integrated
workflow with provenance, resource budgets, exportable experiments and a CLI that reproduces them.

> Attention is a descriptive signal. Activation patching measures one intervention's effect under the
> selected setup; it does not establish a universal causal explanation of the model.

## Status

v0.1 — first implementation of the PRD's P0 scope:

| ID | Requirement | State |
|---|---|---|
| A1 | Model registry, pinned revisions, device selection | done (GPT-2 small, Pythia-70m, fixture; hash, dtype, layers, licence, RAM estimate) |
| A2 | Token inspector and forward pass | done, tested against direct model calls |
| A3 | Layerwise logit lens | done, final row tested equal to model logits |
| A4 | Attention explorer | done, lazy per-layer load with LRU cache, causal mask shown as n/a |
| A5 | Activation patching and zero ablation | done for `resid_pre`, `attn_out`, `mlp_out`, per-head `z`; alignment check; bounded batched sweep with progress |
| A6 | Experiment manager | done: SQLite registry, save/compare/cancel/export, `anatomica run` / `compare` / `reproduce` |
| A7 | Resource manager | done: seq length, cache MB, queue, sweep cells, batch size, memory budget; cancellation frees cache; OOM errors explained |
| A8 | Second model family | done: Pythia-70m (GPT-NeoX, rotary, parallel attention) verified against Hugging Face; `tests/test_model_compat.py` runs on every registry model |
| A9 | Batch prompt suites | done: Suites page and `anatomica suite` share one runner; every case is a normal run linked from the suite; gap distribution, sanity checks, cancellation; fixture suite + 25-case GPT-2 capitals suite |
| A10 | Circuit exploration | done: candidate heads (head patching + DLA), joint and leave-one-out head interventions, composition-ranked sender→receiver path patching, human annotations; never declares a circuit |

## Install a release

Requires Python 3.11+. The wheel on the [releases page](https://github.com/Manoranjini6268/Anatomica/releases)
includes the built UI, so no Node is needed:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install anatomica-0.1.0-py3-none-any.whl
anatomica serve            # http://127.0.0.1:8765
```

## Quick start from source

Requires Python 3.11+ and Node 22 (only to build the UI).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# build the UI once
cd web && npm ci && npm run build && cd ..

anatomica serve            # http://127.0.0.1:8765
```

The first GPT-2 load downloads ~550 MB of safetensors weights from `openai-community/gpt2` at the
pinned commit into the Hugging Face cache.

For UI development run `anatomica serve` and, in `web/`, `npm run dev` (Vite proxies `/api`).

## Flagship experiment from the CLI

```bash
anatomica run examples/flagship_gpt2.json --out runs/flagship
anatomica reproduce runs/flagship        # re-runs the config and checks every array
anatomica compare runs/flagship runs/other
```

`run` prints a JSON summary and writes a bundle: `manifest.json` (configuration, provenance,
metric definition, summary) plus one `.npy` per array (`delta`, `metric`, `target_logit`,
`alternative_logit`, `top_ids`, `top_logits`, `logsumexp`, `input_ids`, `source_ids`).

## Prompt suites

A suite is JSON with `name`, `description`, `defaults` (any experiment config fields) and `cases`
(each overrides the defaults, may set `name` and `expect: {"clean_gt_corrupt": true}`):

```powershell
anatomica suite examples/suites/gpt2_capitals.json
```

Or open **Suites** in the UI, load an example or a file, and run it. All cases are validated before the
first one runs; each case becomes an ordinary experiment you can open, export and reproduce. The CLI
exits non-zero if a case errors or a check fails.

## Experiment config

```json
{
  "name": "Capital of France vs Italy",
  "kind": "patching",               // inspect | patching | ablation
  "model": "gpt2-small",
  "clean_prompt": "The capital of France is",
  "corrupt_prompt": "The capital of Italy is",
  "target": " Paris",               // single token; note the leading space for GPT-2
  "alternative": " Rome",
  "hook": "resid_pre",              // resid_pre | attn_out | mlp_out | z
  "layers": null,                   // null = all
  "columns": null,                  // positions, or heads for hook "z"
  "seed": 0
}
```

## Building a release

```bash
cd web && npm ci && npm run build && cd ..   # the wheel bundles web/dist
python -m build                              # dist/*.whl and dist/*.tar.gz
python -I scripts/smoke_installed.py         # run from a clean venv with the wheel installed
```

Pushing a tag `vX.Y.Z` that matches `pyproject.toml` runs `.github/workflows/release.yml`, which
builds, smoke-tests the wheel in a clean environment and publishes a GitHub release with the
`CHANGELOG.md` section as notes.

## Tests

```bash
pytest -q                                   # fixture model, no downloads
ANATOMICA_SMOKE=1 pytest tests/test_model_compat.py tests/test_gpt2_smoke.py   # real models
ANATOMICA_STRESS=1 pytest -s tests/test_stress_gpt2.py   # GPT-2 RAM stress + crash tests (~25 min)
```

End-to-end UI tests (Playwright) start `anatomica serve` on a fresh temporary data directory and
drive the built UI, the API and the isolated worker with the fixture model:

```bash
cd web && npm run build && npx playwright install chromium && npx playwright test
```

They cover loading a model, the logit lens agreeing with the model output, attention masking and
caching, alignment and multi-token errors, the full patching workflow with keyboard cell selection
and export, cancellation, run comparison and resource budgets.

`test_model_compat.py` runs the same checks on every real model in the registry and compares
log-probabilities and the logit-difference metric with the original Hugging Face implementation.

CI uses a deterministic 2-layer fixture model, so no weights are downloaded. Tests compare top-k,
logit lens and attention against direct TransformerLens calls, check that an identity patch has
|Δ| < 1e-5, that zero ablation equals a hand-written hook, that batching changes nothing, that
mismatched alignments and multi-token targets are rejected, and that cancelled runs are never
recorded.

## Docs

* [Architecture and guarantees](docs/architecture.md)
* [Metric definitions and methodology](docs/methodology.md)
* [Compatibility spike and pinned revisions](docs/compatibility.md)
* [Benchmarks](docs/benchmarks.md)

## Privacy and safety

Binds to 127.0.0.1 only; no telemetry; prompts never leave the machine. Models load only from the
allowlist at pinned commits, safetensors only, never with remote code. Artifacts are NumPy arrays
read with `allow_pickle=False`.

## Licence

MIT for this repository. Model weights and dependencies carry their own licences (GPT-2: MIT;
Pythia: Apache-2.0); check them before redistributing weights.
