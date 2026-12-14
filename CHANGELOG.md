# Changelog

## 0.1.0 — 2026-12-14

First release. A local-first workbench for inspecting and intervening on small transformer
language models on a CPU laptop.

### Models (A1, A8)
- Allowlisted models pinned to exact Hugging Face commits, safetensors only, no remote code:
  GPT-2 small and Pythia-70m-deduped (both verified against direct Hugging Face runs), plus a tiny
  fixture model for tests.
- Registry shows revision, licence, layers, dtype and estimated RAM; model hash recorded on load.

### Inspection (A2–A4)
- Token inspector and forward pass with top-k logits and probabilities.
- Layerwise logit lens; the final row equals the model's own logits (tested).
- Attention explorer with lazy per-layer loading, an LRU cache, and the causal mask shown as n/a.

### Interventions (A5, A10)
- Activation patching and zero ablation on `resid_pre`, `attn_out`, `mlp_out` and per-head `z`, with
  clean/corrupted token alignment checks and bounded, cancellable, batched sweeps.
- Metric: logit(target) − logit(alternative) at the final position, reported as a raw delta.
- Circuit exploration: head patching and direct logit attribution, joint and leave-one-out head
  interventions, composition-ranked sender → receiver path patching, and human annotations.
  Candidates only; nothing is declared a circuit.

### Experiments (A6, A9)
- SQLite experiment registry; runs recorded only after success, in one transaction.
- Content-addressed, atomically written artifacts; export bundles with full provenance;
  `anatomica compare` and `anatomica reproduce` with tolerances.
- Prompt suites from the UI or `anatomica suite`, with aggregate distributions, sanity checks and
  links to every case's run. 25-prompt GPT-2 capitals suite included.

### Resources and reliability (A7)
- Limits on sequence length, cache size, queued jobs, sweep cells, batch size and model memory.
- Inference runs in one isolated worker process that is restarted after a crash and exits if its
  server dies; interrupted runs are marked failed on restart.
- GPT-2 stress run: peak worker RSS 1.8 GB (goal: under 6 GB); see docs/benchmarks.md.

### Interface
- React UI: Workspace, Token lens, Attention, Intervention lab, Circuits, Suites, Compare, Settings.
  Bundled in the wheel, so `pip install` + `anatomica serve` needs no Node.
- Binds to 127.0.0.1 only. No telemetry, no uploads.

### Known limitations
- CPU first; CUDA/MPS paths are not verified.
- No packaged desktop app yet.
- Not yet reproduced by external developers.
