# Benchmarks

Measured 14 December 2026 with `python scripts/benchmark.py` (5 repeats) on one machine. These are
single-machine measurements, not general claims; re-run the script on your hardware.

**Machine:** Intel Core Ultra 5 225H (14 logical CPUs), 15.4 GB RAM, Windows 11, CPU only,
float32, torch 2.15.0+cpu, TransformerLens 2.18.0. GPT-2 weights already in the Hugging Face cache.

| PRD target | Target | Measured |
|---|---|---|
| First model load after download | < 90 s | 22.4 s (in-process); 25.3 s in the isolated worker incl. imports |
| 64-token baseline (forward + logit lens) | < 15 s | p50 0.44 s · p95 0.66 s |
| 12 × 16 `resid_pre` patch sweep (192 cells, batch 16) | < 5 min | p50 3.57 s · p95 3.79 s |
| Max worker RSS, default config | < 6 GB | 1.12 GB (benchmark process); 0.96–0.99 GB worker during UI use |

Other observations:

* Flagship (6 tokens, 12 × 6 = 72 cells): 1.6 s in the UI.
* 25-case GPT-2 capitals suite (`examples/suites/gpt2_capitals.json`): 25/25 runs completed, 25/25
  sanity checks passed (clean prompt favours the target more than the corrupted one); median 1.23 s per
  sweep; clean − corrupted gap mean 9.13, range 2.95 – 16.17 logits. Re-run from the Suites page
  (2026-12-14): same 25/25 and gap statistics, median 1.01 s per case, first case 27 s including model load.
* Flagship export bundle: 31 KB. 25 suite runs + flagship: 475 KB of artifacts.
* `anatomica reproduce` on the flagship bundle: status `reproduced`, all float arrays within atol/rtol 1e-4,
  integer arrays identical; 27 s wall-clock including Python start-up and model load.

## Circuit exploration (GPT-2 small)

Default circuit run on the flagship pair (144-head patching sweep, DLA on both runs, 6-head joint
intervention with leave-one-out, 12 path patches): 30 s in the UI including a fresh worker loading GPT-2.
Composition scores for all 144 × 144 head pairs × 3 channels: 1.15 s with the d_head-space
implementation versus ~183 s with TransformerLens `all_composition_scores` (measured while another
GPT-2 job shared the CPU).

## Pythia-70m-deduped (same machine and method)

| Measure | Result |
|---|---|
| Model load (weights cached) | 17.1 s |
| 64-token baseline | p50 0.17 s · p95 0.21 s |
| 6 × 16 `resid_pre` sweep (96 cells) | p50 0.60 s · p95 0.62 s |
| Process RSS | 845 MB |

First load including the ~160 MB download took 104 s on this connection.

Not yet measured: cold (first download) timings across networks, GPU/MPS, crash-recovery and
RAM stress runs, and reproduction by external developers.
