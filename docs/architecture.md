# Architecture

```mermaid
flowchart TD
 UI[React workbench] --> API[FastAPI local API]
 CLI[Python CLI] --> WB[Workbench service]
 API --> WB
 WB --> Q[Bounded job scheduler]
 Q --> W[Inference worker process]
 W --> E[Engine]
 E --> M[Model adapter]
 M --> T[PyTorch + TransformerLens 2.x]
 E --> A[Content-addressed artifact store]
 WB --> DB[SQLite experiment registry]
 A --> WB
```

| Module | Responsibility |
|---|---|
| `registry.py` | Allowlist of models, pinned commits, licence, RAM estimate (A1, A8) |
| `adapter.py` | The only code touching model internals: tokenise, forward, logit lens, attention, patch/ablation sweeps |
| `circuits.py` | Adapter-layer circuit primitives: head DLA, joint head interventions, composition scores, path patching |
| `engine.py` | Executes one job kind on plain-dict payloads; owns the loaded model and a byte-bounded LRU tensor cache |
| `executors.py` | `ProcessExecutor` (isolated `spawn` worker, crash detection + restart) and `InProcessExecutor` (tests/CLI) |
| `jobs.py` | Bounded FIFO, one running job, cancellation, terminal states `completed`/`failed`/`cancelled` |
| `store.py` | SQLite: `model_revisions`, `experiments`, `runs`, `interventions`, `artifacts`; crash recovery on start-up |
| `artifacts.py` | Compressed `.npz`, SHA-256 addressed, written to a temp file then `os.replace`d; read with `allow_pickle=False` |
| `suites.py` | Suite validation, sequential runner thread, aggregation (A9) |
| `exporting.py` | Export bundles (`manifest.json` + `.npy`) and tolerance-based comparison |
| `api.py` / `cli.py` | Thin front doors over `workbench.py` |

## Guarantees

* **A run is recorded only after success.** Artifacts are published after the sweep finishes; the run row,
  its artifacts and interventions are inserted in one SQLite transaction. Cancelled and failed jobs
  update the experiment status but never create a run.
* **Crash recovery.** If the worker dies (for example the OS kills it for memory), the running job fails
  with `worker_crashed` and the worker restarts. Experiments left `queued`/`running` by a dead server are
  marked `failed` (`interrupted`) on the next start.
* **Cancellation releases memory.** The sweep checks the cancel flag between batches; on cancellation the
  worker clears its tensor cache and runs garbage collection.
* **Resource budgets** (Settings): max sequence length, tensor-cache MB, queued jobs, sweep cells, patch
  batch size and a model memory budget. Memory errors map to `out_of_memory` with remediation text.
* **Security.** Binds 127.0.0.1 only. Weights from allowlisted repos at pinned commits, `use_safetensors=True`,
  `trust_remote_code=False`. No telemetry, nothing uploaded.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/models` | registry + last loaded revision/hash |
| POST | `/models/load` | returns a job |
| POST | `/tokenize`, `/forward`, `/logit-lens`, `/attention`, `/decode` | synchronous helpers (run through the worker) |
| POST | `/experiments` | create from `ExperimentConfig` |
| POST | `/experiments/{id}/run` | returns a job |
| GET | `/jobs/{id}/events` | Server-Sent Events: `queued`, `started`, `progress`, terminal, `end` |
| POST | `/jobs/{id}/cancel` | |
| GET | `/runs/{id}/tensor?name=&layer=&head=` | stored array slice; `name=attention` computes lazily |
| GET | `/experiments/{id}/export` | zip bundle |
| GET | `/compare?a=&b=` | reproducibility report |
| GET/POST | `/suites` | list / start (validates every case first; one suite at a time) |
| GET | `/suites/examples`, `/suites/{id}` | example definitions; suite with cases and aggregate |
| POST/DELETE | `/suites/{id}/cancel`, `/suites/{id}` | cancel remaining cases; delete (keeps the case experiments) |
| GET/POST | `/experiments/{id}/annotations` | human notes on an experiment, run, head or path |
| DELETE | `/annotations/{id}` | |
| GET/PUT | `/settings`, GET `/system`, POST `/cleanup` | |

## Data model

`ModelRevision(id, repository, revision, tokenizer_hash, model_hash, dtype, device, capability_set)` ·
`Experiment(id, configuration, status, seed, environment)` ·
`Run(id, experiment_id, input_ids, baseline_metric, summary, provenance, artifact_refs)` ·
`Intervention(run_id, layer, position|head, hook, source, metric_delta)` ·
`Artifact(hash, shape, dtype, relative_path)` ·
`Annotation(experiment_id, run_id?, label, target, text)` — human-written, exported with the experiment ·
`Suite(id, name, definition, status)` and `SuiteCase(suite_id, idx, experiment_id, run_id, status, baseline, source, check_result)` —
a suite only links ordinary experiments; a suite left running by a crash is marked failed on restart.
