"""Application service shared by the HTTP API and the CLI."""

from __future__ import annotations

import numpy as np

from .adapter import available_devices
from .artifacts import ArtifactStore
from .errors import InvalidInput, NotFound
from .executors import InProcessExecutor, ProcessExecutor
from .exporting import build_manifest, compare_runs, write_zip
from .jobs import Job, Scheduler
from .registry import REGISTRY, get_spec
from .schemas import ExperimentConfig
from .settings import Settings
from .store import Store
from .suites import SuiteDefinition, SuiteRunner, aggregate, expand

SYNC_TIMEOUT = 600.0


def _system_ram() -> dict:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return {"total_mb": vm.total // 2**20, "available_mb": vm.available // 2**20,
                "percent": vm.percent}
    except Exception:  # pragma: no cover
        return {}


class Workbench:
    def __init__(self, settings: Settings | None = None, isolated_worker: bool = True):
        self.settings = settings or Settings.load()
        self.settings.ensure_dirs()
        self.store = Store(self.settings.db_path)
        self.artifacts = ArtifactStore(self.settings.artifact_dir)
        executor_cls = ProcessExecutor if isolated_worker else InProcessExecutor
        self.scheduler = Scheduler(
            lambda on_event: executor_cls(self.settings, on_event),
            max_queued=self.settings.max_queued_jobs,
        )
        self.loaded: dict | None = None
        self._worker_status: dict | None = None
        self._suites: dict[str, SuiteRunner] = {}
        self.scheduler.listeners.append(self._on_job_finished)

    def _on_job_finished(self, job: Job) -> None:
        if (job.error or {}).get("code") == "worker_crashed":
            # The restarted worker holds no model and no cache.
            self.loaded = None
            self._worker_status = None

    def close(self) -> None:
        for runner in list(self._suites.values()):
            runner.cancel()
            runner.thread.join(timeout=30)
        self.scheduler.shutdown()
        self.store.close()

    # ---------------------------------------------------------------- system
    def system(self) -> dict:
        # Never queue a status probe behind a long job: report the last known status instead.
        running = self.scheduler.running()
        if running is None:
            status = self.scheduler.run("worker_status", {}, timeout=30)
            self._worker_status = status
            status = {**status, "busy": False}
        else:
            status = {
                **(self._worker_status or {"worker_rss_mb": None, "loaded": [], "cache_bytes": 0,
                                           "cache_budget_bytes": self.settings.max_cache_mb * 2**20}),
                "busy": True,
                "running_job": running.summary(),
            }
        return {
            "ram": _system_ram(),
            "worker": status,
            "devices": available_devices(),
            "settings": self.settings.model_dump(mode="json"),
            "artifact_bytes": self.artifacts.size_bytes(),
            "jobs": self.scheduler.list()[:20],
        }

    def update_settings(self, changes: dict) -> Settings:
        data = self.settings.model_dump()
        data.update({k: v for k, v in changes.items() if v is not None})
        new = Settings(**data)
        if new.device not in available_devices():
            raise InvalidInput(f"Device '{new.device}' unavailable; choose from {available_devices()}")
        new.save()
        self.settings = new
        self.scheduler.max_queued = new.max_queued_jobs
        self.scheduler.run("update_settings", new.model_dump(mode="json"), timeout=30)
        return new

    def cleanup(self) -> dict:
        freed = self.scheduler.run("clear_cache", {}, timeout=60)
        pruned_rows = self.store.prune_orphan_artifacts()
        removed = self.artifacts.remove_unreferenced(self.store.referenced_artifact_paths())
        return {"cache": freed, "artifact_rows_pruned": pruned_rows, "artifact_files_removed": removed,
                "artifact_bytes": self.artifacts.size_bytes()}

    # ---------------------------------------------------------------- models
    def models(self) -> list[dict]:
        revisions = {r["model_id"]: r for r in self.store.model_revisions()}
        out = []
        for spec in REGISTRY.values():
            d = spec.to_dict(self.settings.dtype)
            rev = revisions.get(spec.id)
            d["last_loaded"] = rev["info"] if rev else None
            d["model_hash"] = rev["model_hash"] if rev else None
            d["loaded"] = bool(self.loaded and self.loaded.get("model_id") == spec.id)
            out.append(d)
        return out

    def load_model(self, model: str, device: str | None = None, dtype: str | None = None) -> Job:
        get_spec(model)

        def done(job: Job) -> None:
            if job.status == "completed":
                self.store.record_model(job.result)
                self.loaded = job.result

        return self.scheduler.submit(
            "load_model",
            {"model": model, "device": device or self.settings.device,
             "dtype": dtype or self.settings.dtype},
            on_done=done, meta={"model": model},
        )

    def unload(self) -> dict:
        res = self.scheduler.run("unload_model", {}, timeout=60)
        self.loaded = None
        return res

    def sync(self, kind: str, payload: dict) -> dict:
        get_spec(payload["model"])
        result = self.scheduler.run(kind, payload, timeout=SYNC_TIMEOUT)
        return result

    # ----------------------------------------------------------- experiments
    def create_experiment(self, config: ExperimentConfig) -> dict:
        get_spec(config.model)
        return self.store.create_experiment(config.model_dump(mode="json"))

    def run_experiment(self, eid: str) -> Job:
        exp = self.store.experiment(eid)
        config = exp["configuration"]

        def done(job: Job) -> None:
            if job.status == "completed":
                self.store.record_run(eid, job.result)
            else:
                self.store.set_experiment_status(eid, job.status, error=job.error)

        job = self.scheduler.submit("run_experiment", {"config": config}, on_done=done,
                                    meta={"experiment_id": eid, "name": exp["name"]})
        self.store.set_experiment_status(eid, "queued" if job.status == "queued" else "running",
                                         job_id=job.id)
        return job

    def run_arrays(self, run: dict) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        arrays, meta = {}, {}
        for name, digest in run["artifact_refs"].items():
            art = self.store.artifact(digest)
            arrays[name] = self.artifacts.get(art["relative_path"])
            meta[name] = art
        return arrays, meta

    def export(self, eid: str, run_id: str | None = None) -> tuple[str, bytes]:
        exp = self.store.experiment(eid)
        if not exp["runs"]:
            raise NotFound("This experiment has no completed run to export.")
        rid = run_id or exp["runs"][0]["id"]
        run = self.store.run(rid)
        if run["experiment_id"] != eid:
            raise InvalidInput("Run does not belong to this experiment")
        arrays, meta = self.run_arrays(run)
        manifest = build_manifest(exp, run, arrays, meta, self.store.annotations(eid))
        return f"{exp['id']}_{rid}.zip", write_zip(manifest, arrays)

    def manifest_for_run(self, rid: str) -> tuple[dict, dict]:
        run = self.store.run(rid)
        exp = self.store.experiment(run["experiment_id"])
        arrays, meta = self.run_arrays(run)
        return build_manifest(exp, run, arrays, meta), arrays

    def compare(self, run_a: str, run_b: str) -> dict:
        ma, aa = self.manifest_for_run(run_a)
        mb, ab = self.manifest_for_run(run_b)
        return compare_runs(ma, aa, mb, ab)

    def tensor(self, rid: str, name: str, layer: int | None = None, head: int | None = None) -> dict:
        """Read one stored array (optionally a layer/head slice), or compute attention lazily."""
        run = self.store.run(rid)
        if name == "attention":
            exp = self.store.experiment(run["experiment_id"])
            cfg = exp["configuration"]
            prompt = cfg.get("prompt") or cfg.get("corrupt_prompt")
            return self.sync("attention", {
                "model": cfg["model"], "prompt": prompt, "prepend_bos": cfg["prepend_bos"],
                "device": cfg["device"], "dtype": cfg["dtype"],
                "layer": layer or 0, "head": head,
            })
        if name not in run["artifact_refs"]:
            raise NotFound(f"Run {rid} has no array '{name}'. Available: {sorted(run['artifact_refs'])}")
        art = self.store.artifact(run["artifact_refs"][name])
        arr = self.artifacts.get(art["relative_path"])
        if layer is not None:
            arr = arr[layer]
        if head is not None:
            arr = arr[head]
        return {"name": name, "shape": list(arr.shape), "dtype": str(arr.dtype), "data": arr.tolist()}

    # ---------------------------------------------------------------- suites
    def start_suite(self, definition: dict) -> dict:
        """Validate every case, record the suite, then run cases one by one in the background."""
        if self._suites:
            raise InvalidInput("A suite is already running; cancel it or wait for it to finish.")
        defn = SuiteDefinition(**definition)
        cases = expand(defn)
        for _, config, _ in cases:
            get_spec(config.model)
        sid = self.store.create_suite(defn.name, defn.model_dump(mode="json"), [n for n, _, _ in cases])
        runner = SuiteRunner(self, sid, cases)
        self._suites[sid] = runner
        runner.start()
        return self.suite(sid)

    def suite(self, sid: str) -> dict:
        d = self.store.suite(sid)
        d["aggregate"] = aggregate(d["cases"])
        return d

    def cancel_suite(self, sid: str) -> dict:
        self.store.suite(sid)
        runner = self._suites.get(sid)
        if runner is None:
            raise InvalidInput(f"Suite {sid} is not running")
        runner.cancel()
        return self.suite(sid)

    def wait_suite(self, sid: str, timeout: float | None = None) -> dict:
        runner = self._suites.get(sid)
        if runner is not None:
            runner.thread.join(timeout)
        return self.suite(sid)

    def _suite_finished(self, sid: str) -> None:
        self._suites.pop(sid, None)
