import threading

import numpy as np
import pytest

from anatomica.artifacts import ArtifactStore
from anatomica.errors import QueueFull
from anatomica.jobs import Scheduler
from anatomica.provenance import missing_provenance
from anatomica.schemas import ExperimentConfig
from anatomica.store import Store

from .conftest import PATCH_CFG


def test_artifact_roundtrip_and_atomicity(tmp_path):
    store = ArtifactStore(tmp_path)
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    ref = store.put(arr)
    assert ref["shape"] == [3, 4] and ref["dtype"] == "float32"
    np.testing.assert_array_equal(store.get(ref["relative_path"]), arr)
    assert store.put(arr)["hash"] == ref["hash"]  # content addressed
    assert not list(tmp_path.rglob("*.tmp"))
    with pytest.raises(ValueError):
        store.get("../../etc/passwd")


def test_store_recovers_interrupted_experiments(tmp_path):
    db = Store(tmp_path / "db.sqlite3")
    cfg = ExperimentConfig(**PATCH_CFG).model_dump(mode="json")
    exp = db.create_experiment(cfg)
    db.set_experiment_status(exp["id"], "running", job_id="j1")
    db.close()
    db2 = Store(tmp_path / "db.sqlite3")
    e = db2.experiment(exp["id"])
    assert e["status"] == "failed" and e["error"]["code"] == "interrupted"
    assert e["runs"] == []


class _BlockingExecutor:
    def __init__(self, on_event):
        self.on_event = on_event
        self.submitted = []
        self.cancelled = []

    def submit(self, job_id, kind, payload):
        self.submitted.append(job_id)

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        self.on_event(job_id, {"type": "error", "error": {"code": "cancelled", "message": "x"}})

    def shutdown(self):
        pass


def test_scheduler_bounds_queue_and_runs_one_at_a_time():
    sched = Scheduler(_BlockingExecutor, max_queued=2)
    j1 = sched.submit("noop", {})
    j2 = sched.submit("noop", {})
    j3 = sched.submit("noop", {})
    assert sched.executor.submitted == [j1.id]
    with pytest.raises(QueueFull):
        sched.submit("noop", {})
    sched.cancel(j2.id)  # queued -> cancelled without touching the worker
    assert j2.status == "cancelled" and sched.executor.cancelled == []
    sched._on_event(j1.id, {"type": "result", "result": {"ok": 1}})
    assert j1.status == "completed" and j1.result == {"ok": 1}
    assert sched.executor.submitted == [j1.id, j3.id]
    sched.cancel(j3.id)
    assert j3.status == "cancelled" and j3.result is None


def test_workbench_run_records_complete_provenance(workbench):
    exp = workbench.create_experiment(ExperimentConfig(**PATCH_CFG))
    job = workbench.scheduler.wait(workbench.run_experiment(exp["id"]).id, timeout=120)
    assert job.status == "completed", job.error
    exp = workbench.store.experiment(exp["id"])
    assert exp["status"] == "completed" and len(exp["runs"]) == 1
    run = workbench.store.run(exp["runs"][0]["id"])
    assert missing_provenance(run["provenance"]) == []
    assert run["provenance"]["revision"] == "fixture"
    arrays, _ = workbench.run_arrays(run)
    assert arrays["delta"].shape == (2, 6)
    assert len(workbench.store.interventions(run["id"])) == 12


def test_cancelled_run_is_never_recorded(workbench):
    cfg = ExperimentConfig(**{**PATCH_CFG, "hook": "attn_out"})
    exp = workbench.create_experiment(cfg)
    workbench.settings.patch_batch_size = 1
    gate = threading.Event()
    engine = workbench.scheduler.executor.engine
    original = engine.execute

    def slow_execute(kind, payload, progress=None, cancelled=None):
        def progress2(*a):
            gate.set()
            import time

            time.sleep(0.05)
            progress(*a)

        return original(kind, payload, progress2, cancelled)

    engine.execute = slow_execute
    engine.settings.patch_batch_size = 1
    job = workbench.run_experiment(exp["id"])
    gate.wait(60)
    workbench.scheduler.cancel(job.id)
    job = workbench.scheduler.wait(job.id, timeout=60)
    assert job.status == "cancelled"
    exp = workbench.store.experiment(exp["id"])
    assert exp["status"] == "cancelled" and exp["runs"] == []
    assert engine.cache.nbytes == 0


def test_export_bundle_reproduces(workbench, tmp_path):
    from anatomica.exporting import compare_runs, read_bundle

    exp = workbench.create_experiment(ExperimentConfig(**PATCH_CFG))
    workbench.scheduler.wait(workbench.run_experiment(exp["id"]).id, timeout=120)
    name, data = workbench.export(exp["id"])
    path = tmp_path / name
    path.write_bytes(data)
    manifest, arrays = read_bundle(path)
    assert manifest["provenance_complete"] is True
    assert set(arrays) >= {"delta", "metric", "top_ids", "input_ids", "source_ids"}

    exp2 = workbench.create_experiment(ExperimentConfig(**PATCH_CFG))
    workbench.scheduler.wait(workbench.run_experiment(exp2["id"]).id, timeout=120)
    m2, a2 = workbench.manifest_for_run(workbench.store.experiment(exp2["id"])["runs"][0]["id"])
    assert compare_runs(manifest, arrays, m2, a2)["status"] == "reproduced"

    exp3 = workbench.create_experiment(ExperimentConfig(**{**PATCH_CFG, "hook": "mlp_out"}))
    workbench.scheduler.wait(workbench.run_experiment(exp3["id"]).id, timeout=120)
    rid3 = workbench.store.experiment(exp3["id"])["runs"][0]["id"]
    m3, a3 = workbench.manifest_for_run(rid3)
    cmp = compare_runs(manifest, arrays, m3, a3)
    assert cmp["status"] == "different_setup" and "hook" in cmp["config_diff"]


def test_sweep_cell_limit(workbench):
    from anatomica.errors import ResourceLimit

    workbench.scheduler.executor.engine.settings.max_sweep_cells = 3
    with pytest.raises(Exception) as info:
        workbench.scheduler.run("run_experiment", {"config": PATCH_CFG}, timeout=60)
    assert getattr(info.value, "code", None) == ResourceLimit.code


def test_system_does_not_queue_behind_running_job(workbench):
    import threading as th

    workbench.system()  # prime the cached worker status
    engine = workbench.scheduler.executor.engine
    original = engine.execute
    release = th.Event()

    def blocking(kind, payload, progress=None, cancelled=None):
        if kind == "tokenize":
            release.wait(30)
        return original(kind, payload, progress, cancelled)

    engine.execute = blocking
    job = workbench.scheduler.submit("tokenize", {"model": "fixture-tiny", "prompt": "the cat"})
    try:
        info = workbench.system()  # must return immediately
        assert info["worker"]["busy"] is True
        assert info["worker"]["running_job"]["id"] == job.id
    finally:
        release.set()
    assert workbench.scheduler.wait(job.id, timeout=30).status == "completed"
    assert workbench.system()["worker"]["busy"] is False


def test_suite_left_running_is_failed_on_restart(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    sid = store.create_suite("s", {"cases": [{}, {}]}, ["a", "b"])
    store.update_suite_case(sid, 0, status="ok", baseline=1.0, source=2.0)
    store.update_suite_case(sid, 1, status="running")
    store.close()
    store = Store(tmp_path / "db.sqlite")  # simulated crash + restart
    s = store.suite(sid)
    assert s["status"] == "failed" and s["error"]["code"] == "interrupted"
    assert [c["status"] for c in s["cases"]] == ["ok", "cancelled"]
    store.close()


def test_update_settings_trims_cache_through_the_worker(workbench):
    body = {"model": "fixture-tiny", "prompt": "the capital of France is"}
    workbench.sync("attention", {**body, "layer": 0})
    engine = workbench.scheduler.executor.engine
    big = np.zeros(2 * 2**20, dtype=np.uint8)  # 2 MB entry, under the default 512 MB budget
    engine.cache.put(("test", "big"), big)
    assert engine.cache.nbytes > 2**20
    workbench.update_settings({"max_cache_mb": 1})
    assert workbench.system()["worker"]["cache_bytes"] <= 2**20
