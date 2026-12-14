"""Opt-in RAM stress and crash tests on GPT-2 small in the isolated worker process.

    ANATOMICA_STRESS=1 pytest -s tests/test_stress_gpt2.py

Needs the GPT-2 weights (downloaded on first use, ~550 MB) and about 2 GB of free RAM.
Prints measured numbers as ``STRESS {...}`` lines; docs/benchmarks.md records them.
"""

import json
import os
import threading
import time

import httpx
import psutil
import pytest

from anatomica.schemas import ExperimentConfig

from .test_worker_process import _free_port, _hard_kill_server, _serve, _stop, _wait_for, _workers

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ANATOMICA_STRESS") != "1", reason="set ANATOMICA_STRESS=1"),
]

MODEL = "gpt2-small"
RSS_LIMIT_MB = 6144  # PRD release goal: max worker RSS under 6 GB in the default configuration
LEAK_LIMIT_MB = 200  # RSS growth allowed between repeated identical sweeps


def report(**kw) -> None:
    print("STRESS " + json.dumps(kw, default=str), flush=True)


class RssSampler:
    """Samples the worker's resident set size every 50 ms, following worker restarts."""

    def __init__(self, executor):
        self.executor = executor
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                rss = psutil.Process(self.executor.pid()).memory_info().rss / 2**20
                self.peak_mb = max(self.peak_mb, rss)
            except psutil.Error:
                pass
            time.sleep(0.05)

    def now_mb(self) -> float:
        return psutil.Process(self.executor.pid()).memory_info().rss / 2**20

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)


@pytest.fixture()
def wb(settings, monkeypatch):
    from anatomica.workbench import Workbench

    monkeypatch.setenv("ANATOMICA_TEST_HOOKS", "1")
    w = Workbench(settings, isolated_worker=True)
    yield w
    w.close()


def _long_pair(wb, target_len: int) -> tuple[str, str]:
    """Clean/corrupted prompts of exactly ``target_len`` tokens (BOS included) differing in one token."""
    # " Paris" is one GPT-2 token, so each repetition adds exactly one token; prompts longer than
    # max_seq_len are rejected, so grow from short rather than trimming from long.
    base = "The capital of France is"
    n_base = len(wb.sync("tokenize", {"model": MODEL, "prompt": "Paris " + base})["tokens"])
    clean = "Paris" + " Paris" * (target_len - n_base) + " " + base
    n = len(wb.sync("tokenize", {"model": MODEL, "prompt": clean})["tokens"])
    assert n == target_len, (n, target_len)
    return clean, clean[: -len("France is")] + "Italy is"


def _run(wb, **cfg) -> dict:
    exp = wb.create_experiment(ExperimentConfig(model=MODEL, **cfg))
    job = wb.scheduler.wait(wb.run_experiment(exp["id"]).id, timeout=1800)
    assert job.status == "completed", job.error
    return wb.store.experiment(exp["id"])


def _status(wb) -> dict:
    return wb.scheduler.run("worker_status", {}, timeout=60)


def test_gpt2_memory_stress(wb):
    seq = wb.settings.max_seq_len
    budget = wb.settings.max_cache_mb * 2**20
    with RssSampler(wb.scheduler.executor) as rss:
        load = wb.scheduler.wait(wb.load_model(MODEL).id, timeout=900)
        assert load.status == "completed", load.error
        loaded_mb = rss.now_mb()
        clean, corrupt = _long_pair(wb, seq)
        pair = dict(clean_prompt=clean, corrupt_prompt=corrupt, target=" Paris", alternative=" Rome")

        # Logit lens and every attention layer at the maximum sequence length.
        for _ in range(3):
            wb.sync("logit_lens", {"model": MODEL, "prompt": clean, "top_k": 10})
        for layer in range(12):
            wb.sync("attention", {"model": MODEL, "prompt": clean, "layer": layer})
            assert _status(wb)["cache_bytes"] <= budget

        # Largest default sweep (12 layers x 128 positions = 1536 cells), three times: no leak.
        after = []
        for i in range(3):
            t0 = time.perf_counter()
            exp = _run(wb, name=f"stress sweep {i}", kind="patching", hook="resid_pre", **pair)
            after.append(rss.now_mb())
            report(step="sweep_resid_pre_12x128", i=i, seconds=round(time.perf_counter() - t0, 1),
                   rss_mb=round(after[-1]), runs=len(exp["runs"]))
        # RSS after a sweep swings by hundreds of MB as the allocator returns and reclaims memory
        # (measured 1655 -> 912 -> 1365 MB), so compare the end of the series with its start:
        # a leak shows up as sustained growth, not as one noisy step.
        assert after[-1] - after[0] < LEAK_LIMIT_MB, after

        _run(wb, name="stress z ablation", kind="ablation", hook="z", prompt=clean, target=" Paris",
             alternative=" Rome")
        t0 = time.perf_counter()
        _run(wb, name="stress circuit", kind="circuit", hook="z", top_heads=8, max_edges=24, **pair)
        report(step="circuit_128_tokens", seconds=round(time.perf_counter() - t0, 1), rss_mb=round(rss.now_mb()))

        # A tiny cache budget is respected while attention keeps being requested.
        wb.update_settings({"max_cache_mb": 1})
        for layer in range(12):
            wb.sync("attention", {"model": MODEL, "prompt": clean, "layer": layer})
            assert _status(wb)["cache_bytes"] <= 1 * 2**20
        wb.update_settings({"max_cache_mb": 512})

        # Limits fail fast with explanations instead of exhausting memory.
        too_long = clean + " and" * 10
        with pytest.raises(Exception) as err:
            wb.sync("forward", {"model": MODEL, "prompt": too_long})
        assert getattr(err.value, "code", "") in ("invalid_input", "resource_limit")
        wb.update_settings({"max_sweep_cells": 1000})
        exp = wb.create_experiment(ExperimentConfig(model=MODEL, name="too big", kind="patching",
                                                    hook="resid_pre", **pair))
        job = wb.scheduler.wait(wb.run_experiment(exp["id"]).id, timeout=120)
        assert job.status == "failed" and job.error["code"] == "resource_limit"
        assert wb.store.experiment(exp["id"])["runs"] == []
        wb.update_settings({"max_sweep_cells": 4096})

        cleared = wb.scheduler.run("clear_cache", {}, timeout=60)
        assert _status(wb)["cache_bytes"] == 0
        wb.unload()
        unloaded_mb = rss.now_mb()
        wb.update_settings({"memory_budget_mb": 300})
        refused = wb.scheduler.wait(wb.load_model(MODEL).id, timeout=120)
        assert refused.status == "failed" and refused.error["code"] == "resource_limit"
        assert "memory budget" in refused.error["message"]
        wb.update_settings({"memory_budget_mb": 6144})

    report(step="summary", load_seconds=load.result["load_seconds"], loaded_rss_mb=round(loaded_mb),
           peak_rss_mb=round(rss.peak_mb), rss_after_sweeps_mb=[round(x) for x in after],
           rss_after_unload_mb=round(unloaded_mb), cache_freed_bytes=cleared["freed_bytes"])
    assert rss.peak_mb < RSS_LIMIT_MB


def _artifact_files(wb) -> set[str]:
    root = wb.settings.artifact_dir
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} if root.exists() else set()


def test_gpt2_worker_killed_mid_sweep(wb):
    assert wb.scheduler.wait(wb.load_model(MODEL).id, timeout=900).status == "completed"
    clean, corrupt = _long_pair(wb, wb.settings.max_seq_len)
    cfg = ExperimentConfig(model=MODEL, name="killed sweep", kind="patching", hook="resid_pre",
                           clean_prompt=clean, corrupt_prompt=corrupt, target=" Paris", alternative=" Rome")
    exp = wb.create_experiment(cfg)
    before = _artifact_files(wb)
    job = wb.run_experiment(exp["id"])
    _wait_for(lambda: (wb.scheduler.get(job.id).progress or {}).get("done", 0) >= 2, timeout=600)
    progress = dict(wb.scheduler.get(job.id).progress)
    old_pid = wb.scheduler.executor.pid()
    psutil.Process(old_pid).kill()

    job = wb.scheduler.wait(job.id, timeout=120)
    assert job.status == "failed" and job.error["code"] == "worker_crashed"
    stored = wb.store.experiment(exp["id"])
    assert stored["status"] == "failed" and stored["error"]["code"] == "worker_crashed"
    assert stored["runs"] == []
    assert _artifact_files(wb) == before, "a killed sweep must not publish artifacts"
    assert wb.loaded is None
    report(step="killed_mid_sweep", progress=progress, old_pid=old_pid, new_pid=wb.scheduler.executor.pid())

    # Re-running the same experiment on the restarted worker works and records exactly one run.
    t0 = time.perf_counter()
    job = wb.scheduler.wait(wb.run_experiment(exp["id"]).id, timeout=1800)
    assert job.status == "completed", job.error
    assert len(wb.store.experiment(exp["id"])["runs"]) == 1
    report(step="rerun_after_crash", seconds=round(time.perf_counter() - t0, 1))


def test_gpt2_worker_killed_during_load(wb):
    job = wb.load_model(MODEL)
    _wait_for(lambda: wb.scheduler.get(job.id).progress, timeout=120)
    time.sleep(1.0)  # inside ModelAdapter.load
    psutil.Process(wb.scheduler.executor.pid()).kill()
    job = wb.scheduler.wait(job.id, timeout=120)
    assert job.status == "failed" and job.error["code"] == "worker_crashed"
    assert wb.loaded is None
    again = wb.scheduler.wait(wb.load_model(MODEL).id, timeout=900)
    assert again.status == "completed", again.error
    assert wb.loaded["model_id"] == MODEL


def test_gpt2_server_killed_mid_run(tmp_path):
    home = tmp_path / "home"
    port = _free_port()
    server, base = _serve(home, port)
    try:
        load = httpx.post(base + "/models/load", json={"model": MODEL}, timeout=30).json()
        httpx.get(f"{base}/jobs/{load['id']}/events", timeout=900)
        filler = "Paris is a large city with many museums, parks and cafes. " * 8
        cfg = {"model": MODEL, "name": "server killed", "kind": "patching", "hook": "resid_pre",
               "clean_prompt": filler + "The capital of France is",
               "corrupt_prompt": filler + "The capital of Italy is", "target": " Paris", "alternative": " Rome"}
        exp = httpx.post(base + "/experiments", json=cfg, timeout=30).json()
        job = httpx.post(f"{base}/experiments/{exp['id']}/run", timeout=30).json()
        _wait_for(lambda: (httpx.get(f"{base}/jobs/{job['id']}", timeout=10).json().get("progress")
                           or {}).get("done", 0) >= 1, timeout=600, every=0.2)
        assert httpx.get(f"{base}/experiments/{exp['id']}", timeout=10).json()["status"] == "running"
        workers = _workers(server)
    except BaseException:
        _stop(server)
        raise
    _hard_kill_server(server)
    t0 = time.time()
    gone, alive = psutil.wait_procs(workers, timeout=30)
    assert not alive, "worker kept running a sweep for a dead server"
    report(step="orphan_worker_exit", seconds=round(time.time() - t0, 1))

    server, base = _serve(home, port)
    try:
        got = httpx.get(f"{base}/experiments/{exp['id']}", timeout=10).json()
        assert got["status"] == "failed" and got["error"]["code"] == "interrupted"
        assert got["runs"] == []
    finally:
        _stop(server)
