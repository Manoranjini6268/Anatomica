"""Crash tests against the real isolated worker process (fixture model, runs in CI).

These kill the inference worker or the whole server process and check that jobs end in a
terminal state, nothing is recorded as complete, and the system recovers.
"""

import os
import socket
import subprocess
import sys
import time

import httpx
import psutil
import pytest

from .conftest import PATCH_CFG


@pytest.fixture()
def proc_wb(settings, monkeypatch):
    from anatomica.workbench import Workbench

    monkeypatch.setenv("ANATOMICA_TEST_HOOKS", "1")  # inherited by the spawned worker
    wb = Workbench(settings, isolated_worker=True)
    yield wb
    wb.close()


def _wait_for(pred, timeout=60.0, every=0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        value = pred()
        if value:
            return value
        time.sleep(every)
    raise AssertionError("condition not met in time")


def _kill(pid: int) -> None:
    psutil.Process(pid).kill()


def test_worker_killed_mid_job_fails_job_and_restarts(proc_wb):
    wb = proc_wb
    load = wb.load_model("fixture-tiny")
    assert wb.scheduler.wait(load.id, timeout=120).status == "completed"
    assert wb.loaded["model_id"] == "fixture-tiny"
    old_pid = wb.scheduler.executor.pid()

    victim = wb.scheduler.submit("debug_sleep", {"seconds": 60})
    queued = wb.scheduler.submit("tokenize", {"model": "fixture-tiny", "prompt": "the cat"})
    _wait_for(lambda: wb.scheduler.get(victim.id).progress)
    _kill(old_pid)

    job = wb.scheduler.wait(victim.id, timeout=60)
    assert job.status == "failed"
    assert job.error["code"] == "worker_crashed"
    assert job.error["details"]["exit_code"] is not None
    assert job.result is None
    # The job queued behind the crashed one runs on the restarted worker.
    after = wb.scheduler.wait(queued.id, timeout=120)
    assert after.status == "completed", after.error
    new_pid = wb.scheduler.executor.pid()
    assert new_pid != old_pid and wb.scheduler.executor.alive()
    # Nothing still claims the model is loaded in the old process.
    assert wb.loaded is None
    assert not any(m["loaded"] for m in wb.models())


def test_worker_killed_while_idle_is_replaced(proc_wb):
    wb = proc_wb
    wb.sync("tokenize", {"model": "fixture-tiny", "prompt": "the cat"})
    old_pid = wb.scheduler.executor.pid()
    _kill(old_pid)
    _wait_for(lambda: wb.scheduler.executor.pid() != old_pid and wb.scheduler.executor.alive())
    res = wb.sync("forward", {"model": "fixture-tiny", "prompt": "the capital of France is", "top_k": 3})
    assert len(res["top_k"]) == 3


def test_repeated_crashes_keep_recovering(proc_wb):
    wb = proc_wb
    for _ in range(3):
        job = wb.scheduler.submit("debug_sleep", {"seconds": 60})
        _wait_for(lambda j=job: wb.scheduler.get(j.id).progress)
        _kill(wb.scheduler.executor.pid())
        assert wb.scheduler.wait(job.id, timeout=60).error["code"] == "worker_crashed"
    from anatomica.schemas import ExperimentConfig

    exp = wb.create_experiment(ExperimentConfig(**PATCH_CFG))
    job = wb.scheduler.wait(wb.run_experiment(exp["id"]).id, timeout=120)
    assert job.status == "completed", job.error
    assert len(wb.store.experiment(exp["id"])["runs"]) == 1


def test_debug_jobs_disabled_without_test_hooks(workbench, monkeypatch):
    monkeypatch.delenv("ANATOMICA_TEST_HOOKS", raising=False)
    job = workbench.scheduler.wait(workbench.scheduler.submit("debug_sleep", {"seconds": 1}).id, timeout=30)
    assert job.status == "failed" and job.error["code"] == "invalid_input"


# ------------------------------------------------------------------- whole server
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(home, port):
    env = {**os.environ, "ANATOMICA_TEST_HOOKS": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "anatomica.cli", "--home", str(home), "serve", "--port", str(port)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"

    def up():
        try:
            return httpx.get(base + "/health", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    _wait_for(up, timeout=120, every=0.3)
    return proc, base


def _tree(proc: subprocess.Popen) -> list[psutil.Process]:
    try:
        root = psutil.Process(proc.pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def _cmd(p: psutil.Process) -> str:
    try:
        return " ".join(p.cmdline())
    except psutil.Error:
        return ""


def _workers(proc: subprocess.Popen) -> list[psutil.Process]:
    return [p for p in _tree(proc) if "spawn_main" in _cmd(p)]


def _hard_kill_server(proc: subprocess.Popen) -> None:
    """Kill the server interpreter (and a venv launcher in front of it) without touching its worker.

    On Windows a venv's python.exe is a launcher whose child is the real interpreter.
    """
    servers = [p for p in _tree(proc) if "anatomica.cli" in _cmd(p) and "spawn_main" not in _cmd(p)]
    for p in reversed(servers):  # innermost (real interpreter) first
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    proc.wait(timeout=30)


def _stop(proc: subprocess.Popen) -> None:
    procs = _tree(proc)
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=10)


def test_hard_killed_server_orphans_no_worker_and_recovers(tmp_path):
    home = tmp_path / "home"
    port = _free_port()
    server, base = _serve(home, port)
    try:
        r = httpx.post(base + "/tokenize", json={"model": "fixture-tiny", "prompt": "the cat"}, timeout=60)
        assert r.status_code == 200
        exp = httpx.post(base + "/experiments", json=PATCH_CFG, timeout=10).json()
        workers = _workers(server)
        assert workers, "expected an inference worker child process"
    except BaseException:
        _stop(server)
        raise
    _hard_kill_server(server)  # no shutdown hooks run
    # The orphaned worker notices its parent is gone and exits on its own.
    gone, alive = psutil.wait_procs(workers, timeout=20)
    assert not alive, f"worker(s) still running after the server died: {[p.pid for p in alive]}"

    server, base = _serve(home, port)
    try:
        listed = httpx.get(base + "/experiments", timeout=10).json()["experiments"]
        assert any(e["id"] == exp["id"] for e in listed)
        job = httpx.post(f"{base}/experiments/{exp['id']}/run", timeout=10).json()
        httpx.get(f"{base}/jobs/{job['id']}/events", timeout=120)
        assert httpx.get(f"{base}/jobs/{job['id']}", timeout=10).json()["status"] == "completed"
    finally:
        _stop(server)
