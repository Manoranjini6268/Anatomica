"""Executors run engine jobs either in an isolated worker process or in-process (tests).

Both deliver events through the same callback: ``on_event(job_id, event_dict)`` with
event types ``started``, ``progress``, ``result`` and ``error``.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import threading
import traceback
from collections.abc import Callable

from .errors import Cancelled, WorkerCrashed, classify_exception
from .settings import Settings

EventFn = Callable[[str, dict], None]


def _run_job(engine, job_id: str, kind: str, payload: dict, emit, is_cancelled) -> None:
    emit(job_id, {"type": "started"})

    def progress(done: int, total: int, message: str = "") -> None:
        emit(job_id, {"type": "progress", "done": done, "total": total, "message": message})

    try:
        result = engine.execute(kind, payload, progress=progress,
                                cancelled=lambda: is_cancelled(job_id))
        emit(job_id, {"type": "result", "result": result})
    except BaseException as exc:  # noqa: BLE001 - every failure becomes an event
        err = classify_exception(exc)
        if isinstance(err, Cancelled):
            engine.cache.clear()  # cancellation releases cached tensors (A7)
        payload_err = err.to_dict()
        if err.code == "error":
            payload_err["traceback"] = traceback.format_exc()[-4000:]
        emit(job_id, {"type": "error", "error": payload_err})
        import gc

        gc.collect()


# --------------------------------------------------------------------- in-process
class InProcessExecutor:
    """Runs jobs on a single background thread. Used by tests and the CLI."""

    def __init__(self, settings: Settings, on_event: EventFn):
        from .engine import Engine

        self.engine = Engine(settings)
        self.on_event = on_event
        self._q: queue.Queue = queue.Queue()
        self._cancelled: set[str] = set()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="anatomica-worker")
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            job_id, kind, payload = item
            _run_job(self.engine, job_id, kind, payload, self.on_event,
                     lambda j: j in self._cancelled)

    def submit(self, job_id: str, kind: str, payload: dict) -> None:
        self._q.put((job_id, kind, payload))

    def cancel(self, job_id: str) -> None:
        self._cancelled.add(job_id)

    def alive(self) -> bool:
        return self._thread.is_alive()

    def shutdown(self) -> None:
        self._q.put(None)


# ------------------------------------------------------------------ worker process
def _parent_alive(parent_pid: int) -> bool:
    try:
        import psutil

        return psutil.pid_exists(parent_pid)
    except Exception:  # pragma: no cover - psutil missing: assume alive
        return True


def _worker_main(settings_json: str, req_q, evt_q, cancel_q, parent_pid: int) -> None:  # pragma: no cover
    import os

    from .engine import Engine

    engine = Engine(Settings.model_validate_json(settings_json))
    cancelled: set[str] = set()
    last_check = [0.0]

    def orphaned() -> bool:
        # A hard-killed server cannot stop its worker; the worker notices and exits instead of
        # holding a model in memory forever.
        import time as _t

        now = _t.monotonic()
        if now - last_check[0] < 1.0:
            return False
        last_check[0] = now
        return not _parent_alive(parent_pid)

    def drain() -> None:
        while True:
            try:
                cancelled.add(cancel_q.get_nowait())
            except queue.Empty:
                return

    def is_cancelled(job_id: str) -> bool:
        if orphaned():
            os._exit(3)
        drain()
        return job_id in cancelled

    def emit(job_id: str, event: dict) -> None:
        evt_q.put((job_id, event))

    while True:
        try:
            item = req_q.get(timeout=1.0)
        except queue.Empty:
            if orphaned():
                os._exit(3)
            continue
        if item is None:
            return
        job_id, kind, payload = item
        _run_job(engine, job_id, kind, payload, emit, is_cancelled)


class ProcessExecutor:
    """One isolated inference worker process with crash detection and restart."""

    def __init__(self, settings: Settings, on_event: EventFn):
        self.settings = settings
        self.on_event = on_event
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._running: str | None = None
        self._stop = False
        self._start()
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name="anatomica-events")
        self._reader.start()

    def _start(self) -> None:
        self._req = self._ctx.Queue()
        self._evt = self._ctx.Queue()
        self._cancel = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_main,
            args=(self.settings.model_dump_json(), self._req, self._evt, self._cancel, os.getpid()),
            daemon=True,
            name="anatomica-inference-worker",
        )
        self._proc.start()

    def _read_loop(self) -> None:
        while not self._stop:
            try:
                job_id, event = self._evt.get(timeout=0.5)
            except queue.Empty:
                if not self._proc.is_alive() and not self._stop:
                    self._handle_crash()
                continue
            except (EOFError, OSError):
                if not self._stop:
                    self._handle_crash()
                continue
            if event["type"] in ("result", "error"):
                with self._lock:
                    if self._running == job_id:
                        self._running = None
            self.on_event(job_id, event)

    def _handle_crash(self) -> None:
        code = self._proc.exitcode
        with self._lock:
            job_id, self._running = self._running, None
            self._start()
        if job_id is not None:
            err = WorkerCrashed(
                f"The inference worker exited unexpectedly (exit code {code}); this often means "
                "the OS killed it for using too much memory. The worker was restarted and the "
                "loaded model was released.",
                exit_code=code,
            )
            self.on_event(job_id, {"type": "error", "error": err.to_dict()})

    def submit(self, job_id: str, kind: str, payload: dict) -> None:
        with self._lock:
            self._running = job_id
            self._req.put((job_id, kind, payload))

    def cancel(self, job_id: str) -> None:
        self._cancel.put(job_id)

    def alive(self) -> bool:
        return self._proc.is_alive()

    def pid(self) -> int | None:
        return self._proc.pid

    def shutdown(self) -> None:
        self._stop = True
        try:
            self._req.put(None)
            self._proc.join(timeout=5)
        finally:
            if self._proc.is_alive():
                self._proc.terminate()
