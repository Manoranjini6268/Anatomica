"""Bounded job scheduler (A6, A7).

Jobs wait in a bounded FIFO and are dispatched to the executor one at a time (v1 has a
single inference worker). Every job ends in exactly one terminal state: ``completed``,
``failed`` or ``cancelled``; only ``completed`` jobs carry results.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from .errors import Cancelled, NotFound, QueueFull

TERMINAL = {"completed", "failed", "cancelled"}


@dataclass
class Job:
    id: str
    kind: str
    payload: dict
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: dict | None = None
    result: dict | None = None
    error: dict | None = None
    events: list[dict] = field(default_factory=list)
    on_done: Callable[["Job"], None] | None = None
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "progress": self.progress,
            "error": self.error,
            "meta": self.meta,
        }


class Scheduler:
    def __init__(self, executor_factory, max_queued: int = 8, history: int = 200):
        self._cond = threading.Condition()
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque(maxlen=history)
        self._pending: deque[str] = deque()
        self._running: str | None = None
        self.max_queued = max_queued
        self.listeners: list[Callable[[Job], None]] = []  # called once per terminal job
        self.executor = executor_factory(self._on_event)

    # --------------------------------------------------------------- public
    def submit(self, kind: str, payload: dict, on_done=None, meta: dict | None = None) -> Job:
        with self._cond:
            if len(self._pending) >= self.max_queued:
                raise QueueFull(
                    f"{len(self._pending)} jobs are already queued (limit {self.max_queued}). "
                    "Wait for them to finish or cancel some.",
                )
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, payload=payload,
                      on_done=on_done, meta=meta or {})
            self._jobs[job.id] = job
            if len(self._order) == self._order.maxlen:
                old = self._order[0]
                if self._jobs.get(old) and self._jobs[old].status in TERMINAL:
                    self._jobs.pop(old, None)
            self._order.append(job.id)
            self._pending.append(job.id)
            job.events.append({"type": "queued", "t": time.time()})
            self._dispatch_locked()
            self._cond.notify_all()
            return job

    def get(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise NotFound(f"Job {job_id} not found")
        return job

    def running(self) -> Job | None:
        """The job currently on the worker, if any."""
        job_id = self._running
        return self._jobs.get(job_id) if job_id else None

    def list(self) -> list[dict]:
        return [self._jobs[j].summary() for j in reversed(self._order) if j in self._jobs]

    def cancel(self, job_id: str) -> Job:
        with self._cond:
            job = self.get(job_id)
            if job.status in TERMINAL:
                return job
            if job_id in self._pending:
                self._pending.remove(job_id)
                self._finish_locked(job, "cancelled", error=Cancelled("Cancelled while queued").to_dict())
            else:
                job.events.append({"type": "cancel_requested", "t": time.time()})
                self.executor.cancel(job_id)
            self._cond.notify_all()
            return job

    def wait(self, job_id: str, timeout: float | None = None) -> Job:
        deadline = None if timeout is None else time.time() + timeout
        with self._cond:
            job = self.get(job_id)
            while job.status not in TERMINAL:
                remaining = None if deadline is None else deadline - time.time()
                if remaining is not None and remaining <= 0:
                    break
                self._cond.wait(timeout=remaining if remaining is not None else 1.0)
            return job

    def run(self, kind: str, payload: dict, timeout: float | None = None) -> dict:
        """Submit and block until finished; raise on failure. Convenience for sync calls."""
        from .errors import AnatomicaError

        job = self.wait(self.submit(kind, payload).id, timeout)
        if job.status == "completed":
            return job.result or {}
        err = job.error or {"code": "error", "message": f"Job ended as {job.status}"}
        exc = AnatomicaError(err.get("message", "Job failed"), **(err.get("details") or {}))
        exc.code = err.get("code", "error")
        from . import errors as E

        for cls in (E.InvalidInput, E.NotFound, E.ResourceLimit, E.QueueFull, E.Cancelled,
                    E.OutOfMemory, E.WorkerCrashed):
            if cls.code == exc.code:
                exc.http_status = cls.http_status
        raise exc

    def shutdown(self) -> None:
        self.executor.shutdown()

    # -------------------------------------------------------------- internal
    def _dispatch_locked(self) -> None:
        if self._running is None and self._pending:
            job_id = self._pending.popleft()
            job = self._jobs[job_id]
            self._running = job_id
            job.status = "running"
            job.started_at = time.time()
            self.executor.submit(job_id, job.kind, job.payload)

    def _finish_locked(self, job: Job, status: str, result=None, error=None) -> None:
        job.status = status
        job.result = result
        job.error = error
        job.finished_at = time.time()
        job.events.append({"type": status, "t": job.finished_at,
                           **({"error": error} if error else {})})
        for listener in self.listeners:
            try:
                listener(job)
            except Exception:  # noqa: BLE001 - a listener must never break job bookkeeping
                pass
        if job.on_done is not None:
            try:
                job.on_done(job)
            except Exception as exc:  # noqa: BLE001 - recording failure must not hang job
                job.status = "failed"
                job.error = {"code": "error", "message": f"Recording result failed: {exc}"}
                job.events.append({"type": "failed", "t": time.time(), "error": job.error})

    def _on_event(self, job_id: str, event: dict) -> None:
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return
            event = {**event, "t": time.time()}
            etype = event["type"]
            if etype == "progress":
                job.progress = {k: event[k] for k in ("done", "total", "message")}
                job.events.append(event)
            elif etype == "started":
                job.events.append(event)
            elif etype == "result":
                self._finish_locked(job, "completed", result=event["result"])
            elif etype == "error":
                err = event["error"]
                status = "cancelled" if err.get("code") == "cancelled" else "failed"
                self._finish_locked(job, status, error=err)
            if etype in ("result", "error") and self._running == job_id:
                self._running = None
                self._dispatch_locked()
            self._cond.notify_all()
