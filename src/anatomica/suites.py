"""Batch prompt suites (A9).

A suite is a list of experiment configs sharing defaults. Every case runs as an ordinary experiment
through the same scheduler, so each case keeps its own run, provenance and export; the suite only
links them and aggregates their metrics. Aggregates are distributions over cases, not claims.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from .errors import AnatomicaError, InvalidInput
from .schemas import ExperimentConfig

MAX_CASES = 500
_PACKAGED_EXAMPLES = Path(__file__).resolve().parent / "_examples" / "suites"
EXAMPLES_DIR = (_PACKAGED_EXAMPLES if _PACKAGED_EXAMPLES.exists()
                else Path(__file__).resolve().parents[2] / "examples" / "suites")


class SuiteDefinition(BaseModel):
    name: str = Field("suite", min_length=1, max_length=200)
    description: str = Field("", max_length=4000)
    defaults: dict = Field(default_factory=dict)
    cases: list[dict] = Field(..., min_length=1, max_length=MAX_CASES)


def expand(defn: SuiteDefinition) -> list[tuple[str, ExperimentConfig, dict]]:
    """Validate every case up front so a typo in case 20 fails before case 1 runs."""
    out = []
    for i, case in enumerate(defn.cases):
        case = dict(case)
        expect = case.pop("expect", {}) or {}
        name = case.pop("name", None) or f"{defn.name} #{i + 1}"
        try:
            config = ExperimentConfig(**{**defn.defaults, **case, "name": name})
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "case"
            raise InvalidInput(f"Case {i + 1} ({name}): {where}: {first['msg']}", case=i) from None
        unknown = set(expect) - {"clean_gt_corrupt"}
        if unknown:
            raise InvalidInput(f"Case {i + 1} ({name}): unknown expectation(s) {sorted(unknown)}", case=i)
        out.append((name, config, expect))
    return out


def check(expect: dict, baseline: float | None, source: float | None) -> str | None:
    if "clean_gt_corrupt" not in expect or baseline is None or source is None:
        return None
    return "pass" if (source > baseline) == bool(expect["clean_gt_corrupt"]) else "fail"


def _stats(values: list[float]) -> dict | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def aggregate(cases: list[dict]) -> dict:
    ok = [c for c in cases if c["status"] == "ok"]
    gaps = [c["source"] - c["baseline"] for c in ok if c["source"] is not None and c["baseline"] is not None]
    return {
        "n_cases": len(cases),
        "n_ok": len(ok),
        "n_errors": sum(c["status"] == "error" for c in cases),
        "n_cancelled": sum(c["status"] == "cancelled" for c in cases),
        "n_pending": sum(c["status"] in ("pending", "running") for c in cases),
        "n_checks_passed": sum(c["check_result"] == "pass" for c in cases),
        "n_checks_failed": sum(c["check_result"] == "fail" for c in cases),
        "clean_minus_corrupt_gap": _stats(gaps),
        "baseline_metric": _stats([c["baseline"] for c in ok if c["baseline"] is not None]),
        "delta_max": _stats([c["delta_max"] for c in ok if c["delta_max"] is not None]),
        "seconds": _stats([c["seconds"] for c in ok if c["seconds"] is not None]),
    }


def example_suites() -> list[dict]:
    """Example suites: bundled in the wheel, or examples/suites in a source checkout."""
    import json

    if not EXAMPLES_DIR.is_dir():
        return []
    out = []
    for p in sorted(EXAMPLES_DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({"file": p.name, "name": d.get("name", p.stem), "description": d.get("description", ""),
                        "n_cases": len(d.get("cases", [])), "definition": d})
        except Exception:  # noqa: BLE001 - skip unreadable files rather than fail the listing
            continue
    return out


class SuiteRunner:
    """Runs one suite's cases sequentially on a background thread."""

    def __init__(self, workbench, suite_id: str, cases: list[tuple[str, ExperimentConfig, dict]]):
        self.wb = workbench
        self.suite_id = suite_id
        self.cases = cases
        self.cancel_event = threading.Event()
        self.current_job: str | None = None
        self.thread = threading.Thread(target=self._run, name=f"suite-{suite_id}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def cancel(self) -> None:
        self.cancel_event.set()
        job = self.current_job
        if job:
            try:
                self.wb.scheduler.cancel(job)
            except AnatomicaError:
                pass

    def _run(self) -> None:
        store = self.wb.store
        try:
            for idx, (_name, config, expect) in enumerate(self.cases):
                if self.cancel_event.is_set():
                    break
                self._run_case(idx, config, expect)
            if self.cancel_event.is_set():
                store.cancel_pending_suite_cases(self.suite_id)
                store.finish_suite(self.suite_id, "cancelled")
            else:
                store.finish_suite(self.suite_id, "completed")
        except Exception as exc:  # noqa: BLE001 - record, never leave a suite "running"
            store.cancel_pending_suite_cases(self.suite_id)
            store.finish_suite(self.suite_id, "failed", {"code": "error", "message": str(exc)})
        finally:
            self.wb._suite_finished(self.suite_id)

    def _run_case(self, idx: int, config: ExperimentConfig, expect: dict) -> None:
        store = self.wb.store
        t0 = time.perf_counter()
        try:
            exp = self.wb.create_experiment(config)
            store.update_suite_case(self.suite_id, idx, status="running", experiment_id=exp["id"])
            job = self.wb.run_experiment(exp["id"])
            self.current_job = job.id
            while job.status not in ("completed", "failed", "cancelled"):
                if self.cancel_event.is_set():
                    self.wb.scheduler.cancel(job.id)
                job = self.wb.scheduler.wait(job.id, timeout=0.5)
        except AnatomicaError as exc:
            store.update_suite_case(self.suite_id, idx, status="error", error=exc.to_dict())
            return
        finally:
            self.current_job = None
        if job.status == "cancelled":
            store.update_suite_case(self.suite_id, idx, status="cancelled")
            return
        if job.status != "completed":
            store.update_suite_case(self.suite_id, idx, status="error", error=job.error)
            return
        run = store.experiment(exp["id"])["runs"][0]
        run = store.run(run["id"])
        s = run["summary"]
        baseline = run["baseline_metric"]
        source = s.get("source_metric")
        store.update_suite_case(
            self.suite_id, idx, status="ok", run_id=run["id"], baseline=baseline, source=source,
            delta_max=s.get("delta_max"), seconds=round(time.perf_counter() - t0, 3),
            check_result=check(expect, baseline, source),
        )
