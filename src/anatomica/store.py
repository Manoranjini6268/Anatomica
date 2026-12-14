"""SQLite experiment registry (A6).

A run row is inserted only after its job completed and its artifacts were published,
inside one transaction, so a cancelled or failed run can never look complete.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .errors import NotFound

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_revisions (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    repository TEXT NOT NULL,
    revision TEXT NOT NULL,
    tokenizer_hash TEXT,
    model_hash TEXT,
    dtype TEXT,
    device TEXT,
    capability_set TEXT,
    info TEXT,
    loaded_at REAL
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    configuration TEXT NOT NULL,
    status TEXT NOT NULL,
    seed INTEGER NOT NULL,
    environment TEXT,
    pinned INTEGER NOT NULL DEFAULT 0,
    last_job_id TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    input_ids TEXT NOT NULL,
    baseline_metric REAL,
    summary TEXT NOT NULL,
    provenance TEXT NOT NULL,
    artifact_refs TEXT NOT NULL,
    timing TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    layer INTEGER NOT NULL,
    position INTEGER,
    head INTEGER,
    hook TEXT NOT NULL,
    source TEXT NOT NULL,
    metric_delta REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    hash TEXT PRIMARY KEY,
    shape TEXT NOT NULL,
    dtype TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    bytes INTEGER
);
CREATE TABLE IF NOT EXISTS annotations (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    run_id TEXT REFERENCES runs(id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    target TEXT,
    text TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS suites (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    definition TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created_at REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS suite_cases (
    suite_id TEXT NOT NULL REFERENCES suites(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    name TEXT NOT NULL,
    experiment_id TEXT REFERENCES experiments(id) ON DELETE SET NULL,
    run_id TEXT REFERENCES runs(id) ON DELETE SET NULL,
    status TEXT NOT NULL,
    error TEXT,
    baseline REAL,
    source REAL,
    delta_max REAL,
    seconds REAL,
    check_result TEXT,
    PRIMARY KEY (suite_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_annotations_experiment ON annotations(experiment_id);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_interventions_run ON interventions(run_id);
"""


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        self.recover()

    def close(self) -> None:
        self._db.close()

    def recover(self) -> int:
        """Crash recovery: experiments left queued/running by a dead server are failed."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE experiments SET status='failed', error=?, updated_at=? "
                "WHERE status IN ('queued','running')",
                (json.dumps({"code": "interrupted",
                             "message": "The server stopped before this run finished."}),
                 time.time()),
            )
            self._db.execute(
                "UPDATE suite_cases SET status='cancelled' WHERE status IN ('pending','running') "
                "AND suite_id IN (SELECT id FROM suites WHERE status='running')")
            self._db.execute(
                "UPDATE suites SET status='failed', error=?, finished_at=? WHERE status='running'",
                (json.dumps({"code": "interrupted",
                             "message": "The server stopped before this suite finished."}), time.time()),
            )
            return cur.rowcount

    # ---------------------------------------------------------------- models
    def record_model(self, info: dict) -> None:
        rid = f"{info['model_id']}@{info['revision']}:{info['dtype']}:{info['device']}"
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO model_revisions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (rid, info["model_id"], info["repository"], info["revision"],
                 info["tokenizer_hash"], info["model_hash"], info["dtype"], info["device"],
                 json.dumps(info.get("capabilities", [])), json.dumps(info), time.time()),
            )

    def model_revisions(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM model_revisions ORDER BY loaded_at DESC").fetchall()
        return [self._model_row(r) for r in rows]

    @staticmethod
    def _model_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["capability_set"] = json.loads(d["capability_set"] or "[]")
        d["info"] = json.loads(d["info"] or "{}")
        return d

    # ----------------------------------------------------------- experiments
    def create_experiment(self, config: dict) -> dict:
        now = time.time()
        eid = _new_id("exp")
        with self._lock:
            self._db.execute(
                "INSERT INTO experiments (id,name,kind,model,configuration,status,seed,created_at,updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (eid, config["name"], config["kind"], config["model"], json.dumps(config),
                 "draft", config["seed"], now, now),
            )
        return self.experiment(eid)

    def set_experiment_status(self, eid: str, status: str, job_id: str | None = None,
                              error: dict | None = None, environment: dict | None = None) -> None:
        with self._lock:
            self._db.execute(
                "UPDATE experiments SET status=?, last_job_id=COALESCE(?, last_job_id), error=?, "
                "environment=COALESCE(?, environment), updated_at=? WHERE id=?",
                (status, job_id, json.dumps(error) if error else None,
                 json.dumps(environment) if environment else None, time.time(), eid),
            )

    def set_pinned(self, eid: str, pinned: bool) -> dict:
        with self._lock:
            self._db.execute("UPDATE experiments SET pinned=? WHERE id=?", (int(pinned), eid))
        return self.experiment(eid)

    def experiment(self, eid: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM experiments WHERE id=?", (eid,)).fetchone()
        if row is None:
            raise NotFound(f"Experiment {eid} not found")
        d = self._exp_row(row)
        d["runs"] = self.runs_for(eid)
        return d

    def experiments(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT e.*, (SELECT id FROM runs r WHERE r.experiment_id=e.id "
                "ORDER BY created_at DESC LIMIT 1) AS latest_run_id, "
                "(SELECT baseline_metric FROM runs r WHERE r.experiment_id=e.id "
                "ORDER BY created_at DESC LIMIT 1) AS latest_baseline "
                "FROM experiments e ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._exp_row(r) for r in rows]

    def delete_experiment(self, eid: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM experiments WHERE id=?", (eid,))

    @staticmethod
    def _exp_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["configuration"] = json.loads(d["configuration"])
        d["environment"] = json.loads(d["environment"]) if d.get("environment") else None
        d["error"] = json.loads(d["error"]) if d.get("error") else None
        d["pinned"] = bool(d["pinned"])
        return d

    # ------------------------------------------------------------------ runs
    def record_run(self, eid: str, result: dict) -> str:
        """Insert run + artifacts + interventions atomically; mark experiment completed."""
        rid = _new_id("run")
        now = time.time()
        refs = {name: ref["hash"] for name, ref in result["artifacts"].items()}
        with self._lock:
            try:
                self._db.execute("BEGIN")
                for ref in result["artifacts"].values():
                    self._db.execute(
                        "INSERT OR IGNORE INTO artifacts VALUES (?,?,?,?,?)",
                        (ref["hash"], json.dumps(ref["shape"]), ref["dtype"],
                         ref["relative_path"], ref.get("bytes")),
                    )
                self._db.execute(
                    "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                    (rid, eid, json.dumps(result["input_ids"]), result.get("baseline_metric"),
                     json.dumps(result["summary"]), json.dumps(result["provenance"]),
                     json.dumps(refs), json.dumps(result.get("timing")), now),
                )
                self._db.executemany(
                    "INSERT INTO interventions (run_id,layer,position,head,hook,source,metric_delta) "
                    "VALUES (?,?,?,?,?,?,?)",
                    [(rid, i["layer"], i["position"], i["head"], i["hook"], i["source"],
                      i["metric_delta"]) for i in result.get("interventions", [])],
                )
                self._db.execute(
                    "UPDATE experiments SET status='completed', error=NULL, environment=?, "
                    "updated_at=? WHERE id=?",
                    (json.dumps(result["provenance"].get("environment")), now, eid),
                )
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return rid

    def run(self, rid: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise NotFound(f"Run {rid} not found")
        return self._run_row(row)

    def runs_for(self, eid: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, baseline_metric, created_at, timing FROM runs WHERE experiment_id=? "
                "ORDER BY created_at DESC", (eid,)
            ).fetchall()
        return [{**dict(r), "timing": json.loads(r["timing"]) if r["timing"] else None} for r in rows]

    def interventions(self, rid: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT layer, position, head, hook, source, metric_delta FROM interventions "
                "WHERE run_id=? ORDER BY id", (rid,)
            ).fetchall()
        return [dict(r) for r in rows]

    def artifact(self, digest: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM artifacts WHERE hash=?", (digest,)).fetchone()
        if row is None:
            raise NotFound(f"Artifact {digest} not found")
        d = dict(row)
        d["shape"] = json.loads(d["shape"])
        return d

    def referenced_artifact_paths(self) -> set[str]:
        with self._lock:
            rows = self._db.execute("SELECT relative_path FROM artifacts").fetchall()
        return {r[0] for r in rows}

    def prune_orphan_artifacts(self) -> int:
        """Drop artifact rows no run references any more."""
        with self._lock:
            used: set[str] = set()
            for (refs,) in self._db.execute("SELECT artifact_refs FROM runs"):
                used.update(json.loads(refs).values())
            rows = self._db.execute("SELECT hash FROM artifacts").fetchall()
            orphans = [r[0] for r in rows if r[0] not in used]
            self._db.executemany("DELETE FROM artifacts WHERE hash=?", [(h,) for h in orphans])
        return len(orphans)

    # ----------------------------------------------------------- annotations
    def add_annotation(self, eid: str, text: str, label: str, run_id: str | None = None,
                       target: dict | None = None) -> dict:
        self.experiment(eid)
        if run_id is not None and self.run(run_id)["experiment_id"] != eid:
            raise NotFound(f"Run {run_id} does not belong to experiment {eid}")
        aid = _new_id("ann")
        with self._lock:
            self._db.execute(
                "INSERT INTO annotations VALUES (?,?,?,?,?,?,?)",
                (aid, eid, run_id, label, json.dumps(target) if target else None, text, time.time()),
            )
        return self.annotation(aid)

    def annotation(self, aid: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM annotations WHERE id=?", (aid,)).fetchone()
        if row is None:
            raise NotFound(f"Annotation {aid} not found")
        return self._ann_row(row)

    def annotations(self, eid: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM annotations WHERE experiment_id=? ORDER BY created_at", (eid,)
            ).fetchall()
        return [self._ann_row(r) for r in rows]

    def delete_annotation(self, aid: str) -> None:
        self.annotation(aid)
        with self._lock:
            self._db.execute("DELETE FROM annotations WHERE id=?", (aid,))

    # ---------------------------------------------------------------- suites
    def create_suite(self, name: str, definition: dict, case_names: list[str]) -> str:
        sid = _new_id("suite")
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute("INSERT INTO suites VALUES (?,?,?,?,?,?,?)",
                                 (sid, name, json.dumps(definition), "running", None, time.time(), None))
                self._db.executemany(
                    "INSERT INTO suite_cases (suite_id, idx, name, status) VALUES (?,?,?,'pending')",
                    [(sid, i, n) for i, n in enumerate(case_names)])
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return sid

    _CASE_FIELDS = {"status", "experiment_id", "run_id", "error", "baseline", "source", "delta_max",
                    "seconds", "check_result"}

    def update_suite_case(self, sid: str, idx: int, **fields) -> None:
        assert set(fields) <= self._CASE_FIELDS, fields
        if "error" in fields:
            fields["error"] = json.dumps(fields["error"]) if fields["error"] else None
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE suite_cases SET {cols} WHERE suite_id=? AND idx=?",
                             (*fields.values(), sid, idx))

    def cancel_pending_suite_cases(self, sid: str) -> None:
        with self._lock:
            self._db.execute("UPDATE suite_cases SET status='cancelled' "
                             "WHERE suite_id=? AND status IN ('pending','running')", (sid,))

    def finish_suite(self, sid: str, status: str, error: dict | None = None) -> None:
        with self._lock:
            self._db.execute("UPDATE suites SET status=?, error=?, finished_at=? WHERE id=?",
                             (status, json.dumps(error) if error else None, time.time(), sid))

    def suite(self, sid: str) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM suites WHERE id=?", (sid,)).fetchone()
            if row is None:
                raise NotFound(f"Suite {sid} not found")
            cases = self._db.execute(
                "SELECT * FROM suite_cases WHERE suite_id=? ORDER BY idx", (sid,)).fetchall()
        d = self._suite_row(row)
        d["cases"] = [self._case_row(c) for c in cases]
        return d

    def suites(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM suites ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
            counts = {r[0]: r for r in self._db.execute(
                "SELECT suite_id, COUNT(*), SUM(status='ok'), SUM(status='error'), SUM(check_result='fail') "
                "FROM suite_cases GROUP BY suite_id").fetchall()}
        out = []
        for r in rows:
            d = self._suite_row(r)
            d.pop("definition")
            c = counts.get(d["id"])
            d.update(n_cases=c[1] if c else 0, n_ok=(c[2] or 0) if c else 0,
                     n_errors=(c[3] or 0) if c else 0, n_checks_failed=(c[4] or 0) if c else 0)
            out.append(d)
        return out

    def delete_suite(self, sid: str) -> None:
        self.suite(sid)
        with self._lock:
            self._db.execute("DELETE FROM suites WHERE id=?", (sid,))

    @staticmethod
    def _suite_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["definition"] = json.loads(d["definition"])
        d["error"] = json.loads(d["error"]) if d.get("error") else None
        return d

    @staticmethod
    def _case_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d.pop("suite_id")
        d["error"] = json.loads(d["error"]) if d.get("error") else None
        return d

    @staticmethod
    def _ann_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["target"] = json.loads(d["target"]) if d.get("target") else None
        return d

    @staticmethod
    def _run_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ("input_ids", "summary", "provenance", "artifact_refs", "timing"):
            d[k] = json.loads(d[k]) if d.get(k) else None
        return d
