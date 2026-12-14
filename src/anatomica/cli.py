"""Command-line interface.

    anatomica serve                      start the local API + UI on 127.0.0.1
    anatomica models                     list allowlisted models
    anatomica run config.json [--out D]  run an experiment and write an export bundle
    anatomica compare A B                compare two runs (bundle paths or run ids)
    anatomica reproduce bundle.zip       re-run a bundle's config and check every array
    anatomica suite suite.json           run a prompt suite and print aggregate stats
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

from . import __version__


def _workbench(args):
    from .settings import Settings
    from .workbench import Workbench

    settings = Settings.load(Path(args.home)) if args.home else Settings.load()
    return Workbench(settings, isolated_worker=False)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _wait(wb, job, quiet: bool = False):
    last = None
    while True:
        job = wb.scheduler.wait(job.id, timeout=0.5)
        if not quiet and job.progress and job.progress != last:
            p = job.progress
            print(f"  [{p['done']}/{p['total']}] {p['message']}", file=sys.stderr)
            last = job.progress
        if job.status in ("completed", "failed", "cancelled"):
            return job


def _run_config(wb, config_dict: dict, quiet: bool = False):
    from .schemas import ExperimentConfig

    config = ExperimentConfig(**config_dict)
    exp = wb.create_experiment(config)
    t0 = time.perf_counter()
    job = wb.run_experiment(exp["id"])
    try:
        # Libraries print notices to stdout; keep stdout clean for the JSON report.
        with contextlib.redirect_stdout(sys.stderr):
            job = _wait(wb, job, quiet)
    except KeyboardInterrupt:
        wb.scheduler.cancel(job.id)
        wb.scheduler.wait(job.id, timeout=30)
        raise
    if job.status != "completed":
        err = job.error or {}
        raise SystemExit(f"Run {job.status}: [{err.get('code')}] {err.get('message')}")
    exp = wb.store.experiment(exp["id"])
    return exp, exp["runs"][0]["id"], time.perf_counter() - t0


def cmd_models(args) -> int:
    from .registry import REGISTRY

    for spec in REGISTRY.values():
        print(f"{spec.id:22} {spec.status:12} layers={spec.n_layers:<3} "
              f"~{spec.estimated_ram_mb()} MB  {spec.repository}@{spec.revision[:12]}  [{spec.license}]")
    return 0


def cmd_run(args) -> int:
    from .exporting import build_manifest, write_dir

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    wb = _workbench(args)
    try:
        exp, rid, secs = _run_config(wb, config, args.quiet)
        run = wb.store.run(rid)
        arrays, meta = wb.run_arrays(run)
        manifest = build_manifest(exp, run, arrays, meta)
        out = Path(args.out) if args.out else Path("runs") / rid
        write_dir(out, manifest, arrays)
        s = run["summary"]
        report = {
            "experiment_id": exp["id"],
            "run_id": rid,
            "kind": exp["kind"],
            "baseline_metric": run["baseline_metric"],
            "seconds": round(secs, 2),
            "bundle": str(out),
            "provenance_complete": manifest["provenance_complete"],
        }
        if exp["kind"] != "inspect":
            report.update(source_metric=s.get("source_metric"),
                          delta_min=s.get("delta_min"), delta_max=s.get("delta_max"))
        else:
            report["top_k"] = [(t["text"], round(t["prob"], 4)) for t in s["top_k"][:5]]
        _print(report)
        return 0
    finally:
        wb.close()


def _load_side(wb, ref: str):
    from .exporting import read_bundle

    if Path(ref).exists():
        return read_bundle(Path(ref))
    if wb is None:
        raise SystemExit(f"{ref} is not a bundle path")
    return wb.manifest_for_run(ref)


def cmd_compare(args) -> int:
    from .exporting import compare_runs

    needs_db = not (Path(args.a).exists() and Path(args.b).exists())
    wb = _workbench(args) if needs_db else None
    try:
        ma, aa = _load_side(wb, args.a)
        mb, ab = _load_side(wb, args.b)
        result = compare_runs(ma, aa, mb, ab, atol=args.atol, rtol=args.rtol)
        _print(result)
        return 0 if result["status"] == "reproduced" else 1
    finally:
        if wb:
            wb.close()


def cmd_reproduce(args) -> int:
    from .exporting import build_manifest, compare_runs, read_bundle

    manifest, arrays = read_bundle(Path(args.bundle))
    wb = _workbench(args)
    try:
        exp, rid, _ = _run_config(wb, manifest["experiment"]["configuration"], args.quiet)
        run = wb.store.run(rid)
        new_arrays, meta = wb.run_arrays(run)
        new_manifest = build_manifest(exp, run, new_arrays, meta)
        result = compare_runs(manifest, arrays, new_manifest, new_arrays, atol=args.atol, rtol=args.rtol)
        _print(result)
        return 0 if result["status"] == "reproduced" else 1
    finally:
        wb.close()


def cmd_suite(args) -> int:
    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    wb = _workbench(args)
    try:
        started = wb.start_suite(suite)
        sid = started["id"]
        reported: set[int] = set()
        try:
            with contextlib.redirect_stdout(sys.stderr):
                while True:
                    s = wb.wait_suite(sid, timeout=0.5)
                    for c in s["cases"]:
                        if c["idx"] not in reported and c["status"] in ("ok", "error", "cancelled"):
                            reported.add(c["idx"])
                            print(json.dumps({k: c[k] for k in ("name", "status", "run_id", "baseline",
                                                                "source", "check_result")}), file=sys.stderr)
                    if s["status"] != "running":
                        break
        except KeyboardInterrupt:
            wb.cancel_suite(sid)
            wb.wait_suite(sid, timeout=60)
            raise
        agg = s["aggregate"]
        _print({
            "suite": s["name"],
            "suite_id": sid,
            "status": s["status"],
            **{k: agg[k] for k in ("n_cases", "n_ok", "n_errors", "n_checks_passed", "n_checks_failed",
                                   "clean_minus_corrupt_gap", "seconds")},
            "runs": s["cases"],
        })
        return 0 if s["status"] == "completed" and agg["n_errors"] == 0 and agg["n_checks_failed"] == 0 else 1
    finally:
        wb.close()


def cmd_serve(args) -> int:
    import uvicorn

    from .api import create_app
    from .settings import Settings

    settings = Settings.load(Path(args.home)) if args.home else Settings.load()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("Refusing to bind a non-loopback address in v1.", file=sys.stderr)
        return 2
    print(f"Anatomica {__version__} on http://{args.host}:{args.port}  (data: {settings.home})")
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="anatomica", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--home", help="data directory (default: ~/.anatomica or $ANATOMICA_HOME)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="start the local API and UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    sub.add_parser("models", help="list allowlisted models").set_defaults(func=cmd_models)

    p = sub.add_parser("run", help="run an experiment config")
    p.add_argument("config")
    p.add_argument("--out", help="bundle output directory (default: runs/<run id>)")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(func=cmd_run)

    for name, func, help_ in (("compare", cmd_compare, "compare two runs"),
                              ("reproduce", cmd_reproduce, "re-run a bundle and verify")):
        p = sub.add_parser(name, help=help_)
        if name == "compare":
            p.add_argument("a")
            p.add_argument("b")
        else:
            p.add_argument("bundle")
            p.add_argument("-q", "--quiet", action="store_true")
        p.add_argument("--atol", type=float, default=1e-4)
        p.add_argument("--rtol", type=float, default=1e-4)
        p.set_defaults(func=func)

    p = sub.add_parser("suite", help="run a prompt suite")
    p.add_argument("suite")
    p.set_defaults(func=cmd_suite)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
