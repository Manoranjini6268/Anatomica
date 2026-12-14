"""Experiment export bundles and run comparison (A6).

An export is a zip (or directory) containing ``manifest.json`` and one ``.npy`` file per
array. Bundles are self-contained: ``anatomica reproduce bundle.zip`` re-runs the
configuration and checks every array against the stored one within a tolerance.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from . import METRIC_DEFINITION, __version__
from .provenance import missing_provenance

FORMAT = "anatomica-export/1"
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-4


def build_manifest(experiment: dict, run: dict, arrays: dict[str, np.ndarray],
                   artifact_meta: dict[str, dict], annotations: list[dict] | None = None) -> dict:
    return {
        "format": FORMAT,
        "anatomica_version": __version__,
        "metric_definition": METRIC_DEFINITION,
        "experiment": {
            "id": experiment["id"],
            "name": experiment["name"],
            "kind": experiment["kind"],
            "configuration": experiment["configuration"],
        },
        "run": {
            "id": run["id"],
            "input_ids": run["input_ids"],
            "baseline_metric": run["baseline_metric"],
            "summary": run["summary"],
            "timing": run.get("timing"),
            "created_at": run["created_at"],
        },
        "provenance": run["provenance"],
        "provenance_complete": not missing_provenance(run["provenance"]),
        # Human-written notes; not computed results.
        "annotations": [
            {k: a[k] for k in ("label", "text", "target", "run_id", "created_at")}
            for a in (annotations or [])
        ],
        "arrays": {
            name: {
                "file": f"arrays/{name}.npy",
                "hash": artifact_meta[name]["hash"],
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
            for name, arr in arrays.items()
        },
    }


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def write_zip(manifest: dict, arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name, arr in arrays.items():
            zf.writestr(f"arrays/{name}.npy", _npy_bytes(arr))
    return buf.getvalue()


def write_dir(path: Path, manifest: dict, arrays: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    (path / "arrays").mkdir(parents=True, exist_ok=True)
    for name, arr in arrays.items():
        np.save(path / "arrays" / f"{name}.npy", arr, allow_pickle=False)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def read_bundle(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a bundle from a zip file or a directory. Never unpickles."""
    path = Path(path)
    arrays: dict[str, np.ndarray] = {}
    if path.is_dir():
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        for name, meta in manifest["arrays"].items():
            arrays[name] = np.load(path / meta["file"], allow_pickle=False)
    else:
        with zipfile.ZipFile(path) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            for name, meta in manifest["arrays"].items():
                arrays[name] = np.load(io.BytesIO(zf.read(meta["file"])), allow_pickle=False)
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Unsupported bundle format {manifest.get('format')!r}")
    return manifest, arrays


def compare_runs(a_manifest: dict, a_arrays: dict, b_manifest: dict, b_arrays: dict,
                 atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL) -> dict:
    """Compare two runs: configuration, provenance, metrics and every shared array."""
    ca = a_manifest["experiment"]["configuration"]
    cb = b_manifest["experiment"]["configuration"]
    config_diff = {
        k: {"a": ca.get(k), "b": cb.get(k)}
        for k in sorted(set(ca) | set(cb))
        if ca.get(k) != cb.get(k) and k != "name"
    }
    pa, pb = a_manifest["provenance"], b_manifest["provenance"]
    prov_keys = ("model_id", "revision", "model_hash", "tokenizer_hash", "device", "dtype", "seed")
    provenance_diff = {k: {"a": pa.get(k), "b": pb.get(k)} for k in prov_keys if pa.get(k) != pb.get(k)}
    env_keys = ("torch", "transformer_lens", "numpy", "python", "platform")
    ea, eb = pa.get("environment", {}), pb.get("environment", {})
    environment_diff = {k: {"a": ea.get(k), "b": eb.get(k)} for k in env_keys if ea.get(k) != eb.get(k)}

    arrays = {}
    for name in sorted(set(a_arrays) | set(b_arrays)):
        x, y = a_arrays.get(name), b_arrays.get(name)
        if x is None or y is None:
            arrays[name] = {"status": "missing", "in_a": x is not None, "in_b": y is not None}
        elif x.shape != y.shape:
            arrays[name] = {"status": "shape_mismatch", "a": list(x.shape), "b": list(y.shape)}
        elif np.issubdtype(x.dtype, np.integer):
            n_diff = int((x != y).sum())
            arrays[name] = {"status": "equal" if n_diff == 0 else "different", "n_different": n_diff}
        else:
            diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
            ok = bool(np.allclose(x, y, atol=atol, rtol=rtol))
            arrays[name] = {
                "status": "within_tolerance" if ok else "different",
                "max_abs_diff": float(diff.max()) if diff.size else 0.0,
                "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
            }
    ba, bb = a_manifest["run"]["baseline_metric"], b_manifest["run"]["baseline_metric"]
    same_setup = not config_diff and not provenance_diff
    arrays_ok = all(v["status"] in ("equal", "within_tolerance") for v in arrays.values())
    if not same_setup:
        status = "different_setup"
    elif arrays_ok:
        status = "reproduced"
    else:
        status = "not_reproduced"
    return {
        "status": status,
        "tolerance": {"atol": atol, "rtol": rtol},
        "a": {"run_id": a_manifest["run"]["id"], "name": a_manifest["experiment"]["name"]},
        "b": {"run_id": b_manifest["run"]["id"], "name": b_manifest["experiment"]["name"]},
        "baseline_metric": {"a": ba, "b": bb,
                            "delta": None if ba is None or bb is None else bb - ba},
        "config_diff": config_diff,
        "provenance_diff": provenance_diff,
        "environment_diff": environment_diff,
        "arrays": arrays,
        "note": "CPU/GPU and library-version differences are reported with tolerances, "
                "not as bitwise guarantees.",
    }
