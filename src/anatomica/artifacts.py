"""Content-addressed tensor artifact store.

Arrays are written to a temporary file and atomically renamed into place, so a crash or
cancellation can never leave a half-written artifact that looks complete. Only NumPy
``.npz`` files with ``allow_pickle=False`` are read back: no pickle deserialisation.
"""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from pathlib import Path

import numpy as np


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, array: np.ndarray) -> dict:
        array = np.ascontiguousarray(array)
        buf = io.BytesIO()
        np.savez_compressed(buf, data=array)
        payload = buf.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        rel = f"{digest[:2]}/{digest}.npz"
        path = self.root / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{digest}.{uuid.uuid4().hex}.tmp")
            with open(tmp, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        return {
            "hash": digest,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "relative_path": rel,
            "bytes": len(payload),
        }

    def get(self, relative_path: str) -> np.ndarray:
        path = (self.root / relative_path).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("Artifact path escapes the artifact store")
        with np.load(path, allow_pickle=False) as data:
            return data["data"]

    def raw_bytes(self, relative_path: str) -> bytes:
        return (self.root / relative_path).read_bytes()

    def size_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.rglob("*.npz"))

    def remove_unreferenced(self, referenced: set[str]) -> int:
        removed = 0
        for p in self.root.rglob("*"):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                if p.suffix == ".tmp" or rel not in referenced:
                    p.unlink(missing_ok=True)
                    removed += 1
        return removed
