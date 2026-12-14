"""Environment provenance recorded with every run."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

from . import METRIC_DEFINITION, __version__


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def environment() -> dict:
    import torch

    return {
        "anatomica": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "transformer_lens": _version("transformer_lens"),
        "transformers": _version("transformers"),
        "numpy": _version("numpy"),
        "cuda_available": torch.cuda.is_available(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "metric_definition": METRIC_DEFINITION,
    }


REQUIRED_PROVENANCE = (
    "model_id", "repository", "revision", "model_hash", "tokenizer_hash",
    "device", "dtype", "seed", "environment",
)


def missing_provenance(prov: dict) -> list[str]:
    missing = [k for k in REQUIRED_PROVENANCE if prov.get(k) in (None, "")]
    env = prov.get("environment") or {}
    for k in ("torch", "transformer_lens", "python", "metric_definition"):
        if not env.get(k):
            missing.append(f"environment.{k}")
    return missing
