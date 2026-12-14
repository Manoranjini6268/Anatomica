"""Measure the PRD release targets on this machine (CPU, float32).

    python scripts/benchmark.py [--model gpt2-small] [--repeats 5]

Reports cold model load, 64-token baseline (forward + logit lens) and an all-layers x 16-position
resid_pre patch sweep (12 x 16 for GPT-2 small), each as p50/p95 over repeats, plus peak process RSS.
"""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

from anatomica.engine import Engine
from anatomica.settings import Settings

FILLER = ("The history of the city is long and complicated, with many kings, wars and treaties "
          "shaping its streets, markets and churches over the centuries before")


def pct(xs, q):
    return round(float(np.percentile(xs, q)), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    proc = psutil.Process()
    engine = Engine(Settings(home=Path(tempfile.mkdtemp()), max_seq_len=256))
    t0 = time.perf_counter()
    adapter = engine.adapter(args.model)
    load_s = time.perf_counter() - t0

    # 64-token prompt
    words = (FILLER + " ") * 4
    ids = adapter.tokenize(words)[:64]
    base = []
    for _ in range(args.repeats):
        t = time.perf_counter()
        adapter.forward(ids, k=10)
        adapter.logit_lens(ids, k=5)
        base.append(time.perf_counter() - t)

    # 16-token clean/corrupt pair -> 12 x 16 sweep
    clean = adapter.tokenize("In the old story the knight rode north to Paris, and the king said the capital of France is")[:16]
    corrupt = list(clean)
    corrupt[8] = adapter.single_token_id(" Rome")
    t_id, a_id = adapter.single_token_id(" Paris"), adapter.single_token_id(" Rome")
    sweep = []
    for _ in range(args.repeats):
        t = time.perf_counter()
        adapter.patch_sweep(corrupt, t_id, a_id, "resid_pre", source_ids=clean,
                            batch_size=engine.settings.patch_batch_size)
        sweep.append(time.perf_counter() - t)

    print(json.dumps({
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)},
        "model": args.model,
        "cold_load_s": round(load_s, 2),
        "baseline_64_tokens_s": {"p50": pct(base, 50), "p95": pct(base, 95), "n": len(base)},
        "sweep_layers_x16_s": {"p50": pct(sweep, 50), "p95": pct(sweep, 95), "n": len(sweep),
                          "cells": adapter.n_layers * len(clean)},
        "rss_mb": round(proc.memory_info().rss / 2**20),
    }, indent=2))


if __name__ == "__main__":
    main()
