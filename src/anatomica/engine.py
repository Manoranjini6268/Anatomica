"""Job execution engine. Runs inside the isolated inference worker (or in-process for tests).

``Engine.execute`` is the only entry point; it receives plain dict payloads and returns
plain dict results, writing tensors to the artifact store only after a job succeeds.
"""

from __future__ import annotations

import gc
import os
import time
from collections import OrderedDict
from collections.abc import Callable

import numpy as np

from . import METRIC_DEFINITION
from .adapter import ModelAdapter, available_devices, set_determinism
from .artifacts import ArtifactStore
from .errors import Cancelled, InvalidInput, ResourceLimit
from .provenance import environment
from .registry import get_spec
from .schemas import ExperimentConfig
from .settings import Settings

Progress = Callable[[int, int, str], None]
IsCancelled = Callable[[], bool]


class TensorCache:
    """Small LRU cache bounded by bytes (A7)."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._items: OrderedDict[tuple, np.ndarray] = OrderedDict()

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self._items.values())

    def get(self, key: tuple):
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        return None

    def put(self, key: tuple, value: np.ndarray) -> None:
        if value.nbytes > self.max_bytes:
            return
        self._items[key] = value
        self._items.move_to_end(key)
        self.trim()

    def trim(self) -> None:
        """Evict least recently used entries until the cache fits its budget."""
        while self.nbytes > self.max_bytes and self._items:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()


def _rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:  # pragma: no cover - psutil missing or restricted
        return None


class Engine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = ArtifactStore(settings.artifact_dir)
        self.adapters: dict[tuple[str, str, str], ModelAdapter] = {}
        self.cache = TensorCache(settings.max_cache_mb * 2**20)

    def update_settings(self, settings: Settings) -> None:
        self.settings = settings
        self.cache.max_bytes = settings.max_cache_mb * 2**20
        self.cache.trim()  # a lowered budget applies to what is already cached
        for adapter in self.adapters.values():
            adapter.max_seq_len = settings.max_seq_len

    # ---------------------------------------------------------------- models
    def adapter(self, model_id: str, device: str | None = None, dtype: str | None = None,
                progress: Progress | None = None) -> ModelAdapter:
        device = device or self.settings.device
        dtype = dtype or self.settings.dtype
        key = (model_id, device, dtype)
        if key in self.adapters:
            return self.adapters[key]
        spec = get_spec(model_id)
        est = spec.estimated_ram_mb(dtype)
        if est > self.settings.memory_budget_mb:
            raise ResourceLimit(
                f"{model_id} needs an estimated {est} MB, above the {self.settings.memory_budget_mb} MB "
                "memory budget. Raise the budget in Settings or pick a smaller model.",
                estimated_mb=est,
            )
        # Keep at most one model resident to respect the RAM budget.
        self.unload_all()
        if progress:
            progress(0, 1, f"loading {model_id} ({device}, {dtype})")
        t0 = time.perf_counter()
        adapter = ModelAdapter.load(
            spec, device=device, dtype=dtype, max_seq_len=self.settings.max_seq_len,
            allow_remote_code=self.settings.allow_remote_code,
        )
        adapter.load_seconds = time.perf_counter() - t0
        self.adapters[key] = adapter
        if progress:
            progress(1, 1, f"loaded {model_id} in {adapter.load_seconds:.1f}s")
        return adapter

    def unload_all(self) -> None:
        self.adapters.clear()
        self.cache.clear()
        gc.collect()

    def provenance(self, adapter: ModelAdapter, seed: int) -> dict:
        return {
            "model_id": adapter.spec.id,
            "repository": adapter.spec.repository,
            "revision": adapter.resolved_revision,
            "model_hash": adapter.model_hash(),
            "tokenizer_hash": adapter.tokenizer_hash(),
            "device": adapter.device,
            "dtype": adapter.dtype,
            "seed": seed,
            "metric_definition": METRIC_DEFINITION,
            "environment": environment(),
        }

    # -------------------------------------------------------------- dispatch
    def execute(self, kind: str, payload: dict, progress: Progress | None = None,
                cancelled: IsCancelled | None = None) -> dict:
        progress = progress or (lambda *_: None)
        cancelled = cancelled or (lambda: False)
        handler = getattr(self, f"_job_{kind}", None)
        if kind.startswith("debug_") and os.environ.get("ANATOMICA_TEST_HOOKS") != "1":
            handler = None  # fault-injection jobs exist only for the crash tests
        if handler is None:
            raise InvalidInput(f"Unknown job kind '{kind}'")
        return handler(payload, progress, cancelled)

    # ------------------------------------------------------------------ jobs
    def _job_debug_sleep(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        """Test-only (ANATOMICA_TEST_HOOKS=1): a long job that crash tests can kill mid-run."""
        steps = max(1, int(float(p.get("seconds", 1)) / 0.05))
        for i in range(steps):
            if cancelled():
                raise Cancelled("Cancelled")
            progress(i, steps, "sleeping")
            time.sleep(0.05)
        return {"slept": True, "pid": os.getpid()}

    def _job_load_model(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter = self.adapter(p["model"], p.get("device"), p.get("dtype"), progress)
        info = adapter.info()
        info["load_seconds"] = round(getattr(adapter, "load_seconds", 0.0), 3)
        info["worker_rss_mb"] = _rss_mb()
        return info

    def _job_unload_model(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        self.unload_all()
        return {"unloaded": True, "worker_rss_mb": _rss_mb()}

    def _job_clear_cache(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        freed = self.cache.nbytes
        self.cache.clear()
        gc.collect()
        return {"freed_bytes": freed, "worker_rss_mb": _rss_mb()}

    def _job_worker_status(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        return {
            "pid": os.getpid(),
            "worker_rss_mb": _rss_mb(),
            "loaded": [
                {"model": k[0], "device": k[1], "dtype": k[2]} for k in self.adapters
            ],
            "cache_bytes": self.cache.nbytes,
            "cache_budget_bytes": self.cache.max_bytes,
            "devices": available_devices(),
        }

    def _job_update_settings(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        self.update_settings(Settings(**p))
        return {"ok": True}

    def _prompt(self, p: dict) -> tuple[ModelAdapter, list[int]]:
        adapter = self.adapter(p["model"], p.get("device"), p.get("dtype"))
        ids = adapter.tokenize(p["prompt"], p.get("prepend_bos", True))
        return adapter, ids

    def _job_tokenize(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter, ids = self._prompt(p)
        return {"tokens": adapter.tokens(ids)}

    def _job_forward(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter, ids = self._prompt(p)
        out = adapter.forward(ids, k=p.get("top_k", 10))
        out["tokens"] = adapter.tokens(ids)
        return out

    def _job_decode(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter = self.adapter(p["model"], p.get("device"), p.get("dtype"))
        ids = [int(i) for i in p["ids"]][:1000]
        return {"tokens": [adapter.token_str(i) for i in ids]}

    def _job_logit_lens(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter, ids = self._prompt(p)
        lens = adapter.logit_lens(ids, k=p.get("top_k", 5))
        return self._lens_json(adapter, ids, lens)

    def _lens_json(self, adapter: ModelAdapter, ids: list[int], lens: dict) -> dict:
        top_ids = lens["top_ids"]
        texts = [[[adapter.token_str(int(t)) for t in cell] for cell in row] for row in top_ids]
        return {
            "tokens": adapter.tokens(ids),
            "labels": lens["labels"],
            "top_ids": top_ids.tolist(),
            "top_text": texts,
            "top_probs": lens["top_probs"].round(6).tolist(),
            "top_logits": lens["top_logits"].round(5).tolist(),
        }

    def _job_attention(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        adapter, ids = self._prompt(p)
        layer = int(p.get("layer", 0))
        key = (adapter.spec.id, adapter.device, adapter.dtype, tuple(ids), layer)
        pattern = self.cache.get(key)
        cached = pattern is not None
        if pattern is None:
            pattern = adapter.attention(ids, layer)
            self.cache.put(key, pattern)
        head = p.get("head")
        out = pattern if head is None else pattern[int(head)]
        return {
            "tokens": adapter.tokens(ids),
            "layer": layer,
            "head": head,
            "n_heads": adapter.n_heads,
            "cached": cached,
            "pattern": out.round(6).tolist(),
        }

    # ------------------------------------------------------------ experiments
    def _job_run_experiment(self, p: dict, progress: Progress, cancelled: IsCancelled) -> dict:
        cfg = ExperimentConfig(**p["config"])
        set_determinism(cfg.seed)
        t0 = time.perf_counter()
        adapter = self.adapter(cfg.model, cfg.device, cfg.dtype, progress)
        if cancelled():
            from .errors import Cancelled

            raise Cancelled("Cancelled before start")
        if cfg.kind == "inspect":
            result = self._inspect(adapter, cfg, progress)
        elif cfg.kind == "circuit":
            result = self._circuit(adapter, cfg, progress, cancelled)
        else:
            result = self._sweep(adapter, cfg, progress, cancelled)
        result["provenance"] = self.provenance(adapter, cfg.seed)
        result["timing"] = {"seconds": round(time.perf_counter() - t0, 3), "worker_rss_mb": _rss_mb()}
        return result

    def _inspect(self, adapter: ModelAdapter, cfg: ExperimentConfig, progress: Progress) -> dict:
        ids = adapter.tokenize(cfg.prompt, cfg.prepend_bos)
        progress(0, 2, "forward pass")
        lens = adapter.logit_lens(ids, k=min(cfg.top_k, 10))
        final = lens["final_logits"]
        progress(1, 2, "logit lens")
        artifacts = {
            "input_ids": self.store.put(np.array(ids, dtype=np.int32)),
            "lens_top_ids": self.store.put(lens["top_ids"]),
            "lens_top_probs": self.store.put(lens["top_probs"]),
            "lens_top_logits": self.store.put(lens["top_logits"]),
            "final_logits": self.store.put(final[-1].numpy().astype(np.float32)),
        }
        baseline_metric = None
        summary: dict = {
            "tokens": adapter.tokens(ids),
            "top_k": adapter.topk(final[-1], cfg.top_k),
            "lens_labels": lens["labels"],
        }
        if cfg.target and cfg.alternative:
            t = adapter.single_token_id(cfg.target)
            a = adapter.single_token_id(cfg.alternative)
            per_layer = (lens["lens_logits"][:, -1, t] - lens["lens_logits"][:, -1, a]).numpy()
            artifacts["lens_metric"] = self.store.put(per_layer.astype(np.float32))
            baseline_metric = float(final[-1, t] - final[-1, a])
            summary["lens_metric"] = per_layer.round(5).tolist()
        progress(2, 2, "done")
        return {
            "input_ids": ids,
            "baseline_metric": baseline_metric,
            "summary": summary,
            "artifacts": artifacts,
            "interventions": [],
        }

    def _sweep(self, adapter: ModelAdapter, cfg: ExperimentConfig, progress: Progress,
               cancelled: IsCancelled) -> dict:
        t = adapter.single_token_id(cfg.target)
        a = adapter.single_token_id(cfg.alternative)
        if cfg.kind == "patching":
            clean_ids = adapter.tokenize(cfg.clean_prompt, cfg.prepend_bos)
            target_ids = adapter.tokenize(cfg.corrupt_prompt, cfg.prepend_bos)
            alignment = adapter.alignment(adapter.tokens(clean_ids), adapter.tokens(target_ids))
            source_ids = clean_ids
        else:
            target_ids = adapter.tokenize(cfg.prompt, cfg.prepend_bos)
            source_ids = None
            alignment = None
        n_layers = len(cfg.layers) if cfg.layers is not None else adapter.n_layers
        n_cols = len(cfg.columns) if cfg.columns is not None else (
            adapter.n_heads if cfg.hook == "z" else len(target_ids)
        )
        cells = n_layers * n_cols
        if cells > self.settings.max_sweep_cells:
            raise ResourceLimit(
                f"Sweep has {cells} cells; the limit is {self.settings.max_sweep_cells}. "
                "Select fewer layers/positions or raise max_sweep_cells.",
                cells=cells,
            )
        res = adapter.patch_sweep(
            target_ids, t, a, cfg.hook, source_ids=source_ids, layers=cfg.layers,
            columns=cfg.columns, head_positions=cfg.head_positions, k=cfg.top_k,
            batch_size=self.settings.patch_batch_size, progress=progress, cancelled=cancelled,
        )
        # Only reached when the sweep completed: publish artifacts now.
        artifacts = {
            name: self.store.put(res[name])
            for name in ("delta", "metric", "target_logit", "alternative_logit", "top_ids", "top_logits",
                         "logsumexp")
        }
        artifacts["input_ids"] = self.store.put(np.array(target_ids, dtype=np.int32))
        if source_ids is not None:
            artifacts["source_ids"] = self.store.put(np.array(source_ids, dtype=np.int32))
        interventions = []
        for li, layer in enumerate(res["layers"]):
            for ci, col in enumerate(res["columns"]):
                interventions.append({
                    "layer": layer,
                    "position": col if res["column_kind"] == "position" else None,
                    "head": col if res["column_kind"] == "head" else None,
                    "hook": cfg.hook,
                    "source": "clean" if source_ids is not None else "zero",
                    "metric_delta": float(res["delta"][li, ci]),
                })
        summary = {
            "tokens": adapter.tokens(target_ids),
            "source_tokens": adapter.tokens(source_ids) if source_ids is not None else None,
            "alignment": alignment,
            "layers": res["layers"],
            "columns": res["columns"],
            "column_kind": res["column_kind"],
            "target": {"text": cfg.target, "id": t},
            "alternative": {"text": cfg.alternative, "id": a},
            "base_metric": res["base_metric"],
            "source_metric": res["source_metric"],
            "base_top_k": res["base_top_k"],
            "source_top_k": res["source_top_k"],
            "base_target_logit": res["base_target_logit"],
            "base_alternative_logit": res["base_alternative_logit"],
            "delta_min": float(res["delta"].min()),
            "delta_max": float(res["delta"].max()),
        }
        return {
            "input_ids": target_ids,
            "baseline_metric": res["base_metric"],
            "summary": summary,
            "artifacts": artifacts,
            "interventions": interventions,
        }

    def _circuit(self, adapter: ModelAdapter, cfg: ExperimentConfig, progress: Progress,
                 cancelled: IsCancelled) -> dict:
        """Candidate heads -> joint intervention -> candidate edges -> path patching (A10)."""
        from . import circuits

        t = adapter.single_token_id(cfg.target)
        a = adapter.single_token_id(cfg.alternative)
        clean = adapter.tokenize(cfg.clean_prompt, cfg.prepend_bos)
        corrupt = adapter.tokenize(cfg.corrupt_prompt, cfg.prepend_bos)
        alignment = adapter.alignment(adapter.tokens(clean), adapter.tokens(corrupt))
        n_edges = cfg.max_edges
        if adapter.n_layers * adapter.n_heads + 3 * n_edges > self.settings.max_sweep_cells:
            raise ResourceLimit("Circuit run exceeds max_sweep_cells; lower max_edges or raise the limit.")
        total_steps = adapter.n_layers * adapter.n_heads + 3

        def sweep_progress(done: int, total: int, msg: str) -> None:
            progress(done, total_steps, f"head patching {msg}")

        # 1. Per-head patching effect (clean -> corrupted), all positions.
        sweep = adapter.patch_sweep(corrupt, t, a, "z", source_ids=clean, k=min(cfg.top_k, 10),
                                    batch_size=self.settings.patch_batch_size,
                                    progress=sweep_progress, cancelled=cancelled)
        head_delta = sweep["delta"]
        step = adapter.n_layers * adapter.n_heads

        # 2. Descriptive direct logit attribution on both runs.
        progress(step, total_steps, "direct logit attribution")
        dla_clean = circuits.head_dla(adapter, clean, t, a)
        dla_corrupt = circuits.head_dla(adapter, corrupt, t, a)

        # 3. Heads to study: user-chosen, else the largest |patch effect|.
        if cfg.heads:
            heads = circuits._check_heads(adapter, cfg.heads)
            selection = "user"
        else:
            order = np.argsort(-np.abs(head_delta), axis=None)[: cfg.top_heads]
            heads = sorted((int(i // adapter.n_heads), int(i % adapter.n_heads)) for i in order)
            selection = f"top {cfg.top_heads} by |head patching delta|"
        progress(step + 1, total_steps, "joint intervention")
        if cfg.joint_mode == "patch":
            joint = circuits.joint_head_intervention(adapter, corrupt, clean, heads, t, a)
        else:
            joint = circuits.joint_head_intervention(adapter, clean, None, heads, t, a)

        # 4. Candidate edges ranked by weight composition, each tested by one path patch.
        progress(step + 2, total_steps, "candidate paths")
        edges = circuits.candidate_edges(adapter, heads, n_edges)
        if edges:
            patched = circuits.path_patch(
                adapter, corrupt, clean,
                [((e["sender"][0], e["sender"][1]), (e["receiver"][0], e["receiver"][1]), e["channel"])
                 for e in edges], t, a, cancelled=cancelled)
            for e, p in zip(edges, patched):
                e["path_metric"] = p["metric"]
                e["path_delta"] = p["delta"]
        comp = circuits.composition_scores(adapter)
        progress(total_steps, total_steps, "done")

        artifacts = {
            "head_delta": self.store.put(head_delta),
            "dla_clean": self.store.put(dla_clean),
            "dla_corrupt": self.store.put(dla_corrupt),
            "composition_q": self.store.put(comp["q"]),
            "composition_k": self.store.put(comp["k"]),
            "composition_v": self.store.put(comp["v"]),
            "input_ids": self.store.put(np.array(corrupt, dtype=np.int32)),
            "source_ids": self.store.put(np.array(clean, dtype=np.int32)),
        }
        interventions = [
            {"layer": layer, "position": None, "head": head, "hook": "z", "source": "clean",
             "metric_delta": float(head_delta[layer, head])}
            for layer in range(adapter.n_layers) for head in range(adapter.n_heads)
        ] + [
            {"layer": e["receiver"][0], "position": None, "head": e["receiver"][1],
             "hook": f"path:{e['channel']}:L{e['sender'][0]}H{e['sender'][1]}",
             "source": "clean", "metric_delta": e["path_delta"]}
            for e in edges
        ]
        summary = {
            "tokens": adapter.tokens(corrupt),
            "source_tokens": adapter.tokens(clean),
            "alignment": alignment,
            "target": {"text": cfg.target, "id": t},
            "alternative": {"text": cfg.alternative, "id": a},
            "n_layers": adapter.n_layers,
            "n_heads": adapter.n_heads,
            "base_metric": sweep["base_metric"],
            "source_metric": sweep["source_metric"],
            "head_delta": head_delta.round(5).tolist(),
            "dla_clean": dla_clean.round(5).tolist(),
            "dla_corrupt": dla_corrupt.round(5).tolist(),
            "selection": selection,
            "heads": [list(h) for h in heads],
            "joint": joint,
            "edges": edges,
            "caveat": (
                "Candidates only. Head effects and path deltas are single interventions on this prompt "
                "pair; DLA and composition scores are descriptive. None of this establishes a circuit."
            ),
        }
        return {
            "input_ids": corrupt,
            "baseline_metric": sweep["base_metric"],
            "summary": summary,
            "artifacts": artifacts,
            "interventions": interventions,
        }
