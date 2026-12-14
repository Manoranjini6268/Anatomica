"""Model adapter over TransformerLens (A1-A5).

The adapter is the only module that touches model internals. Everything it returns is
plain Python / NumPy so results can cross process boundaries and be stored as artifacts.
"""

from __future__ import annotations

import gc
import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .errors import Cancelled, InvalidInput, ResourceLimit
from .fixture import FixtureTokenizer, build_fixture_model
from .registry import ModelSpec

HOOKS = {
    "resid_pre": "blocks.{layer}.hook_resid_pre",
    "attn_out": "blocks.{layer}.hook_attn_out",
    "mlp_out": "blocks.{layer}.hook_mlp_out",
    "z": "blocks.{layer}.attn.hook_z",  # per-head output; grid columns are heads
}

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}

ProgressFn = Callable[[int, int, str], None]
CancelFn = Callable[[], bool]


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        devices.append("mps")
    return devices


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class Token:
    position: int
    id: int
    text: str


class ModelAdapter:
    def __init__(self, spec: ModelSpec, model, tokenizer, device: str, dtype: str,
                 resolved_revision: str, max_seq_len: int):
        self.spec = spec
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.resolved_revision = resolved_revision
        self.max_seq_len = max_seq_len
        self.model.eval()
        self._model_hash: str | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, spec: ModelSpec, device: str = "cpu", dtype: str = "float32",
             max_seq_len: int = 128, allow_remote_code: bool = False) -> "ModelAdapter":
        if device not in available_devices():
            raise InvalidInput(
                f"Device '{device}' is not available here. Available: {available_devices()}"
            )
        if dtype not in DTYPES:
            raise InvalidInput(f"Unsupported dtype '{dtype}'. Choose one of {list(DTYPES)}")
        if spec.source == "fixture":
            model = build_fixture_model(seed=0, device=device)
            if dtype != "float32":
                model = model.to(DTYPES[dtype])
            return cls(spec, model, FixtureTokenizer(), device, dtype, "fixture", max_seq_len)

        if allow_remote_code:
            raise InvalidInput("Remote model code is disabled in v1.")
        from transformer_lens import HookedTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        hf_model = AutoModelForCausalLM.from_pretrained(
            spec.repository,
            revision=spec.revision,
            trust_remote_code=False,
            use_safetensors=True,  # never unpickle weights
            torch_dtype=DTYPES[dtype],
        )
        tokenizer = AutoTokenizer.from_pretrained(
            spec.repository, revision=spec.revision, trust_remote_code=False
        )
        model = HookedTransformer.from_pretrained(
            spec.tl_name,
            hf_model=hf_model,
            tokenizer=tokenizer,
            device=device,
            dtype=DTYPES[dtype],
        )
        del hf_model
        gc.collect()
        return cls(spec, model, tokenizer, device, dtype, spec.revision, max_seq_len)

    # --------------------------------------------------------------- metadata
    @property
    def n_layers(self) -> int:
        return self.model.cfg.n_layers

    @property
    def n_heads(self) -> int:
        return self.model.cfg.n_heads

    @property
    def d_vocab(self) -> int:
        return self.model.cfg.d_vocab

    def tokenizer_hash(self) -> str:
        tok = self.tokenizer
        if isinstance(tok, FixtureTokenizer):
            return tok.fingerprint()
        backend = getattr(tok, "backend_tokenizer", None)
        if backend is not None:
            return hashlib.sha256(backend.to_str().encode()).hexdigest()
        vocab = sorted(tok.get_vocab().items())
        return hashlib.sha256(repr(vocab).encode()).hexdigest()

    def model_hash(self) -> str:
        """SHA-256 over the loaded (TransformerLens-processed) state dict."""
        if self._model_hash is None:
            h = hashlib.sha256()
            for name, t in sorted(self.model.state_dict().items()):
                h.update(name.encode())
                h.update(str(tuple(t.shape)).encode())
                h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
            self._model_hash = h.hexdigest()
        return self._model_hash

    def info(self) -> dict:
        n_params = sum(p.numel() for p in self.model.parameters())
        return {
            "model_id": self.spec.id,
            "repository": self.spec.repository,
            "revision": self.resolved_revision,
            "model_hash": self.model_hash(),
            "tokenizer_hash": self.tokenizer_hash(),
            "dtype": self.dtype,
            "device": self.device,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_model": self.model.cfg.d_model,
            "d_vocab": self.d_vocab,
            "n_ctx": self.model.cfg.n_ctx,
            "n_params": n_params,
            "license": self.spec.license,
            "capabilities": self.capabilities(),
        }

    def capabilities(self) -> list[str]:
        """Discover which hook points this model actually exposes."""
        names = set(self.model.hook_dict)
        caps = ["forward", "logit_lens"]
        if "blocks.0.attn.hook_pattern" in names:
            caps.append("attention")
        caps += [f"patch:{k}" for k, tmpl in HOOKS.items() if tmpl.format(layer=0) in names]
        caps.append("ablation")
        return caps

    # ------------------------------------------------------------- tokenising
    def encode(self, text: str) -> list[int]:
        if isinstance(self.tokenizer, FixtureTokenizer):
            return self.tokenizer.encode(text)
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def bos_id(self) -> int | None:
        return getattr(self.tokenizer, "bos_token_id", None)

    def tokenize(self, text: str, prepend_bos: bool = True) -> list[int]:
        ids = self.encode(text)
        if prepend_bos and self.bos_id() is not None:
            ids = [self.bos_id()] + ids
        if not ids:
            raise InvalidInput("Prompt is empty after tokenisation.")
        limit = min(self.max_seq_len, self.model.cfg.n_ctx)
        if len(ids) > limit:
            raise ResourceLimit(
                f"Prompt has {len(ids)} tokens; the configured limit is {limit}. "
                "Shorten the prompt or raise max_seq_len in Settings.",
                n_tokens=len(ids), limit=limit,
            )
        return ids

    def token_str(self, token_id: int) -> str:
        if isinstance(self.tokenizer, FixtureTokenizer):
            return self.tokenizer.decode_token(token_id)
        return self.tokenizer.decode([token_id])

    def tokens(self, ids: Sequence[int]) -> list[dict]:
        return [{"position": i, "id": int(t), "text": self.token_str(int(t))} for i, t in enumerate(ids)]

    def single_token_id(self, text: str) -> int:
        """v1 accepts only targets that tokenise to exactly one token."""
        ids = self.encode(text)
        if len(ids) != 1:
            pieces = [self.token_str(i) for i in ids]
            raise InvalidInput(
                f"'{text}' tokenises to {len(ids)} tokens {pieces}; v1 needs a single token. "
                "For GPT-2 style tokenizers include the leading space, e.g. ' Paris'.",
                text=text, pieces=pieces,
            )
        if isinstance(self.tokenizer, FixtureTokenizer) and ids[0] == FixtureTokenizer.unk_token_id:
            raise InvalidInput(f"'{text}' is not in the fixture vocabulary.")
        return ids[0]

    # ---------------------------------------------------------------- forward
    def _tensor(self, ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor([list(ids)], dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def logits(self, ids: Sequence[int]) -> torch.Tensor:
        """Final-layer logits, shape [seq, vocab] (float32 on CPU)."""
        return self.model(self._tensor(ids))[0].float().cpu()

    def topk(self, logit_vec: torch.Tensor, k: int) -> list[dict]:
        logit_vec = logit_vec.float()
        probs = torch.softmax(logit_vec, dim=-1)
        vals, idx = torch.topk(logit_vec, k)
        return [
            {
                "rank": r,
                "id": int(i),
                "text": self.token_str(int(i)),
                "logit": float(v),
                "prob": float(probs[i]),
            }
            for r, (v, i) in enumerate(zip(vals.tolist(), idx.tolist()))
        ]

    def forward(self, ids: Sequence[int], k: int = 10, position: int = -1) -> dict:
        logits = self.logits(ids)
        pos = position if position >= 0 else len(ids) + position
        return {"position": pos, "top_k": self.topk(logits[pos], k)}

    # ------------------------------------------------------------- logit lens
    def lens_labels(self) -> list[str]:
        labels = [f"L{i} resid_pre" + (" (embed)" if i == 0 else "") for i in range(self.n_layers)]
        labels.append(f"L{self.n_layers - 1} resid_post (final)")
        return labels

    @torch.inference_mode()
    def logit_lens(self, ids: Sequence[int], k: int = 5) -> dict:
        """Decode the residual stream before every block and after the last one.

        Row i < n_layers is ``blocks.i.hook_resid_pre``; the last row is the final
        ``resid_post``, which passes through ``ln_final`` + unembed exactly like the
        model's own output, so it must agree with ``logits()``.
        """
        last = self.n_layers - 1
        wanted = {HOOKS["resid_pre"].format(layer=i) for i in range(self.n_layers)}
        wanted.add(f"blocks.{last}.hook_resid_post")
        final_logits, cache = self.model.run_with_cache(
            self._tensor(ids), names_filter=lambda n: n in wanted
        )
        stack = [cache[HOOKS["resid_pre"].format(layer=i)] for i in range(self.n_layers)]
        stack.append(cache[f"blocks.{last}.hook_resid_post"])
        resid = torch.cat(stack, dim=0)  # [L+1, seq, d_model]
        lens_logits = self.model.unembed(self.model.ln_final(resid)).float().cpu()
        log_probs = torch.log_softmax(lens_logits, dim=-1)
        top_lp, top_ids = torch.topk(log_probs, k, dim=-1)
        top_logits = torch.gather(lens_logits, -1, top_ids)
        del cache
        return {
            "labels": self.lens_labels(),
            "top_ids": top_ids.numpy().astype(np.int32),  # [L+1, seq, k]
            "top_probs": top_lp.exp().numpy().astype(np.float32),
            "top_logits": top_logits.numpy().astype(np.float32),
            "final_logits": final_logits[0].float().cpu(),
            "lens_logits": lens_logits,  # kept in memory only; callers slice what they need
        }

    # -------------------------------------------------------------- attention
    @torch.inference_mode()
    def attention(self, ids: Sequence[int], layer: int, head: int | None = None) -> np.ndarray:
        """Attention pattern(s) for one layer, loaded lazily: [heads, q, k] or [q, k]."""
        self._check_layer(layer)
        name = f"blocks.{layer}.attn.hook_pattern"
        _, cache = self.model.run_with_cache(
            self._tensor(ids), names_filter=lambda n: n == name,
            stop_at_layer=layer + 1,
        )
        pattern = cache[name][0].float().cpu().numpy()
        if head is not None:
            if not 0 <= head < self.n_heads:
                raise InvalidInput(f"Head {head} out of range 0..{self.n_heads - 1}")
            pattern = pattern[head]
        return pattern.astype(np.float32)

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.n_layers:
            raise InvalidInput(f"Layer {layer} out of range 0..{self.n_layers - 1}")

    # --------------------------------------------------------------- patching
    @staticmethod
    def alignment(clean_tokens: list[dict], corrupt_tokens: list[dict]) -> list[dict]:
        if len(clean_tokens) != len(corrupt_tokens):
            raise InvalidInput(
                f"Clean prompt has {len(clean_tokens)} tokens and corrupted prompt has "
                f"{len(corrupt_tokens)}; activation patching needs a position-by-position "
                "alignment, so both must tokenise to the same length.",
                clean=[t["text"] for t in clean_tokens],
                corrupt=[t["text"] for t in corrupt_tokens],
            )
        return [
            {
                "position": c["position"],
                "clean": c["text"],
                "corrupt": d["text"],
                "differs": c["id"] != d["id"],
            }
            for c, d in zip(clean_tokens, corrupt_tokens)
        ]

    @torch.inference_mode()
    def patch_sweep(
        self,
        target_ids: Sequence[int],
        target_token: int,
        alternative_token: int,
        hook: str,
        source_ids: Sequence[int] | None = None,
        layers: Sequence[int] | None = None,
        columns: Sequence[int] | None = None,
        head_positions: Sequence[int] | None = None,
        k: int = 10,
        batch_size: int = 16,
        progress: ProgressFn | None = None,
        cancelled: CancelFn | None = None,
    ) -> dict:
        """Patch (or zero-ablate when ``source_ids`` is None) one cell at a time.

        Grid rows are layers. Columns are token positions, or heads when ``hook == 'z'``
        (then ``head_positions`` selects which positions of the head are replaced).
        The metric is logit(target) - logit(alternative) at the final position of the
        target run; the delta is relative to the unmodified target run.
        """
        if hook not in HOOKS:
            raise InvalidInput(f"Unknown hook '{hook}'. Choose one of {list(HOOKS)}")
        seq = len(target_ids)
        if source_ids is not None and len(source_ids) != seq:
            raise InvalidInput("Source and target runs must have the same number of tokens.")
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        for layer in layers:
            self._check_layer(layer)
        n_cols = self.n_heads if hook == "z" else seq
        columns = list(range(n_cols)) if columns is None else list(columns)
        for c in columns:
            if not 0 <= c < n_cols:
                raise InvalidInput(f"Column {c} out of range 0..{n_cols - 1} for hook '{hook}'")
        head_pos = list(range(seq)) if head_positions is None else list(head_positions)

        tgt = self._tensor(target_ids)
        base_logits = self.model(tgt)[0, -1].float().cpu()
        base_metric = float(base_logits[target_token] - base_logits[alternative_token])

        names = {HOOKS[hook].format(layer=layer) for layer in layers}
        source_cache = None
        source_metric = None
        source_top = None
        if source_ids is not None:
            src_logits, source_cache = self.model.run_with_cache(
                self._tensor(source_ids), names_filter=lambda n: n in names
            )
            sl = src_logits[0, -1].float().cpu()
            source_metric = float(sl[target_token] - sl[alternative_token])
            source_top = self.topk(sl, k)

        n_l, n_c = len(layers), len(columns)
        metric = np.zeros((n_l, n_c), dtype=np.float32)
        t_logit = np.zeros((n_l, n_c), dtype=np.float32)
        a_logit = np.zeros((n_l, n_c), dtype=np.float32)
        top_ids = np.zeros((n_l, n_c, k), dtype=np.int32)
        top_logits = np.zeros((n_l, n_c, k), dtype=np.float32)
        lse = np.zeros((n_l, n_c), dtype=np.float32)
        total = n_l * n_c
        done = 0
        pos_index = torch.tensor(head_pos, dtype=torch.long, device=self.device)
        hook_kind_is_z = hook == "z"

        for li, layer in enumerate(layers):
            name = HOOKS[hook].format(layer=layer)
            src_act = source_cache[name] if source_cache is not None else None
            for start in range(0, n_c, batch_size):
                if cancelled is not None and cancelled():
                    raise Cancelled("Sweep cancelled", done=done, total=total)
                chunk = columns[start:start + batch_size]

                def fn(act, hook=None, chunk=chunk, src_act=src_act):
                    for i, col in enumerate(chunk):
                        if hook_kind_is_z:
                            if src_act is None:
                                act[i, pos_index, col] = 0.0
                            else:
                                act[i, pos_index, col] = src_act[0, pos_index, col]
                        else:
                            act[i, col] = 0.0 if src_act is None else src_act[0, col]
                    return act

                batch = tgt.repeat(len(chunk), 1)
                out = self.model.run_with_hooks(batch, fwd_hooks=[(name, fn)])[:, -1].float().cpu()
                cols = slice(start, start + len(chunk))
                t_logit[li, cols] = out[:, target_token].numpy()
                a_logit[li, cols] = out[:, alternative_token].numpy()
                metric[li, cols] = t_logit[li, cols] - a_logit[li, cols]
                tl, ti = torch.topk(out, k, dim=-1)
                top_ids[li, cols] = ti.numpy()
                top_logits[li, cols] = tl.numpy()
                lse[li, cols] = torch.logsumexp(out, dim=-1).numpy()
                done += len(chunk)
                if progress is not None:
                    progress(done, total, f"layer {layer}")
        del source_cache
        return {
            "layers": layers,
            "columns": columns,
            "column_kind": "head" if hook == "z" else "position",
            "base_metric": base_metric,
            "source_metric": source_metric,
            "base_top_k": self.topk(base_logits, k),
            "source_top_k": source_top,
            "base_target_logit": float(base_logits[target_token]),
            "base_alternative_logit": float(base_logits[alternative_token]),
            "metric": metric,
            "delta": (metric - base_metric).astype(np.float32),
            "target_logit": t_logit,
            "alternative_logit": a_logit,
            "top_ids": top_ids,
            "top_logits": top_logits,
            "logsumexp": lse,  # prob(token) = exp(logit - logsumexp)
        }
