"""Circuit exploration primitives (A10). Part of the adapter layer: touches model internals.

Everything here is either *descriptive* (direct logit attribution, weight-based composition
scores) or a *single, explicitly specified intervention* (joint head patching, sender→receiver
path patching). Nothing in this module decides that a set of heads "is" a circuit; results are
candidates for a human to examine and annotate.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .adapter import ModelAdapter
from .errors import InvalidInput

Head = tuple[int, int]
CHANNELS = ("q", "k", "v")


def _check_heads(adapter: ModelAdapter, heads: Sequence[Sequence[int]]) -> list[Head]:
    out: list[Head] = []
    for h in heads:
        if len(h) != 2:
            raise InvalidInput(f"Heads are [layer, head] pairs; got {list(h)}")
        layer, head = int(h[0]), int(h[1])
        if not 0 <= layer < adapter.n_layers or not 0 <= head < adapter.n_heads:
            raise InvalidInput(
                f"Head L{layer}H{head} is out of range for {adapter.spec.id} "
                f"({adapter.n_layers} layers x {adapter.n_heads} heads)"
            )
        if (layer, head) not in out:
            out.append((layer, head))
    return out


def _metric(logits: torch.Tensor, t: int, a: int) -> torch.Tensor:
    """logit(t) - logit(a) at the final position; logits [batch, pos, vocab] -> [batch]."""
    last = logits[:, -1].float()
    return last[:, t] - last[:, a]


def _z_names(adapter: ModelAdapter) -> set[str]:
    return {f"blocks.{layer}.attn.hook_z" for layer in range(adapter.n_layers)}


@torch.inference_mode()
def head_dla(adapter: ModelAdapter, ids: Sequence[int], t: int, a: int) -> np.ndarray:
    """Direct logit attribution of every head to logit(t) - logit(a) at the final position.

    Each head's output z·W_O is passed through the final layer norm using the scale of the
    actual run (a linearisation), then projected on W_U[:, t] - W_U[:, a]. Descriptive only:
    it ignores everything downstream of the head except the unembedding.
    """
    model = adapter.model
    wanted = _z_names(adapter) | {"ln_final.hook_scale"}
    _, cache = model.run_with_cache(adapter._tensor(ids), names_filter=lambda n: n in wanted)
    stack = []
    for layer in range(adapter.n_layers):
        z = cache[f"blocks.{layer}.attn.hook_z"]  # [1, pos, H, dh]
        z_last = z[:, -1]  # [1, H, dh]; final position only
        out = torch.einsum("bhd,hdm->hbm", z_last, model.W_O[layer])  # [H, 1, d_model]
        stack.append(out)
    stack_t = torch.cat(stack, dim=0)  # [L*H, 1, d]
    # pos_slice only slices the LN scale; the stack must already be at the final position.
    normed = cache.apply_ln_to_stack(stack_t, layer=None, pos_slice=-1)  # [L*H, 1, d]
    direction = (model.W_U[:, t] - model.W_U[:, a]).to(normed.dtype)
    dla = (normed[:, 0] @ direction).float().cpu().numpy()
    return dla.reshape(adapter.n_layers, adapter.n_heads).astype(np.float32)


@torch.inference_mode()
def joint_head_intervention(adapter: ModelAdapter, target_ids: Sequence[int],
                            source_ids: Sequence[int] | None, heads: Sequence[Sequence[int]],
                            t: int, a: int, positions: Sequence[int] | None = None) -> dict:
    """Replace the output (hook_z) of *all* selected heads at once, plus leave-one-out runs.

    With ``source_ids`` the heads take their clean-run values (activation patching); without,
    they are zeroed (ablation). Returns the base metric, the joint metric and, for each head,
    the metric when every selected head *except* that one is intervened on.
    """
    sel = _check_heads(adapter, heads)
    if not sel:
        raise InvalidInput("Select at least one head")
    if source_ids is not None and len(source_ids) != len(target_ids):
        raise InvalidInput("Source and target runs must have the same number of tokens.")
    model = adapter.model
    seq = len(target_ids)
    pos = torch.tensor(list(range(seq)) if positions is None else list(positions), dtype=torch.long)
    src_cache = None
    if source_ids is not None:
        names = {f"blocks.{layer}.attn.hook_z" for layer, _ in sel}
        _, src_cache = model.run_with_cache(adapter._tensor(source_ids), names_filter=lambda n: n in names)

    # Batch row 0: unmodified; row 1: all heads; rows 2..: leave one out.
    variants: list[list[Head]] = [[], sel] + [[h for h in sel if h != drop] for drop in sel]
    by_layer: dict[int, list[tuple[int, int]]] = {}
    for row, hs in enumerate(variants):
        for layer, head in hs:
            by_layer.setdefault(layer, []).append((row, head))

    def make_hook(layer: int):
        entries = by_layer[layer]

        def hook(z, hook=None):
            for row, head in entries:
                if src_cache is None:
                    z[row, pos, head] = 0.0
                else:
                    z[row, pos, head] = src_cache[f"blocks.{layer}.attn.hook_z"][0, pos, head]
            return z

        return hook

    batch = adapter._tensor(target_ids).repeat(len(variants), 1)
    hooks = [(f"blocks.{layer}.attn.hook_z", make_hook(layer)) for layer in by_layer]
    metrics = _metric(model.run_with_hooks(batch, fwd_hooks=hooks), t, a).cpu().numpy()
    base, joint = float(metrics[0]), float(metrics[1])
    return {
        "heads": [list(h) for h in sel],
        "mode": "patch" if source_ids is not None else "zero",
        "base_metric": base,
        "joint_metric": joint,
        "joint_delta": joint - base,
        "leave_one_out": [
            {
                "head": list(h),
                "metric": float(metrics[2 + i]),
                # How much the joint effect drops when this head is left out.
                "contribution_within_set": joint - float(metrics[2 + i]),
            }
            for i, h in enumerate(sel)
        ],
    }


@torch.inference_mode()
def composition_scores(adapter: ModelAdapter) -> dict[str, np.ndarray]:
    """Weight-based Q/K/V composition scores [L, H, L, H] (sender, receiver); descriptive.

    Entries where the sender is not in an earlier layer than the receiver are zero.
    Computed once per loaded model and cached on the adapter.
    """
    cached = getattr(adapter, "_composition", None)
    if cached is None:
        cached = {ch: _fast_composition(adapter.model, ch) for ch in CHANNELS}
        adapter._composition = cached
    return cached


@torch.inference_mode()
def _fast_composition(model, channel: str) -> np.ndarray:
    """Same quantity as TransformerLens ``all_composition_scores`` but in d_head space.

    score[s, r] = ||L_s R_r||_F / (||L_s||_F ||R_r||_F) with sender L_s = W_V W_O (OV) and
    receiver R_r = W_Q W_K^T (Q), W_K W_Q^T (K) or W_V W_O (V). Writing L = A B and R = C D,
    ||A (B C) D||_F^2 = tr(M^T (A^T A) M (D D^T)) with M = B C, so every pair costs a few
    d_head x d_head products instead of d_model x d_model ones.
    """
    W_Q, W_K, W_V, W_O = (w.float() for w in (model.W_Q, model.W_K, model.W_V, model.W_O))
    n_l, n_h = W_Q.shape[0], W_Q.shape[1]
    A, B = W_V, W_O  # sender OV factors: [L, H, d, dh], [L, H, dh, d]
    if channel == "q":
        C, D = W_Q, W_K.transpose(-1, -2)
    elif channel == "k":
        C, D = W_K, W_Q.transpose(-1, -2)
    else:
        C, D = W_V, W_O
    ga = A.transpose(-1, -2) @ A  # [L, H, dh, dh]
    gd = D @ D.transpose(-1, -2)  # [L, H, dh, dh]
    left_norm = torch.einsum("lhij,lhji->lh", ga, B @ B.transpose(-1, -2)).clamp_min(0).sqrt()
    right_norm = torch.einsum("lhij,lhji->lh", C.transpose(-1, -2) @ C, gd).clamp_min(0).sqrt()
    out = torch.zeros(n_l, n_h, n_l, n_h)
    for sl in range(n_l - 1):
        rl = slice(sl + 1, n_l)
        M = torch.einsum("hik,lgkj->hlgij", B[sl], C[rl])  # [H_s, L_r, H_r, dh, dh]
        GM = torch.einsum("hik,hlgkj->hlgij", ga[sl], M)  # (A^T A) M
        MD = torch.einsum("hlgik,lgkj->hlgij", M, gd[rl])  # M (D D^T)
        sq = torch.einsum("hlgij,hlgij->hlg", GM, MD).clamp_min(0)  # tr(M^T G_A M G_D)
        denom = left_norm[sl][:, None, None] * right_norm[rl][None]
        out[sl, :, rl] = sq.sqrt() / denom.clamp_min(1e-12)
    return out.numpy().astype(np.float32)


@torch.inference_mode()
def path_patch(adapter: ModelAdapter, target_ids: Sequence[int], source_ids: Sequence[int],
               edges: Sequence[tuple[Head, Head, str]], t: int, a: int,
               cancelled=None) -> list[dict]:
    """Patch the *direct* path from a sender head into one input channel of a receiver head.

    For edge (sender, receiver, channel) the receiver's query/key/value input in the target
    (corrupted) run gets ``(z_src - z_tgt)[sender] @ W_O[sender]`` added, i.e. the change the
    sender's output would make if only this path saw the clean value. Everything downstream of
    the receiver is recomputed; no other path is changed.
    """
    model = adapter.model
    if len(source_ids) != len(target_ids):
        raise InvalidInput("Source and target runs must have the same number of tokens.")
    senders = {e[0][0] for e in edges}
    names = {f"blocks.{layer}.attn.hook_z" for layer in senders}
    tgt = adapter._tensor(target_ids)
    base_logits, tgt_cache = model.run_with_cache(tgt, names_filter=lambda n: n in names)
    _, src_cache = model.run_with_cache(adapter._tensor(source_ids), names_filter=lambda n: n in names)
    base = float(_metric(base_logits, t, a)[0])

    results = []
    model.set_use_split_qkv_input(True)
    try:
        for (sl, sh), (rl, rh), channel in edges:
            if cancelled is not None and cancelled():
                from .errors import Cancelled

                raise Cancelled("Path patching cancelled")
            if channel not in CHANNELS:
                raise InvalidInput(f"Channel must be one of {CHANNELS}")
            if sl >= rl:
                raise InvalidInput(f"Sender L{sl}H{sh} must be in an earlier layer than receiver L{rl}H{rh}")
            name = f"blocks.{sl}.attn.hook_z"
            dz = src_cache[name][0, :, sh] - tgt_cache[name][0, :, sh]  # [pos, dh]
            delta_resid = dz @ model.W_O[sl, sh]  # [pos, d_model]

            def hook(x, hook=None, delta_resid=delta_resid, rh=rh):
                x[0, :, rh] = x[0, :, rh] + delta_resid
                return x

            logits = model.run_with_hooks(tgt, fwd_hooks=[(f"blocks.{rl}.hook_{channel}_input", hook)])
            metric = float(_metric(logits, t, a)[0])
            results.append({
                "sender": [sl, sh], "receiver": [rl, rh], "channel": channel,
                "metric": metric, "delta": metric - base,
            })
    finally:
        model.set_use_split_qkv_input(False)
    return results


def candidate_edges(adapter: ModelAdapter, heads: Sequence[Head], max_edges: int) -> list[dict]:
    """Rank sender→receiver pairs among ``heads`` by composition score (descriptive)."""
    comp = composition_scores(adapter)
    cands = []
    for sl, sh in heads:
        for rl, rh in heads:
            if sl >= rl:
                continue
            for ch in CHANNELS:
                cands.append({"sender": [sl, sh], "receiver": [rl, rh], "channel": ch,
                              "composition": float(comp[ch][sl, sh, rl, rh])})
    cands.sort(key=lambda e: e["composition"], reverse=True)
    return cands[:max_edges]
