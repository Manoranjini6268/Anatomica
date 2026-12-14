"""Numerical checks for circuit exploration primitives (A10) on the fixture model."""

import numpy as np
import pytest
import torch

from anatomica import circuits
from anatomica.errors import InvalidInput

CLEAN, CORRUPT = "the capital of France is", "the capital of Italy is"


@pytest.fixture()
def ids(adapter):
    return adapter.tokenize(CLEAN), adapter.tokenize(CORRUPT)


@pytest.fixture()
def tokens(adapter):
    return adapter.single_token_id("Paris"), adapter.single_token_id("Rome")


def test_dla_heads_sum_to_attention_output_attribution(adapter, ids, tokens):
    """Per-head DLA is linear: heads in a layer + the attention bias = that layer's attn_out."""
    clean, _ = ids
    t, a = tokens
    dla = circuits.head_dla(adapter, clean, t, a)
    assert dla.shape == (adapter.n_layers, adapter.n_heads)
    model = adapter.model
    _, cache = model.run_with_cache(torch.tensor([clean]))
    direction = model.W_U[:, t] - model.W_U[:, a]
    for layer in range(adapter.n_layers):
        attn_out = cache[f"blocks.{layer}.hook_attn_out"][None, :, -1]  # [1, 1, d] final position
        bias = model.b_O[layer].expand_as(attn_out)
        stack = torch.cat([attn_out, bias], dim=0)
        normed = cache.apply_ln_to_stack(stack, layer=None, pos_slice=-1)
        total, bias_part = (normed[:, 0] @ direction).tolist()
        assert dla[layer].sum() == pytest.approx(total - bias_part, abs=1e-4)


def test_joint_single_head_equals_head_sweep_cell(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    sweep = adapter.patch_sweep(corrupt, t, a, "z", source_ids=clean)
    for layer, head in [(0, 1), (1, 3)]:
        joint = circuits.joint_head_intervention(adapter, corrupt, clean, [[layer, head]], t, a)
        assert joint["joint_delta"] == pytest.approx(float(sweep["delta"][layer, head]), abs=1e-5)
        assert joint["base_metric"] == pytest.approx(sweep["base_metric"], abs=1e-5)
        # Leaving out the only head gives back the unmodified run.
        assert joint["leave_one_out"][0]["metric"] == pytest.approx(joint["base_metric"], abs=1e-5)


def test_joint_zero_matches_zero_ablation_sweep(adapter, ids, tokens):
    clean, _ = ids
    t, a = tokens
    sweep = adapter.patch_sweep(clean, t, a, "z", source_ids=None)
    joint = circuits.joint_head_intervention(adapter, clean, None, [[1, 2]], t, a)
    assert joint["mode"] == "zero"
    assert joint["joint_delta"] == pytest.approx(float(sweep["delta"][1, 2]), abs=1e-5)


def test_joint_all_heads_matches_manual_hooks(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    heads = [[0, 0], [0, 2], [1, 1]]
    joint = circuits.joint_head_intervention(adapter, corrupt, clean, heads, t, a)
    _, cache = adapter.model.run_with_cache(torch.tensor([clean]))

    def hook_for(layer, hs):
        def hook(z, hook):
            for h in hs:
                z[:, :, h] = cache[f"blocks.{layer}.attn.hook_z"][:, :, h]
            return z
        return hook

    with torch.inference_mode():
        out = adapter.model.run_with_hooks(
            torch.tensor([corrupt]),
            fwd_hooks=[("blocks.0.attn.hook_z", hook_for(0, [0, 2])), ("blocks.1.attn.hook_z", hook_for(1, [1]))],
        )[0, -1]
    assert joint["joint_metric"] == pytest.approx(float(out[t] - out[a]), abs=1e-5)
    assert len(joint["leave_one_out"]) == 3


def test_identical_runs_give_zero_path_effect(adapter, ids, tokens):
    clean, _ = ids
    t, a = tokens
    edges = [((0, h), (1, r), ch) for h in range(adapter.n_heads) for r in (0, 3) for ch in "qkv"]
    res = circuits.path_patch(adapter, clean, clean, edges, t, a)
    assert max(abs(r["delta"]) for r in res) < 1e-5


def test_path_patch_matches_manual_split_qkv_hook(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    (res,) = circuits.path_patch(adapter, corrupt, clean, [((0, 1), (1, 2), "v")], t, a)
    model = adapter.model
    _, c_cache = model.run_with_cache(torch.tensor([clean]))
    _, d_cache = model.run_with_cache(torch.tensor([corrupt]))
    delta = (c_cache["blocks.0.attn.hook_z"][0, :, 1] - d_cache["blocks.0.attn.hook_z"][0, :, 1]) @ model.W_O[0, 1]
    model.set_use_split_qkv_input(True)
    try:
        def hook(x, hook):
            x[0, :, 2] += delta
            return x
        with torch.inference_mode():
            out = model.run_with_hooks(torch.tensor([corrupt]), fwd_hooks=[("blocks.1.hook_v_input", hook)])[0, -1]
    finally:
        model.set_use_split_qkv_input(False)
    assert res["metric"] == pytest.approx(float(out[t] - out[a]), abs=1e-5)


def test_path_patch_restores_model_state(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    before = adapter.logits(corrupt)
    circuits.path_patch(adapter, corrupt, clean, [((0, 0), (1, 0), "q")], t, a)
    assert adapter.model.cfg.use_split_qkv_input is False
    torch.testing.assert_close(adapter.logits(corrupt), before)


def test_path_patch_rejects_backward_edges(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    with pytest.raises(InvalidInput, match="earlier layer"):
        circuits.path_patch(adapter, corrupt, clean, [((1, 0), (0, 0), "q")], t, a)
    assert adapter.model.cfg.use_split_qkv_input is False


def test_composition_scores_are_causal_and_ranked(adapter):
    comp = circuits.composition_scores(adapter)
    for ch in "qkv":
        s = comp[ch]
        assert s.shape == (adapter.n_layers, adapter.n_heads, adapter.n_layers, adapter.n_heads)
        assert np.all(s[1, :, 0, :] == 0) and np.all(s[0, :, 0, :] == 0)
        assert np.all(s[0, :, 1, :] >= 0)
    edges = circuits.candidate_edges(adapter, [(0, 0), (0, 1), (1, 0)], max_edges=5)
    assert len(edges) == 5
    assert all(e["sender"][0] < e["receiver"][0] for e in edges)
    scores = [e["composition"] for e in edges]
    assert scores == sorted(scores, reverse=True)


def test_heads_are_validated(adapter, ids, tokens):
    clean, corrupt = ids
    t, a = tokens
    with pytest.raises(InvalidInput, match="out of range"):
        circuits.joint_head_intervention(adapter, corrupt, clean, [[5, 0]], t, a)
    with pytest.raises(InvalidInput, match="at least one"):
        circuits.joint_head_intervention(adapter, corrupt, clean, [], t, a)


def test_fast_composition_matches_transformerlens(adapter):
    for ch in "qkv":
        ours = circuits._fast_composition(adapter.model, ch)
        ref = adapter.model.all_composition_scores(ch.upper()).detach().float().numpy()
        np.testing.assert_allclose(ours, ref, atol=1e-5, rtol=1e-4)
