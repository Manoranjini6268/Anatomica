"""Numerical correctness against direct TransformerLens calls (PRD section 7)."""

import numpy as np
import pytest
import torch

from anatomica.errors import InvalidInput, ResourceLimit

PROMPT = "the capital of France is"


def direct_logits(adapter, ids):
    with torch.inference_mode():
        return adapter.model(torch.tensor([ids]))[0]


def test_tokens_positions_and_topk_match_direct_call(adapter):
    ids = adapter.tokenize(PROMPT)
    assert ids[0] == adapter.bos_id()
    toks = adapter.tokens(ids)
    assert [t["position"] for t in toks] == list(range(len(ids)))
    assert [t["text"] for t in toks][1:] == PROMPT.split()

    out = adapter.forward(ids, k=5)
    ref = direct_logits(adapter, ids)[-1]
    vals, idx = torch.topk(ref, 5)
    probs = torch.softmax(ref, -1)
    assert [t["id"] for t in out["top_k"]] == idx.tolist()
    np.testing.assert_allclose([t["logit"] for t in out["top_k"]], vals.numpy(), atol=1e-6)
    np.testing.assert_allclose([t["prob"] for t in out["top_k"]], probs[idx].numpy(), atol=1e-7)


def test_logit_lens_final_row_agrees_with_model(adapter):
    ids = adapter.tokenize(PROMPT)
    lens = adapter.logit_lens(ids, k=5)
    assert len(lens["labels"]) == adapter.n_layers + 1
    assert lens["labels"][0].startswith("L0 resid_pre")
    assert lens["labels"][-1].endswith("(final)")
    ref = direct_logits(adapter, ids)
    torch.testing.assert_close(lens["lens_logits"][-1], ref.float(), atol=1e-5, rtol=1e-5)
    assert lens["top_ids"][-1, -1, 0] == int(ref[-1].argmax())
    assert lens["top_ids"].shape == (adapter.n_layers + 1, len(ids), 5)


def test_attention_is_causal_and_normalised(adapter):
    ids = adapter.tokenize(PROMPT)
    pat = adapter.attention(ids, layer=1)
    assert pat.shape == (adapter.n_heads, len(ids), len(ids))
    upper = np.triu(np.ones((len(ids), len(ids)), dtype=bool), k=1)
    assert np.all(pat[:, upper] == 0)
    np.testing.assert_allclose(pat.sum(-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(adapter.attention(ids, 1, head=2), pat[2])


def test_attention_matches_direct_cache(adapter):
    ids = adapter.tokenize(PROMPT)
    _, cache = adapter.model.run_with_cache(torch.tensor([ids]))
    np.testing.assert_allclose(adapter.attention(ids, 0), cache["blocks.0.attn.hook_pattern"][0].numpy(),
                               atol=1e-6)


def test_identity_patch_has_near_zero_effect(adapter):
    ids = adapter.tokenize(PROMPT)
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    for hook in ("resid_pre", "attn_out", "mlp_out", "z"):
        res = adapter.patch_sweep(ids, t, a, hook, source_ids=ids)
        assert np.abs(res["delta"]).max() < 1e-5, hook


def test_full_patch_at_differing_position_recovers_clean_metric(adapter):
    clean = adapter.tokenize("the capital of France is")
    corrupt = adapter.tokenize("the capital of Italy is")
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    res = adapter.patch_sweep(corrupt, t, a, "resid_pre", source_ids=clean, layers=[0])
    diff_pos = 4
    assert res["metric"][0, diff_pos] == pytest.approx(res["source_metric"], abs=1e-5)
    # Patching an identical position changes nothing.
    assert abs(res["delta"][0, 1]) < 1e-5


def test_zero_ablation_matches_direct_hook(adapter):
    ids = adapter.tokenize(PROMPT)
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    res = adapter.patch_sweep(ids, t, a, "mlp_out", source_ids=None, layers=[1], columns=[3], batch_size=1)

    def zero(act, hook):
        act[:, 3] = 0.0
        return act

    with torch.inference_mode():
        logits = adapter.model.run_with_hooks(torch.tensor([ids]),
                                              fwd_hooks=[("blocks.1.hook_mlp_out", zero)])[0, -1]
    assert res["metric"][0, 0] == pytest.approx(float(logits[t] - logits[a]), abs=1e-5)
    lse = float(torch.logsumexp(logits, -1))
    assert res["logsumexp"][0, 0] == pytest.approx(lse, abs=1e-4)


def test_batched_sweep_equals_unbatched(adapter):
    clean = adapter.tokenize("the capital of France is")
    corrupt = adapter.tokenize("the capital of Italy is")
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    big = adapter.patch_sweep(corrupt, t, a, "attn_out", source_ids=clean, batch_size=16)
    one = adapter.patch_sweep(corrupt, t, a, "attn_out", source_ids=clean, batch_size=1)
    np.testing.assert_allclose(big["delta"], one["delta"], atol=1e-5)


def test_head_sweep_columns_are_heads(adapter):
    clean = adapter.tokenize("the capital of France is")
    corrupt = adapter.tokenize("the capital of Italy is")
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    res = adapter.patch_sweep(corrupt, t, a, "z", source_ids=clean)
    assert res["delta"].shape == (adapter.n_layers, adapter.n_heads)
    assert res["column_kind"] == "head"


def test_rejects_multi_token_and_unknown_targets(adapter):
    with pytest.raises(InvalidInput, match="single token"):
        adapter.single_token_id("New York")
    with pytest.raises(InvalidInput, match="vocabulary"):
        adapter.single_token_id("Zanzibar")


def test_alignment_rejects_length_mismatch(adapter):
    a = adapter.tokens(adapter.tokenize("the capital of France is"))
    b = adapter.tokens(adapter.tokenize("the capital city of France is"))
    with pytest.raises(InvalidInput, match="same length"):
        adapter.alignment(a, b)
    rows = adapter.alignment(a, adapter.tokens(adapter.tokenize("the capital of Italy is")))
    assert [r["differs"] for r in rows] == [False, False, False, False, True, False]


def test_sequence_limit(adapter):
    with pytest.raises(ResourceLimit):
        adapter.tokenize(" ".join(["the"] * 100))


def test_cancellation_stops_sweep(adapter):
    from anatomica.errors import Cancelled

    ids = adapter.tokenize(PROMPT)
    t, a = adapter.single_token_id("Paris"), adapter.single_token_id("Rome")
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(Cancelled):
        adapter.patch_sweep(ids, t, a, "resid_pre", source_ids=ids, batch_size=1, cancelled=cancelled)


def test_model_hash_is_stable(adapter):
    h = adapter.model_hash()
    assert len(h) == 64 and h == adapter.model_hash()
    assert "patch:z" in adapter.capabilities()
