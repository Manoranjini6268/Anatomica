"""Adapter compatibility tests for every real model in the registry (A8).

Downloads weights on first run, so they are opt-in:

    ANATOMICA_SMOKE=1 pytest tests/test_model_compat.py

Each model is checked against TransformerLens itself *and* against the original Hugging Face
implementation, so a processing bug in the adapter (weight folding, BOS handling, positional
embeddings, parallel attention) cannot hide behind a self-consistent result.
"""

import os

import numpy as np
import pytest
import torch

from anatomica.registry import REGISTRY

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ANATOMICA_SMOKE") != "1", reason="set ANATOMICA_SMOKE=1"),
]

REAL_MODELS = [m for m, s in REGISTRY.items() if s.source == "huggingface"]
CLEAN, CORRUPT = "The capital of France is", "The capital of Italy is"


@pytest.fixture(scope="module", params=REAL_MODELS)
def adapter(request):
    from anatomica.adapter import ModelAdapter, set_determinism

    set_determinism(0)
    a = ModelAdapter.load(REGISTRY[request.param])
    yield a
    del a


@pytest.fixture(scope="module")
def hf_model(adapter):
    from transformers import AutoModelForCausalLM

    spec = adapter.spec
    model = AutoModelForCausalLM.from_pretrained(
        spec.repository, revision=spec.revision, use_safetensors=True, trust_remote_code=False
    )
    model.eval()
    return model


def test_registry_metadata_matches_loaded_model(adapter):
    spec = adapter.spec
    info = adapter.info()
    assert info["n_layers"] == spec.n_layers
    assert info["n_heads"] == spec.n_heads
    assert info["d_model"] == spec.d_model
    assert info["n_ctx"] == spec.n_ctx
    assert info["revision"] == spec.revision
    assert len(info["model_hash"]) == 64 and len(info["tokenizer_hash"]) == 64


def test_capability_discovery(adapter):
    caps = adapter.capabilities()
    for cap in ("forward", "logit_lens", "attention", "patch:resid_pre", "patch:attn_out",
                "patch:mlp_out", "patch:z", "ablation"):
        assert cap in caps, cap


def test_probabilities_match_huggingface(adapter, hf_model):
    ids = adapter.tokenize(CLEAN)
    with torch.inference_mode():
        hf_logits = hf_model(torch.tensor([ids])).logits[0].float()
    tl_logits = adapter.logits(ids)
    # TransformerLens centres the unembedding, which shifts logits by a per-position constant,
    # so compare log-probabilities (shift invariant) rather than raw logits.
    torch.testing.assert_close(torch.log_softmax(tl_logits, -1), torch.log_softmax(hf_logits, -1),
                               atol=2e-3, rtol=1e-3)
    assert torch.equal(tl_logits[-1].topk(10).indices, hf_logits[-1].topk(10).indices)
    # Logit *differences* (our metric) are shift invariant too.
    t, a = adapter.single_token_id(" Paris"), adapter.single_token_id(" Rome")
    assert float(tl_logits[-1, t] - tl_logits[-1, a]) == pytest.approx(
        float(hf_logits[-1, t] - hf_logits[-1, a]), abs=2e-3)


def test_forward_topk_matches_adapter_logits(adapter):
    ids = adapter.tokenize(CLEAN)
    out = adapter.forward(ids, k=5)
    ref = adapter.logits(ids)[-1]
    assert [t["id"] for t in out["top_k"]] == ref.topk(5).indices.tolist()


def test_logit_lens_final_row(adapter):
    ids = adapter.tokenize(CLEAN)
    lens = adapter.logit_lens(ids)
    torch.testing.assert_close(lens["lens_logits"][-1], adapter.logits(ids), atol=1e-4, rtol=1e-4)
    assert len(lens["labels"]) == adapter.n_layers + 1


def test_attention_causal_and_normalised(adapter):
    ids = adapter.tokenize(CLEAN)
    pat = adapter.attention(ids, adapter.n_layers - 1)
    n = len(ids)
    assert pat.shape == (adapter.n_heads, n, n)
    np.testing.assert_allclose(pat.sum(-1), 1.0, atol=1e-4)
    assert np.triu(pat, 1).max() == 0


@pytest.mark.parametrize("hook", ["resid_pre", "attn_out", "mlp_out", "z"])
def test_identity_patch(adapter, hook):
    ids = adapter.tokenize(CLEAN)
    t, a = adapter.single_token_id(" Paris"), adapter.single_token_id(" Rome")
    res = adapter.patch_sweep(ids, t, a, hook, source_ids=ids)
    assert np.abs(res["delta"]).max() < 1e-3


def test_flagship_pair(adapter):
    clean, corrupt = adapter.tokenize(CLEAN), adapter.tokenize(CORRUPT)
    rows = adapter.alignment(adapter.tokens(clean), adapter.tokens(corrupt))
    diff = [r["position"] for r in rows if r["differs"]]
    assert len(diff) == 1
    t, a = adapter.single_token_id(" Paris"), adapter.single_token_id(" Rome")
    res = adapter.patch_sweep(corrupt, t, a, "resid_pre", source_ids=clean)
    assert res["source_metric"] > res["base_metric"]
    # Layer-0 residual patch at the only differing token reproduces the clean run exactly.
    assert res["metric"][0, diff[0]] == pytest.approx(res["source_metric"], abs=1e-3)
    others = [p for p in range(len(clean) - 1) if p != diff[0]]
    assert np.abs(res["delta"][:, others]).max() < 1e-3


def test_zero_ablation_matches_direct_hook(adapter):
    ids = adapter.tokenize(CLEAN)
    t, a = adapter.single_token_id(" Paris"), adapter.single_token_id(" Rome")
    layer, pos = adapter.n_layers // 2, len(ids) - 1
    res = adapter.patch_sweep(ids, t, a, "mlp_out", layers=[layer], columns=[pos], batch_size=1)

    def zero(act, hook):
        act[:, pos] = 0.0
        return act

    with torch.inference_mode():
        out = adapter.model.run_with_hooks(
            torch.tensor([ids]), fwd_hooks=[(f"blocks.{layer}.hook_mlp_out", zero)])[0, -1]
    assert res["metric"][0, 0] == pytest.approx(float(out[t] - out[a]), abs=1e-4)
