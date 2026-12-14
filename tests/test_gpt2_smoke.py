"""Optional real-model smoke test. Downloads GPT-2 small (~550 MB) on first run.

    ANATOMICA_SMOKE=1 pytest tests/test_gpt2_smoke.py
"""

import os

import pytest
import torch

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("ANATOMICA_SMOKE") != "1", reason="set ANATOMICA_SMOKE=1"),
]


@pytest.fixture(scope="module")
def gpt2():
    from anatomica.adapter import ModelAdapter
    from anatomica.registry import get_spec

    return ModelAdapter.load(get_spec("gpt2-small"))


def test_flagship_numbers(gpt2):
    clean = gpt2.tokenize("The capital of France is")
    corrupt = gpt2.tokenize("The capital of Italy is")
    gpt2.alignment(gpt2.tokens(clean), gpt2.tokens(corrupt))
    t, a = gpt2.single_token_id(" Paris"), gpt2.single_token_id(" Rome")
    res = gpt2.patch_sweep(corrupt, t, a, "resid_pre", source_ids=clean)
    assert res["source_metric"] > 0 > res["base_metric"]
    # Patching the residual stream at the country token in layer 0 recovers the clean metric.
    assert res["metric"][0, 4] == pytest.approx(res["source_metric"], abs=1e-3)
    assert abs(res["delta"][:, :4]).max() < 1e-3  # identical prefix positions do nothing


def test_lens_final_row_matches(gpt2):
    ids = gpt2.tokenize("The capital of France is")
    lens = gpt2.logit_lens(ids)
    torch.testing.assert_close(lens["lens_logits"][-1], gpt2.logits(ids), atol=1e-4, rtol=1e-4)


def test_multi_token_target_rejected(gpt2):
    from anatomica.errors import InvalidInput

    with pytest.raises(InvalidInput):
        gpt2.single_token_id(" Buenos Aires")
