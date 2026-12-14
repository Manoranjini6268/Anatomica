"""Model registry (A1, A8).

Only allowlisted models can be loaded. Each entry pins a repository revision so that
runs are reproducible; remote model code is never executed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

BYTES_PER_DTYPE = {"float32": 4, "float16": 2, "bfloat16": 2}


@dataclass(frozen=True)
class ModelSpec:
    id: str
    family: str
    source: str  # "huggingface" or "fixture"
    repository: str
    revision: str  # pinned commit sha (or "fixture")
    tl_name: str  # name understood by TransformerLens
    license: str
    n_params: int
    n_layers: int
    n_heads: int
    d_model: int
    n_ctx: int
    status: str = "verified"  # verified | experimental | fixture
    notes: str = ""
    capabilities: tuple[str, ...] = field(
        default=("forward", "logit_lens", "attention", "patching", "ablation")
    )

    def estimated_ram_mb(self, dtype: str = "float32", seq_len: int = 64) -> int:
        """Rough estimate: weights + TransformerLens processing copy + activations."""
        bpd = BYTES_PER_DTYPE.get(dtype, 4)
        weights = self.n_params * bpd
        overhead = weights * 0.6  # processing (folding/centering) keeps transient copies
        acts = self.n_layers * seq_len * self.d_model * bpd * 16
        return int((weights + overhead + acts) / 2**20) + 300  # + Python/torch runtime

    def to_dict(self, dtype: str = "float32") -> dict:
        d = asdict(self)
        d["capabilities"] = list(self.capabilities)
        d["estimated_ram_mb"] = self.estimated_ram_mb(dtype)
        return d


REGISTRY: dict[str, ModelSpec] = {
    spec.id: spec
    for spec in [
        ModelSpec(
            id="gpt2-small",
            family="gpt2",
            source="huggingface",
            repository="openai-community/gpt2",
            revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
            tl_name="gpt2",
            license="MIT",
            n_params=124_439_808,
            n_layers=12,
            n_heads=12,
            d_model=768,
            n_ctx=1024,
            notes="Flagship model. CPU verified.",
        ),
        ModelSpec(
            id="pythia-70m-deduped",
            family="gpt-neox",
            source="huggingface",
            repository="EleutherAI/pythia-70m-deduped",
            revision="e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            tl_name="pythia-70m-deduped",
            license="Apache-2.0",
            n_params=70_426_624,
            n_layers=6,
            n_heads=8,
            d_model=512,
            n_ctx=2048,
            notes=(
                "Second family (A8): GPT-NeoX with rotary embeddings and parallel attention+MLP. "
                "CPU verified against the Hugging Face implementation (tests/test_model_compat.py)."
            ),
        ),
        ModelSpec(
            id="fixture-tiny",
            family="fixture",
            source="fixture",
            repository="anatomica/fixture-tiny",
            revision="fixture",
            tl_name="fixture-tiny",
            license="MIT",
            n_params=0,
            n_layers=2,
            n_heads=4,
            d_model=32,
            n_ctx=64,
            status="fixture",
            notes="Deterministic random 2-layer model with a word-level vocabulary, for tests and CI.",
        ),
    ]
}


def get_spec(model_id: str) -> ModelSpec:
    try:
        return REGISTRY[model_id]
    except KeyError as exc:
        raise KeyError(
            f"Model '{model_id}' is not in the allowlist. Available: {', '.join(REGISTRY)}"
        ) from exc
