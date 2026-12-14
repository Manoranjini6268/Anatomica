"""Tiny deterministic fixture model used by tests and CI (no downloads)."""

from __future__ import annotations

import hashlib

import torch

FIXTURE_VOCAB = [
    "<bos>", "<unk>",
    "the", "capital", "of", "is", "a", "an", "and", "to", "in", "city", "country",
    "France", "Paris", "Italy", "Rome", "Germany", "Berlin", "Spain", "Madrid",
    "Japan", "Tokyo", "Egypt", "Cairo", "Peru", "Lima",
    "John", "Mary", "went", "store", "gave", "drink", "book", "cat", "dog", "sat",
    "on", "mat", "red", "blue", "green", "big", "small", "was", "it", "he", "she",
    "they", "we", "you", "one", "two", "three", "four", "five", "yes", "no", ".", ",",
    "?", "!", "when", "then",
]


class FixtureTokenizer:
    """Whitespace word tokenizer with a fixed vocabulary."""

    bos_token_id = 0
    unk_token_id = 1

    def __init__(self) -> None:
        self.vocab = list(FIXTURE_VOCAB)
        self.index = {w: i for i, w in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        return [self.index.get(w, self.unk_token_id) for w in text.split()]

    def decode_token(self, token_id: int) -> str:
        return self.vocab[token_id]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.vocab).encode()).hexdigest()


def build_fixture_model(seed: int = 0, device: str = "cpu"):
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=32,
        n_ctx=64,
        d_head=8,
        n_heads=4,
        d_mlp=64,
        d_vocab=len(FIXTURE_VOCAB),
        act_fn="gelu_new",
        normalization_type="LN",
        seed=seed,
        device=device,
        model_name="fixture-tiny",
    )
    torch.manual_seed(seed)
    model = HookedTransformer(cfg)
    # Give weights a larger, deterministic scale so logits are not all near zero.
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _name, p in sorted(model.named_parameters()):
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
    model.eval()
    return model
