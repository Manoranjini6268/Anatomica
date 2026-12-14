# Compatibility spike (December 2026)

Tested on Windows 11, Python 3.11.9, CPU only. The full tested environment is in
`requirements-lock.txt`.

| Package | Version | Note |
|---|---|---|
| torch | 2.15.0+cpu | |
| transformer-lens | 2.18.0 | **4.x removed `HookedTransformer`** (replaced by `TransformerBridge`); v1 targets the 2.x hook API |
| transformers | 4.57.6 | TransformerLens 2.x needs < 5 |
| numpy | 1.26.4 | TransformerLens 2.x needs < 2 |
| datasets | 3.6.0 | 4.x/5.x need pyarrow ≥ 21, which needs numpy 2 |
| pyarrow | 17.0.0 | last line supporting numpy 1.x used here |
| fastapi / uvicorn / pydantic | 0.168 / 0.56 / 2.14 | |

## Pinned model revisions

Verified against the Hugging Face API on 14 December 2026:

| Registry id | Repository | Commit |
|---|---|---|
| gpt2-small | openai-community/gpt2 | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| pythia-70m-deduped | EleutherAI/pythia-70m-deduped | `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` |

Both repositories publish `model.safetensors`; Anatomica refuses pickle weights.

## Migration risk

Moving to TransformerLens 4.x means re-implementing `adapter.py` on `TransformerBridge` and re-running the
numerical test suite. Nothing outside the adapter imports TransformerLens directly.
