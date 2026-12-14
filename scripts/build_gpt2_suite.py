"""Build examples/suites/gpt2_capitals.json from candidate pairs.

Keeps only cases whose clean/corrupt prompts tokenise to equal length and whose target and
alternative are single GPT-2 tokens. Run once after the GPT-2 tokenizer is cached:

    python scripts/build_gpt2_suite.py
"""

import json
from pathlib import Path

from transformers import AutoTokenizer

from anatomica.registry import get_spec

CAPITALS = [
    ("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"),
    ("England", "London"), ("Greece", "Athens"), ("Austria", "Vienna"), ("Ireland", "Dublin"),
    ("Poland", "Warsaw"), ("Portugal", "Lisbon"), ("Norway", "Oslo"), ("Sweden", "Stockholm"),
    ("Turkey", "Ankara"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Cuba", "Havana"),
    ("Thailand", "Bangkok"), ("Canada", "Ottawa"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
    ("Hungary", "Budapest"), ("Denmark", "Copenhagen"), ("Finland", "Helsinki"),
    ("Belgium", "Brussels"), ("Chile", "Santiago"), ("Syria", "Damascus"),
]
TEMPLATE = "The capital of {} is"
N = 25


def main() -> None:
    spec = get_spec("gpt2-small")
    tok = AutoTokenizer.from_pretrained(spec.repository, revision=spec.revision)

    def single(word: str) -> bool:
        return len(tok.encode(" " + word)) == 1

    good = [(c, k) for c, k in CAPITALS if single(c) and single(k)]
    cases = []
    for i, (country, capital) in enumerate(good):
        other_country, other_capital = good[(i + 1) % len(good)]
        clean, corrupt = TEMPLATE.format(country), TEMPLATE.format(other_country)
        if len(tok.encode(clean)) != len(tok.encode(corrupt)):
            continue
        cases.append({
            "name": f"{country} vs {other_country}",
            "clean_prompt": clean,
            "corrupt_prompt": corrupt,
            "target": " " + capital,
            "alternative": " " + other_capital,
            "expect": {"clean_gt_corrupt": True},
        })
        if len(cases) == N:
            break
    suite = {
        "name": "gpt2-capitals",
        "description": (
            "Curated factual-recall pairs for GPT-2 small. Sanity check only: the clean prompt should "
            "favour the target over the alternative more than the corrupted prompt does. "
            "No claims about mechanisms."
        ),
        "defaults": {"kind": "patching", "model": "gpt2-small", "hook": "resid_pre", "seed": 0},
        "cases": cases,
    }
    out = Path(__file__).resolve().parents[1] / "examples" / "suites" / "gpt2_capitals.json"
    out.write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"kept {len(good)} single-token pairs, wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main()
