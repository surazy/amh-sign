"""Benchmark copy-and-strip vs rule normalization vs Qwen LoRA on held-out CESLR and motion-practice sets."""
import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "studio"))
from gloss_translator import QwenGlossTranslator, normalize_amharic_surface, rule_normalize_to_ethsl


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_vocab_set() -> set[str]:
    with (REPO_ROOT / "data" / "vocabulary.csv").open("r", encoding="utf-8-sig") as f:
        return {r["word"].strip() for r in csv.DictReader(f) if r.get("word")}


def score_predictions(rows: list[dict], preds: list[str], vset: set[str], label: str) -> None:
    exact = sum(1 for r, p in zip(rows, preds) if p == r["target_text"])
    tokens = [tok for p in preds for tok in p.split()]
    cov = sum(1 for t in tokens if t in vset) / max(1, len(tokens))
    print(f"[{label}] Exact: {exact}/{len(rows)} ({100 * exact / len(rows):.1f}%) | Vocab token coverage: {100 * cov:.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", help="Optional local path or Hugging Face repo ID for Qwen LoRA adapter")
    args = parser.parse_args()

    vset = load_vocab_set()
    mw = REPO_ROOT / "data" / "multiword"
    sets = {
        "ceslr_val+test": load_jsonl(mw / "translation-validation.jsonl") + load_jsonl(mw / "translation-test.jsonl"),
        "mp_val+test": [
            {**r, "target_text": " ".join(r["lexical_units"])}
            for r in load_jsonl(mw / "motion-practice-validation.jsonl") + load_jsonl(mw / "motion-practice-test.jsonl")
        ],
    }

    translator = QwenGlossTranslator(args.adapter) if args.adapter else None

    for name, rows in sets.items():
        print(f"=== {name} ({len(rows)} rows) ===")
        score_predictions(rows, [normalize_amharic_surface(r["amharic"]) for r in rows], vset, "copy+strip")
        score_predictions(rows, [" ".join(rule_normalize_to_ethsl(r["amharic"])) for r in rows], vset, "rule_norm")
        if translator is not None:
            q_preds = [translator.translate(r["amharic"])[0] for r in rows]
            score_predictions(rows, q_preds, vset, "qwen_lora")


if __name__ == "__main__":
    main()
