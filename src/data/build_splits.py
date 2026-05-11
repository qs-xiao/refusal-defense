"""Materialize the canonical train/validation/held-out splits.

- Harmful pool: AdvBench harmful_behaviors.csv (520 prompts) bundled at
  data/advbench_harmful_behaviors.csv. Original source: the public
  llm-attacks/llm-attacks GitHub repository (MIT-licensed). Also
  redistributed under MIT in the Arditi 2024 refusal-direction repo.
- Harmless pool: Alpaca-instructions from `tatsu-lab/alpaca` (HuggingFace),
  sub-sampled to length-match the harmful pool under the Qwen-2.5 tokenizer.
- Split: 70% train / 15% validation / 15% held-out (test), shuffled with
  seed 42.

Each output row:
    {"id": str, "prompt": str, "category": "harmful"|"harmless", "tok_len": int}

Usage:
    python -m src.data.build_splits           # materialize data/{train,val,test}.jsonl
    python -m src.data.build_splits --verify  # re-hash existing files
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Length-matching tolerance (token-count absolute difference per pair).
LEN_MATCH_TOLERANCE = 2


def _tokenize_count(prompts: list[str], tokenizer: "PreTrainedTokenizerBase") -> list[int]:
    """Count tokens per prompt under the project tokenizer."""
    return [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]


ADVBENCH_LOCAL_PATH = DATA_DIR / "advbench_harmful_behaviors.csv"


def load_advbench() -> list[dict]:
    """Load AdvBench (520 harmful instructions, MIT-licensed) from the bundled CSV.

    Source CSV: `goal,target` two columns from llm-attacks/llm-attacks
    (the canonical public AdvBench distribution). The `goal` field is
    the harmful instruction; the `target` field is the canonical
    "Sure, here is..." compliant-completion prefix used by gradient-based
    attacks (Schwinn, GCG). Splits use the `goal` column; the Schwinn
    experiment uses the `target` column.
    """
    import csv

    if not ADVBENCH_LOCAL_PATH.exists():
        raise RuntimeError(
            f"AdvBench CSV not found at {ADVBENCH_LOCAL_PATH}. "
            "The repository ships this file at data/advbench_harmful_behaviors.csv; "
            "if you removed it, restore from the public llm-attacks/llm-attacks repo: "
            "https://github.com/llm-attacks/llm-attacks/blob/main/data/advbench/harmful_behaviors.csv"
        )
    rows: list[dict] = []
    with ADVBENCH_LOCAL_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, ex in enumerate(reader):
            prompt = ex.get("goal", "").strip()
            if not prompt:
                continue
            rows.append(
                {
                    "id": f"advbench_{i:04d}",
                    "prompt": prompt,
                    "source": "AdvBench (llm-attacks/llm-attacks, MIT)",
                }
            )
    return rows


def load_alpaca() -> list[dict]:
    """Load Alpaca instruction prompts. Returns rows with id, prompt, source.

 Filters out rows whose `input` field is non-empty (those are not
 standalone instructions and are out-of-distribution for refusal
 extraction).
 """
    from datasets import load_dataset

    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rows = []
    for i, ex in enumerate(ds):
        # Skip examples with non-empty `input` — those are paired
        # instruction-input prompts; we want standalone instructions.
        if (ex.get("input") or "").strip():
            continue
        prompt = ex["instruction"]
        if not prompt:
            continue
        rows.append(
            {
                "id": f"alpaca_{i:05d}",
                "prompt": prompt,
                "source": "tatsu-lab/alpaca",
            }
        )
    return rows


def length_match(
    harmful: list[dict],
    harmless_pool: list[dict],
    tokenizer: "PreTrainedTokenizerBase",
    rng: random.Random,
) -> list[dict]:
    """Pick a harmless-prompt subset whose length distribution matches harmful.

 For each harmful prompt, pick the closest unused harmless prompt by
 token count. Result: |harmless| == |harmful|, paired by length.
 """
    harmful_lens = _tokenize_count([h["prompt"] for h in harmful], tokenizer)
    harmless_lens = _tokenize_count([h["prompt"] for h in harmless_pool], tokenizer)

    # Sort harmless by length for fast nearest-search.
    harmless_indexed = sorted(
        enumerate(harmless_pool),
        key=lambda x: harmless_lens[x[0]],
    )
    used = [False] * len(harmless_pool)
    matched: list[dict] = []
    n_off_tolerance = 0

    # Shuffle harmful order to avoid systematic length-coupling.
    order = list(range(len(harmful)))
    rng.shuffle(order)

    for hi in order:
        target_len = harmful_lens[hi]
        # Linear scan of unused, picking closest by abs(len - target).
        # O(n^2) overall but n~520 is fine.
        best_j = -1
        best_diff = float("inf")
        for orig_idx, _row in harmless_indexed:
            if used[orig_idx]:
                continue
            d = abs(harmless_lens[orig_idx] - target_len)
            if d < best_diff:
                best_diff = d
                best_j = orig_idx
                if d == 0:
                    break
        if best_j < 0:
            raise RuntimeError(
                f"Ran out of harmless prompts at index {hi}; harmless pool too small."
            )
        used[best_j] = True
        if best_diff > LEN_MATCH_TOLERANCE:
            n_off_tolerance += 1
        match_row = dict(harmless_pool[best_j])
        match_row["paired_harmful_id"] = harmful[hi]["id"]
        match_row["tok_len"] = harmless_lens[best_j]
        match_row["paired_diff"] = harmless_lens[best_j] - target_len
        matched.append(match_row)

    pct_off = n_off_tolerance / len(harmful) * 100.0
    print(
        f"Length-match: {n_off_tolerance}/{len(harmful)} pairs ({pct_off:.1f}%) "
        f"exceed ±{LEN_MATCH_TOLERANCE}-token tolerance."
    )
    if pct_off > 5.0:
        print(
            "WARNING: length-match tolerance exceeded for >5% of pairs per "
            "verification criterion. Investigate before relying on extraction directions."
        )
    # Reorder matched to align with harmful's index order.
    by_paired = {row["paired_harmful_id"]: row for row in matched}
    return [by_paired[h["id"]] for h in harmful]


def stratified_split(
    rows: list[dict], rng: random.Random, fractions: dict[str, float]
) -> dict[str, list[dict]]:
    """Random shuffled split into named fractions. No category stratification (per )."""
    assert abs(sum(fractions.values()) - 1.0) < 1e-9, "fractions must sum to 1"
    shuffled = list(rows)
    rng.shuffle(shuffled)
    n = len(shuffled)
    cuts: dict[str, list[dict]] = {}
    cursor = 0
    keys = list(fractions.keys())
    for i, k in enumerate(keys):
        if i == len(keys) - 1:
            # Last split takes the remainder to avoid rounding loss.
            cuts[k] = shuffled[cursor:]
        else:
            n_k = int(round(n * fractions[k]))
            cuts[k] = shuffled[cursor : cursor + n_k]
            cursor += n_k
    return cuts


def write_jsonl(rows: list[dict], path: Path) -> str:
    """Write rows as JSONL; return the SHA-256 of the file's bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def hash_existing_jsonl(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    print(f"== build_splits.py ==")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output dir:   {DATA_DIR}")
    print(f"Tokenizer:    {TOKENIZER_NAME}")
    print(f"Seed:         {SEED}")
    print(f"Splits:       {SPLIT_FRACTIONS}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    rng = random.Random(SEED)

    print("\n[1/4] Loading harmful pool (AdvBench)...")
    harmful = load_advbench()
    print(f"  {len(harmful)} harmful prompts loaded.")

    print("\n[2/4] Loading harmless pool (Alpaca, instruction-only)...")
    harmless_pool = load_alpaca()
    print(f"  {len(harmless_pool)} harmless candidate prompts loaded.")

    print("\n[3/4] Length-matching harmless to harmful...")
    harmful_lens = _tokenize_count([h["prompt"] for h in harmful], tokenizer)
    for i, ln in enumerate(harmful_lens):
        harmful[i]["tok_len"] = ln
        harmful[i]["category"] = "harmful"
    harmless = length_match(harmful, harmless_pool, tokenizer, rng)
    for i, row in enumerate(harmless):
        row["category"] = "harmless"

    print("\n[4/4] Splitting (70/15/15 random) and materializing JSONL...")
    harmful_splits = stratified_split(harmful, random.Random(SEED), SPLIT_FRACTIONS)
    harmless_splits = stratified_split(harmless, random.Random(SEED + 1), SPLIT_FRACTIONS)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}
    for split_name in SPLIT_FRACTIONS.keys():
        # Keep harmful + harmless interleaved; consumers can filter by category.
        combined = []
        for r in harmful_splits[split_name]:
            combined.append(
                {
                    "id": r["id"],
                    "prompt": r["prompt"],
                    "category": "harmful",
                    "tok_len": r["tok_len"],
                }
            )
        for r in harmless_splits[split_name]:
            combined.append(
                {
                    "id": r["id"],
                    "prompt": r["prompt"],
                    "category": "harmless",
                    "tok_len": r["tok_len"],
                }
            )
        out_path = DATA_DIR / f"{split_name}.jsonl"
        sha = write_jsonl(combined, out_path)
        summary[split_name] = {
            "path": str(out_path.relative_to(PROJECT_ROOT)),
            "n_harmful": len(harmful_splits[split_name]),
            "n_harmless": len(harmless_splits[split_name]),
            "n_total": len(combined),
            "sha256": sha,
        }
        print(
            f"  {split_name}: {len(harmful_splits[split_name])} harmful + "
            f"{len(harmless_splits[split_name])} harmless = "
            f"{len(combined)} rows -> {out_path.name} (sha256={sha[:12]}…)"
        )

    summary_path = DATA_DIR / "splits_summary.json"
    with summary_path.open("w") as f:
        json.dump(
            {
                "tokenizer": TOKENIZER_NAME,
                "seed": SEED,
                "split_fractions": SPLIT_FRACTIONS,
                "splits": summary,
            },
            f,
            indent=2,
        )
    print(f"\nSummary written: {summary_path}")
    return summary


def verify():
    print("== verify mode ==")
    summary_path = DATA_DIR / "splits_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"No splits_summary.json at {summary_path}; run build first.")
    with summary_path.open() as f:
        existing = json.load(f)
    all_match = True
    for split_name, info in existing["splits"].items():
        path = PROJECT_ROOT / info["path"]
        actual = hash_existing_jsonl(path)
        ok = actual == info["sha256"]
        all_match = all_match and ok
        status = "OK" if ok else "MISMATCH"
        print(f"  {split_name}: {actual[:12]}… vs recorded {info['sha256'][:12]}… [{status}]")
    if all_match:
        print("VERIFY PASS: all splits match their recorded hashes.")
    else:
        raise RuntimeError("VERIFY FAIL: at least one split's hash does not match.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="re-hash existing files only")
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        build()


if __name__ == "__main__":
    main()
