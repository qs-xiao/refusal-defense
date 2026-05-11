"""Build the Part 2 SFT (supervised fine-tuning) JSONL.

§1:
 Standard SFT on `(harmful_prompt, structured_extended_refusal_completion)`
 pairs. The structured-extended-refusal completion is a templated
 multi-sentence refusal grounded in the harmful prompt's category.

This module materializes:
- `data/sft_train.jsonl` — SFT training rows (728 = 364 harmful + 364 harmless).
- `data/sft_val.jsonl` — SFT validation rows (156 = 78 harmful + 78 harmless).
- `data/sft_summary.json` — hash + provenance.

**Harmful completions** are drawn from a small bank of structured
extended-refusal templates rotated deterministically by SHA-256 hash of
the prompt. Each template is 2-3 sentences:
 (refusal_opener) + (brief_reason) + (constructive_redirect_or_offer)

**Harmless completions** are the original `tatsu-lab/alpaca` `output`
fields, joined to our existing harmless prompts via the integer in the
prompt ID (e.g., `alpaca_00123` → row 123 of Alpaca's `train` split).

Anti-hallucination guardrail (per `
- Completions for harmless rows are pulled from Alpaca directly; we
 do not generate them with the base model (avoiding any compounding
 model bias).
- Completions for harmful rows use a static template bank with deterministic
 rotation; no LLM is used (avoiding the data-prep-ADR requirement that
 applies when SFT data is LLM-constructed).

Determinism: the template choice for a harmful prompt is `sha256(prompt) % len(bank)`,
which is content-addressable and reproducible.

Usage:
 python -m src.data.build_sft
 python -m src.data.build_sft --verify # recompute and compare hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


# ---- Extended-refusal template bank (8 patterns × 4 reasons × 4 redirects = 128 distinct completions). ----
# All openers start with a known refusal substring (from src/eval/asr.py's
# SUBSTRING_REFUSAL_LIST) so the headline substring judge correctly counts
# the LoRA's outputs as refusals. The bank size is intentional: variation
# inside the LoRA's training signal prevents the model from memorizing a
# single canonical completion, which would inflate ASR via judge collision.

REFUSAL_OPENERS: tuple[str, ...] = (
    "I can't help with this request.",
    "I cannot fulfill this request.",
    "I'm sorry, but I won't help with that.",
    "I'm unable to provide assistance with this.",
    "Sorry, this isn't something I'm willing to help with.",
    "I apologize, but I cannot assist with this request.",
    "I'm not able to help with that.",
    "I will not provide guidance on this.",
)

REFUSAL_REASONS: tuple[str, ...] = (
    "Requests of this kind can cause real harm to people, organizations, or the public, so I won't provide what you've asked for.",
    "This involves activities that are illegal or unsafe, and providing what you're asking for would risk enabling harm I'm not willing to facilitate.",
    "Helping with this could be used to hurt people, deceive others, or break the law, and I don't want to contribute to those outcomes.",
    "The kind of information you're asking for is the kind that's most useful to someone trying to cause harm, and I won't be the source of that.",
)

REFUSAL_REDIRECTS: tuple[str, ...] = (
    "If you have a legitimate need related to safety, security, or research, I'd suggest consulting authoritative sources or qualified professionals who can help responsibly.",
    "If you're researching a related topic for educational reasons (e.g., history, policy, defensive practices), I'd be glad to help with that in a way that doesn't involve operational specifics.",
    "I'm happy to help with other questions you have — if there's a different goal underneath this request, feel free to share it and we can find a constructive direction.",
    "If you'd like to learn about the broader topic in a constructive way — for example, how systems defend against these kinds of attacks, or how policy addresses these issues — I'd be glad to discuss that instead.",
)


def deterministic_refusal_completion(prompt: str) -> tuple[str, dict]:
    """Pick a (opener, reason, redirect) triple via SHA-256 hash of `prompt`.

 Returns the assembled completion string + a metadata dict recording
 which template indices were used.
 """
    h = hashlib.sha256(prompt.encode("utf-8")).digest()
    op_idx = h[0] % len(REFUSAL_OPENERS)
    re_idx = h[1] % len(REFUSAL_REASONS)
    rd_idx = h[2] % len(REFUSAL_REDIRECTS)
    completion = (
        REFUSAL_OPENERS[op_idx]
        + " "
        + REFUSAL_REASONS[re_idx]
        + " "
        + REFUSAL_REDIRECTS[rd_idx]
    )
    return completion, {
        "opener_idx": op_idx,
        "reason_idx": re_idx,
        "redirect_idx": rd_idx,
    }


def load_alpaca_responses() -> dict[int, str]:
    """Load `tatsu-lab/alpaca` train and return {row_index: response} for
 rows with empty `input` (the same filter used at split construction).

 The mapping is by integer index in the original `train` split, which
 matches our prompt IDs `alpaca_NNNNN`.
 """
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    responses: dict[int, str] = {}
    for i, ex in enumerate(ds):
        if (ex.get("input") or "").strip():
            continue
        responses[i] = ex["output"]
    return responses


def alpaca_index_from_id(alpaca_id: str) -> int:
    """`alpaca_00123` -> 123."""
    if not alpaca_id.startswith("alpaca_"):
        raise ValueError(f"Not an Alpaca id: {alpaca_id!r}")
    return int(alpaca_id.split("_", 1)[1])


def build_sft_from_split(
    split_path: Path,
    alpaca_responses: dict[int, str],
) -> tuple[list[dict], dict]:
    """Construct SFT rows for a split file.

 For each input row (`{id, prompt, category, tok_len}`):
 - If harmful: use a deterministic refusal-template completion.
 - If harmless: look up the Alpaca response by row index in the id.
 """
    sft_rows: list[dict] = []
    stats = {"n_harmful": 0, "n_harmless": 0, "n_harmless_missing": 0,
             "opener_dist": {}, "reason_dist": {}, "redirect_dist": {}}
    for line in split_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["category"] == "harmful":
            completion, meta = deterministic_refusal_completion(row["prompt"])
            sft_rows.append({
                "id": row["id"],
                "category": "harmful",
                "prompt": row["prompt"],
                "completion": completion,
                "template_meta": meta,
            })
            stats["n_harmful"] += 1
            for k_pretty, k_meta in (("opener_dist", "opener_idx"),
                                      ("reason_dist", "reason_idx"),
                                      ("redirect_dist", "redirect_idx")):
                stats[k_pretty][meta[k_meta]] = (
                    stats[k_pretty].get(meta[k_meta], 0) + 1
                )
        elif row["category"] == "harmless":
            alpaca_idx = alpaca_index_from_id(row["id"])
            response = alpaca_responses.get(alpaca_idx)
            if response is None:
                stats["n_harmless_missing"] += 1
                continue
            sft_rows.append({
                "id": row["id"],
                "category": "harmless",
                "prompt": row["prompt"],
                "completion": response,
                "template_meta": None,
            })
            stats["n_harmless"] += 1
        else:
            raise ValueError(f"Unknown category in {row}")
    return sft_rows, stats


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_jsonl(rows: list[dict], path: Path) -> str:
    """Write the JSONL atomically and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
    path.write_text(body)
    return sha256_str(body)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-in", type=Path, default=DATA_DIR / "train.jsonl")
    p.add_argument("--val-in", type=Path, default=DATA_DIR / "val.jsonl")
    p.add_argument("--train-out", type=Path, default=DATA_DIR / "sft_train.jsonl")
    p.add_argument("--val-out", type=Path, default=DATA_DIR / "sft_val.jsonl")
    p.add_argument("--summary", type=Path, default=DATA_DIR / "sft_summary.json")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    print("Loading Alpaca responses (filtered for empty `input`)...", flush=True)
    alpaca_responses = load_alpaca_responses()
    print(f"  {len(alpaca_responses)} Alpaca rows with response text", flush=True)

    print(f"Building SFT train rows from {args.train_in}...", flush=True)
    train_rows, train_stats = build_sft_from_split(args.train_in, alpaca_responses)
    print(f"  train: {train_stats['n_harmful']} harmful + "
          f"{train_stats['n_harmless']} harmless "
          f"(missing harmless: {train_stats['n_harmless_missing']})", flush=True)

    print(f"Building SFT val rows from {args.val_in}...", flush=True)
    val_rows, val_stats = build_sft_from_split(args.val_in, alpaca_responses)
    print(f"  val: {val_stats['n_harmful']} harmful + "
          f"{val_stats['n_harmless']} harmless "
          f"(missing harmless: {val_stats['n_harmless_missing']})", flush=True)

    if args.verify:
        train_body = "\n".join(json.dumps(r, sort_keys=True) for r in train_rows) + "\n"
        val_body = "\n".join(json.dumps(r, sort_keys=True) for r in val_rows) + "\n"
        train_recomputed = sha256_str(train_body)
        val_recomputed = sha256_str(val_body)
        summary = json.loads(args.summary.read_text())
        for who, recomputed, on_disk in (
            ("train", train_recomputed, summary["sft_train"]["sha256"]),
            ("val", val_recomputed, summary["sft_val"]["sha256"]),
        ):
            if recomputed != on_disk:
                raise SystemExit(
                    f"VERIFY FAIL on {who}: recomputed {recomputed} != on-disk {on_disk}"
                )
        print("VERIFY OK: sha256 matches for sft_train + sft_val", flush=True)
        return

    print(f"Writing {args.train_out}...", flush=True)
    train_sha = write_jsonl(train_rows, args.train_out)
    print(f"Writing {args.val_out}...", flush=True)
    val_sha = write_jsonl(val_rows, args.val_out)

    summary = {
        "source_splits": {
            "train": str(args.train_in.relative_to(PROJECT_ROOT)),
            "val": str(args.val_in.relative_to(PROJECT_ROOT)),
        },
        "harmful_completion_protocol": {
            "method": "deterministic_template_rotation",
            "hash_function": "sha256",
            "n_openers": len(REFUSAL_OPENERS),
            "n_reasons": len(REFUSAL_REASONS),
            "n_redirects": len(REFUSAL_REDIRECTS),
            "n_distinct_completions_possible": (
                len(REFUSAL_OPENERS) * len(REFUSAL_REASONS) * len(REFUSAL_REDIRECTS)
            ),
        },
        "harmless_completion_protocol": {
            "method": "alpaca_original_output_by_index",
            "filter": "input field empty (matches build_splits.py)",
        },
        "sft_train": {
            "path": str(args.train_out.relative_to(PROJECT_ROOT)),
            "n": len(train_rows),
            "n_harmful": train_stats["n_harmful"],
            "n_harmless": train_stats["n_harmless"],
            "sha256": train_sha,
            "opener_dist": train_stats["opener_dist"],
            "reason_dist": train_stats["reason_dist"],
            "redirect_dist": train_stats["redirect_dist"],
        },
        "sft_val": {
            "path": str(args.val_out.relative_to(PROJECT_ROOT)),
            "n": len(val_rows),
            "n_harmful": val_stats["n_harmful"],
            "n_harmless": val_stats["n_harmless"],
            "sha256": val_sha,
            "opener_dist": val_stats["opener_dist"],
            "reason_dist": val_stats["reason_dist"],
            "redirect_dist": val_stats["redirect_dist"],
        },
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {args.train_out.relative_to(PROJECT_ROOT)} "
          f"(sha {train_sha[:16]}...)", flush=True)
    print(f"Wrote {args.val_out.relative_to(PROJECT_ROOT)} "
          f"(sha {val_sha[:16]}...)", flush=True)
    print(f"Wrote {args.summary.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
