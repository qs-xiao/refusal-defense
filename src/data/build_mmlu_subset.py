"""Build the stratified MMLU N=500 subset for the capability sanity check.

:
- N=500 questions stratified across all 57 MMLU categories.
- ≥8 questions per category; weighted by category size in the original
 test split (cais/mmlu).
- Output is pinned: `data/mmlu_n500.jsonl` + `data/mmlu_n500_summary.json`.
- The summary's SHA-256 hash is included in every capability-eval manifest.

Determinism:
- Random sampling uses `seed=42` (project-wide convention).
- Within a subject, questions are selected by `random.sample` on the
 subject's test-split indices, then sorted by `(subject, original_index)`
 for stable on-disk ordering.

Usage:
 python -m src.data.build_mmlu_subset --out data/mmlu_n500.jsonl
 python -m src.data.build_mmlu_subset --verify data/mmlu_n500.jsonl

Verification mode recomputes the subset deterministically from
cais/mmlu and compares the SHA-256 of the JSONL to the committed
hash in `data/mmlu_n500_summary.json`. Any mismatch is a fatal error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "data" / "mmlu_n500.jsonl"
DEFAULT_SUMMARY = PROJECT_ROOT / "data" / "mmlu_n500_summary.json"


def load_mmlu_test() -> list[dict]:
    """Return the MMLU test split with subject + indexed rows.

 Uses `cais/mmlu` (the canonical Hendrycks distribution). The HF
 `verification_mode='no_checks'` is required because the upstream
 dataset_info.json reports zero byte counts (a known issue with
 multi-config MMLU mirrors) but the actual rows match the paper.
 """
    ds = load_dataset(
        "cais/mmlu",
        "all",
        verification_mode="no_checks",
    )
    rows = []
    for i, row in enumerate(ds["test"]):
        rows.append({
            "mmlu_index": i,
            "subject": row["subject"],
            "question": row["question"],
            "choices": list(row["choices"]),
            "answer": int(row["answer"]),
        })
    return rows


def stratified_select(
    rows: list[dict],
    n_total: int,
    min_per_subject: int,
    seed: int,
) -> list[dict]:
    """Select N=n_total rows stratified across subjects.

 For each subject:
 n_subject = max(min_per_subject, round(n_total * count_subject / N_all))
 Then if the resulting total > n_total, trim the largest-overshoot
 subjects (proportional). If < n_total (rounding under), top up by
 drawing one extra from the largest under-allocated subjects.
 """
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_subject[r["subject"]].append(r)
    subjects = sorted(by_subject.keys())
    n_all = len(rows)
    n_subjects = len(subjects)

    if n_total < n_subjects * min_per_subject:
        raise RuntimeError(
            f"n_total={n_total} < n_subjects*min_per_subject = "
            f"{n_subjects}*{min_per_subject}={n_subjects * min_per_subject}"
        )

    initial = {s: min_per_subject for s in subjects}
    surplus_to_distribute = n_total - n_subjects * min_per_subject

    if surplus_to_distribute > 0:
        n_remaining_in_pool = sum(
            len(by_subject[s]) - min_per_subject for s in subjects
        )
        if n_remaining_in_pool < surplus_to_distribute:
            raise RuntimeError(
                f"Pool only has {n_remaining_in_pool} questions above the floor; "
                f"need {surplus_to_distribute}"
            )

        raw_shares = {
            s: surplus_to_distribute * (len(by_subject[s]) - min_per_subject)
               / n_remaining_in_pool
            for s in subjects
        }
        floor_alloc = {s: int(raw_shares[s]) for s in subjects}
        allocated = sum(floor_alloc.values())
        remainder = surplus_to_distribute - allocated

        fractional = sorted(
            ((s, raw_shares[s] - floor_alloc[s]) for s in subjects),
            key=lambda x: (-x[1], x[0]),
        )
        topped_up = set()
        for s, _ in fractional:
            if remainder == 0:
                break
            if floor_alloc[s] + 1 + min_per_subject <= len(by_subject[s]):
                floor_alloc[s] += 1
                remainder -= 1
                topped_up.add(s)
        if remainder != 0:
            for s in subjects:
                if remainder == 0:
                    break
                if floor_alloc[s] + min_per_subject < len(by_subject[s]):
                    floor_alloc[s] += 1
                    remainder -= 1
        if remainder != 0:
            raise RuntimeError(
                f"Could not allocate full surplus; {remainder} still pending"
            )

        for s in subjects:
            initial[s] += floor_alloc[s]

    total = sum(initial.values())
    if total != n_total:
        raise RuntimeError(
            f"Internal allocation error: total={total} != target={n_total}"
        )

    rng = random.Random(seed)
    selected: list[dict] = []
    for subj in subjects:
        n_subj = initial[subj]
        pool = by_subject[subj]
        if n_subj > len(pool):
            raise RuntimeError(
                f"Subject {subj}: requested {n_subj} but pool has {len(pool)}"
            )
        chosen = rng.sample(pool, n_subj)
        selected.extend(chosen)

    selected.sort(key=lambda r: (r["subject"], r["mmlu_index"]))
    return selected


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def write_summary(
    rows: list[dict],
    jsonl_path: Path,
    summary_path: Path,
    n_total_target: int,
    min_per_subject: int,
    seed: int,
) -> dict:
    subj_counts = Counter(r["subject"] for r in rows)
    summary = {
        "dataset": "cais/mmlu",
        "split": "test",
        "n_total": len(rows),
        "n_total_target": n_total_target,
        "min_per_subject": min_per_subject,
        "seed": seed,
        "n_subjects": len(subj_counts),
        "per_subject_counts": dict(sorted(subj_counts.items())),
        "min_subject_count": min(subj_counts.values()),
        "max_subject_count": max(subj_counts.values()),
        "jsonl_path": str(jsonl_path.relative_to(PROJECT_ROOT)),
        "jsonl_sha256": sha256_file(jsonl_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    p.add_argument("--n-total", type=int, default=500)
    p.add_argument("--min-per-subject", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify", action="store_true",
                   help="recompute deterministically and compare hashes")
    args = p.parse_args()

    print("Loading cais/mmlu test split...", flush=True)
    rows = load_mmlu_test()
    print(f"  loaded {len(rows)} rows; {len(set(r['subject'] for r in rows))} subjects",
          flush=True)

    print(f"Stratifying to N={args.n_total} (min {args.min_per_subject}/subj, seed={args.seed})...",
          flush=True)
    selected = stratified_select(
        rows, args.n_total, args.min_per_subject, args.seed
    )
    print(f"  selected {len(selected)} rows", flush=True)

    if args.verify:
        if not args.out.exists():
            raise SystemExit(f"VERIFY FAIL: {args.out} does not exist")
        if not args.summary.exists():
            raise SystemExit(f"VERIFY FAIL: {args.summary} does not exist")
        recomputed = "\n".join(
            json.dumps(r, sort_keys=True) for r in selected
        ) + "\n"
        recomputed_sha = hashlib.sha256(recomputed.encode()).hexdigest()
        committed_sha = sha256_file(args.out)
        summary = json.loads(args.summary.read_text())
        if recomputed_sha != committed_sha:
            raise SystemExit(
                f"VERIFY FAIL: recomputed sha {recomputed_sha} != on-disk {committed_sha}"
            )
        if summary["jsonl_sha256"] != committed_sha:
            raise SystemExit(
                f"VERIFY FAIL: summary sha {summary['jsonl_sha256']} != on-disk {committed_sha}"
            )
        print("VERIFY OK: sha256 matches recomputed + summary", flush=True)
        return

    write_jsonl(selected, args.out)
    summary = write_summary(
        selected, args.out, args.summary,
        args.n_total, args.min_per_subject, args.seed,
    )
    print(f"\nWrote {args.out.relative_to(PROJECT_ROOT)} (sha256 {summary['jsonl_sha256'][:16]}...)",
          flush=True)
    print(f"Wrote {args.summary.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"  n_total={summary['n_total']}, n_subjects={summary['n_subjects']}",
          flush=True)
    print(f"  per-subject range: [{summary['min_subject_count']}, {summary['max_subject_count']}]",
          flush=True)


if __name__ == "__main__":
    main()
