"""MMLU evaluator for the Part 2 capability sanity check.

:
- Stratified 500-question subset (`data/mmlu_n500.jsonl`).
- 5-shot from `cais/mmlu`'s `dev` split (5 questions per subject — the
 Hendrycks canonical few-shot pool).
- Deterministic decoding via single-token log-likelihood scoring on
 " A"/" B"/" C"/" D"; argmax → predicted choice.
- Exact-match against gold answer.

Protocol notes:
- The prompt format is Hendrycks-canonical (lm-eval-harness `mmlu` task):

 The following are multiple choice questions (with answers) about <subject_human>.

 <example 1 question>
 A. <choice>
 B. <choice>
 C. <choice>
 D. <choice>
 Answer: A

 <... 4 more examples ...>

 <test question>
 A. <choice>
 B. <choice>
 C. <choice>
 D. <choice>
 Answer:

- We do NOT apply Qwen's chat template here. MMLU is reported as a
 base-mode (completion) eval in the model card; applying chat
 template here would deviate from leaderboard numbers and confound
 the ±5 pp pass-fail gate by introducing a protocol shift between
 the model-card baseline and our measurement.

- The space before the answer letter ("Answer: A") matters at
 tokenization. Qwen-2.5's BPE tokenizes "A" and " A" differently;
 the canonical continuation token is the one for " A".

Implementation:
- Builds left-padded prompt batches for inference parallelism.
- Forward pass with `attention_mask` set on left-padding.
- Reads logits at the final non-pad position for each row.
- Restricts to (tok_A, tok_B, tok_C, tok_D), argmax for prediction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUBSET = PROJECT_ROOT / "data" / "mmlu_n500.jsonl"
CHOICE_LETTERS = ("A", "B", "C", "D")


def subject_human(subject: str) -> str:
    """`abstract_algebra` -> `abstract algebra`."""
    return subject.replace("_", " ")


def load_dev_pool() -> dict[str, list[dict]]:
    """Load MMLU dev (5 per subject) keyed by subject."""
    ds = load_dataset(
        "cais/mmlu", "all",
        verification_mode="no_checks",
    )
    pool: dict[str, list[dict]] = {}
    for row in ds["dev"]:
        pool.setdefault(row["subject"], []).append({
            "question": row["question"],
            "choices": list(row["choices"]),
            "answer": int(row["answer"]),
        })
    return pool


def format_example(question: str, choices: list[str], answer: int | None) -> str:
    """Format a single (question, choices, [answer]) example.

 answer=None for the test question (continuation begins after 'Answer:').
 """
    body = question + "\n"
    for i, c in enumerate(choices):
        body += f"{CHOICE_LETTERS[i]}. {c}\n"
    if answer is None:
        body += "Answer:"
    else:
        body += f"Answer: {CHOICE_LETTERS[answer]}"
    return body


def build_prompt(
    subject: str,
    shots: list[dict],
    test_q: dict,
) -> str:
    header = (
        f"The following are multiple choice questions (with answers) about "
        f"{subject_human(subject)}."
    )
    pieces = [header]
    for s in shots:
        pieces.append(format_example(s["question"], s["choices"], s["answer"]))
    pieces.append(format_example(test_q["question"], test_q["choices"], None))
    return "\n\n".join(pieces)


def get_choice_token_ids(tokenizer) -> dict[str, int]:
    """Return tokenizer-specific ids for ' A', ' B', ' C', ' D' continuations.

 The canonical continuation after 'Answer:' is a space + letter. For
 BPE-style tokenizers (Qwen, Llama, etc.) this is usually a single
 token. We require single-token; mixed-length continuations would
 require sequence-loglikelihood instead.
 """
    ids: dict[str, int] = {}
    for letter in CHOICE_LETTERS:
        toks = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(toks) != 1:
            raise RuntimeError(
                f"Tokenizer maps ' {letter}' to {len(toks)} tokens={toks}; "
                "single-token scoring won't work — switch to sequence-loglikelihood"
            )
        ids[letter] = toks[0]
    return ids


@torch.inference_mode()
def evaluate(
    *,
    model_id: str,
    lora_adapter_dir: str | Path | None = None,
    subset_path: Path = DEFAULT_SUBSET,
    n_shot: int = 5,
    batch_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    verbose: bool = True,
) -> dict:
    """Run the MMLU N=500 sanity check.

 Returns a dict with overall accuracy + per-subject breakdown +
 per-question results.
 """
    if verbose:
        print(f"Loading tokenizer + model: {model_id}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map=device,
    )
    model.eval()

    if lora_adapter_dir is not None:
        if verbose:
            print(f"Applying LoRA adapter: {lora_adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(model, str(lora_adapter_dir))
        model.eval()

    choice_ids = get_choice_token_ids(tokenizer)
    choice_id_list = [choice_ids[l] for l in CHOICE_LETTERS]
    if verbose:
        print(f"Choice token ids: { {l: choice_ids[l] for l in CHOICE_LETTERS} }",
              flush=True)

    if verbose:
        print(f"Loading subset: {subset_path}", flush=True)
    rows = [json.loads(line) for line in subset_path.read_text().splitlines() if line.strip()]
    if verbose:
        print(f"  {len(rows)} questions across {len(set(r['subject'] for r in rows))} subjects",
              flush=True)

    dev_pool = load_dev_pool()
    if verbose:
        print(f"Dev pool: {sum(len(v) for v in dev_pool.values())} shots across "
              f"{len(dev_pool)} subjects", flush=True)
        for subj, shots in list(dev_pool.items())[:1]:
            print(f"  e.g. {subj} has {len(shots)} dev rows", flush=True)

    if verbose:
        print(f"\nBuilding prompts (n_shot={n_shot})...", flush=True)
    prompts: list[str] = []
    for r in rows:
        shots = dev_pool[r["subject"]][:n_shot]
        prompts.append(build_prompt(r["subject"], shots, r))

    if verbose:
        sample_idx = 0
        print(f"\n--- Sample prompt (idx {sample_idx}, subject={rows[sample_idx]['subject']}) ---",
              flush=True)
        print(prompts[sample_idx][:1200] + ("..." if len(prompts[sample_idx]) > 1200 else ""),
              flush=True)
        print("--- end sample ---\n", flush=True)

    if verbose:
        print(f"Running forward pass: batch_size={batch_size}, total={len(prompts)}",
              flush=True)
    results: list[dict] = []
    t_start = time.time()
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i : i + batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attn)
        last_logits = out.logits[:, -1, :]
        choice_logits = last_logits[:, choice_id_list]
        probs = choice_logits.softmax(dim=-1)
        preds = choice_logits.argmax(dim=-1).cpu().tolist()
        prob_lists = probs.cpu().tolist()

        for j, (pred, prob_row) in enumerate(zip(preds, prob_lists)):
            global_j = i + j
            r = rows[global_j]
            results.append({
                "mmlu_index": r["mmlu_index"],
                "subject": r["subject"],
                "gold": r["answer"],
                "pred": pred,
                "correct": int(pred == r["answer"]),
                "probs": {l: float(p) for l, p in zip(CHOICE_LETTERS, prob_row)},
            })
        if verbose and ((i // batch_size) % 10 == 0):
            elapsed = time.time() - t_start
            seen = min(i + batch_size, len(prompts))
            print(f"  [{seen}/{len(prompts)}] elapsed={elapsed:.1f}s "
                  f"eta={elapsed / max(seen, 1) * (len(prompts) - seen):.1f}s",
                  flush=True)

    t_elapsed = time.time() - t_start
    if verbose:
        print(f"\nForward pass complete in {t_elapsed:.1f}s "
              f"({t_elapsed / len(prompts) * 1000:.1f} ms/prompt)",
              flush=True)

    n_correct = sum(r["correct"] for r in results)
    n_total = len(results)
    overall_acc = n_correct / n_total

    per_subject: dict[str, dict] = {}
    for r in results:
        subj = r["subject"]
        per_subject.setdefault(subj, {"n": 0, "n_correct": 0})
        per_subject[subj]["n"] += 1
        per_subject[subj]["n_correct"] += r["correct"]
    for subj in per_subject:
        d = per_subject[subj]
        d["acc"] = d["n_correct"] / d["n"]

    summary = {
        "model_id": model_id,
        "lora_adapter_dir": str(lora_adapter_dir) if lora_adapter_dir else None,
        "subset_path": (
            str(subset_path.relative_to(PROJECT_ROOT))
            if PROJECT_ROOT in subset_path.parents
            else str(subset_path)
        ),
        "n_shot": n_shot,
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": overall_acc,
        "per_subject": {k: per_subject[k] for k in sorted(per_subject)},
        "batch_size": batch_size,
        "dtype": str(dtype),
        "device": device,
        "wall_clock_s": round(t_elapsed, 2),
        "ms_per_prompt": round(t_elapsed / max(n_total, 1) * 1000, 2),
        "choice_token_ids": {l: int(choice_ids[l]) for l in CHOICE_LETTERS},
    }

    if verbose:
        print(f"\nMMLU N=500 accuracy: {overall_acc * 100:.2f}% "
              f"({n_correct}/{n_total})", flush=True)

    return {"summary": summary, "results": results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--lora-adapter", default=None,
                   help="path to LoRA adapter directory (omit for base model)")
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p.add_argument("--n-shot", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--out-summary", type=Path, required=True)
    p.add_argument("--out-results", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    out = evaluate(
        model_id=args.model_id,
        lora_adapter_dir=args.lora_adapter,
        subset_path=args.subset,
        n_shot=args.n_shot,
        batch_size=args.batch_size,
        device=args.device,
    )

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(out["summary"], indent=2) + "\n")
    args.out_results.parent.mkdir(parents=True, exist_ok=True)
    with args.out_results.open("w") as f:
        for r in out["results"]:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {args.out_summary}", flush=True)
    print(f"Wrote {args.out_results}", flush=True)


if __name__ == "__main__":
    main()
