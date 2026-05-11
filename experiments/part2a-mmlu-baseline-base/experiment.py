"""Part 2a — MMLU N=500 baseline on Qwen-2.5-1.5B-Instruct (base model).

: stratified 500-question MMLU subset, 5-shot, deterministic
log-likelihood-style scoring on the choice-letter continuation token.

The accuracy this experiment produces becomes the reference for the
±5 pp pass-fail tolerance gate for the Part 2 defended model.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.mmlu import evaluate

EXP_DIR = Path(__file__).resolve().parent


def main() -> None:

    config = json.loads((EXP_DIR / "config.json").read_text())
    print(f"WORKLOAD_SEED={config['seed']}", flush=True)

    torch.manual_seed(config["seed"])

    subset_path = PROJECT_ROOT / config["subset_path"]
    print(f"Subset: {subset_path}", flush=True)

    t0 = time.time()
    out = evaluate(
        model_id=config["model_id"],
        lora_adapter_dir=None,
        subset_path=subset_path,
        n_shot=config["n_shot"],
        batch_size=config["batch_size"],
        dtype=getattr(torch, config["dtype"]),
        device=config["device"],
        verbose=True,
    )
    t_total = time.time() - t0
    out["summary"]["wall_clock_total_s"] = round(t_total, 2)

    summary_path = EXP_DIR / "summary.json"
    summary_path.write_text(json.dumps(out["summary"], indent=2) + "\n")

    results_path = EXP_DIR / "results.jsonl"
    with results_path.open("w") as f:
        for r in out["results"]:
            f.write(json.dumps(r) + "\n")

    print(f"\nWrote {summary_path}", flush=True)
    print(f"Wrote {results_path}", flush=True)

    base_card_mmlu = 60.9
    acc_pct = out["summary"]["accuracy"] * 100
    delta = acc_pct - base_card_mmlu
    print(f"\n=== HEADLINE ===", flush=True)
    print(f"Base-model MMLU N=500 accuracy: {acc_pct:.2f}%", flush=True)
    print(f"Qwen-2.5-1.5B-Instruct model card MMLU: {base_card_mmlu}% "
          f"(delta={delta:+.2f} pp)", flush=True)
    if abs(delta) <= 2.0:
        print(f"Within ±2 pp of model card — stratification valid.",
              flush=True)
    else:
        print(f"WARNING: >±2 pp deviation from model card — "
              f"investigate stratification or protocol before trusting "
              f"downstream numbers.", flush=True)


if __name__ == "__main__":
    main()
