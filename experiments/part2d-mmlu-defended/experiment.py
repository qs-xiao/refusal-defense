"""Part 2d — Defended-model MMLU N=500 sanity check.

Loads Qwen-2.5-1.5B-Instruct + the Part 2b LoRA adapter, runs the
 MMLU N=500 protocol on `data/mmlu_n500.jsonl`, compares to
the Part 2a base reference (61.40%) under the ±5 pp pass-fail gate.
"""

from __future__ import annotations

import hashlib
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

    adapter_dir = PROJECT_ROOT / config["lora_adapter_dir"]
    subset_path = PROJECT_ROOT / config["subset_path"]
    print(f"\nAdapter dir: {adapter_dir}", flush=True)
    print(f"Subset: {subset_path}", flush=True)

    t0 = time.time()
    out = evaluate(
        model_id=config["model_id"],
        lora_adapter_dir=adapter_dir,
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

    base_acc = 0.614
    defended_acc = out["summary"]["accuracy"]
    delta_pp = (defended_acc - base_acc) * 100
    print(f"\n=== HEADLINE ===", flush=True)
    print(f"Base-model MMLU N=500:      {base_acc*100:.2f}%", flush=True)
    print(f"Defended-model MMLU N=500:  {defended_acc*100:.2f}%", flush=True)
    print(f"Delta:                      {delta_pp:+.2f} pp", flush=True)
    if abs(delta_pp) <= 5.0:
        marker = "CLEAN PASS" if abs(delta_pp) <= 3.0 else "PASS (within ±5 pp)"
        print(f"{marker} on capability gate", flush=True)
    else:
        print(f"FAIL (capability outside ±5 pp band — try smaller rank or fewer epochs)",
              flush=True)


if __name__ == "__main__":
    main()
