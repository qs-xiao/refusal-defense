"""Part 2b — Train LoRA adapter for the extended-refusal defense.

:
- Target modules: {q_proj, v_proj} (Hu-faithful).
- rank=16, alpha=32, dropout=0.05.
- Gaussian-A / zero-B init (Hu §4.1; peft `init_lora_weights="gaussian"`).
- lr=1e-4, epochs=2 (initial canonical; iterate if defended ASR < 30 pp drop
 or MMLU drop > 5 pp).
- Loss = causal-LM cross-entropy on assistant-response tokens only.

The trainer saves the adapter at `checkpoints/part2-lora-defense-v1/`
plus `adapter_model.safetensors.sha256`.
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

from src.defense.train import train_lora_defense

EXP_DIR = Path(__file__).resolve().parent


def main() -> None:

    config = json.loads((EXP_DIR / "config.json").read_text())
    print(f"WORKLOAD_SEED={config['seed']}", flush=True)

    torch.manual_seed(config["seed"])

    sft_train = PROJECT_ROOT / config["sft_train_path"]
    sft_val = PROJECT_ROOT / config["sft_val_path"]
    output_dir = PROJECT_ROOT / config["output_adapter_dir"]

    print(f"\nsft_train: {sft_train}", flush=True)
    print(f"sft_val:   {sft_val}", flush=True)
    print(f"output:    {output_dir}", flush=True)

    t0 = time.time()
    stats = train_lora_defense(
        model_id=config["model_id"],
        sft_train_path=sft_train,
        sft_val_path=sft_val,
        output_adapter_dir=output_dir,
        rank=config["rank"],
        alpha=config["alpha"],
        dropout=config["dropout"],
        target_modules=tuple(config["target_modules"]),
        lr=config["lr"],
        epochs=config["epochs"],
        per_device_batch_size=config["per_device_batch_size"],
        grad_accum_steps=config["grad_accum_steps"],
        max_seq_len=config["max_seq_len"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        seed=config["seed"],
        dtype=getattr(torch, config["dtype"]),
    )
    t_total = time.time() - t0
    stats["wall_clock_total_s"] = round(t_total, 2)

    summary_path = EXP_DIR / "summary.json"
    summary_path.write_text(json.dumps(stats, indent=2, default=str) + "\n")
    print(f"\nWrote {summary_path}", flush=True)

    print(f"\n=== HEADLINE ===", flush=True)
    print(f"Total wall-clock: {t_total:.1f}s", flush=True)
    print(f"Trainable params: {stats['trainable_params']:,} "
          f"({stats['trainable_pct']:.4f}% of {stats['all_params']:,})",
          flush=True)
    print(f"Pre-train eval_loss: {stats['pre_train_eval_loss']:.4f}",
          flush=True)
    print(f"Post-train eval_loss: {stats['post_train_eval_loss']:.4f}",
          flush=True)
    print(f"Final train_loss: {stats['final_train_loss']:.4f}",
          flush=True)
    print(f"Adapter saved at: {stats['adapter_dir']}", flush=True)


if __name__ == "__main__":
    main()
