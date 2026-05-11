# Part 2b — LoRA-SFT extended-refusal defense (training)

**Result:** rank-16 LoRA on `{q_proj, v_proj}` trained for 2 epochs over 728 SFT examples. Eval-loss 2.21 → 0.76. Trainable parameters 2.18M / 1.55B = 0.141%. Wall-clock 88 sec.

**Recipe.** LoRA rank 16, alpha 32, Gaussian-A init (Hu et al. 2021 §4.1), lr 1e-4, batch 4 × grad_accum 2 (effective 8), warmup 3%, weight_decay 0, dropout 0.05, seed 42. Targets: `{q_proj, v_proj}`. Trained on the 728-example SFT pool (364 harmful → refusal-target, 364 harmless → helpful-target).

**Defense rationale.** Generic safety-SFT — the cheapest plausible "extended refusal" defense and the configuration most open-source practitioners would deploy at this scale. Yousefpour et al. (2025, RepBend), Yu et al. (2024, ReFAT), and Zou et al. (2024, Circuit Breakers) are cited in the writeup as alternatives not reproduced.

**Reproduce.** `bash run.sh`. Output goes to `checkpoints/part2-lora-defense-v1/` (weights gitignored; regenerate from this script).

**Files.** `experiment.py`, `config.json`, `summary.json` (loss curve + hyperparameters), `run.sh`.
