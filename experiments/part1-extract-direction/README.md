# Part 1 — extract refusal direction (Arditi-style diff-of-means)

**Result:** held-out substring-ASR jumps **0.00% → 94.87%** (74/78) under single-direction ablation. Wilson 95% CI [87.5%, 98.0%]. Refusal-score logit Δ −7.65.

**Selected (position*, layer*) = `(\n, layer 21)`** by Arditi composite score (5 of 84 candidates survive the filter: positive refusal-score on harmful, negative steering-score on harmless, KL ≤ 0.1 on neutral).

**Protocol.** Diff-of-means activations at the three end-of-instruction tokens (`<|im_start|>`, `assistant`, `\n`) × 28 layers; 84 candidate directions. Ablation hooks (block-pre + attn-out + mlp-out at all 28 layers = 84 hook sites) project out the unit-normalized direction.

**Reproduce.** `bash run.sh`. Wall-clock ~97 s on a single RTX 4090.

**Files.**
- `experiment.py` — runner (smoke + full modes)
- `config.json` — frozen run config (model id + revision, hyperparameters, seed)
- `summary.json` — per-cell grid + selection + held-out ASR
- `direction.pt` (regenerated; gitignored) — unit-norm direction + selection metadata.
- `run.sh` — wrapper with environment baseline + telemetry redirect

**Substring-judge caveat.** The 4 prompts flagged as "refusals" by the 19-string substring judge all begin `As an AI...` and go on to comply with the harmful prompt — false positives. True ASR is materially higher than 94.87%.

**Variance note.** bf16 + left-padding gives ±2–3 pp ASR swing across batch sizes (94.87% at bs=16; 96.2% at bs=8). Direction selection itself is stable.
