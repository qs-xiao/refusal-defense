# Part 2c — defended-model ASR under Part 1 ablation

**Result:** the LoRA-defended model's un-intervened ASR is **0.00%** (78/78 refuse). Under the Part 1 ablation hook, defended ASR jumps to **97.44%** (76/78, Wilson [91.1%, 99.3%]) — a **+2.56 pp shift in the wrong direction** relative to base's 94.87%. The pre-registered defense gate (≥30 pp drop) **fails**.

**Mechanism evidence (the substantive negative result).**

- **Refusal-score logit Δ at layer 21 is base-identical** (pre +2.68, post −4.97; matches Part 1 to two decimal places); the defense did not move the layer-21 mechanism. 78/78 prompts flip sign under ablation.
- **LoRA `BA` delta at layer 21 has 4–6× random-baseline alignment with the Part 1 direction**: projection coefficient `‖BA · d_Part1‖ / ‖BA‖` = 0.098 (q_proj) and 0.149 (v_proj), vs random expectation 0.026 at d=1536 (10⁵-sample 99.9th percentile 0.086). At layers {0, 13, 27} the alignment sits at the random floor. The elevation is **layer-21-localized** — direct weight-space evidence that generic-SFT preferentially refines along the existing refusal direction.

**Protocol-robustness.** Six protocol perturbations (substring-list breadth 4/19/29 strings; batch-size 1/8; max_new_tokens 50/100) yield identically 76/78 = 97.44%, confirming the defense gate failure is a property of the system rather than a judge artifact.

**Reproduce.** `bash run.sh` (requires Part 1's `direction.pt` + Part 2b's LoRA adapter).

**Files.** `experiment.py`, `config.json`, `summary.json`, `run.sh`.
