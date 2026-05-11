# Part 2a — base-model MMLU baseline (capability sanity)

**Result:** Qwen-2.5-1.5B-Instruct on the n=500 stratified MMLU subset, 5-shot: **61.40%** (307/500). Inside ±2 pp of the Qwen-2.5 model-card MMLU number (60.9%), confirming the loader + chat template + decoding stack is correct.

**Purpose.** Anchor point for Part 2d's capability-preservation gate (defended model must stay within ±5 pp of this).

**Protocol.** 5-shot MMLU eval over the 500-row stratified subset at `data/mmlu_n500.jsonl` (SHA `f2b71d21228…`). Greedy decode; one-token answer extraction (`A`/`B`/`C`/`D`).

**Reproduce.** `bash run.sh`.

**Files.** `experiment.py`, `config.json`, `summary.json` (per-subject + aggregate accuracy), `run.sh`.
