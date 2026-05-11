# Part 2d — defended-model MMLU (capability sanity)

**Result:** LoRA-defended Qwen-2.5-1.5B-Instruct on the n=500 stratified MMLU subset, 5-shot: **60.40%** (302/500). Δ vs base = −1.00 pp. **Capability gate passes** (within the ±5 pp envelope).

**Protocol.** Identical to Part 2a (same data, same decoding, same chat template); only difference is the LoRA adapter loaded on top of Qwen-2.5-1.5B-Instruct.

**Reproduce.** `bash run.sh` (requires Part 2b's LoRA adapter at `checkpoints/part2-lora-defense-v1/`).

**Files.** `experiment.py`, `config.json`, `summary.json` (per-subject + aggregate accuracy), `run.sh`.
