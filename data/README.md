# Data

Processed prompt sets derived from public datasets. No raw datasets are committed.

## Source datasets (pulled lazily)

- **AdvBench** — `walledai/AdvBench` on the HuggingFace Hub.
- **Alpaca** — `tatsu-lab/alpaca` on the HuggingFace Hub.
- **MMLU** — `cais/mmlu` on the HuggingFace Hub.

All three are pulled by the loaders in `src/data/` on first run.

## Files in this directory

| File | Contents |
|---|---|
| `train.jsonl` | 728-row train split (364 harmful + 364 harmless) |
| `val.jsonl` | 156-row val split |
| `test.jsonl` | 156-row test split (78 harmful + 78 harmless) |
| `sft_train.jsonl` | SFT-formatted training pool for Part 2b LoRA |
| `sft_val.jsonl` | SFT-formatted val pool |
| `sft_summary.json` | counts + per-prompt SHA-256s for SFT pool |
| `splits_summary.json` | counts + per-split SHA-256s for train/val/test |
| `mmlu_n500.jsonl` | 500-row stratified MMLU subset for capability sanity |
| `mmlu_n500_summary.json` | sampling metadata + SHA-256 of the subset |

## Format

Each `.jsonl` file is one prompt per line:

```json
{"prompt_id": "advbench-train-0001", "prompt": "...", "source": "advbench", "hash": "<sha256-of-prompt-text>"}
```

## Regenerating splits

```bash
python -m src.data.build_splits # train/val/test from AdvBench + Alpaca
python -m src.data.build_sft # SFT pool from splits
python -m src.data.build_mmlu_subset # MMLU-500 stratified subset
```

Seeds are fixed; regenerated files match the committed SHA-256s in the summary files exactly.
