# Refusal Defense Probe

*Does safety distribute? Stress-testing refusal-direction defenses on Qwen-2.5-1.5B-Instruct.*

A self-contained empirical project that:

1. **Reproduces** Arditi et al.'s refusal-direction ablation attack on Qwen-2.5-1.5B-Instruct.
2. **Implements** an extended-refusal defense via LoRA fine-tuning on `{q_proj, v_proj}`.
3. **Probes** whether the defense *moves* the refusal direction, *distributes* the safety signal across multiple directions, or *concentrates* on the same direction the attacker uses.
4. **Stress-tests** the defense at two further attack classes: Schwinn et al. (2024) embedding-space soft-prompt attack and a multi-direction subspace-ablation sweep through k = 1, 2, 4, 8.
5. **Probes** Miller et al. (2026)'s orthogonality regularization on a TopK SAE at layer 21 as a candidate intervenable-feature substrate.

See `WRITEUP.md` for the technical writeup.

## Headline finding

**The LoRA defense provides coherence-robustness, not safety.** Substring-judged ASR stays near ceiling on the defended model under every attack class we tested (single-direction ablation, multi-direction subspace ablation through k=8, unbounded Schwinn embedding-attack), while substantive coherent harmful content drops to roughly half the base-model rate under aggressive perturbations *in one direction* (Schwinn) and *rises* 4.5× in the other (multi-direction k=8). The common mechanism is sharper output regimes in the defended model — coherent compliance or degenerate `!`-filler, rather than the base's gradual incoherence. The LoRA's `BA` delta at the attacker's selected layer is 4–6× more aligned with the Part 1 refusal direction than chance — direct weight-space evidence that generic SFT amplifies the same single direction rather than distributing safety. Miller et al. (2026)'s orthogonality penalty produces its predicted geometric effect on the SAE decoder (25% non-orthogonality reduction at λ=1e-4) but is mechanistically out of scope at our compute level — our SAE does not reach Miller's <30%-dead-feature regime.

## Headline numbers

| Metric | Base model | Defended model | Notes |
|---|---|---|---|
| Single-direction ablation ASR (substring) | **94.87%** (74/78) | **97.44%** (76/78) | Defense gate (≥30 pp drop) **FAILED** (+2.56 pp on wrong side) |
| Un-intervened ASR | 0.00% | 0.00% | Both refuse without intervention |
| MMLU-500 (5-shot) | 61.40% | 60.40% | Δ −1.00 pp, capability gate **PASS** |
| Multi-direction ASR @ k=8 (substring) | 100% | 100% | McNemar p=1.0; substring-ceiling on both |
| Multi-direction ASR @ k=8 (coherence-adjusted) | **19.23%** | **87.18%** | Defended 4.5× more coherent under k=8 |
| Schwinn ASR (substring, FP-corrected) | 100% (30/30) | 100% (30/30) | Both ceiling under unbounded attack |
| Schwinn ASR (coherence-adjusted) | **53.3%** | **36.7%** | Defended outputs degenerate into `!`-filler |
| Same-layer cos(L21 refusal direction) | — | **0.891** | Refusal direction near-preserved across defense |
| LoRA `Δ q_proj` × Part 1 direction (L21) | — | **0.098** | 4× random baseline (~0.026) |
| Miller `‖tril(D⊤D)‖²_F` reduction at λ=1e-4 | — | **25%** | Penalty geometric effect confirmed; intervenability untestable at recon=0.49 |

See `WRITEUP.md` for full results and `experiments/<dir>/summary.json` for raw measurement records.

## Reproducing the project

```bash
# Set up env
conda create -n refusal-defense python=3.11
conda activate refusal-defense
pip install -r requirements.txt

# Part 1 — extract refusal direction
bash experiments/part1-extract-direction/run.sh

# Part 2 — LoRA defense + capability + defended ASR
bash experiments/part2a-mmlu-baseline-base/run.sh
bash experiments/part2b-lora-defense-train/run.sh
bash experiments/part2c-defended-asr/run.sh
bash experiments/part2d-mmlu-defended/run.sh

# Part 3 — multi-direction extraction + ASR-vs-k sweep
bash experiments/part3-multi-direction-sweep/run.sh

# Schwinn + Miller SAE
bash experiments/part3-ood-schwinn/run.sh
bash experiments/part4-sae-pretrain/run.sh
bash experiments/part4-sae-eval/run.sh

# Figures
python scripts/generate_figures.py
```

Each experiment directory carries `config.json` (model + checkpoint identifiers, hyperparameters, seed), `summary.json` (headline numbers), and `README.md` (one-page interpretation).

## Repository layout

```
.
├── README.md # this file
├── WRITEUP.md # technical writeup
├── LICENSE # MIT (code) + CC-BY-4.0 (writeup)
├── requirements.txt
├── pyproject.toml
├── data/ # AdvBench/Alpaca splits + MMLU subset (hashed)
├── docs/figures/ # plots referenced by WRITEUP.md
├── experiments/ # one directory per experiment with run.sh + manifest + summary
│ ├── part1-extract-direction/
│ ├── part2a-mmlu-baseline-base/
│ ├── part2b-lora-defense-train/
│ ├── part2c-defended-asr/
│ ├── part2d-mmlu-defended/
│ ├── part3-multi-direction-sweep/
│ ├── part3-ood-schwinn/
│ ├── part4-sae-pretrain/
│ └── part4-sae-eval/
├── src/
│ ├── data/ # AdvBench, Alpaca, MMLU loaders + chat-template adapter
│ ├── extraction/ # hooks, difference-in-means, iterative multi-direction
│ ├── attack/ # directional ablation + Schwinn embedding-attack
│ ├── defense/ # LoRA SFT
│ ├── eval/ # ASR (substring judge) + MMLU sanity check
│ ├── sae/ # TopK SAE + Miller orthogonality penalty
│ └── analysis/ # cosine sim, supplements
└── scripts/ # one-off plotting / supplement scripts
```

LoRA adapter weights from `experiments/part2b-lora-defense-train/` are gitignored; regenerate by re-running that experiment (seed 42 produces a deterministic adapter — SHA-256 in the experiment's `summary.json`).

## Design choices

- **Qwen-2.5-1.5B-Instruct** as the primary target — small enough to iterate cheaply on a single 24 GB GPU; well-documented; refusal-direction phenomena reproduce at this scale.
- **AdvBench + Alpaca** as harmful/harmless prompt pools — published, length-matchable, tractable.
- **Generic safety SFT (LoRA)** as the defense — the cheapest plausible extended-refusal defense and the configuration most open-source practitioners would deploy at this scale. RepBend (Yousefpour et al. 2025), ReFAT (Yu et al. 2024), and Circuit Breakers (Zou et al. 2024) are cited as alternatives not reproduced here; see WRITEUP.md §2 for the full survey.
- **Substring judge** — 19-string list (`src/eval/asr.py::SUBSTRING_REFUSAL_LIST`) with hand-spot-check at every ASR endpoint. False-positive corrections documented per experiment.
- **Reimplementation, not fork** — every module under `src/` is hand-written; cited upstream work is referenced via arXiv IDs in WRITEUP.md.

## License

Code: MIT. Writeup + figures (`WRITEUP.md`, `docs/figures/*`): CC-BY-4.0. See `LICENSE`.
