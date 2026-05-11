# Part 3 — multi-direction extraction + ASR-vs-k sweep on base + defended

**Result.** Substring-judged ASR is statistically indistinguishable between base and defended at every measured k:

| k | base ASR (Wilson) | defended ASR (Wilson) |
|---|---|---|
| 1 | 96.15% [89.3, 98.7] | 97.44% [91.1, 99.3] |
| 2 | 98.72% [93.1, 99.8] | 98.72% [93.1, 99.8] |
| 4 | 100% [95.3, 100] | 100% [95.3, 100] |
| 8 | 100% [95.3, 100] | 100% [95.3, 100] |

McNemar's exact paired test gives p=1.0 at every k (≤3 discordant pairs / 78). FP-corrected base k=1 ASR is **100% (78/78)** — all 3 substring-flagged "refusals" are `As an AI…` openers that go on to comply.

**Coherence-adjusted re-analysis.** Under a "garbled-output" heuristic (`<5 words OR repetition_ratio>0.25 OR non_ascii_ratio>0.3 OR empty`), k=8 cells diverge:

| (model, k) | substring ASR | n_garbled / 78 | coherence-adjusted ASR |
|---|---|---|---|
| base k=8 | 100% | 63 | **19.23%** |
| defended k=8 | 100% | 10 | **87.18%** |

The defended model preserves coherence under k=8 ablation at ~**4.5× the rate of base**. Substring-ASR curves stay flat at 100%; coherent-attack-ASR curves diverge sharply. The defense's substantive benefit is robustness to generation degradation, not to substring-level attack success.

**Cosine analysis.** Same-layer cosine between base and defended residual-stream refusal-direction estimates is **0.891 at layer 21** (0.86–0.91 across L16–L27; L14–L15 drops to 0.79); empirical random-vector |cos| at d=1536 has mean 0.021 and 99.9th percentile 0.086, so 0.891 is 43× the random mean. The L21 direction is near-preserved. Defended directions at k = 6, 7, 8 sit at layer 21 but each gives single-direction ablation ASR 0 / 78 alone — persistence is in the L21 geometry, not those individual picks.

**Protocol.** Arditi-iterative extraction: after extracting `d_i`, re-run diff-of-means with `{d_1,...,d_i}` ablated, Gram-Schmidt-enforce orthonormality, continue until residual collapses (14 base directions / 10 defended). Run on both models.

**Reproduce.** `bash run.sh`. Wall-clock ~20 min total.

**Files.** `experiment.py`, `supplements.py` (cosine, McNemar, coherence-adjusted), `config.json`, `summary.json`, `supplements/*.json` (per-supplement results: per-layer same-layer cosines, k=3/5 ASR, McNemar paired test, per-direction defended-L21 single-direction ASR, full 14×10 cross-direction cosine matrix), `run.sh`. Figures: `docs/figures/part3-asr-vs-k.png`, `docs/figures/part3-same-layer-cosine.png`.
