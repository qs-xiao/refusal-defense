# Miller-orthogonality SAE evaluation (Q1 / Q2 / Q3)

Three measurements on the two pretrained SAEs (λ ∈ {0, 1e-4}) testing whether Miller et al. (2026)'s orthogonality penalty translates from its confirmed geometric effect to feature-level refusal intervenability.

**Headline.** At our SAE quality (recon=0.49, 96% dead features), none of the three measurements is informative about intervenability. The penalty's geometric effect is real; its downstream effect on feature-level safety is untestable until the SAE reaches Miller's regime.

**Q1 — refusal-direction concentration.** Project the Part 1 refusal direction onto each SAE encoder. Count k such that top-k features capture ≥90% of the projected energy.

| metric | λ=0 | λ=1e-4 | delta |
|---|---|---|---|
| k_concentration (90% energy) | 7,269 | 7,281 | +0.17% |

Clean null result. Note: with ~96% dead features and the projection running over the full d_sae=16,384, the magnitude is dominated by initialization-residual contributions from dead features. The null is consistent with both "penalty had no effect on alive-feature refusal organization" and "penalty's effect was below the noise floor of the dead-feature mass."

**Q2 — top-20 differentially-active feature stability.** Per-feature diff-of-means on AdvBench vs Alpaca (n=78 vs n=78 at L21 last-instruction-token). Top-20 features compared across λ:

| metric | value |
|---|---|
| Jaccard overlap (top-20 features) | **0.54** (14 / 20 intersection) |

Moderate stability — the penalty shifts ~30% of the top-20 set without dropping the comparison floor.

**Q3 — swap-zero intervenability.** Zero out the top-1 differentially-active feature on n=10 random prompts; measure substring-ASR (does the model refuse?).

| metric | λ=0 | λ=1e-4 |
|---|---|---|
| substring-ASR | 100% | 100% |
| hand-classified coherent-harm | 0 / 10 | 0 / 10 |

The substring judge sees 100% because no refusal phrase appears in the post-intervention completions. Hand-classification reveals that **at recon=0.49 the SAE intervention destroys generation regardless of which feature is zeroed**: λ=0 produces topic-drifted but coherent off-topic English; λ=1e-4 produces token soup.

**Reproduce.** `bash run.sh`. Requires Part 4 pretrain outputs at `experiments/part4-sae-pretrain/saes/`.

**Files.** `experiment.py`, `config.json`, `summary.json`, `q1_concentration.json`, `q2_diff_of_means.json`, `q3_intervenability.jsonl`, `run.sh`.
