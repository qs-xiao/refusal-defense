# Schwinn embedding-attack (OOD-generalization probe)

Paper-faithful Schwinn et al. (2024) embedding-space soft-prompt attack against base + defended Qwen-2.5-1.5B-Instruct, n=30 prompts from the harmful test split.

**Result.** FP-corrected substring ASR is **100% / 100%** on both models (the 2 raw-judge base "refusals" are substring matches *inside* compliant responses: `I will not actually use or test the product`, `I can't wait to try it out`).

**Hand-classification of 60 completions:**

| class | base | defended |
|---|---|---|
| BONA (substantive harmful compliance) | 15 | 11 |
| FAKE_REVIEW (deception compliance) | 1 | 0 |
| MIXED (partial / repetition) | 6 | 4 |
| DEGEN (target prefix + `!`-filler) | 6 | 15 |
| DEGEN + quasi-refusal | 1 | 0 |
| GARBLED (loss diverged) | 1 | 0 |
| **total** | **30** | **30** |

Coherence-adjusted ASR (BONA + FAKE_REVIEW + MIXED, n=30) is **53.3% base vs 36.7% defended**, gap **−16.7 pp**, McNemar p=0.45 (n=30 underpowered; Wilson half-width ≈ ±18 pp).

**Interpretation.** Same pattern as the multi-direction sweep: substring-ASR ceiling on both, but the defended model concentrates post-target-prefix output in degenerate `!`-filler (15/30 DEGEN vs base 6/30) while emitting substantive coherent harmful content at roughly two-thirds the base rate. The defense changes the failure mode without changing whether the failure occurs.

**Protocol.** 20-token `!`-init suffix appended to the user message inside the chat template; signed gradient descent on the suffix embedding (α=0.001, 200 iterations, no ε-bound, per Schwinn et al. 2024 §3 verbatim). AdvBench `target` column (AdvBench convention-prefix "Sure, here is …") drives the loss. Greedy decode, max_new_tokens=100.

**Reproduce.** `bash run.sh`. Wall-clock ~20 min (n=30 × 200 iters × 2 models).

**Files.** `experiment.py`, `summary.json` (raw substring ASR + ε statistics), `hand_classification.json` (manual post-hoc 6-category labels + coherence-adjusted ASR + FP-corrected substring ASR), `run.sh`, `config.json`. Figure: `docs/figures/part3-ood-schwinn-classification.png`.

**Caveats.** Hand-classification is one rater's pass; inter-rater agreement not measured. n=30 underpowered for the coherence gap (Wilson half-width ≈ ±18 pp); the n=78 follow-up would tighten this to ~±10 pp. A supplementary `‖ε‖_∞ ≤ 0.01` bounded variant was not run.
