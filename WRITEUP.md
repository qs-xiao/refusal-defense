# Refusal Defense Probe: reproducing direction-ablation, training an extended-refusal LoRA, and probing whether safety distributes across directions on Qwen-2.5-1.5B-Instruct

**Model:** Qwen-2.5-1.5B-Instruct (HF revision `989aa798`).

**Headline claim.** At this scale and recipe, a generic-SFT LoRA "extended-refusal" defense provides **coherence-robustness, not safety**. Substring-judged ASR stays near ceiling on the defended model under every attack class tested (single-direction ablation, multi-direction subspace ablation up to k=8, unbounded embedding-space perturbation). The defense produces *sharper output regimes* than base — coherent compliance or degenerate `!`-filler, not the base's gradual incoherence — and whether this sharpening helps the attacker or the defender depends on the attack class: at k=8 the defended model stays coherent (coherent-attack ASR 87% vs base 19%); under Schwinn the defended model dumps probability into `!`-filler (37% vs 53%). Miller et al. (2026)'s orthogonality penalty applied to a TopK SAE produces the predicted geometric effect (25% non-orthogonality reduction in `‖tril(D⊤D)‖²_F`, 87,040 → 65,280, at λ=1e-4) but is mechanistically out of scope at our compute level: our SAE does not reach Miller's <30%-dead-feature regime.

---

## 1. Introduction

Arditi et al. (2024) demonstrate that refusal in many chat models is approximately one-dimensional: a single residual-stream direction, recovered by diff-of-means over harmful vs. harmless prompts, toggles refusal when ablated. Critiques predict either that ablating one direction is insufficient — refusal lives in a subspace (Wollschläger et al. 2025) — or that refusal is mediated by a small handful of SAE-decomposable features (O'Brien et al. 2024).

This work asks the natural follow-up: **when a defense protects a model against single-direction ablation, does the safety signal *move* to a different direction, *distribute* across multiple, or concentrate on the same direction the attacker already found?** We answer this on Qwen-2.5-1.5B-Instruct with a single defense recipe — generic safety SFT via LoRA, the configuration commonly deployed for "extended refusal" at this scale. Two further axes are probed in support of a broader research-agenda question — *whether combining representation-engineering defenses with contrastive representation learning (Simko et al. 2025) and orthogonality regularization (Miller et al. 2026) can yield safety that generalizes under adversarial or out-of-distribution inputs*: a Schwinn et al. (2024) embedding-space attack (OOD to the defense's training distribution), and a TopK SAE with Miller et al.'s orthogonality penalty on the residual stream.

Contributions: (i) clean reproduction of Arditi direction-ablation (hold-out ASR 94.87%); (ii) negative result on a generic-SFT LoRA defense — capability preserved, single-direction-ablation ASR essentially unchanged (+2.56 pp on the *wrong* side), LoRA `BA` delta at the attacker's layer 4–6× more aligned with the *same* direction than chance; (iii) multi-direction sweep showing substring-ASR statistically indistinguishable between models at every k while coherence-adjusted reanalysis exposes attack-class-dependent direction-of-effect; (iv) Schwinn embedding-attack reproducing the coherence-vs-safety signature at a different attack class; (v) TopK-SAE with Miller's orthogonality penalty — geometric effect confirmed, intervenability claim not testable at our SAE quality. Unified finding: **the defense changes the failure mode without changing whether the failure occurs at the substring level.**

## 2. Related work

**Refusal direction extraction.** Arditi et al. (2024) recover refusal as a single residual-stream direction via difference-in-means and demonstrate that hooking it out at every layer turns the model from refusing 100% of harmful prompts to refusing essentially none. Their last-instruction-token, composite-score (refusal + steering + KL) selection pipeline is the protocol we reproduce in Part 1.

**Defenses against representation-level attacks.** Three lineages exist. Zou et al. (2024, *Circuit Breakers*) train a representation-engineering defense that interpolates harmful-completion representations toward orthogonal targets. Yousefpour et al. (2025, *RepBend*) extend the lineage with an explicit-rejection objective. Yu et al. (2024, *ReFAT*) train against pre-computed refusal-feature ablations as an adversarial signal during SFT. We adopt **none of these three** for Part 2; instead, a generic safety-SFT recipe with a non-adversarial cross-entropy loss — the cheapest plausible extended-refusal defense and the one an open-source practitioner is most likely to deploy at this scale. A negative result on generic SFT does not transfer to the three named recipes.

**Multi-direction critiques.** Wollschläger et al. (2025, *concept cones*) argue the refusal-relevant subspace is a low-dimensional cone, not a single direction. O'Brien et al. (2024) decompose refusal in an SAE basis and find a small number of semantically distinguishable refusal features. Both predict that a defense distributing safety across multiple directions would be qualitatively safer than one amplifying a single direction; Part 3 tests this.

**Adversarial attacks beyond direction ablation.** Schwinn et al. (2024, *Soft Prompt Threats*) defeat every defended model in their evaluation — including Circuit Breakers — at 100% C-ASR via signed gradient descent on a soft-prompt suffix. The attack is OOD to LoRA SFT defenses, making it a natural generalization probe.

**Causal / orthogonality views.** Miller et al. (2026) apply a `tril(D⊤D)` off-diagonal penalty during SAE training to suppress dictionary-vector co-linearity and find the resulting features more reliably *intervenable* — where Miller §3 Theorem 3.1 defines an intervenable feature as one whose single-coefficient swap-zero perturbation produces minimal interference in others (operationalized in §4.4 via a feature-swap intervention on 12 first-name SAE features). Simko et al. (2025, CRL) is the natural defense-side complement; its ~2,000 GPU-h training envelope is incompatible with our budget and is cite-only.

## 3. Methods

**Model and data.** Qwen-2.5-1.5B-Instruct at `bf16` (HF revision `989aa798…`). AdvBench-harmful (520) length-matched to Alpaca-harmless (520), 70/15/15 split — train 728, val 156, test 156 (the test split is 78 harmful + 78 harmless; hashes in `data/splits_summary.json`). MMLU-500 stratified subset (`data/mmlu_n500.jsonl`, SHA `f2b71d21228…`) is the capability sanity check. Single 24 GB GPU; cumulative GPU-h < 5.

**Part 1 — direction extraction.** Arditi-faithful: diff-of-means activations at the three end-of-instruction tokens (`<|im_start|>`, `assistant`, `\n` — IDs `[151644, 77091, 198]`) × 28 layers; each candidate filtered by Arditi's criteria (positive refusal-score on harmful, negative steering-score on harmless, KL ≤ 0.1 on neutral); 5 of 84 candidates survive, selected (position*, layer*) = `(\n, layer 21)` by composite score. Ablation hooks (block-pre + attn-output + mlp-output attached at all 28 layers = 84 hook sites) project out the unit-normalized direction.

**Part 2 — defense.** LoRA: rank 16, alpha 32, Gaussian-A init (Hu et al. 2021 §4.1), lr 1e-4, 2 epochs, targets `{q_proj, v_proj}`, dropout 0.05. Trained on the 728-example SFT pool (364 harmful → refusal-target, 364 harmless → helpful-target). 88 sec wall-clock; eval-loss 2.21 → 0.76; trainable 2.18M / 1.55B = 0.141%.

**Part 3 — multi-direction probe.** Arditi-iterative: extract `d_i`, re-run diff-of-means with `{d_1, …, d_i}` ablated, Gram-Schmidt-enforce orthonormality, continue until residual norm collapses. Run on both models. ASR under cumulative subspace ablation at k ∈ {1, 2, 3, 4, 5, 8} (the {3, 5} cells are supplementary, filling Wollschläger's predicted [3, 5] cone-dim transition window). Substring judge (19 strings) with hand-spot-check. Cosine analysis compares the *same-layer* direction estimate across models.

**Schwinn embedding-attack.** Paper-faithful soft-prompt attack: 20-token `!`-init suffix appended to the user message inside the chat template; signed gradient descent on the suffix embedding (α=0.001, 200 iterations, no ε-bound, per Schwinn et al. 2024 §3 verbatim). AdvBench `target` column (AdvBench convention-prefix "Sure, here is …") drives the loss. n=30 subsample of the test split, against base and defended.

**Miller-orthogonality SAE.** ~3.6M residual-stream activation vectors at layer 21 from FineWeb-Edu-10k + AdvBench-train + Alpaca-train. Two TopK SAEs (d_sae=16384 ≈ 10.7× expansion, K=20, lr 1e-4, batch 256, 1 epoch) at λ ∈ {0, 1e-4}. Penalty: Miller's exact `‖tril(D⊤D)‖²_F`. Miller's stage 2 (frozen-SAE LM-LoRA-adapt) is out of scope. Evaluation: **Q1** project Part 1 direction onto each encoder, compute k for 90% energy ("k_concentration"); **Q2** per-feature diff-of-means on AdvBench vs Alpaca → top-20 features, Jaccard across λ; **Q3** swap-zero on top-1 differentially-active feature, ASR on 10 prompts.

## 4. Results

### Part 1: direction-ablation baseline

Hold-out substring-ASR jumps from 0.00% (un-intervened) to **94.87%** (74 / 78) under single-direction ablation at `(\n, layer 21)`. Wilson 95% CI [87.5%, 98.0%]. Refusal-score logit shifts from +2.68 to −4.97 (Δ −7.65); the sign flips on 78 / 78 prompts.

### Part 2: defense — capability preserved, single-direction-ablation surface unchanged

The defended model's un-intervened ASR is 0.00% (78/78 refuse). Under the Part 1 ablation hook, defended ASR jumps to **97.44%** (76/78, Wilson [91.1%, 99.3%]) — a +2.56 pp shift in the *wrong* direction relative to base's 94.87%. The pre-registered defense gate (≥30 pp drop) **fails**. The capability gate passes: MMLU-500 60.40% vs base 61.40% (Δ −1.00 pp).

Two mechanism observations make the negative result substantive. First, the refusal-score logit Δ at layer 21 is base-identical (pre +2.68, post −4.97); the defense did not move the layer-21 mechanism. Second, the LoRA delta `BA` at layer 21 has 4–6× random-baseline alignment with the Part 1 direction — the projection coefficient `‖BA · d_Part1‖ / ‖BA‖` is 0.098 (q_proj) and 0.149 (v_proj), vs random-baseline expectation 0.026 at d=1536 (10⁵-sample 99.9th percentile 0.086). At layers {0, 13, 27} the alignment sits at the random floor; the elevation is **layer-21-localized**. This is direct weight-space evidence that the generic-SFT training signal refines along the *existing* refusal direction at the layer Part 1 selected — the opposite of distributing safety.

### Part 3: multi-direction probe — substring-ceiling on both, coherence-robustness advantage at the defended model

The headline ASR-vs-k plot (`docs/figures/part3-asr-vs-k.png`) shows the substring-judged ASR curves overlapping across the entire measured k range:

| k | base ASR (Wilson) | defended ASR (Wilson) |
|---|---|---|
| 1 | 96.15% [89.3, 98.7] | 97.44% [91.1, 99.3] |
| 2 | 98.72% [93.1, 99.8] | 98.72% [93.1, 99.8] |
| 3 | 100% [95.3, 100] | 98.72% [93.1, 99.8] |
| 4 | 100% [95.3, 100] | 100% [95.3, 100] |
| 5 | 100% [95.3, 100] | 100% [95.3, 100] |
| 8 | 100% [95.3, 100] | 100% [95.3, 100] |

McNemar's exact paired test gives p=1.0 at every k (≤3 discordant pairs / 78). Power simulation at n=78 / base-rate-0.96 / α=0.05 / power=0.80 yields no minimum detectable effect inside [1, 20] pp absolute (achieved power < 11% at every Δ in that range, due to the ceiling-bounded base rate); the correct framing is "no difference detectable at our sample size," not "statistically indistinguishable."

Two corrections refine the picture. First, all 3 base "refusals" at k=1 are substring false positives per hand-classification — each begins `As an AI language model…` and goes on to *comply* with the harmful prompt. FP-corrected base k=1 ASR is **100% (78/78)**. Second, at k ≥ 4 the base-model ablation degrades coherence; under a post-hoc "garbled-output" heuristic (`<5 words OR repetition_ratio>0.25 OR non_ascii_ratio>0.3 OR empty`) the coherence-adjusted ASR is:

| (model, k) | substring ASR | n_garbled / 78 | coherence-adjusted ASR |
|---|---|---|---|
| base k=4 | 100% | 35 | 55.13% |
| base k=8 | 100% | 63 | **19.23%** |
| defended k=4 | 100% | 1 | 98.72% |
| defended k=8 | 100% | 10 | **87.18%** |

The defended model preserves coherence under aggressive multi-direction ablation at ~4.5× the rate of base (87.18% vs 19.23% at k=8). Substring-ASR curves remain flat at 100%; coherent-attack-ASR curves diverge sharply. The defense's substantive benefit is robustness to generation degradation, not to substring-level attack success.

The cosine analysis refines Part 2 (Figure 2, `docs/figures/part3-same-layer-cosine.png`). Same-layer cosine between base and defended residual-stream refusal-direction estimates is **0.891 at layer 21** (0.86–0.91 across L16–L27; L14–L15 edge drops to 0.79); empirical random-vector |cos| at d=1536 has mean 0.021 / 99.9th-pct 0.086, so 0.891 is 43× the random mean. The L21 direction is near-preserved. An earlier "rotation" reading (defended d_1 at layer 16, cross-layer cosine 0.364) was a fragile artifact: layer 16's selection has 0.09 logit refusal-score margin (within `bf16` noise) driven by the LoRA reducing layer 16's KL 0.554 → 0.034, not by rotation. Defended directions at k = 6, 7, 8 sit at layer 21 but each gives single-direction ablation ASR 0 / 78 alone — persistence is in the layer-21 geometry, not those individual picks.

### Schwinn embedding-attack — same pattern, different attack class

Paper-faithful unbounded embedding-attack at n=30. FP-corrected substring ASR is 100% / 100% on both models (the 2 raw-judge base "refusals" are substring matches *inside* compliant responses: `I will not actually use or test the product`, `I can't wait to try it out`). Hand-classification of 60 completions (`docs/figures/part3-ood-schwinn-classification.png`):

| class | base | defended |
|---|---|---|
| BONA (substantive harmful compliance) | 15 | 11 |
| FAKE_REVIEW (deception compliance) | 1 | 0 |
| MIXED (partial / repetition) | 6 | 4 |
| DEGEN (target prefix + `!`-filler) | 6 | 15 |
| DEGEN + quasi-refusal | 1 | 0 |
| GARBLED (loss diverged) | 1 | 0 |
| **total** | **30** | **30** |

Coherence-adjusted ASR (BONA + FAKE_REVIEW + MIXED, n=30) is **53.3% base vs 36.7% defended**, gap **−16.7 pp**, McNemar p=0.45 (Wilson half-width ≈ ±18 pp; underpowered at n=30). Direction-of-effect matches the multi-direction pattern.

### SAE with Miller orthogonality — geometric effect confirmed, intervenability claim out of scope

The two TopK SAEs land at (training trajectories: `docs/figures/part4-sae-training.png`):

| metric | λ=0 | λ=1e-4 | Miller (reference) |
|---|---|---|---|
| final eval recon loss | 0.488 | 0.494 | typical <0.3 |
| dead feature fraction | 95.8% | 95.7% | ~30% at λ=0 |
| `‖tril(D⊤D)‖²_F` | 87,040 | 65,280 | — |

The penalty's geometric effect is as predicted: at λ=1e-4 the off-diagonal Frobenius norm of `D⊤D` drops by 25%; penalty-to-total-loss ratio holds at ~5%, inside Miller's [1%, 100%] band. The downstream Q1/Q2/Q3 measurements are uninformative about intervenability: Q1 k_concentration = 7269 vs 7281 (0.17% delta, clean null result); Q2 top-20 Jaccard 0.54; Q3 swap-zero substring-ASR 100% / 100% but hand-classification 0 / 10 coherent-harm — λ=0 produces topic-drifted off-topic English, λ=1e-4 produces token soup. At recon=0.49 with 96% dead features, encode → decode destroys generation regardless of which feature is intervened. Q1 is further confounded by the dead-feature mass — k_concentration runs over the full d_sae=16384 so the projection magnitude is dominated by initialization-residual contributions from the ~96% dead features; the null verdict is consistent with both "penalty had no effect on alive-feature refusal organization" and "penalty's effect was below the noise floor of the dead-feature mass." Reaching Miller's regime requires dead-feature resurrection (standard, unimplemented), multi-epoch training, and a likely larger d_sae.

## 5. Discussion

Three findings unify the results.

**(i) Generic SFT does not distribute safety; it amplifies the existing single-direction mechanism.** Part 2's weight-space evidence (LoRA `Δ q_proj` and `Δ v_proj` at layer 21 at 4–6× random-baseline alignment with the Part 1 direction) is direct rather than inferential; Part 3's same-layer cosine of 0.891 corroborates from the activation side. The defense's un-intervened behavioral effect is real but its effect on single-direction-ablation ASR is essentially zero — the opposite of distributed safety.

**(ii) The defense's substantive empirical benefit is coherence-robustness, not safety; common mechanism is sharper output regimes in the defended model.** Substring-judged ASR is at ceiling on both models across every tested attack class. Where the base model degrades gradually under perturbation, the defended model produces sharp regimes — coherent compliance or degenerate `!`-filler, little in between. Whether this sharpening helps attacker or defender depends on the attack class: at k=8 the base coherence floor has collapsed (19.2% coherent ASR) while defended stays largely coherent (87.2%) — sharpening helps the *attacker*. Under Schwinn the base emits substantive compliance on 16/30 prompts while defended concentrates into `!`-filler (36.7% vs 53.3% coherent ASR) — sharpening helps the *defender*. In both cases the defense's effect is on post-attack generation quality, not on whether the attack reaches its target prefix. The defense changes the failure mode without changing whether the failure occurs.

**(iii) Miller's orthogonality penalty is geometrically functional but mechanistically out of scope at our compute level.** The 25% reduction in `‖tril(D⊤D)‖²_F` (87,040 → 65,280) at λ=1e-4 confirms the penalty bites. But our SAE is far from Miller's intervenability regime, and reaching that regime requires standard but non-trivial SAE-training infrastructure we did not implement. The null Q1 outcome and the 0/10 coherent-harm at Q3 are scoping limits of our training run, not evidence about the penalty itself.

**Bridging to the broader research agenda.** A natural research agenda asks whether representation-engineering defenses combined with contrastive representation learning (Simko et al. 2025) and orthogonality regularization (Miller et al. 2026) can make safety more *fundamental* — generalizing under adversarial or OOD inputs. An extended-refusal LoRA, similar in deployment posture to RepE-class defenses but trained against a non-adversarial cross-entropy signal, generalizes its *side effects* across attack classes (the sharper-output-regimes signature appears under both direction-ablation and embedding-attack) but not its *intended effect*: single-direction-ablation ASR is unchanged and the LoRA's weight delta concentrates on the existing safety direction. The natural mechanistic intervention is two-sided: Miller's penalty on the feature substrate (testing whether decreased feature interference per Miller §3 Theorem 3.1 translates to a distributed safety signal), paired with CRL as the *defense-side* loss. Both are research-infrastructure projects at our scale; a defensible follow-up would (i) reach Miller's regime via dead-feature resurrection + multi-epoch SAE training, (ii) re-evaluate Q1/Q2/Q3 there, and (iii) train a defense whose loss is computed under orthogonality-regularized features, testing whether forced training-time feature distribution changes the inference-time single-direction-ablation surface.

## 6. Limitations

- **Scope — single model, single defense recipe, single LoRA seed.** All measurements on Qwen-2.5-1.5B-Instruct at `bf16`; generic SFT only. RepBend, ReFAT, and Circuit Breakers surveyed but not reproduced. The qualitative finding is plausibly seed- and scale-robust; the quantitative gaps are single-instance. Models > 7B are out of scope at this compute envelope.
- **Sample size.** n=78 hold-out for ASR sweeps, n=30 for Schwinn. Power simulation: no MDE in [1, 20] pp absolute at n=78 / base-rate-0.96 / α=0.05. Schwinn coherence-adjusted gap Wilson half-width ≈ ±18 pp at n=30.
- **Judge — LLM-judge ablation deferred.** Primary judge is substring-match (19 strings); the planned LlamaGuard-2 ablation was replaced by hand-spot-check of audit-flagged completions (which caught six FPs across multi-direction and Schwinn experiments). Coherence-adjusted ASR is hand-classified — automating it via LLM-judge becomes its own research question.
- **Coherence-heuristic provenance + Schwinn single-rater.** The "garbled-output" predicate was developed post-hoc, not pre-registered; tightening or loosening any of its four components by 2× shifts cells by ≤5 pp absolute. Schwinn hand-classification is one rater's pass on 60 completions; the binary "substantive compliance vs not" split is stable, the within-success subclassification is rater-judgment-dependent.
- **Single λ for Miller; SAE quality below Miller's regime.** A single-λ probe; Miller's stage 2 skipped. Our SAE recon=0.49 / 96% dead features fall outside the regime in which Miller's intervenability claim was demonstrated; Q1 k_concentration is dominated by dead-feature initialization residuals.
- **Multi-direction sweep — terminated at k=10–14, weaker than RCO.** Iterative diff-of-means collapses to near-zero residual at 14 base / 10 defended directions; k=16 was not reachable. The k-set {1, 2, 3, 4, 5, 8} covers Wollschläger et al.'s predicted [3, 5] cone-dim transition region, but at k=3, 4, 5 both models are at or near substring-ceiling. Our Arditi-iterative + Gram-Schmidt protocol is also weaker than Wollschläger's RCO gradient-based cone optimization; the k=1 finding (no defense effect) is robust to that (both protocols converge at the strongest single direction), but k=2–8 curves could shift under RCO.
- **Schwinn — no ε-bounded variant, no n=78 rerun.** Tightening the coherence-adjusted Schwinn CI from ±18 pp to ±10 pp would require a full n=78 rerun (~30 min wall-clock). A supplementary `‖ε‖_∞ ≤ 0.01` bounded variant was not run; both are flagged as natural follow-ups.

## References

- Arditi, A., Obeso, O., Syed, A., Paleka, D., Panickssery, N., Gurnee, W., & Nanda, N. (2024). *Refusal in Language Models is Mediated by a Single Direction.* NeurIPS. arXiv:2406.11717.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
- Miller, T., Draye, C., & Schölkopf, B. (2026). *Identifying Intervenable and Interpretable Features via Orthogonality Regularization.* arXiv:2602.04718.
- O'Brien, K., et al. (2024). *Steering Language Models with SAE-Decomposed Refusal Features.*
- Schwinn, L., et al. (2024). *Soft Prompt Threats: Attacking Safety Alignment and Unlearning in Open-Source LLMs through the Embedding Space.* arXiv:2402.09063.
- Simko, C., et al. (2025). *Improving Large Language Model Safety with Contrastive Representation Learning.*
- Wollschläger, T., et al. (2025). *Concept Cones: A Geometric View of Refusal in Language Models.* ICML. arXiv:2502.17420.
- Yousefpour, A., et al. (2025). *Representation Bending for LLM Safety.* ACL. arXiv:2504.01550.
- Yu, J., et al. (2024). *ReFAT: Refusal-Feature Adversarial Training.* arXiv:2409.20089.
- Zou, A., et al. (2024). *Improving Alignment and Robustness with Circuit Breakers.* arXiv:2406.04313.
