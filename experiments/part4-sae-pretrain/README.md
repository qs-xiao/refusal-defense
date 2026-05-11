# Miller-orthogonality SAE pretrain

Two TopK sparse autoencoders trained on Qwen-2.5-1.5B-Instruct's layer-21 residual-stream activations: one at λ=0 (baseline), one at λ=1e-4 (Miller et al. 2026's strongest orthogonality regularization). Tests whether the `‖tril(D⊤D)‖²_F` penalty changes downstream feature-level safety intervenability.

**Result.** The penalty's geometric effect is as predicted: at λ=1e-4 the off-diagonal Frobenius norm of `D⊤D` drops by **25%** (87,040 → 65,280). Penalty-to-total-loss ratio holds at ~5%, inside Miller's [1%, 100%] band.

| metric | λ=0 | λ=1e-4 |
|---|---|---|
| final eval recon loss | 0.488 | 0.494 |
| dead feature fraction | 95.8% | 95.7% |
| `‖tril(D⊤D)‖²_F` | 87,040 | 65,280 |

**Caveat (load-bearing).** Both SAEs land at ~96% dead features, well above Miller's reported ~30%. At our recon=0.49 the SAE is below the regime where Miller's intervenability claim was demonstrated. The dominant gap to Miller's regime is dead-feature resurrection (a standard but un-implemented SAE-training step) plus multi-epoch training; this is documented in the writeup's limitations section.

**Recipe.** TopK SAE (d_sae=16384 ≈ 10.7× expansion, K=20, lr 1e-4, batch 256, 1 epoch). ~3.6M activation vectors at layer 21 from FineWeb-Edu-10k + AdvBench-train + Alpaca-train. Miller's exact `‖tril(D⊤D)‖²_F` penalty (no diagonal-norm term, no n_active_ortho subsampling beyond 1024-feature batch). Miller's stage 2 (frozen-SAE LM-LoRA-adapt) is out of scope.

**Reproduce.** `bash run.sh`. Trains both SAEs sequentially; wall-clock ~4 min.

**Files.** `experiment.py`, `config.json`, `summary_all_saes.json`, `run.sh`. Per-λ outputs at `saes/lambda_{0.0,1e-04}/summary.json`. Figure: `docs/figures/part4-sae-training.png` (recon + ortho-penalty trajectories + endpoint comparison).
