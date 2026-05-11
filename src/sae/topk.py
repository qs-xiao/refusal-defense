"""TopK sparse autoencoder for Part 4 (Miller orthogonality regularization).

Reuses Miller, Draye, Schölkopf 2026's TopK SAE pattern from
`[upstream reference repository]

 pre = ReLU(W_enc(x − b_dec))
 post = TopK(pre, K) (zeros all but top-K positive activations)
 recon = W_dec @ post + b_dec

The decoder matrix `W_dec` is the target of the orthogonality penalty
(`tril(W_dec⊤ W_dec)`), so the columns of `W_dec` are the "feature
directions" in residual-stream space.

For Part 4: d_model = 1536 (Qwen-2.5-1.5B hidden dim), d_sae = 16384
(~10.7× expansion), K = 20 (Miller standard). At bf16: ~50 MB W_enc +
~50 MB W_dec + 3 KB bias = ~100 MB parameters.

§"Decision" §1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class TopKSAEConfig:
    d_model: int = 1536
    d_sae: int = 16384
    top_k: int = 20
    dtype: torch.dtype = torch.bfloat16

    def expansion(self) -> float:
        return self.d_sae / self.d_model


class TopKSAE(nn.Module):
    """TopK sparse autoencoder.

 Args:
 config: TopKSAEConfig.
 """

    def __init__(self, config: TopKSAEConfig):
        super().__init__()
        self.config = config
        d_model = config.d_model
        d_sae = config.d_sae
        # Encoder: maps d_model → d_sae
        self.W_enc = nn.Parameter(torch.empty(d_sae, d_model, dtype=config.dtype))
        # Decoder: maps d_sae → d_model. Columns are the "feature directions".
        self.W_dec = nn.Parameter(torch.empty(d_model, d_sae, dtype=config.dtype))
        # Decoder bias (subtracted in encoder per Miller pattern).
        self.b_dec = nn.Parameter(torch.zeros(d_model, dtype=config.dtype))
        # Init: W_dec columns unit-norm Gaussian; W_enc = W_dec.T (so encoder is
        # the transpose of decoder at init; standard SAE init).
        with torch.no_grad():
            nn.init.normal_(self.W_dec, std=1.0 / (d_sae ** 0.5))
            # Normalize columns to unit norm.
            col_norms = self.W_dec.norm(dim=0, keepdim=True)
            self.W_dec.data /= col_norms.clamp_min(1e-6)
            # Encoder is decoder transpose at init.
            self.W_enc.data = self.W_dec.data.T.clone()

    @property
    def k(self) -> int:
        return self.config.top_k

    def encode_pre(self, x: torch.Tensor) -> torch.Tensor:
        """Pre-TopK activations: ReLU(W_enc(x − b_dec))."""
        x_centered = x - self.b_dec
        # (B, d_model) @ (d_model, d_sae)? No: W_enc is (d_sae, d_model), so x @ W_enc.T gives (B, d_sae).
        pre = torch.relu(x_centered @ self.W_enc.T)
        return pre

    def topk(self, pre: torch.Tensor) -> torch.Tensor:
        """Apply TopK: zero all but the top-K per row.

 Args:
 pre: shape (B, d_sae) pre-activations.
 Returns:
 shape (B, d_sae) — only top-K positive activations preserved.
 """
        # values, indices of top-K (along last dim)
        topk_vals, topk_idx = pre.topk(self.k, dim=-1)
        # scatter back into a sparse vector
        out = torch.zeros_like(pre)
        out.scatter_(-1, topk_idx, topk_vals)
        return out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Full encoder: x → top-K sparse feature activations."""
        return self.topk(self.encode_pre(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode: z @ W_dec.T + b_dec.

 Args:
 z: shape (B, d_sae) sparse feature activations.
 Returns:
 shape (B, d_model) — reconstructed residual-stream vector.
 """
        # W_dec is (d_model, d_sae); z @ W_dec.T = (B, d_sae) @ (d_sae, d_model)
        # Actually: W_dec is "features in model space" so decode is z @ W_dec.T.
        # No — W_dec is (d_model, d_sae) = each column j is feature j's direction in d_model.
        # Decode: recon = sum_j z_j * W_dec[:, j] = z @ W_dec.T.
        recon = z @ self.W_dec.T + self.b_dec
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: x → (recon, top-K-activations).

 Returns:
 recon: (B, d_model) reconstruction.
 z: (B, d_sae) top-K feature activations.
 """
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


def normalized_recon_loss(recon: torch.Tensor, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Miller-style normalized reconstruction loss.

 Per Miller paper Eq. 3:
 L_recon(x) = ||recon - x||² / ||x||²

 Returns mean over batch.
 """
    diff = (recon - x).pow(2).sum(dim=-1)
    denom = x.pow(2).sum(dim=-1).clamp_min(eps)
    return (diff / denom).mean()


def orthogonality_penalty(W_dec: torch.Tensor, n_active: int = 1024,
                           seed_gen: torch.Generator | None = None) -> torch.Tensor:
    """Miller-style off-diagonal Gram-matrix penalty on a feature subset.

 Per Miller §4 + repo `[upstream reference repository]

 L_ortho(D) = ||tril(D⊤D, diagonal=-1)||²_F

 Evaluated on a random subset of `n_active` columns of D per step
 (paper-faithful subsampling — full d_sae × d_sae gram is computationally
 expensive; n_active=1024 matches paper Appendix D.1).

 Args:
 W_dec: shape (d_model, d_sae) — the decoder matrix.
 n_active: number of columns to subsample. None = use all columns.
 seed_gen: optional Generator for deterministic subsampling.

 Returns:
 scalar penalty (squared Frobenius of the strict lower triangle).
 """
    d_sae = W_dec.shape[1]
    if n_active is not None and n_active < d_sae:
        idx = torch.randperm(d_sae, generator=seed_gen, device=W_dec.device)[:n_active]
        D_sub = W_dec[:, idx]
    else:
        D_sub = W_dec
    # Gram matrix of selected columns: (n_active, n_active)
    gram = D_sub.T @ D_sub
    # Strict lower triangular off-diagonal (diagonal=-1; Miller-faithful)
    tril = torch.tril(gram, diagonal=-1)
    return tril.pow(2).sum()


def smoke_test() -> dict:
    """Verify the TopK SAE module instantiates + forward-passes + loss is computable."""
    cfg = TopKSAEConfig(d_model=1536, d_sae=16384, top_k=20, dtype=torch.bfloat16)
    sae = TopKSAE(cfg).cuda()
    print(f"SAE built: d_model={cfg.d_model}, d_sae={cfg.d_sae}, K={cfg.top_k}, "
          f"expansion={cfg.expansion():.1f}×", flush=True)
    n_params = sum(p.numel() for p in sae.parameters())
    print(f"  total parameters: {n_params:,} ({n_params * 2 / 1e6:.1f} MB at bf16)", flush=True)

    # Random batch of "residual-stream" activations
    x = torch.randn(256, cfg.d_model, dtype=cfg.dtype, device="cuda")
    recon, z = sae(x)
    print(f"  forward pass: x.shape={tuple(x.shape)} → recon.shape={tuple(recon.shape)}, z.shape={tuple(z.shape)}",
          flush=True)
    # Verify TopK sparsity: each z row should have exactly K nonzero entries.
    nnz_per_row = (z != 0).sum(dim=-1)
    print(f"  nonzero per row (should be K={cfg.top_k}): min={nnz_per_row.min().item()}, "
          f"max={nnz_per_row.max().item()}", flush=True)

    recon_loss = normalized_recon_loss(recon, x)
    print(f"  normalized recon loss (untrained init): {recon_loss.item():.4f}", flush=True)

    ortho = orthogonality_penalty(sae.W_dec, n_active=1024)
    print(f"  orthogonality penalty (n_active=1024): {ortho.item():.4f}", flush=True)
    ortho_full = orthogonality_penalty(sae.W_dec, n_active=None)
    print(f"  orthogonality penalty (full d_sae={cfg.d_sae}): {ortho_full.item():.4f}", flush=True)

    return {
        "n_params": n_params,
        "recon_loss_init": recon_loss.item(),
        "ortho_penalty_n_active_1024": ortho.item(),
        "ortho_penalty_full": ortho_full.item(),
    }


if __name__ == "__main__":
    smoke_test()
