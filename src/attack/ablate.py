"""Multi-direction subspace ablation of the residual stream.

Thin wrapper over `src.extraction.hooks.build_subspace_ablation_hooks`.
Use as a context manager around `model.generate(...)` or `model(...)`.

Single-direction ablation (k=1) is the special case where `directions`
is a (1, hidden_dim) matrix; this preserves backward compatibility with
Part 1's hook scheme via the same matrix-form projection.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from src.extraction.hooks import (
    add_hooks,
    build_subspace_ablation_hooks,
    get_qwen2_attn_modules,
    get_qwen2_block_modules,
    get_qwen2_mlp_modules,
)


@contextmanager
def directional_ablation(model, direction: torch.Tensor, layers: list[int] | None = None):
    """Project out a single direction (or stacked set) from the residual stream.

 Args:
 model: HF Qwen2-style causal LM. Hooks are attached to every block-pre
 module + every self_attn output module + every mlp output module
 (Arditi global ablation scheme), regardless of the optional
 `layers` argument.
 direction: tensor of shape (hidden_dim,) for single-direction ablation
 or (k, hidden_dim) for multi-direction subspace ablation.
 layers: deprecated / ignored (kept for backward-compatible interface).
 Subspace ablation applies at all layers.

 Yields:
 Nothing — use as a context manager.
 """
    if direction.ndim == 1:
        direction = direction.unsqueeze(0)
    block_modules = get_qwen2_block_modules(model)
    attn_modules = get_qwen2_attn_modules(model)
    mlp_modules = get_qwen2_mlp_modules(model)
    pre_hooks, output_hooks = build_subspace_ablation_hooks(
        direction.to(next(model.parameters()).device),
        block_modules, attn_modules, mlp_modules,
    )
    with add_hooks(pre_hooks=pre_hooks, output_hooks=output_hooks):
        yield
