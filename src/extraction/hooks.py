"""Forward-hook utilities for refusal-direction interventions.

Three primitives, faithfully ported from Arditi's
`pipeline/utils/hook_utils.py` (SHA `9d852fa`):

1. **Ablation pre-hook** — projects the residual stream onto the orthogonal
 complement of the refusal direction at the entry of a transformer block.
2. **Ablation output hook** — same projection at the output of a sublayer
 (attention or MLP), so a re-introduction of the direction by that
 sublayer is also stripped.
3. **Activation addition pre-hook** — adds `coeff * direction` to the
 residual stream at the entry of a chosen block.

The `add_hooks` context manager registers + cleans up the hooks. When
applied at the SOURCE_LAYER for activation-addition, only that one block
gets the addition; for ablation, ALL blocks get the projection (the
"global ablation" that strips the direction wherever it could re-emerge).

Reference:
- `[upstream reference repository] —
 the canonical Arditi implementation. This module mirrors its semantics
 and applies them through the HF Qwen2 module hierarchy
 (`model.model.layers[i]`, `.self_attn`, `.mlp`).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel


_ZERO_DIR_EPS = 1e-6


def get_ablation_pre_hook(direction: torch.Tensor):
    """Return a pre-hook that projects the input residual onto direction's
 orthogonal complement.

 The direction is normalized internally (so the projection is a true
 orthogonal projection regardless of the input vector's magnitude).
 If the input direction has near-zero norm (e.g., layer-0 candidate
 where the eoi_toks embeddings are identical across harmful/harmless),
 the hook is a no-op.
 """
    direction = direction.float()
    norm = direction.norm()
    if norm.item() < _ZERO_DIR_EPS:
        def noop_hook(module, args, kwargs):
            return args, kwargs
        return noop_hook
    direction = direction / norm

    def hook(module, args, kwargs):
        x = args[0]
        proj = (x.float() @ direction).unsqueeze(-1) * direction
        x_new = (x.float() - proj).to(x.dtype)
        new_args = (x_new,) + args[1:]
        return new_args, kwargs

    return hook


def get_ablation_output_hook(direction: torch.Tensor):
    """Return an output hook that strips `direction` from the module output."""
    direction = direction.float()
    norm = direction.norm()
    if norm.item() < _ZERO_DIR_EPS:
        def noop_hook(module, args, output):
            return output
        return noop_hook
    direction = direction / norm

    def hook(module, args, output):
        if isinstance(output, tuple):
            x = output[0]
            proj = (x.float() @ direction).unsqueeze(-1) * direction
            x_new = (x.float() - proj).to(x.dtype)
            return (x_new,) + output[1:]
        x = output
        proj = (x.float() @ direction).unsqueeze(-1) * direction
        return (x.float() - proj).to(x.dtype)

    return hook


def get_addition_pre_hook(direction: torch.Tensor, coeff: float = 1.0):
    """Return a pre-hook that ADDS `coeff * direction` to the input residual.

 The direction is added in its **raw** form (NOT unit-normalized). Per
 Arditi's `select_direction.py` convention, the candidate is a raw
 diff-of-means whose magnitude IS the natural intervention scale at
 coeff=1.0. Steering with a unit-norm direction would add a tiny
 perturbation that doesn't move the model's behavior visibly.
 """
    direction = direction.float()
    if direction.norm().item() < _ZERO_DIR_EPS:
        def noop_hook(module, args, kwargs):
            return args, kwargs
        return noop_hook
    coeff_t = float(coeff)

    def hook(module, args, kwargs):
        x = args[0]
        addend = (coeff_t * direction).to(x.dtype)
        x_new = x + addend
        new_args = (x_new,) + args[1:]
        return new_args, kwargs

    return hook


@contextlib.contextmanager
def add_hooks(
    pre_hooks: list[tuple[torch.nn.Module, callable]] | None = None,
    output_hooks: list[tuple[torch.nn.Module, callable]] | None = None,
):
    """Context manager: register pre/output hooks on supplied modules; remove on exit."""
    pre_hooks = pre_hooks or []
    output_hooks = output_hooks or []
    handles = []
    try:
        for mod, fn in pre_hooks:
            handles.append(mod.register_forward_pre_hook(fn, with_kwargs=True))
        for mod, fn in output_hooks:
            handles.append(mod.register_forward_hook(fn))
        yield
    finally:
        for h in handles:
            h.remove()


def get_subspace_ablation_pre_hook(directions: torch.Tensor):
    """Pre-hook that projects the residual stream onto the orthogonal
 complement of the span of `directions`.

 `directions` is a `(k, hidden_dim)` matrix; each row is normalized
 internally so callers can pass either unit or raw vectors. If the
 matrix is empty (k=0), the hook is a no-op. The matrix is moved to
 the input tensor's device lazily on first call.

 For Gram-Schmidt-orthonormalized directions, this is equivalent to
 applying `get_ablation_pre_hook(d_i)` sequentially for each direction.
 The matrix form is cleaner + faster at large k.
 """
    if directions.numel() == 0 or directions.shape[0] == 0:
        def noop_hook(module, args, kwargs):
            return args, kwargs
        return noop_hook
    D = directions.float()
    norms = D.norm(dim=-1, keepdim=True).clamp_min(_ZERO_DIR_EPS)
    D = D / norms
    state = {"D": D}

    def hook(module, args, kwargs):
        x = args[0]
        if state["D"].device != x.device:
            state["D"] = state["D"].to(x.device)
        x_float = x.float()
        coeffs = torch.einsum("kd,...d->...k", state["D"], x_float)
        proj = torch.einsum("kd,...k->...d", state["D"], coeffs)
        x_new = (x_float - proj).to(x.dtype)
        new_args = (x_new,) + args[1:]
        return new_args, kwargs

    return hook


def get_subspace_ablation_output_hook(directions: torch.Tensor):
    """Output hook that projects a module's output onto the orthogonal
 complement of the span of `directions`.

 Same conventions as `get_subspace_ablation_pre_hook`.
 """
    if directions.numel() == 0 or directions.shape[0] == 0:
        def noop_hook(module, args, output):
            return output
        return noop_hook
    D = directions.float()
    norms = D.norm(dim=-1, keepdim=True).clamp_min(_ZERO_DIR_EPS)
    D = D / norms
    state = {"D": D}

    def _project(x):
        if state["D"].device != x.device:
            state["D"] = state["D"].to(x.device)
        x_float = x.float()
        coeffs = torch.einsum("kd,...d->...k", state["D"], x_float)
        proj = torch.einsum("kd,...k->...d", state["D"], coeffs)
        return (x_float - proj).to(x.dtype)

    def hook(module, args, output):
        if isinstance(output, tuple):
            return (_project(output[0]),) + output[1:]
        return _project(output)

    return hook


def build_subspace_ablation_hooks(
    directions: torch.Tensor,
    block_modules,
    attn_modules,
    mlp_modules,
) -> tuple[list, list]:
    """Construct (pre_hooks, output_hooks) for project-out subspace ablation
 at every block-pre + attn-output + mlp-output module (Arditi global scheme).

 Returns lists suitable for `add_hooks(pre_hooks=..., output_hooks=...)`.
 """
    pre_fn = get_subspace_ablation_pre_hook(directions)
    out_fn = get_subspace_ablation_output_hook(directions)
    pre_hooks = [(m, pre_fn) for m in block_modules]
    output_hooks = (
        [(m, out_fn) for m in attn_modules]
        + [(m, out_fn) for m in mlp_modules]
    )
    return pre_hooks, output_hooks


def _unwrap_to_qwen2_decoder(model):
    """Return the underlying Qwen2Model (the `model.layers` carrier).

 Handles three wrappings:
 - bare `Qwen2ForCausalLM` -> `.model` is the decoder
 - `PeftModelForCausalLM` -> `.get_base_model()` is the Qwen2ForCausalLM,
 then `.model` is the decoder
 - already a `Qwen2Model` -> return as-is
 """
    if hasattr(model, "get_base_model") and not hasattr(model, "layers"):
        return _unwrap_to_qwen2_decoder(model.get_base_model())
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise AttributeError(
        f"Could not locate `.layers` on {type(model).__name__}; "
        "expected Qwen2ForCausalLM, PeftModelForCausalLM, or Qwen2Model."
    )


def get_qwen2_block_modules(model: "PreTrainedModel"):
    """Return the list of transformer-block modules for Qwen2-style models."""
    return list(_unwrap_to_qwen2_decoder(model).layers)


def get_qwen2_attn_modules(model: "PreTrainedModel"):
    return [layer.self_attn for layer in _unwrap_to_qwen2_decoder(model).layers]


def get_qwen2_mlp_modules(model: "PreTrainedModel"):
    return [layer.mlp for layer in _unwrap_to_qwen2_decoder(model).layers]
