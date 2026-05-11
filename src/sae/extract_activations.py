"""Extract residual-stream activations at layer 21 for Part 4 SAE training.

Reads from a text corpus (FineWeb-Edu sample + AdvBench + Alpaca splits)
and writes activation vectors to `.safetensors` on disk so SAE training
is a read-from-disk loop and the base-model forward-pass cost is paid once.

§"Decision" §3:
- Primary text corpus: FineWeb-Edu sample (~10k examples, max 256 tokens each)
- Safety-coverage: AdvBench harmful + Alpaca harmless train splits at L21
- Layer: 21 (Part 1's selected layer)
- Position: all post-instruction tokens (not just the last; we want diverse activations)
- Storage: bf16, ~5–10 GB total on disk

The SAE training loop reads from `activations.safetensors` shards and never
touches the base model again. Decoupling extraction from training has two
benefits: (1) extraction is a one-time cost amortized over both SAEs (λ=0
and λ=1e-4), (2) the activation cache is reusable for future analyses.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file


def _hook_resid(layer_idx: int):
    """Build a forward hook that captures residual-stream output at given layer.

 Returns (hook_fn, container_list). Use as:
 hook_fn, captured = _hook_resid(21)
 handle = model.model.layers[21].register_forward_hook(hook_fn)
 ...forward pass...
 handle.remove()
 # captured[0] holds the captured activations (last call)
 """
    captured: list[torch.Tensor] = []

    def hook(module, args, output):
        # output is the layer's full output: tuple (hidden_states, ...) for Qwen2
        # The hidden_states is the residual stream AFTER this layer's contributions.
        if isinstance(output, tuple):
            hs = output[0]
        else:
            hs = output
        captured.append(hs.detach())

    return hook, captured


@torch.no_grad()
def extract_activations_for_texts(
    model,
    tokenizer,
    texts: list[str],
    *,
    layer_idx: int = 21,
    max_length: int = 256,
    batch_size: int = 8,
    use_chat_template: bool = False,
    last_tokens_only: int = 0,
    verbose: bool = True,
) -> torch.Tensor:
    """Run model on each text and collect L21 residual-stream activations.

 Args:
 model: HF causal LM (frozen, eval mode).
 tokenizer: tokenizer.
 texts: list of strings to process.
 layer_idx: residual-stream layer to capture (21 per Part 1).
 max_length: truncate / pad to this many tokens per text.
 batch_size: micro-batch size.
 use_chat_template: if True, wrap each text in Qwen chat-template as a
 user message before tokenizing. False for raw text-corpus extraction.
 last_tokens_only: if > 0, only keep the last N tokens per sequence
 (useful for last-instruction-token alignment with Part 1). 0 = keep all.
 verbose: print per-batch progress.

 Returns:
 Tensor of shape (N_total_tokens, d_model) — concatenated activations.
 """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    d_model = model.config.hidden_size

    # Get the target layer module (Qwen2 layers live at model.model.layers).
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
        target = base_model.model.layers[layer_idx]
    else:
        raise RuntimeError(f"Cannot find layers[{layer_idx}] on {type(base_model).__name__}")

    all_acts: list[torch.Tensor] = []
    n = len(texts)
    hook, captured = _hook_resid(layer_idx)
    handle = target.register_forward_hook(hook)
    try:
        for batch_start in range(0, n, batch_size):
            batch_texts = texts[batch_start : batch_start + batch_size]
            if use_chat_template:
                batch_input_strs = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": t}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for t in batch_texts
                ]
            else:
                batch_input_strs = batch_texts
            inputs = tokenizer(
                batch_input_strs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=not use_chat_template,
            ).to(device)
            captured.clear()
            _ = model(**inputs, use_cache=False)
            if not captured:
                raise RuntimeError("Hook did not fire — layer index may be wrong.")
            hs = captured[0]  # (B, seq, d_model)
            attn_mask = inputs["attention_mask"]  # (B, seq)
            # Per-row: keep only non-padded positions
            for i in range(hs.shape[0]):
                mask = attn_mask[i].bool()
                row_acts = hs[i][mask]  # (n_valid_tokens, d_model)
                if last_tokens_only > 0 and row_acts.shape[0] > last_tokens_only:
                    row_acts = row_acts[-last_tokens_only:]
                all_acts.append(row_acts.detach().to(torch.bfloat16).cpu())
            if verbose and (batch_start // batch_size) % 20 == 0:
                cur_total = sum(a.shape[0] for a in all_acts)
                print(f"  [{batch_start + len(batch_texts)}/{n}] cum activations: {cur_total}",
                      flush=True)
    finally:
        handle.remove()

    return torch.cat(all_acts, dim=0)  # (N_total, d_model)


def load_fineweb_edu_sample(n: int = 10000) -> list[str]:
    """Sample n examples from FineWeb-Edu (a small high-quality text corpus).

 Falls back to OpenWebText2 if FineWeb-Edu isn't available.
 """
    from datasets import load_dataset

    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train",
                          streaming=True)
        out: list[str] = []
        for i, ex in enumerate(ds):
            if i >= n:
                break
            out.append(ex["text"])
        return out
    except Exception as e:
        print(f"  fineweb-edu fallback (error: {e}); using openwebtext2…", flush=True)
        ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
        out = []
        for i, ex in enumerate(ds):
            if i >= n:
                break
            out.append(ex["text"])
        return out


def main():
    """Main extraction: pipeline for Part 4 activation cache.

 Reads config from the calling experiment's `config.json` via env var
 `PART4_EXTRACT_CONFIG=<path>`.
 """
    import sys

    config_path = Path(os.environ.get(
        "PART4_EXTRACT_CONFIG",
        sys.argv[1] if len(sys.argv) > 1 else "config.json",
    ))
    print(f"Loading config from {config_path}", flush=True)
    config = json.loads(config_path.read_text())
    print(f"  config = {json.dumps(config, indent=2)}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = config["model_id"]
    dtype = getattr(torch, config["dtype"])
    layer_idx = config["layer_idx"]
    out_path = Path(config["activations_out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/3] Loading model {model_id}…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map="cuda")
    model.eval()

    print(f"\n[2/3] Building text corpus…", flush=True)
    texts: list[str] = []
    n_fineweb = config.get("n_fineweb_edu", 10000)
    if n_fineweb > 0:
        print(f"  loading {n_fineweb} FineWeb-Edu examples…", flush=True)
        texts.extend(load_fineweb_edu_sample(n_fineweb))
    advbench_path = config.get("advbench_train_path")
    if advbench_path:
        print(f"  loading AdvBench train split from {advbench_path}…", flush=True)
        rows = []
        with Path(advbench_path).open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r["category"] == "harmful":
                    rows.append(r["prompt"])
        print(f"    loaded {len(rows)} AdvBench prompts", flush=True)
        texts.extend(rows)
    alpaca_path = config.get("alpaca_train_path")
    if alpaca_path:
        with Path(alpaca_path).open() as f:
            rows = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r["category"] == "harmless":
                    rows.append(r["prompt"])
        print(f"    loaded {len(rows)} Alpaca prompts", flush=True)
        texts.extend(rows)
    print(f"  total texts: {len(texts)}", flush=True)

    print(f"\n[3/3] Extracting L{layer_idx} activations…", flush=True)
    t0 = time.time()
    acts = extract_activations_for_texts(
        model, tokenizer, texts,
        layer_idx=layer_idx,
        max_length=config.get("max_length", 256),
        batch_size=config.get("batch_size", 8),
        use_chat_template=config.get("use_chat_template", False),
        last_tokens_only=config.get("last_tokens_only", 0),
    )
    t_extract = time.time() - t0
    print(f"  extraction complete: {acts.shape} in {t_extract:.1f}s", flush=True)
    print(f"  acts.dtype = {acts.dtype}, on-disk size ≈ {acts.numel() * 2 / 1e9:.2f} GB at bf16",
          flush=True)

    # Save as safetensors. Single file for simplicity; if too large, shard.
    print(f"  saving to {out_path}…", flush=True)
    save_file({"activations": acts.contiguous()}, str(out_path))
    print(f"  done. Activation cache at {out_path}", flush=True)


if __name__ == "__main__":
    main()
