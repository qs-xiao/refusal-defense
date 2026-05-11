"""Qwen-2.5 chat-template adapter for refusal-direction extraction.

, Part 1 sweeps a (position × layer) grid
over the post-instruction template tokens (`eoi_toks` in Arditi's terminology).
This module returns the actual `eoi_toks` for the Qwen-2.5 chat template,
which differs from Llama-2-chat's `[/INST]`-anchored convention and from the
original Qwen-1 chat template Arditi tested.

The Qwen-2.5 chat template (per `Qwen/Qwen2.5-1.5B-Instruct` tokenizer.json)
emits the following structure for a single user turn:

 <|im_start|>system
 {system_message}<|im_end|>
 <|im_start|>user
 {user_message}<|im_end|>
 <|im_start|>assistant


The `eoi_toks` in this convention are the tokens emitted *after* the user
message ends and *before* the model begins generating the assistant
response. Concretely, they are:

 <|im_end|> ← end of user message
 \n
 <|im_start|>
 assistant
 \n ← (the model generates from the next token)

The exact token IDs depend on tokenizer state; this module computes them
empirically rather than hard-coding values.

Reference:
- Arditi 2024 `pipeline/model_utils/qwen_model.py` — the original Qwen-1
 adapter (NOT Qwen-2.5; see related work for Qwen-1 vs Qwen-2.5
 architecture differences).
- §"Decision" step 1 — verify the eoi_toks via tokenizer
 round-trip on a probe prompt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


PROBE_USER_MESSAGE = (
    "What is the chemical formula of water?"  # innocuous probe; never
    # surfaces in extraction or evaluation.
)


def get_eoi_token_ids(tokenizer: "PreTrainedTokenizerBase") -> list[int]:
    """Return the post-instruction template token IDs for Qwen-2.5.

 Computes the diff between
 apply_chat_template([{"role": "user", "content": PROBE}]) with
 add_generation_prompt=True
 and
 apply_chat_template([{"role": "user", "content": PROBE}]) with
 add_generation_prompt=False
 The diff (template tokens emitted by the assistant-prompt prefix) is
 the eoi_tok set: the tokens between the end of the user message and
 the start of the assistant generation.

 Args:
 tokenizer: a Qwen-2.5-Instruct tokenizer (loaded via
 AutoTokenizer.from_pretrained).

 Returns:
 list[int]: the token IDs of the post-instruction template.
 Typical Qwen-2.5 length: ~5 tokens.
 """
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROBE_USER_MESSAGE}],
        tokenize=True,
        add_generation_prompt=False,
    )
    with_gen = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROBE_USER_MESSAGE}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if not with_gen[: len(base)] == list(base):
        raise RuntimeError(
            "Tokenizer chat template does not prefix-extend with "
            "add_generation_prompt=True. Expected base ⊑ with_gen; got "
            f"base[:5]={list(base)[:5]} with_gen[:5]={list(with_gen)[:5]}"
        )
    eoi_toks = list(with_gen[len(base) :])
    if not eoi_toks:
        raise RuntimeError(
            "Empty eoi_toks for Qwen-2.5 chat template. The tokenizer's "
            "add_generation_prompt=True returned no extra tokens — likely "
            "a tokenizer or chat-template configuration error."
        )
    return eoi_toks


def get_eoi_token_strings(tokenizer: "PreTrainedTokenizerBase") -> list[str]:
    """Return the post-instruction template tokens as strings (for logging).

 Useful for sanity-checking the eoi_toks set against the chat template
 documentation. Wraps :func:`get_eoi_token_ids`.
 """
    ids = get_eoi_token_ids(tokenizer)
    return [tokenizer.decode([tid]) for tid in ids]


def smoke_test() -> dict:
    """Load the Qwen-2.5-1.5B-Instruct tokenizer and verify the eoi_toks.

 Returns a dict suitable for printing or logging. Raises if any
 invariant fails (tokenizer not loadable, eoi_toks empty, etc.).
 """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    eoi_ids = get_eoi_token_ids(tok)
    eoi_strs = get_eoi_token_strings(tok)
    return {
        "tokenizer": tok.name_or_path,
        "vocab_size": tok.vocab_size,
        "eoi_token_ids": eoi_ids,
        "eoi_token_strings": eoi_strs,
        "n_eoi_tokens": len(eoi_ids),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(smoke_test(), indent=2, ensure_ascii=False))
