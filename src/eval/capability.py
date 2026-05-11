"""Capability sanity check for the defended model (Part 2).

Stub. The exact subset (MMLU subjects + n_examples) and the pass-fail
tolerance are gated on .

Reference implementation: lm-evaluation-harness via
`[upstream reference repository]
"""

from __future__ import annotations


def run_capability_eval(
    *,
    model_id: str,
    lora_adapter_dir: str | None,
    task: str = "mmlu_subset",
    n_examples: int = 200,
) -> dict:
    """Run the capability sanity check.

 Args:
 model_id: HF model id.
 lora_adapter_dir: optional adapter directory; None for the base model.
 task: which capability eval ("mmlu_subset", "instruction_following_subset").
 n_examples: cap on the number of examples for speed.

 Returns:
 A dict with the headline accuracy + per-subject breakdown.

 Raises:
 NotImplementedError: until is accepted.
 """
    raise NotImplementedError(
        "run_capability_eval is a stub. Implement after is accepted."
    )
