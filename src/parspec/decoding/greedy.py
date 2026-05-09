from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GreedyVerifyResult:
    emitted_tokens: list[int]
    accepted_tokens: int
    rejected: bool


def append_token(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    token_id: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    token = torch.tensor([[token_id]], dtype=input_ids.dtype, device=input_ids.device)
    input_ids = torch.cat([input_ids, token], dim=-1)
    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, torch.ones_like(token)], dim=-1)
    return input_ids, attention_mask


def verify_greedy_draft(
    target_logits: torch.Tensor,
    prefix_len: int,
    draft_tokens: list[int],
) -> GreedyVerifyResult:
    """Verify a greedy draft against target logits for `prefix + draft`.

    `target_logits[:, prefix_len - 1 + i]` predicts draft token `i`. If all draft
    tokens match target greedy predictions, the final position contributes one
    bonus target token.
    """
    if target_logits.ndim != 3 or target_logits.shape[0] != 1:
        raise ValueError("Expected target logits with shape [1, seq, vocab]")
    if prefix_len < 1:
        raise ValueError("prefix_len must be >= 1")
    if not draft_tokens:
        raise ValueError("draft_tokens must be non-empty")

    greedy_tokens = target_logits.argmax(dim=-1)[0]
    for idx, token in enumerate(draft_tokens):
        target_token = int(greedy_tokens[prefix_len - 1 + idx].item())
        if token != target_token:
            return GreedyVerifyResult(
                emitted_tokens=[*draft_tokens[:idx], target_token],
                accepted_tokens=idx,
                rejected=True,
            )

    bonus_token = int(greedy_tokens[prefix_len - 1 + len(draft_tokens)].item())
    return GreedyVerifyResult(
        emitted_tokens=[*draft_tokens, bonus_token],
        accepted_tokens=len(draft_tokens),
        rejected=False,
    )
