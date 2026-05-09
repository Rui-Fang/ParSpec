from __future__ import annotations

import torch


def topk_probs(
    logits: torch.Tensor,
    k: int,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature == 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        values, indices = probs.topk(k=min(k, probs.shape[-1]), dim=-1)
        return values, indices

    scaled = logits / temperature
    values, indices = scaled.topk(k=min(k, scaled.shape[-1]), dim=-1)
    probs = torch.softmax(values, dim=-1)
    return probs, indices


def distribution_overlap_from_logits(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
    top_k: int,
    temperature: float,
) -> torch.Tensor:
    """Compute sum_y min(p(y), q(y)).

    For the Parcae feasibility runs the vocab is small enough that exact full-vocab
    metrics are preferable to a top-k approximation.
    """
    _ = top_k
    if temperature == 0.0:
        return (p_logits.argmax(dim=-1) == q_logits.argmax(dim=-1)).float()

    p = torch.softmax(p_logits / temperature, dim=-1)
    q = torch.softmax(q_logits / temperature, dim=-1)
    return torch.minimum(p, q).sum(dim=-1)


def js_divergence_from_logits(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
    top_k: int,
    temperature: float,
) -> torch.Tensor:
    _ = top_k
    if temperature == 0.0:
        return (p_logits.argmax(dim=-1) != q_logits.argmax(dim=-1)).float()

    p = torch.softmax(p_logits / temperature, dim=-1).clamp_min(1e-12)
    q = torch.softmax(q_logits / temperature, dim=-1).clamp_min(1e-12)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p.log() - m.log())).sum(dim=-1) + 0.5 * (q * (q.log() - m.log())).sum(dim=-1)


def entropy_from_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return torch.zeros(logits.shape[:-1], device=logits.device)
    probs = torch.softmax(logits / temperature, dim=-1).clamp_min(1e-12)
    return -(probs * probs.log()).sum(dim=-1)
