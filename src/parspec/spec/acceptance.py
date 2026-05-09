from __future__ import annotations

import torch


def greedy_acceptance(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    return (p_logits.argmax(dim=-1) == q_logits.argmax(dim=-1)).float()


def speculative_acceptance_samples(
    p_logits: torch.Tensor,
    q_logits: torch.Tensor,
    temperature: float,
    samples_per_position: int,
) -> torch.Tensor:
    """Monte Carlo acceptance for standard speculative sampling at one position.

    For y ~ q, accept with probability min(1, p(y) / q(y)).
    """
    if temperature == 0.0:
        return greedy_acceptance(p_logits, q_logits)

    p = torch.softmax(p_logits / temperature, dim=-1)
    q = torch.softmax(q_logits / temperature, dim=-1)
    flat_q = q.reshape(-1, q.shape[-1])
    sampled = torch.multinomial(flat_q, num_samples=samples_per_position, replacement=True)
    flat_p = p.reshape(-1, p.shape[-1])
    p_y = flat_p.gather(-1, sampled)
    q_y = flat_q.gather(-1, sampled).clamp_min(1e-12)
    accept_prob = torch.minimum(torch.ones_like(p_y), p_y / q_y)
    draws = torch.rand_like(accept_prob)
    accepted = (draws <= accept_prob).float().mean(dim=-1)
    return accepted.reshape(q.shape[:-1])
