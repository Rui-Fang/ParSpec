import torch

from parspec.analysis.speedup import expected_emitted_tokens
from parspec.config import DataConfig
from parspec.data.prompts import load_prompts
from parspec.decoding.greedy import verify_greedy_draft
from parspec.metrics.distributions import distribution_overlap_from_logits
from parspec.spec.acceptance import greedy_acceptance


def test_greedy_acceptance_matches_argmax():
    p = torch.tensor([[0.0, 2.0], [3.0, 1.0]])
    q = torch.tensor([[1.0, 2.0], [0.0, 4.0]])
    out = greedy_acceptance(p, q)
    assert out.tolist() == [1.0, 0.0]


def test_overlap_is_one_for_same_distribution():
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    out = distribution_overlap_from_logits(logits, logits, top_k=3, temperature=1.0)
    assert torch.allclose(out, torch.ones_like(out), atol=1e-6)


def test_expected_emitted_tokens():
    assert expected_emitted_tokens(1.0, 4) == 5.0
    assert expected_emitted_tokens(0.0, 4) == 1.0
    assert expected_emitted_tokens(0.5, 2) == 1.75


def test_prompt_filtering_and_limit():
    config = DataConfig(
        prompts=["manual prompt one", "manual prompt two"],
        num_prompts=1,
        min_chars=20,
        max_chars=100,
    )
    assert load_prompts(config, seed=1) == ["manual prompt one"]


def test_prompt_template_with_missing_keys():
    config = DataConfig(
        prompts=["manual prompt"],
        prompt_template="unused {missing}",
        min_chars=1,
    )
    assert load_prompts(config, seed=1) == ["manual prompt"]


def test_verify_greedy_draft_accepts_all_and_bonus():
    logits = torch.zeros(1, 5, 6)
    logits[0, 1, 3] = 1
    logits[0, 2, 4] = 1
    logits[0, 3, 5] = 1
    result = verify_greedy_draft(logits, prefix_len=2, draft_tokens=[3, 4])
    assert result.emitted_tokens == [3, 4, 5]
    assert result.accepted_tokens == 2
    assert not result.rejected


def test_verify_greedy_draft_rejects_at_first_mismatch():
    logits = torch.zeros(1, 5, 6)
    logits[0, 1, 3] = 1
    logits[0, 2, 4] = 1
    result = verify_greedy_draft(logits, prefix_len=2, draft_tokens=[3, 2])
    assert result.emitted_tokens == [3, 4]
    assert result.accepted_tokens == 1
    assert result.rejected
