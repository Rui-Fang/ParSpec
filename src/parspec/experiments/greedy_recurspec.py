from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from rich.progress import track

from parspec.config import RunConfig
from parspec.data.prompts import load_prompts
from parspec.decoding.greedy import append_token, verify_greedy_draft
from parspec.models.parcae import ParcaeAdapter
from parspec.utils.device import seed_everything


def run_greedy_recurspec(
    config: RunConfig,
    draft_depth: int,
    draft_length: int,
    max_new_tokens: int,
    num_prompts: int,
    dtype: str,
) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    model_config = replace(config.model, dtype=dtype)
    adapter = ParcaeAdapter.load(model_config)
    prompts = load_prompts(config.data, config.experiment.seed)[:num_prompts]

    rows: list[dict[str, float | int | str | bool]] = []
    for prompt_idx, prompt in enumerate(track(prompts, description="Greedy RecurSpec")):
        batch = adapter.encode([prompt], max_length=config.data.max_prompt_tokens)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")

        baseline = _baseline_greedy(
            adapter,
            input_ids,
            attention_mask,
            target_depth=config.model.target_depth,
            max_new_tokens=max_new_tokens,
        )
        spec = _recurspec_greedy(
            adapter,
            input_ids,
            attention_mask,
            draft_depth=draft_depth,
            target_depth=config.model.target_depth,
            draft_length=draft_length,
            max_new_tokens=max_new_tokens,
        )
        rows.append(
            {
                "prompt_idx": prompt_idx,
                "draft_depth": draft_depth,
                "target_depth": config.model.target_depth,
                "draft_length": draft_length,
                "max_new_tokens": max_new_tokens,
                "dtype": dtype,
                "exact_match": baseline.token_ids == spec.token_ids,
                "baseline_new_tokens": " ".join(map(str, baseline.new_tokens)),
                "recurspec_new_tokens": " ".join(map(str, spec.new_tokens)),
                "baseline_latency_s": baseline.latency_s,
                "recurspec_latency_s": spec.latency_s,
                "wall_speedup": baseline.latency_s / spec.latency_s if spec.latency_s > 0 else 0.0,
                "rounds": spec.rounds,
                "drafted_tokens": spec.drafted_tokens,
                "accepted_tokens": spec.accepted_tokens,
                "rejections": spec.rejections,
                "acceptance_rate": (
                    spec.accepted_tokens / spec.drafted_tokens if spec.drafted_tokens else 0.0
                ),
            }
        )

    out_path = (
        config.experiment.output_dir
        / f"greedy_recurspec_d{draft_depth}_k{draft_length}_{dtype}.csv"
    )
    pd.DataFrame.from_records(rows).to_csv(out_path, index=False)
    return out_path


class _DecodeResult:
    def __init__(
        self,
        token_ids: list[int],
        prompt_len: int,
        latency_s: float,
        rounds: int = 0,
        drafted_tokens: int = 0,
        accepted_tokens: int = 0,
        rejections: int = 0,
    ) -> None:
        self.token_ids = token_ids
        self.prompt_len = prompt_len
        self.latency_s = latency_s
        self.rounds = rounds
        self.drafted_tokens = drafted_tokens
        self.accepted_tokens = accepted_tokens
        self.rejections = rejections

    @property
    def new_tokens(self) -> list[int]:
        return self.token_ids[self.prompt_len :]


def _baseline_greedy(
    adapter: ParcaeAdapter,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    target_depth: int,
    max_new_tokens: int,
) -> _DecodeResult:
    ids = input_ids.clone()
    mask = attention_mask.clone() if attention_mask is not None else None
    prompt_len = int(ids.shape[-1])
    _sync()
    start = perf_counter()
    for _ in range(max_new_tokens):
        logits = adapter.logits_at_depth(ids, mask, target_depth).logits[:, -1, :]
        next_token = int(logits.argmax(dim=-1).item())
        ids, mask = append_token(ids, mask, next_token)
    _sync()
    return _DecodeResult(
        token_ids=ids[0].tolist(),
        prompt_len=prompt_len,
        latency_s=perf_counter() - start,
    )


def _recurspec_greedy(
    adapter: ParcaeAdapter,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    draft_depth: int,
    target_depth: int,
    draft_length: int,
    max_new_tokens: int,
) -> _DecodeResult:
    ids = input_ids.clone()
    mask = attention_mask.clone() if attention_mask is not None else None
    prompt_len = int(ids.shape[-1])
    rounds = 0
    drafted_tokens = 0
    accepted_tokens = 0
    rejections = 0

    _sync()
    start = perf_counter()
    while ids.shape[-1] - prompt_len < max_new_tokens:
        remaining = max_new_tokens - (ids.shape[-1] - prompt_len)
        current_draft_length = min(draft_length, remaining)
        prefix_len = int(ids.shape[-1])

        draft_ids = ids.clone()
        draft_mask = mask.clone() if mask is not None else None
        draft_tokens: list[int] = []
        for _ in range(current_draft_length):
            logits = adapter.logits_at_depth(draft_ids, draft_mask, draft_depth).logits[:, -1, :]
            token = int(logits.argmax(dim=-1).item())
            draft_tokens.append(token)
            draft_ids, draft_mask = append_token(draft_ids, draft_mask, token)

        target = adapter.logits_at_depth(draft_ids, draft_mask, target_depth).logits
        result = verify_greedy_draft(target, prefix_len=prefix_len, draft_tokens=draft_tokens)
        emitted = result.emitted_tokens[:remaining]
        for token in emitted:
            ids, mask = append_token(ids, mask, token)

        rounds += 1
        drafted_tokens += len(draft_tokens)
        accepted_tokens += result.accepted_tokens
        rejections += int(result.rejected)

    _sync()
    return _DecodeResult(
        token_ids=ids[0].tolist(),
        prompt_len=prompt_len,
        latency_s=perf_counter() - start,
        rounds=rounds,
        drafted_tokens=drafted_tokens,
        accepted_tokens=accepted_tokens,
        rejections=rejections,
    )


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
