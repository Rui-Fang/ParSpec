from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from rich.progress import track

from parspec.config import RunConfig
from parspec.data.prompts import load_prompts
from parspec.metrics.distributions import (
    distribution_overlap_from_logits,
    js_divergence_from_logits,
)
from parspec.models.parcae import ParcaeAdapter
from parspec.spec.acceptance import speculative_acceptance_samples
from parspec.utils.device import seed_everything


def run_depth_semantics_pretest(
    config: RunConfig,
    dtypes: list[str],
    repeats: int,
    prompt_index: int,
) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(config.data, config.experiment.seed)
    prompt = prompts[prompt_index]

    records: list[dict[str, float | int | str]] = []
    for dtype in track(dtypes, description="Depth semantics dtypes"):
        model_config = replace(config.model, dtype=dtype)
        adapter = ParcaeAdapter.load(model_config)
        batch = adapter.encode([prompt], max_length=config.data.max_prompt_tokens)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")

        explicit_logits = [
            adapter.logits_at_depth(
                input_ids,
                attention_mask,
                config.model.target_depth,
            ).logits
            for _ in range(repeats)
        ]
        default_logits = [
            _default_logits(adapter, input_ids, attention_mask)
            for _ in range(repeats)
        ]

        base = explicit_logits[0]
        for idx, logits in enumerate(explicit_logits[1:], start=1):
            records.append(
                _compare_logits(
                    dtype=dtype,
                    comparison="explicit_repeat",
                    lhs_index=0,
                    rhs_index=idx,
                    lhs=base,
                    rhs=logits,
                )
            )

        default_base = default_logits[0]
        for idx, logits in enumerate(default_logits[1:], start=1):
            records.append(
                _compare_logits(
                    dtype=dtype,
                    comparison="default_repeat",
                    lhs_index=0,
                    rhs_index=idx,
                    lhs=default_base,
                    rhs=logits,
                )
            )

        records.append(
            _compare_logits(
                dtype=dtype,
                comparison="explicit_vs_default",
                lhs_index=0,
                rhs_index=0,
                lhs=base,
                rhs=default_base,
            )
        )

        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = config.experiment.output_dir / "depth_semantics.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    return out_path


def run_generated_continuation_acceptance(
    config: RunConfig,
    num_prompts: int,
    max_new_tokens: int,
) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(config.data, config.experiment.seed)[:num_prompts]
    adapter = ParcaeAdapter.load(config.model)

    records: list[dict[str, float | int]] = []
    for prompt_idx, prompt in enumerate(track(prompts, description="Generated prefixes")):
        batch = adapter.encode([prompt], max_length=config.data.max_prompt_tokens)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")

        for generated_idx in range(max_new_tokens):
            target = adapter.logits_at_depth(input_ids, attention_mask, config.model.target_depth)
            target_logits = target.logits[:, -1:, :]

            for depth in config.model.draft_depths:
                draft = adapter.logits_at_depth(input_ids, attention_mask, depth)
                draft_logits = draft.logits[:, -1:, :]
                for temperature in config.acceptance.temperatures:
                    overlap = distribution_overlap_from_logits(
                        target_logits,
                        draft_logits,
                        top_k=config.acceptance.top_k_for_metrics,
                        temperature=temperature,
                    )
                    js = js_divergence_from_logits(
                        target_logits,
                        draft_logits,
                        top_k=config.acceptance.top_k_for_metrics,
                        temperature=temperature,
                    )
                    acceptance = speculative_acceptance_samples(
                        target_logits,
                        draft_logits,
                        temperature=temperature,
                        samples_per_position=config.acceptance.samples_per_position,
                    )
                    records.append(
                        {
                            "prompt_idx": prompt_idx,
                            "generated_idx": generated_idx,
                            "prefix_tokens": int(input_ids.numel()),
                            "depth": depth,
                            "target_depth": config.model.target_depth,
                            "temperature": temperature,
                            "overlap_mean": float(overlap.mean().item()),
                            "js_mean": float(js.mean().item()),
                            "acceptance_mean": float(acceptance.mean().item()),
                        }
                    )

            next_token = target_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)

    out_path = config.experiment.output_dir / "generated_continuation_acceptance.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    return out_path


def run_split_continuation_pretest(
    config: RunConfig,
    prompt_index: int,
    dtype: str | None = None,
) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(config.data, config.experiment.seed)
    model_config = replace(config.model, dtype=dtype) if dtype is not None else config.model
    adapter = ParcaeAdapter.load(model_config)
    batch = adapter.encode([prompts[prompt_index]], max_length=config.data.max_prompt_tokens)
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")

    full = adapter.logits_at_depth(input_ids, attention_mask, config.model.target_depth).logits
    records: list[dict[str, float | int]] = []
    for split_depth in track(config.model.draft_depths, description="Split depths"):
        split = adapter.logits_split_continuation(
            input_ids,
            attention_mask,
            split_depth=split_depth,
            target_depth=config.model.target_depth,
        ).logits
        diff = (full - split).abs()
        full_top = full.argmax(dim=-1)
        split_top = split.argmax(dim=-1)
        top_match = full_top == split_top
        records.append(
            {
                "dtype": model_config.dtype,
                "split_depth": split_depth,
                "target_depth": config.model.target_depth,
                "max_abs_diff": float(diff.max().item()),
                "mean_abs_diff": float(diff.mean().item()),
                "top_agreement": float(top_match.float().mean().item()),
                "last_token_top_agreement": float(
                    (full_top[:, -1] == split_top[:, -1]).float().mean().item()
                ),
                "num_top_diffs": int((~top_match).sum().item()),
                "num_positions": int(top_match.numel()),
            }
        )

    suffix = f"_{dtype}" if dtype is not None else ""
    out_path = config.experiment.output_dir / f"split_continuation{suffix}.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    return out_path


@torch.inference_mode()
def _default_logits(
    adapter: ParcaeAdapter,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    kwargs = {"return_logits": True}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    return adapter.model(input_ids, **kwargs)["logits"].float()


def _compare_logits(
    dtype: str,
    comparison: str,
    lhs_index: int,
    rhs_index: int,
    lhs: torch.Tensor,
    rhs: torch.Tensor,
) -> dict[str, float | int | str]:
    diff = (lhs - rhs).abs()
    lhs_top = lhs.argmax(dim=-1)
    rhs_top = rhs.argmax(dim=-1)
    top_match = lhs_top == rhs_top
    last_match = lhs_top[:, -1] == rhs_top[:, -1]
    return {
        "dtype": dtype,
        "comparison": comparison,
        "lhs_index": lhs_index,
        "rhs_index": rhs_index,
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "top_agreement": float(top_match.float().mean().item()),
        "last_token_top_agreement": float(last_match.float().mean().item()),
        "num_top_diffs": int((~top_match).sum().item()),
        "num_positions": int(top_match.numel()),
    }
