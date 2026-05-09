from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from rich.progress import track

from parspec.config import RunConfig
from parspec.data.prompts import load_prompts
from parspec.logging import make_aim_run
from parspec.metrics.distributions import (
    distribution_overlap_from_logits,
    entropy_from_logits,
    js_divergence_from_logits,
)
from parspec.models.parcae import ParcaeAdapter
from parspec.spec.acceptance import speculative_acceptance_samples
from parspec.utils.device import seed_everything


def run_acceptance_law(
    config: RunConfig,
    position_mode: str = "tail",
    output_filename: str = "acceptance_law.csv",
) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)

    adapter = ParcaeAdapter.load(config.model)
    aim_run = make_aim_run(config)
    prompts = load_prompts(config.data, config.experiment.seed)
    aim_run["data.num_prompts_loaded"] = len(prompts)

    records: list[dict[str, float | int | str]] = []
    for prompt_idx, prompt in enumerate(track(prompts, description="Prompts")):
        batch = adapter.encode([prompt], max_length=config.data.max_prompt_tokens)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")

        target = adapter.logits_at_depth(input_ids, attention_mask, config.model.target_depth)
        target_logits = _select_positions(
            target.logits,
            config.data.max_eval_positions,
            position_mode,
        )

        for depth in config.model.draft_depths:
            draft = adapter.logits_at_depth(input_ids, attention_mask, depth)
            draft_logits = _select_positions(
                draft.logits,
                config.data.max_eval_positions,
                position_mode,
            )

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
                entropy = entropy_from_logits(draft_logits, temperature=temperature)

                record = {
                    "prompt_idx": prompt_idx,
                    "depth": depth,
                    "target_depth": config.model.target_depth,
                    "temperature": temperature,
                    "overlap_mean": float(overlap.mean().item()),
                    "js_mean": float(js.mean().item()),
                    "acceptance_mean": float(acceptance.mean().item()),
                    "draft_entropy_mean": float(entropy.mean().item()),
                    "positions": int(overlap.numel()),
                    "position_mode": position_mode,
                }
                records.append(record)
                step = prompt_idx * 1000 + depth * 100 + int(temperature * 10)
                context = {"prompt_idx": prompt_idx, "depth": depth, "temperature": temperature}
                for key, value in record.items():
                    if isinstance(value, int | float):
                        aim_run.track(value, name=key, step=step, context=context)

    out_path = config.experiment.output_dir / output_filename
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    aim_run["outputs.acceptance_law_csv"] = str(out_path)
    aim_run.close()
    return out_path


def _last_positions(logits: torch.Tensor, max_positions: int) -> torch.Tensor:
    if logits.ndim != 3:
        raise ValueError(f"Expected [batch, seq, vocab] logits, got shape {tuple(logits.shape)}")
    return logits[:, -max_positions:, :].contiguous()


def _select_positions(
    logits: torch.Tensor,
    max_positions: int,
    position_mode: str,
) -> torch.Tensor:
    if position_mode == "tail":
        return _last_positions(logits, max_positions)
    if position_mode == "last":
        return _last_positions(logits, 1)
    raise ValueError(f"Unsupported position_mode: {position_mode}")
