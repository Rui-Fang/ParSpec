from __future__ import annotations

from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from rich.progress import track

from parspec.config import RunConfig
from parspec.data.prompts import load_prompts
from parspec.logging import make_aim_run
from parspec.models.parcae import ParcaeAdapter
from parspec.utils.device import seed_everything


def run_latency_profile(config: RunConfig) -> Path:
    seed_everything(config.experiment.seed)
    config.experiment.output_dir.mkdir(parents=True, exist_ok=True)

    adapter = ParcaeAdapter.load(config.model)
    aim_run = make_aim_run(config)
    prompts = load_prompts(config.data, config.experiment.seed)
    depths = sorted({*config.model.draft_depths, config.model.target_depth})

    records: list[dict[str, float | int]] = []
    for prompt_idx in config.latency.prompt_indices:
        prompt = prompts[prompt_idx]
        batch = adapter.encode([prompt], max_length=config.data.max_prompt_tokens)
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")

        for depth in track(depths, description=f"Latency prompt {prompt_idx}"):
            for _ in range(config.latency.warmup):
                adapter.logits_at_depth(input_ids, attention_mask, depth)
            _synchronize()

            timings_ms: list[float] = []
            for _ in range(config.latency.repeats):
                if torch.cuda.is_available():
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    adapter.logits_at_depth(input_ids, attention_mask, depth)
                    end.record()
                    torch.cuda.synchronize()
                    timings_ms.append(float(start.elapsed_time(end)))
                else:
                    start_time = perf_counter()
                    adapter.logits_at_depth(input_ids, attention_mask, depth)
                    timings_ms.append((perf_counter() - start_time) * 1000)

            tensor = torch.tensor(timings_ms)
            record = {
                "prompt_idx": prompt_idx,
                "depth": depth,
                "latency_ms_mean": float(tensor.mean().item()),
                "latency_ms_std": float(tensor.std(unbiased=False).item()),
                "latency_ms_min": float(tensor.min().item()),
                "latency_ms_max": float(tensor.max().item()),
                "repeats": config.latency.repeats,
                "prompt_tokens": int(input_ids.numel()),
            }
            records.append(record)
            step = prompt_idx * 1000 + depth
            context = {"prompt_idx": prompt_idx, "depth": depth}
            for key, value in record.items():
                if isinstance(value, int | float):
                    aim_run.track(value, name=key, step=step, context=context)

    out_path = config.experiment.output_dir / "latency_profile.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    aim_run["outputs.latency_profile_csv"] = str(out_path)
    aim_run.close()
    return out_path


def _synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
