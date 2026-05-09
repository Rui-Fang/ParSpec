from __future__ import annotations

from pathlib import Path

import pandas as pd

from parspec.config import RunConfig


def expected_emitted_tokens(acceptance: float, draft_length: int) -> float:
    """Expected tokens emitted by one speculative round with IID acceptance proxy."""
    if draft_length < 1:
        raise ValueError("draft_length must be >= 1")
    alpha = max(0.0, min(float(acceptance), 1.0))
    if alpha == 1.0:
        return float(draft_length + 1)
    return float((1.0 - alpha ** (draft_length + 1)) / (1.0 - alpha))


def build_speedup_summary(
    config: RunConfig,
    acceptance_csv: str | Path | None = None,
    latency_csv: str | Path | None = None,
) -> Path:
    acceptance_path = Path(acceptance_csv or config.experiment.output_dir / "acceptance_law.csv")
    latency_path = Path(latency_csv or config.experiment.output_dir / "latency_profile.csv")
    acceptance = pd.read_csv(acceptance_path)
    latency = pd.read_csv(latency_path)

    latency_by_depth = latency.groupby("depth")["latency_ms_mean"].mean().to_dict()
    target_cost = latency_by_depth[config.model.target_depth]

    records: list[dict[str, float | int]] = []
    grouped = acceptance.groupby(["depth", "temperature"], as_index=False).agg(
        acceptance_mean=("acceptance_mean", "mean"),
        overlap_mean=("overlap_mean", "mean"),
        js_mean=("js_mean", "mean"),
    )
    for row in grouped.itertuples(index=False):
        depth = int(row.depth)
        draft_cost = latency_by_depth.get(depth)
        if draft_cost is None:
            continue
        for draft_length in config.acceptance.draft_lengths:
            emitted = expected_emitted_tokens(row.acceptance_mean, draft_length)
            conservative_cost = draft_length * draft_cost + target_cost
            reuse_cost = draft_length * draft_cost + max(target_cost - draft_cost, 0.0)
            baseline_cost = emitted * target_cost
            records.append(
                {
                    "depth": depth,
                    "target_depth": config.model.target_depth,
                    "temperature": float(row.temperature),
                    "draft_length": draft_length,
                    "acceptance_mean": float(row.acceptance_mean),
                    "overlap_mean": float(row.overlap_mean),
                    "js_mean": float(row.js_mean),
                    "expected_emitted": emitted,
                    "draft_latency_ms": float(draft_cost),
                    "target_latency_ms": float(target_cost),
                    "conservative_speedup": float(baseline_cost / conservative_cost),
                    "reuse_speedup": (
                        float(baseline_cost / reuse_cost) if reuse_cost > 0 else float("inf")
                    ),
                }
            )

    out_path = config.experiment.output_dir / "speedup_summary.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    return out_path
