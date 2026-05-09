from __future__ import annotations

from pathlib import Path

import pandas as pd

from parspec.analysis.speedup import expected_emitted_tokens
from parspec.config import RunConfig


def build_policy_summary(
    config: RunConfig,
    acceptance_csv: str | Path | None = None,
    latency_csv: str | Path | None = None,
) -> Path:
    acceptance_path = Path(acceptance_csv or config.experiment.output_dir / "acceptance_law.csv")
    latency_path = Path(latency_csv or config.experiment.output_dir / "latency_profile.csv")
    acceptance = pd.read_csv(acceptance_path)
    latency = pd.read_csv(latency_path)

    latency_by_depth = latency.groupby("depth")["latency_ms_mean"].mean().to_dict()
    target_cost = float(latency_by_depth[config.model.target_depth])

    candidates = _candidate_table(config, acceptance, latency_by_depth, target_cost)
    rows: list[dict[str, float | int | str]] = []

    grouped = candidates.groupby("temperature")
    for temperature, temp_df in grouped:
        static_best = _best_static_policy(temp_df)
        rows.append(_evaluate_policy("static_best", temp_df, static_best))

        for depth in [1, 2, 3, 4]:
            if depth in latency_by_depth:
                policy = {"depth": depth, "draft_length": 2}
                rows.append(_evaluate_policy(f"fixed_d{depth}_k2", temp_df, policy))

        oracle = temp_df.loc[temp_df.groupby("prompt_idx")["conservative_speedup"].idxmax()]
        rows.append(
            {
                "policy": "per_prompt_oracle",
                "temperature": float(temperature),
                "depth": -1,
                "draft_length": -1,
                "mean_conservative_speedup": float(oracle["conservative_speedup"].mean()),
                "median_conservative_speedup": float(oracle["conservative_speedup"].median()),
                "p10_conservative_speedup": float(oracle["conservative_speedup"].quantile(0.10)),
                "positive_speedup_rate": float((oracle["conservative_speedup"] > 1.0).mean()),
                "mean_expected_emitted": float(oracle["expected_emitted"].mean()),
            }
        )

    out_path = config.experiment.output_dir / "policy_summary.csv"
    pd.DataFrame.from_records(rows).to_csv(out_path, index=False)
    return out_path


def _candidate_table(
    config: RunConfig,
    acceptance: pd.DataFrame,
    latency_by_depth: dict[int, float],
    target_cost: float,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for row in acceptance.itertuples(index=False):
        depth = int(row.depth)
        draft_cost = latency_by_depth.get(depth)
        if draft_cost is None:
            continue
        for draft_length in config.acceptance.draft_lengths:
            emitted = expected_emitted_tokens(row.acceptance_mean, draft_length)
            conservative_cost = draft_length * draft_cost + target_cost
            baseline_cost = emitted * target_cost
            rows.append(
                {
                    "prompt_idx": int(row.prompt_idx),
                    "temperature": float(row.temperature),
                    "depth": depth,
                    "draft_length": draft_length,
                    "acceptance_mean": float(row.acceptance_mean),
                    "expected_emitted": emitted,
                    "conservative_speedup": float(baseline_cost / conservative_cost),
                }
            )
    return pd.DataFrame.from_records(rows)


def _best_static_policy(df: pd.DataFrame) -> dict[str, int]:
    grouped = df.groupby(["depth", "draft_length"], as_index=False)["conservative_speedup"].mean()
    best = grouped.loc[grouped["conservative_speedup"].idxmax()]
    return {"depth": int(best["depth"]), "draft_length": int(best["draft_length"])}


def _evaluate_policy(
    name: str,
    df: pd.DataFrame,
    policy: dict[str, int],
) -> dict[str, float | int | str]:
    subset = df[
        (df["depth"] == policy["depth"])
        & (df["draft_length"] == policy["draft_length"])
    ]
    return {
        "policy": name,
        "temperature": float(subset["temperature"].iloc[0]),
        "depth": int(policy["depth"]),
        "draft_length": int(policy["draft_length"]),
        "mean_conservative_speedup": float(subset["conservative_speedup"].mean()),
        "median_conservative_speedup": float(subset["conservative_speedup"].median()),
        "p10_conservative_speedup": float(subset["conservative_speedup"].quantile(0.10)),
        "positive_speedup_rate": float((subset["conservative_speedup"] > 1.0).mean()),
        "mean_expected_emitted": float(subset["expected_emitted"].mean()),
    }
