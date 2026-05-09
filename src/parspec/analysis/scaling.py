from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from parspec.config import RunConfig


def increasing_saturation(x: np.ndarray, y_inf: float, amplitude: float, beta: float) -> np.ndarray:
    return y_inf - amplitude * np.exp(-beta * x)


def decreasing_saturation(
    x: np.ndarray,
    y_floor: float,
    amplitude: float,
    beta: float,
) -> np.ndarray:
    return y_floor + amplitude * np.exp(-beta * x)


def fit_scaling_law(
    config: RunConfig,
    acceptance_csv: str | Path | None = None,
) -> Path:
    acceptance_path = Path(acceptance_csv or config.experiment.output_dir / "acceptance_law.csv")
    df = pd.read_csv(acceptance_path)
    grouped = df.groupby(["depth", "temperature"], as_index=False).agg(
        acceptance_mean=("acceptance_mean", "mean"),
        overlap_mean=("overlap_mean", "mean"),
        js_mean=("js_mean", "mean"),
    )

    records: list[dict[str, float | str]] = []
    metrics = [
        ("acceptance_mean", "increasing"),
        ("overlap_mean", "increasing"),
        ("js_mean", "decreasing"),
    ]
    for temperature, temp_df in grouped.groupby("temperature"):
        x = temp_df["depth"].to_numpy(dtype=np.float64)
        for metric, direction in metrics:
            y = temp_df[metric].to_numpy(dtype=np.float64)
            record = _fit_one(x, y, direction)
            record["temperature"] = float(temperature)
            record["metric"] = metric
            record["direction"] = direction
            records.append(record)

    out_path = config.experiment.output_dir / "scaling_fits.csv"
    pd.DataFrame.from_records(records).to_csv(out_path, index=False)
    return out_path


def _fit_one(x: np.ndarray, y: np.ndarray, direction: str) -> dict[str, float]:
    if direction == "increasing":
        fn = increasing_saturation
        p0 = [float(max(y)), float(max(y) - min(y)), 0.5]
        bounds = ([0.0, 0.0, 0.0], [1.1, 2.0, 10.0])
    elif direction == "decreasing":
        fn = decreasing_saturation
        p0 = [float(min(y)), float(max(y) - min(y)), 0.5]
        bounds = ([0.0, 0.0, 0.0], [1.0, 2.0, 10.0])
    else:
        raise ValueError(direction)

    try:
        params, _ = curve_fit(fn, x, y, p0=p0, bounds=bounds, maxfev=10000)
        y_hat = fn(x, *params)
        r2 = _r2(y, y_hat)
        return {
            "asymptote_or_floor": float(params[0]),
            "amplitude": float(params[1]),
            "beta": float(params[2]),
            "r2": float(r2),
            "status": 1.0,
        }
    except Exception:
        return {
            "asymptote_or_floor": float("nan"),
            "amplitude": float("nan"),
            "beta": float("nan"),
            "r2": float("nan"),
            "status": 0.0,
        }


def _r2(y: np.ndarray, y_hat: np.ndarray) -> float:
    residual = float(np.square(y - y_hat).sum())
    total = float(np.square(y - y.mean()).sum())
    if total == 0.0:
        return 1.0 if residual == 0.0 else 0.0
    return 1.0 - residual / total
