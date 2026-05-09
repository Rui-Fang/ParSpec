from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    seed: int = 17
    output_dir: Path = Path("outputs/default")


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    tokenizer_id: str | None
    target_depth: int
    draft_depths: list[int]
    dtype: str = "bfloat16"
    device: str = "cuda"
    compile: bool = False


@dataclass(frozen=True)
class DataConfig:
    prompts: list[str]
    dataset_name: str | None = None
    dataset_config: str | None = None
    split: str = "validation"
    text_column: str = "text"
    prompt_template: str | None = None
    num_prompts: int | None = None
    min_chars: int = 80
    max_chars: int = 2000
    shuffle: bool = True
    cache_dir: str | None = None
    max_prompt_tokens: int = 256
    max_eval_positions: int = 64


@dataclass(frozen=True)
class AcceptanceConfig:
    temperatures: list[float] = field(default_factory=lambda: [0.0])
    top_k_for_metrics: int = 2048
    draft_lengths: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    samples_per_position: int = 8


@dataclass(frozen=True)
class LatencyConfig:
    warmup: int = 3
    repeats: int = 10
    prompt_indices: list[int] = field(default_factory=lambda: [0])


@dataclass(frozen=True)
class LoggingConfig:
    aim_repo: str = ".aim"
    tags: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RunConfig:
    experiment: ExperimentConfig
    model: ModelConfig
    data: DataConfig
    acceptance: AcceptanceConfig
    latency: LatencyConfig
    logging: LoggingConfig
    raw: dict[str, Any]


def load_config(path: str | Path) -> RunConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    experiment = ExperimentConfig(
        name=raw["experiment"]["name"],
        seed=int(raw["experiment"].get("seed", 17)),
        output_dir=Path(raw["experiment"].get("output_dir", "outputs/default")),
    )
    model = ModelConfig(
        model_id=raw["model"]["model_id"],
        tokenizer_id=raw["model"].get("tokenizer_id"),
        target_depth=int(raw["model"]["target_depth"]),
        draft_depths=[int(x) for x in raw["model"]["draft_depths"]],
        dtype=raw["model"].get("dtype", "bfloat16"),
        device=raw["model"].get("device", "cuda"),
        compile=bool(raw["model"].get("compile", False)),
    )
    data_raw = raw["data"]
    data = DataConfig(
        prompts=list(data_raw.get("prompts", [])),
        dataset_name=data_raw.get("dataset_name"),
        dataset_config=data_raw.get("dataset_config"),
        split=data_raw.get("split", "validation"),
        text_column=data_raw.get("text_column", "text"),
        prompt_template=data_raw.get("prompt_template"),
        num_prompts=(
            int(data_raw["num_prompts"]) if data_raw.get("num_prompts") is not None else None
        ),
        min_chars=int(data_raw.get("min_chars", 80)),
        max_chars=int(data_raw.get("max_chars", 2000)),
        shuffle=bool(data_raw.get("shuffle", True)),
        cache_dir=data_raw.get("cache_dir"),
        max_prompt_tokens=int(raw["data"].get("max_prompt_tokens", 256)),
        max_eval_positions=int(raw["data"].get("max_eval_positions", 64)),
    )
    acceptance = AcceptanceConfig(
        temperatures=[float(x) for x in raw["acceptance"].get("temperatures", [0.0])],
        top_k_for_metrics=int(raw["acceptance"].get("top_k_for_metrics", 2048)),
        draft_lengths=[int(x) for x in raw["acceptance"].get("draft_lengths", [1, 2, 4, 8])],
        samples_per_position=int(raw["acceptance"].get("samples_per_position", 8)),
    )
    latency = LatencyConfig(
        warmup=int(raw.get("latency", {}).get("warmup", 3)),
        repeats=int(raw.get("latency", {}).get("repeats", 10)),
        prompt_indices=[int(x) for x in raw.get("latency", {}).get("prompt_indices", [0])],
    )
    logging = LoggingConfig(
        aim_repo=raw.get("logging", {}).get("aim_repo", ".aim"),
        tags=list(raw.get("logging", {}).get("tags", [])),
    )
    return RunConfig(
        experiment=experiment,
        model=model,
        data=data,
        acceptance=acceptance,
        latency=latency,
        logging=logging,
        raw=raw,
    )
