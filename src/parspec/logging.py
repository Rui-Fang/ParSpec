from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from aim import Run

from parspec.config import RunConfig


def make_aim_run(config: RunConfig) -> Run:
    run = Run(repo=config.logging.aim_repo, experiment=config.experiment.name)
    for tag in config.logging.tags:
        run.add_tag(tag)
    run["hparams"] = _flatten_mapping(config.raw)
    return run


def _flatten_mapping(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(_flatten_mapping(value, name))
        else:
            out[name] = value
    return out
