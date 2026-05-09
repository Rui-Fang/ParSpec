from __future__ import annotations

from parspec.config import DataConfig


def load_prompts(config: DataConfig, seed: int) -> list[str]:
    prompts = [_normalize_text(prompt) for prompt in config.prompts]
    if config.dataset_name is not None:
        prompts.extend(_load_dataset_prompts(config, seed))

    if config.num_prompts is not None:
        prompts = prompts[: config.num_prompts]
    if not prompts:
        raise ValueError("No prompts found after filtering")
    return prompts


def _load_dataset_prompts(config: DataConfig, seed: int) -> list[str]:
    from datasets import load_dataset

    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config,
        split=config.split,
        cache_dir=config.cache_dir,
    )
    if config.shuffle:
        dataset = dataset.shuffle(seed=seed)

    prompts: list[str] = []
    for row in dataset:
        if config.prompt_template is not None:
            text = _format_prompt(config.prompt_template, row)
        else:
            text = row.get(config.text_column)
        if not isinstance(text, str):
            continue
        text = _normalize_text(text)
        if config.min_chars <= len(text) <= config.max_chars:
            prompts.append(text)
            if config.num_prompts is not None and len(prompts) >= config.num_prompts:
                break
    return prompts


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _format_prompt(template: str, row: dict) -> str:
    safe_row = {key: "" if value is None else value for key, value in row.items()}
    return template.format_map(_MissingKeyDict(safe_row))


class _MissingKeyDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"
