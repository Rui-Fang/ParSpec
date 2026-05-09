from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoTokenizer

from parspec.config import ModelConfig
from parspec.utils.device import dtype_from_name, resolve_device

DEPTH_KWARG_CANDIDATES = (
    "recurrence",
    "recurrences",
    "num_recurrences",
    "n_recurrences",
    "num_loops",
    "n_loops",
    "max_loops",
    "mean_recurrence",
)


@dataclass
class DepthOutput:
    depth: int
    logits: torch.Tensor
    hidden: torch.Tensor | None = None


class ParcaeAdapter:
    """Thin adapter around the official parcae-lm package.

    This intentionally keeps depth control isolated. Parcae's public examples show
    `parcae_lm.from_pretrained(...)`, but intermediate recurrent-depth logits are
    not a standard Transformers contract. `inspect-model` should be run first and
    this adapter adjusted if the package exposes a more direct loop API.
    """

    def __init__(self, model: torch.nn.Module, tokenizer: Any, config: ModelConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = dtype_from_name(config.dtype)

    @classmethod
    def load(cls, config: ModelConfig) -> ParcaeAdapter:
        import parcae_lm

        device = resolve_device(config.device)
        dtype = dtype_from_name(config.dtype)
        model = parcae_lm.from_pretrained(config.model_id, device=str(device), dtype=dtype)
        tokenizer_id = config.tokenizer_id or config.model_id
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model.eval()
        if config.compile:
            model = torch.compile(model)
        return cls(model=model, tokenizer=tokenizer, config=config)

    def describe(self) -> dict[str, Any]:
        forward = getattr(self.model, "forward", self.model.__call__)
        return {
            "model_type": type(self.model).__qualname__,
            "model_module": type(self.model).__module__,
            "forward_signature": str(inspect.signature(forward)),
            "config": repr(getattr(self.model, "config", None)),
            "candidate_depth_kwargs": _matching_depth_kwargs(forward),
            "attrs_with_recurrence": [
                name
                for name in dir(self.model)
                if "recurr" in name.lower() or "loop" in name.lower()
            ][:50],
        }

    def encode(self, prompts: list[str], max_length: int) -> dict[str, torch.Tensor]:
        padding = len(prompts) > 1 and self.tokenizer.pad_token_id is not None
        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=max_length,
        )
        return {key: value.to(self.device) for key, value in batch.items()}

    @torch.inference_mode()
    def logits_at_depth(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        depth: int,
    ) -> DepthOutput:
        kwargs: dict[str, Any] = {}
        signature = inspect.signature(getattr(self.model, "forward", self.model.__call__))
        if "attention_mask" in signature.parameters and attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if "return_logits" in signature.parameters:
            kwargs["return_logits"] = True

        if "num_steps_pair" in signature.parameters:
            kwargs["num_steps_pair"] = torch.tensor([depth, 0], device=input_ids.device)
            output = self.model(input_ids, **kwargs)
            logits = _extract_logits(output)
            hidden = _extract_hidden(output)
            return DepthOutput(depth=depth, logits=logits.float(), hidden=hidden)

        depth_kwarg = next(
            (name for name in DEPTH_KWARG_CANDIDATES if name in signature.parameters),
            None,
        )
        if depth_kwarg is not None:
            kwargs[depth_kwarg] = depth
            output = self.model(input_ids, **kwargs)
        else:
            old_values = self._set_depth_attrs(depth)
            try:
                output = self.model(input_ids, **kwargs)
            finally:
                self._restore_depth_attrs(old_values)

        logits = _extract_logits(output)
        hidden = _extract_hidden(output)
        return DepthOutput(depth=depth, logits=logits.float(), hidden=hidden)

    @torch.inference_mode()
    def logits_split_continuation(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        split_depth: int,
        target_depth: int,
    ) -> DepthOutput:
        """Run recurrent steps in two phases and return final logits.

        This is a feasibility hook for state-reuse experiments. It duplicates the
        public Parcae forward path while exposing the point where `h_t` would be
        cached and later continued to `h_T`.
        """
        model = self.model
        if not hasattr(model, "update_recurrent_state"):
            raise RuntimeError("Loaded model does not expose Parcae recurrent state updates")

        freqs_cis = model.freqs_cis[:, : input_ids.shape[1]]
        input_embeds = model.transformer.wte(input_ids)
        if model.emb_scale != 1:
            input_embeds = input_embeds * model.emb_scale

        model._current_input_ids = input_ids
        for i, block in enumerate(model.transformer.prelude):
            ve = model.value_embeds[str(i)](input_ids) if str(i) in model.value_embeds else None
            input_embeds = block(input_embeds, freqs_cis, attention_mask, ve=ve)

        if model.config.prelude_norm:
            input_embeds = model.transformer.ln_prelude(input_embeds)

        x = model.initialize_state(input_embeds)
        total_steps = torch.tensor(target_depth, device=input_ids.device)
        for step in range(target_depth):
            xk = x
            step_t = torch.tensor(step, device=input_ids.device)
            x = model.update_recurrent_state(
                xk,
                input_embeds,
                freqs_cis,
                attention_mask,
                step_t,
                total_steps,
            )
            if step + 1 == split_depth:
                x = x.clone()

        x = model.transformer.C(x)
        coda_ve_offset = model.config.n_layers_in_prelude + model.config.n_layers_in_recurrent_block
        for i, block in enumerate(model.transformer.coda):
            ve_idx = str(coda_ve_offset + i)
            ve = model.value_embeds[ve_idx](input_ids) if ve_idx in model.value_embeds else None
            x = block(x, freqs_cis, attention_mask, ve=ve)
        x = model.transformer.ln_f(x)
        logits = _lm_head_logits(model, x)
        return DepthOutput(depth=target_depth, logits=logits.float(), hidden=None)

    def _set_depth_attrs(self, depth: int) -> list[tuple[Any, str, Any]]:
        changed: list[tuple[Any, str, Any]] = []
        for obj in (self.model, getattr(self.model, "config", None)):
            if obj is None:
                continue
            for name in DEPTH_KWARG_CANDIDATES:
                if hasattr(obj, name):
                    old = getattr(obj, name)
                    setattr(obj, name, depth)
                    changed.append((obj, name, old))
        if not changed:
            raise RuntimeError(
                "Could not find a Parcae depth control parameter. Run "
                "`parspec inspect-model` and bind the adapter to the package API."
            )
        return changed

    @staticmethod
    def _restore_depth_attrs(values: list[tuple[Any, str, Any]]) -> None:
        for obj, name, value in values:
            setattr(obj, name, value)


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    if isinstance(output, tuple) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Could not extract logits from output type {type(output)!r}")


def _extract_hidden(output: Any) -> torch.Tensor | None:
    if hasattr(output, "hidden_states") and output.hidden_states:
        return output.hidden_states[-1]
    if isinstance(output, dict) and output.get("hidden_states"):
        return output["hidden_states"][-1]
    return None


def _lm_head_logits(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if model.config.use_fused_head == "cce":
        logits = model.lm_head(x).float() * model.config.init.logit_scale
    elif model.config.use_fused_head == "full-triton":
        weight = model.lm_head.weight.T if model.config.tie_embeddings else model.lm_head.weight
        logits = torch.matmul(x, weight).float() * model.config.init.logit_scale
    else:
        logits = model.lm_head(x).float() * model.config.init.logit_scale
    if model.config.logit_softcap is not None:
        softcap = model.config.logit_softcap
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def _matching_depth_kwargs(forward: Any) -> list[str]:
    parameters = inspect.signature(forward).parameters
    return [name for name in DEPTH_KWARG_CANDIDATES if name in parameters]
