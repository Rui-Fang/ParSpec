# ParSpec

Feasibility repository for **recurrent-depth self-speculative decoding** on Parcae.

The first goal is deliberately narrow: test whether shallow recurrent depths `q_t`
become predictably closer to the full-depth verifier `p_T`, and whether this creates
realistic speculative decoding speedup headroom.

## Setup

```bash
uv sync
```

For GPU runs, install the PyTorch build that matches the machine CUDA stack if the
default resolver does not pick the right wheel.

## Primary Model

The default config targets the official Parcae 1.3B checkpoint:

```text
SandyResearch/parcae-1.3b
```

Weights and tokenizer files are loaded from HuggingFace. The model class comes from
the Parcae source package because the HuggingFace checkpoint repo contains weights
and config, but not `modeling_*.py` code. The project pins a CUDA 12.4 PyTorch wheel
for the current H200 driver stack.

## First Commands

Inspect the model API:

```bash
uv run parspec inspect-model --config configs/parcae_1_3b_acceptance.yaml
```

Run the acceptance-law experiment once the Parcae adapter is bound to the model
forward API:

```bash
uv run parspec acceptance-law --config configs/parcae_1_3b_acceptance.yaml
```

Profile recurrent-depth latency and combine it with acceptance metrics:

```bash
uv run parspec latency-profile --config configs/parcae_1_3b_acceptance.yaml
uv run parspec speedup-summary --config configs/parcae_1_3b_acceptance.yaml
uv run parspec fit-scaling-law --config configs/parcae_1_3b_acceptance.yaml
uv run parspec policy-summary --config configs/parcae_1_3b_acceptance.yaml
```

Run pre-tests before implementing exact decoding:

```bash
uv run parspec pretest-depth-semantics --config configs/parcae_1_3b_acceptance.yaml
uv run parspec last-token-acceptance --config configs/parcae_1_3b_wikitext_100.yaml
uv run parspec generated-continuation-acceptance --config configs/parcae_1_3b_wikitext_100.yaml
uv run parspec pretest-split-continuation --config configs/parcae_1_3b_acceptance.yaml
```

Run the first exact greedy RecurSpec prototype:

```bash
uv run parspec greedy-recurspec \
  --config configs/parcae_1_3b_gsm8k_100.yaml \
  --draft-depth 2 \
  --draft-length 2 \
  --max-new-tokens 32 \
  --num-prompts 5 \
  --dtype float32
```

Run the larger WikiText feasibility pass:

```bash
uv run parspec acceptance-law --config configs/parcae_1_3b_wikitext_100.yaml
uv run parspec fit-scaling-law --config configs/parcae_1_3b_wikitext_100.yaml
```

Additional harder-domain configs:

```bash
uv run parspec acceptance-law --config configs/parcae_1_3b_mbpp_100.yaml
uv run parspec acceptance-law --config configs/parcae_1_3b_gsm8k_100.yaml
```

Run metric-only tests:

```bash
uv run pytest
```

## Repository Shape

```text
configs/                         YAML experiment configs
src/parspec/cli.py                command line entrypoints
src/parspec/models/parcae.py      Parcae loading and recurrent-depth adapter
src/parspec/experiments/          feasibility experiments
src/parspec/spec/                 speculative acceptance estimators
src/parspec/metrics/              distribution distances and curve fitting
```

## Feasibility Gates

Go:

```text
1. acceptance-vs-depth is smooth enough to fit
2. some t,k setting gives positive speedup proxy
3. entropy/logit convergence features predict acceptance
4. exact verification path can preserve p_T equivalence
```

No-go or pivot:

```text
1. acceptance only becomes useful at t ≈ T
2. draft cost dominates theoretical speedup
3. acceptance is too context-dependent for a controller
4. recurrent state/KV handling overhead erases gains
```
