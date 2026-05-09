# ParSpec Feasibility Results

Date: 2026-05-10

This document summarizes the current feasibility experiments for recurrent-depth
self-speculative decoding on `SandyResearch/parcae-1.3b`.

## Executive Summary

Current evidence supports continuing the project.

- Recurrent-depth acceptance scaling is stable across WikiText, MBPP, GSM8K, and
  generated GSM8K prefixes.
- Conservative speedup proxy is positive across tested domains, roughly `1.3x -
  1.4x`.
- `h_t -> h_T` split continuation is feasible in fp32: top-token agreement is
  `1.0` for all tested split depths.
- A batch=1 fp32 exact greedy RecurSpec prototype is working. On GSM8K 5 prompts,
  32 generated tokens, tested settings all achieved `exact_match=100%` with
  measured speedups from `1.33x` to `1.46x`.
- Main risk: bf16 exactness is not stable enough for correctness claims. Exact
  decoding experiments should use fp32 first; bf16 should be treated as a
  performance/approximation track until numerical behavior is controlled.

## Experimental Setup

Model:

```text
SandyResearch/parcae-1.3b
target recurrent depth T = 8
draft depths t = 1..7
tokenizer = SandyResearch/parcae-tokenizer
model code = Parcae GitHub source package
```

Environment:

```text
GPU: NVIDIA H200
torch: 2.6.0+cu124
logger: Aim
environment manager: uv
```

Main configs:

```text
configs/parcae_1_3b_acceptance.yaml
configs/parcae_1_3b_wikitext_100.yaml
configs/parcae_1_3b_mbpp_100.yaml
configs/parcae_1_3b_gsm8k_100.yaml
```

Output roots:

```text
outputs/parcae_1_3b_acceptance/
outputs/parcae_1_3b_wikitext_100/
outputs/parcae_1_3b_mbpp_100/
outputs/parcae_1_3b_gsm8k_100/
```

## Acceptance Scaling Law

Acceptance was measured between shallow recurrent proposal `q_t` and full-depth
target `p_T`.

### Tail-Position Acceptance

Mean acceptance at `temperature=1.0`.

| Depth | WikiText | MBPP | GSM8K |
|---:|---:|---:|---:|
| 1 | 0.7308 | 0.6854 | 0.6922 |
| 2 | 0.8236 | 0.8254 | 0.8051 |
| 3 | 0.8804 | 0.8879 | 0.8729 |
| 4 | 0.9113 | 0.9193 | 0.9106 |
| 5 | 0.9287 | 0.9336 | 0.9298 |
| 6 | 0.9406 | 0.9399 | 0.9438 |
| 7 | 0.9449 | 0.9471 | 0.9470 |

Conclusion: acceptance increases smoothly with recurrent depth across text, code,
and reasoning prompts.

### Scaling Fit

Saturating exponential fit for acceptance:

```text
acceptance(t) ~= asymptote - amplitude * exp(-beta * t)
```

| Domain | Temp | R2 | Beta | Asymptote |
|---|---:|---:|---:|---:|
| WikiText | 0.0 | 0.9998 | 0.5103 | 0.9482 |
| WikiText | 0.7 | 1.0000 | 0.5441 | 0.9484 |
| WikiText | 1.0 | 0.9999 | 0.5492 | 0.9540 |
| MBPP | 0.0 | 0.9990 | 1.2459 | 0.9548 |
| MBPP | 0.7 | 0.9998 | 0.7627 | 0.9481 |
| MBPP | 1.0 | 0.9997 | 0.7485 | 0.9475 |
| GSM8K | 0.0 | 0.9926 | 0.4286 | 0.9711 |
| GSM8K | 0.7 | 0.9995 | 0.5582 | 0.9565 |
| GSM8K | 1.0 | 0.9998 | 0.5681 | 0.9577 |

Conclusion: the acceptance curve is highly predictable in these three domains.

## Last-Token Acceptance

Last-token acceptance is closer to real decoding than averaging over prompt tail
positions.

Mean acceptance at `temperature=1.0`.

| Depth | WikiText | MBPP | GSM8K |
|---:|---:|---:|---:|
| 1 | 0.7950 | 0.6650 | 0.6188 |
| 2 | 0.8662 | 0.8038 | 0.7438 |
| 3 | 0.9162 | 0.8650 | 0.8625 |
| 4 | 0.9388 | 0.9238 | 0.9200 |
| 5 | 0.9312 | 0.9525 | 0.9275 |
| 6 | 0.9788 | 0.9525 | 0.9638 |
| 7 | 0.9625 | 0.9638 | 0.9712 |

Conclusion: GSM8K is harder for shallow depths at the actual next-token position,
but the recurrent-depth trend remains strong.

## Generated-Prefix Acceptance

Generated-prefix acceptance was measured on GSM8K by using full-depth greedy
decoding to generate continuations, then measuring `q_t` vs `p_T` on those generated
prefixes.

Run:

```bash
uv run parspec generated-continuation-acceptance \
  --config configs/parcae_1_3b_gsm8k_100.yaml \
  --num-prompts 20 \
  --max-new-tokens 16
```

Mean generated-prefix acceptance at `temperature=1.0`.

| Depth | Acceptance |
|---:|---:|
| 1 | 0.7699 |
| 2 | 0.8301 |
| 3 | 0.8840 |
| 4 | 0.9223 |
| 5 | 0.9496 |
| 6 | 0.9551 |
| 7 | 0.9605 |

Mean acceptance by generated step at `temperature=1.0` stayed roughly stable,
between `0.8607` and `0.9170`.

Conclusion: the acceptance law survives on model-generated prefixes, not only
teacher-forced dataset prompts.

## Speedup Proxy

The proxy combines measured forward latency by depth with empirical acceptance.
It is conservative because it does not assume recurrent-state continuation reuse.

Top conservative proxy settings:

| Domain | Depth | Temp | Draft Length | Acceptance | Conservative Speedup | Reuse Proxy |
|---|---:|---:|---:|---:|---:|---:|
| WikiText | 1 | 1.0 | 2 | 0.7308 | 1.3785 | 1.7138 |
| WikiText | 2 | 1.0 | 2 | 0.8236 | 1.3596 | 1.7618 |
| MBPP | 3 | 0.0 | 4 | 0.9301 | 1.4110 | 1.6977 |
| MBPP | 2 | 0.0 | 2 | 0.8427 | 1.3808 | 1.7922 |
| GSM8K | 2 | 1.0 | 2 | 0.8051 | 1.3315 | 1.7262 |
| GSM8K | 2 | 0.7 | 2 | 0.7985 | 1.3222 | 1.7141 |

Conclusion: the proxy suggests viable speedup headroom, especially around
`draft_depth=1..2`, `draft_length=2`.

## Policy / Controller Headroom

Static policies were compared against a per-prompt oracle under the conservative
proxy. At `temperature=1.0`:

| Domain | Static Best | Oracle | Gap |
|---|---:|---:|---:|
| WikiText | 1.3797 | 1.3958 | 0.0161 |
| MBPP | 1.3565 | 1.3742 | 0.0177 |
| GSM8K | 1.3320 | 1.3484 | 0.0164 |

Conclusion: current oracle gap is small. A complex controller should not be a main
contribution yet. Static or light heuristic policies are enough for the next phase.

## Depth Semantics / Determinism

Depth semantics pretest compares explicit `num_steps_pair=[8,0]`, repeated calls,
and Parcae default eval.

Output:

```text
outputs/parcae_1_3b_acceptance/depth_semantics.csv
```

Summary:

| Dtype | Comparison | Max Abs Diff | Mean Abs Diff | Top Agreement | Last-Token Top Agreement |
|---|---|---:|---:|---:|---:|
| bf16 | explicit repeat | 2.5000 | 0.4198 | 0.9091 | 1.0000 |
| bf16 | default repeat | 1.2500 | 0.1748 | 0.9091 | 1.0000 |
| bf16 | explicit vs default | 2.7500 | 0.4328 | 0.8182 | 0.0000 |
| fp32 | explicit repeat | 0.1536 | 0.0212 | 1.0000 | 1.0000 |
| fp32 | default repeat | 0.1106 | 0.0202 | 1.0000 | 1.0000 |
| fp32 | explicit vs default | 1.8998 | 0.3059 | 1.0000 | 1.0000 |

Conclusion:

- Exactness experiments should use fp32 first.
- `p_T` should be defined as explicit `num_steps_pair=[8,0]`, not Parcae default
  eval semantics.
- bf16 exactness requires additional numerical controls or token-level tolerance.

## Split-Continuation Feasibility

Split-continuation manually runs:

```text
prelude
recurrent steps 1..t
clone h_t
continue recurrent steps t+1..T
coda + lm_head
```

Then it compares against explicit full-depth `T=8`.

fp32 results:

| Split Depth | Max Abs Diff | Mean Abs Diff | Top Agreement | Last-Token Top Agreement |
|---:|---:|---:|---:|---:|
| 1 | 0.044662 | 0.006322 | 1.0 | 1.0 |
| 2 | 0.030273 | 0.004866 | 1.0 | 1.0 |
| 3 | 0.052418 | 0.010509 | 1.0 | 1.0 |
| 4 | 0.060780 | 0.007575 | 1.0 | 1.0 |
| 5 | 0.027073 | 0.005346 | 1.0 | 1.0 |
| 6 | 0.086227 | 0.016376 | 1.0 | 1.0 |
| 7 | 0.075504 | 0.010159 | 1.0 | 1.0 |

Conclusion: recurrent-state continuation is feasible in fp32. This supports the
runtime idea of caching `h_t` and continuing to `h_T` for verification.

## Exact Greedy RecurSpec Prototype

Prototype:

```text
batch size = 1
dtype = fp32
target depth T = 8
draft depth t in {1,2,3}
draft length k in {2,4}
baseline = full-depth greedy decoding
RecurSpec = greedy draft + full-depth block verify
verifier = from-scratch p_T for now, not continuation verifier yet
```

The prototype caught and fixed a correctness bug: on rejection after accepting a
nonempty prefix, the decoder must emit `accepted draft prefix + corrected target
token`, not only the corrected target token.

GSM8K 5 prompts, 32 generated tokens:

| Setting | Exact Match | Mean Speedup | Median Speedup | Min Speedup | Max Speedup | Mean Acceptance | Mean Rounds | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d1,k2 | 100% | 1.4615 | 1.4957 | 1.1483 | 1.8225 | 0.6933 | 14.0 | 30 |
| d2,k2 | 100% | 1.4622 | 1.4509 | 1.2539 | 1.7617 | 0.8269 | 12.4 | 15 |
| d2,k4 | 100% | 1.4303 | 1.3181 | 1.0203 | 1.9971 | 0.7057 | 9.2 | 21 |
| d3,k2 | 100% | 1.3295 | 1.3415 | 1.0481 | 1.5887 | 0.8469 | 12.4 | 12 |

Conclusion: exact greedy recurrent-depth self-speculation is feasible and already
shows positive measured speedup in fp32, even without state-reuse verification.

## Current Interpretation

Strongest supported claim:

> Stable looped LMs expose a recurrent-depth proposal axis whose acceptance follows
> a predictable saturating curve. This axis can be used for exact greedy
> self-speculative decoding in fp32 with positive measured speedup.

Still unproven:

- Exact sampling with residual correction.
- Recurrent-state reuse inside the actual decode prototype.
- KV/cache-aware serving behavior.
- bf16 exactness.
- Batch correctness with ragged acceptance.

## Revised Roadmap

Recommended next steps:

1. **Continuation verifier prototype**
   - Replace from-scratch `p_T` verification in greedy RecurSpec with `h_t -> h_T`
     continuation.
   - Compare exactness and latency.

2. **Decode-time cost model**
   - Measure prompt length sweeps: `64, 256, 1024, 2048`.
   - Measure draft and verify block latency for `k in {1,2,4,8}`.

3. **Exact sampling**
   - Implement standard speculative sampling:
     `accept = min(1, p(y)/q(y))`, reject from normalized residual
     `max(p-q,0)`.
   - Unit-test on toy distributions before running Parcae.

4. **bf16 numerical study**
   - Determine whether deterministic kernels / disabling flash / tolerance-based
     exactness can control top-token instability.

5. **Batch transaction runtime**
   - Only after batch=1 continuation verifier is stable.
   - Handle ragged acceptance, rollback, attention masks, and recurrent-state
     isolation.
