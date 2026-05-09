from __future__ import annotations

import argparse
import json

from rich.console import Console

from parspec.analysis.policy import build_policy_summary
from parspec.analysis.scaling import fit_scaling_law
from parspec.analysis.speedup import build_speedup_summary
from parspec.config import load_config
from parspec.experiments.acceptance_law import run_acceptance_law
from parspec.experiments.greedy_recurspec import run_greedy_recurspec
from parspec.experiments.latency import run_latency_profile
from parspec.experiments.pretests import (
    run_depth_semantics_pretest,
    run_generated_continuation_acceptance,
    run_split_continuation_pretest,
)
from parspec.models.parcae import ParcaeAdapter


def main() -> None:
    parser = argparse.ArgumentParser(prog="parspec")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect-model")
    inspect_parser.add_argument("--config", required=True)

    acceptance_parser = subparsers.add_parser("acceptance-law")
    acceptance_parser.add_argument("--config", required=True)

    last_acceptance_parser = subparsers.add_parser("last-token-acceptance")
    last_acceptance_parser.add_argument("--config", required=True)

    latency_parser = subparsers.add_parser("latency-profile")
    latency_parser.add_argument("--config", required=True)

    speedup_parser = subparsers.add_parser("speedup-summary")
    speedup_parser.add_argument("--config", required=True)
    speedup_parser.add_argument("--acceptance-csv")
    speedup_parser.add_argument("--latency-csv")

    scaling_parser = subparsers.add_parser("fit-scaling-law")
    scaling_parser.add_argument("--config", required=True)
    scaling_parser.add_argument("--acceptance-csv")

    policy_parser = subparsers.add_parser("policy-summary")
    policy_parser.add_argument("--config", required=True)
    policy_parser.add_argument("--acceptance-csv")
    policy_parser.add_argument("--latency-csv")

    depth_semantics_parser = subparsers.add_parser("pretest-depth-semantics")
    depth_semantics_parser.add_argument("--config", required=True)
    depth_semantics_parser.add_argument("--dtypes", default="bfloat16,float32")
    depth_semantics_parser.add_argument("--repeats", type=int, default=3)
    depth_semantics_parser.add_argument("--prompt-index", type=int, default=0)

    generated_parser = subparsers.add_parser("generated-continuation-acceptance")
    generated_parser.add_argument("--config", required=True)
    generated_parser.add_argument("--num-prompts", type=int, default=20)
    generated_parser.add_argument("--max-new-tokens", type=int, default=16)

    split_parser = subparsers.add_parser("pretest-split-continuation")
    split_parser.add_argument("--config", required=True)
    split_parser.add_argument("--prompt-index", type=int, default=0)
    split_parser.add_argument("--dtype")

    greedy_parser = subparsers.add_parser("greedy-recurspec")
    greedy_parser.add_argument("--config", required=True)
    greedy_parser.add_argument("--draft-depth", type=int, required=True)
    greedy_parser.add_argument("--draft-length", type=int, required=True)
    greedy_parser.add_argument("--max-new-tokens", type=int, default=32)
    greedy_parser.add_argument("--num-prompts", type=int, default=5)
    greedy_parser.add_argument("--dtype", default="float32")

    args = parser.parse_args()
    console = Console()
    config = load_config(args.config)

    if args.command == "inspect-model":
        adapter = ParcaeAdapter.load(config.model)
        console.print_json(json.dumps(adapter.describe(), indent=2, default=str))
        return

    if args.command == "acceptance-law":
        out_path = run_acceptance_law(config)
        console.print(f"Wrote acceptance-law metrics to {out_path}")
        return

    if args.command == "last-token-acceptance":
        out_path = run_acceptance_law(
            config,
            position_mode="last",
            output_filename="last_token_acceptance.csv",
        )
        console.print(f"Wrote last-token acceptance metrics to {out_path}")
        return

    if args.command == "latency-profile":
        out_path = run_latency_profile(config)
        console.print(f"Wrote latency profile to {out_path}")
        return

    if args.command == "speedup-summary":
        out_path = build_speedup_summary(config, args.acceptance_csv, args.latency_csv)
        console.print(f"Wrote speedup summary to {out_path}")
        return

    if args.command == "fit-scaling-law":
        out_path = fit_scaling_law(config, args.acceptance_csv)
        console.print(f"Wrote scaling-law fits to {out_path}")
        return

    if args.command == "policy-summary":
        out_path = build_policy_summary(config, args.acceptance_csv, args.latency_csv)
        console.print(f"Wrote policy summary to {out_path}")
        return

    if args.command == "pretest-depth-semantics":
        dtypes = [dtype.strip() for dtype in args.dtypes.split(",") if dtype.strip()]
        out_path = run_depth_semantics_pretest(config, dtypes, args.repeats, args.prompt_index)
        console.print(f"Wrote depth semantics pretest to {out_path}")
        return

    if args.command == "generated-continuation-acceptance":
        out_path = run_generated_continuation_acceptance(
            config,
            num_prompts=args.num_prompts,
            max_new_tokens=args.max_new_tokens,
        )
        console.print(f"Wrote generated-continuation acceptance to {out_path}")
        return

    if args.command == "pretest-split-continuation":
        out_path = run_split_continuation_pretest(config, args.prompt_index, args.dtype)
        console.print(f"Wrote split-continuation pretest to {out_path}")
        return

    if args.command == "greedy-recurspec":
        out_path = run_greedy_recurspec(
            config,
            draft_depth=args.draft_depth,
            draft_length=args.draft_length,
            max_new_tokens=args.max_new_tokens,
            num_prompts=args.num_prompts,
            dtype=args.dtype,
        )
        console.print(f"Wrote greedy RecurSpec results to {out_path}")
        return

    raise ValueError(args.command)
