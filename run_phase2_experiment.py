#!/usr/bin/env python3
"""CLI: run a single-seed Phase 2 Fairy Chess experiment."""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phase2.fairy_experiment_v2 import run_phase2_experiment, CONDITIONS


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 Fairy Chess experiment — multi-step simulation"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--n-tasks", type=int, default=50, help="Tasks per seed")
    parser.add_argument(
        "--oracle-depth", type=int, default=5,
        help="Alpha-beta depth for oracle task labeling",
    )
    parser.add_argument(
        "--max-target-fraction", type=float, default=0.3,
        help="Max fraction of legal moves that are oracle-best (difficulty filter)",
    )
    parser.add_argument(
        "--condition", choices=CONDITIONS, default=None,
        help="Run only this condition (default: all)",
    )
    parser.add_argument(
        "--qwen-model", default="Qwen/Qwen2.5-7B-Instruct",
        help="HuggingFace model name or local path",
    )
    parser.add_argument(
        "--qwen-max-steps-1step", type=int, default=10,
        help="ReAct steps for qwen_1step condition",
    )
    parser.add_argument(
        "--qwen-max-steps-multistep", type=int, default=25,
        help="ReAct steps for qwen_multistep condition",
    )
    parser.add_argument(
        "--random-tree-budget", type=int, default=25,
        help="Max states for random_tree baseline",
    )
    parser.add_argument(
        "--save-traces", action="store_true",
        help="Include per-task trace data in output JSON",
    )
    args = parser.parse_args()

    conds = [args.condition] if args.condition else None

    results = run_phase2_experiment(
        seed=args.seed,
        n_tasks=args.n_tasks,
        oracle_depth=args.oracle_depth,
        max_target_fraction=args.max_target_fraction,
        qwen_model=args.qwen_model,
        qwen_max_steps_1step=args.qwen_max_steps_1step,
        qwen_max_steps_multistep=args.qwen_max_steps_multistep,
        random_tree_budget=args.random_tree_budget,
        conditions=conds,
        save_traces=args.save_traces,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
