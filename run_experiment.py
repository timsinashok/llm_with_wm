"""CLI entry point for single-seed 4×4 Tic-Tac-Toe experiments."""

import argparse
import json
import sys

from phase1_baseline.experiment import run_phase1_experiment, summarize_results


def main():
    p = argparse.ArgumentParser(description="Run one TTT experiment seed.")
    p.add_argument(
        "--condition",
        choices=[
            "no_tool", "legal_only", "one_step_sim", "n_step_sim", "with_evaluator",
            "qwen_no_tool", "qwen_legal_only", "qwen_react",
            "all", "all_with_qwen",
        ],
        default="all_with_qwen",
    )
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--qwen-max-steps", type=int, default=8)
    p.add_argument("--task-mode", choices=["tactical_1ply", "planning_3ply"],
                   default="planning_3ply")
    p.add_argument("--max-target-fraction", type=float, default=0.3)
    args = p.parse_args()

    result = run_phase1_experiment(
        condition=args.condition,
        num_tasks=args.num_tasks,
        depth=args.depth,
        seed=args.seed,
        qwen_model=args.qwen_model,
        max_new_tokens=args.max_new_tokens,
        qwen_max_steps=args.qwen_max_steps,
        task_mode=args.task_mode,
        max_target_fraction=args.max_target_fraction,
    )
    summary = summarize_results(result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
