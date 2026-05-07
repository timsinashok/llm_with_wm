"""CLI entry point for single-seed Fairy Chess experiments."""

import argparse
import json

from phase1_baseline.fairy_experiment import run_fairy_experiment, summarize_results


def main():
    p = argparse.ArgumentParser(description="Run one Fairy Chess experiment seed.")
    p.add_argument(
        "--condition",
        choices=[
            "no_tool", "legal_only", "one_step_sim", "n_step_sim", "with_evaluator",
            "qwen_no_tool", "qwen_rules_no_tool", "qwen_legal_only",
            "qwen_react", "qwen_react_deep_eval",
            "all", "all_with_qwen",
        ],
        default="all_with_qwen",
    )
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--qwen-max-steps", type=int, default=8)
    p.add_argument("--task-mode", choices=["tactical_1ply", "planning_3ply"],
                   default="planning_3ply")
    p.add_argument("--max-target-fraction", type=float, default=0.3)
    args = p.parse_args()

    result = run_fairy_experiment(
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
