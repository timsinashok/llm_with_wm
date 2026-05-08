"""Run multi-seed 4×4 TTT sweeps and aggregate metrics."""

import argparse
import json
import os
from collections import defaultdict

from phase1_baseline.experiment import run_phase1_experiment, summarize_results


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _std(values):
    """Sample standard deviation (Bessel-corrected, N-1 divisor)."""
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    var = sum((x - m) ** 2 for x in values) / float(len(values) - 1)
    return var ** 0.5


def aggregate(rows):
    metrics = [
        "task_success_rate", "hallucination_rate",
        "avg_tool_calls_per_task", "tool_calls_per_correct_solution",
        "avg_task_difficulty",
    ]
    by_cond = defaultdict(list)
    for row in rows:
        by_cond[row["condition"]].append(row)

    result = {}
    for cond, crows in by_cond.items():
        n_seeds = len(crows)
        agg = {"n_seeds": n_seeds}
        for m in metrics:
            vals = [r[m] for r in crows if m in r]
            agg[m + "_mean"] = round(_mean(vals), 4)
            agg[m + "_std"] = round(_std(vals), 4)
        # Aggregate strategy distributions
        total_strat = defaultdict(int)
        for r in crows:
            for s, c in r.get("strategy_distribution", {}).items():
                total_strat[s] += c
        agg["strategy_distribution_total"] = dict(total_strat)
        result[cond] = agg
    return result


def main():
    p = argparse.ArgumentParser(description="Multi-seed TTT sweep.")
    p.add_argument(
        "--condition",
        choices=[
            "no_tool", "legal_only", "random_sim_k",
            "one_step_sim", "n_step_sim", "with_evaluator",
            "qwen_no_tool", "qwen_legal_only", "qwen_react",
            "all", "all_with_qwen",
        ],
        default="all_with_qwen",
    )
    p.add_argument("--num-tasks", type=int, default=100)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=1)
    p.add_argument("--num-seeds", type=int, default=10)
    p.add_argument("--qwen-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--qwen-max-steps", type=int, default=8)
    p.add_argument("--task-mode", choices=["tactical_1ply", "planning_3ply"],
                   default="planning_3ply")
    p.add_argument("--max-target-fraction", type=float, default=0.3)
    p.add_argument("--out-dir", type=str, default="artifacts/phase1_sweep_planning")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    per_seed = {}
    flat = []

    for seed in range(args.seed_start, args.seed_start + args.num_seeds):
        result = run_phase1_experiment(
            condition=args.condition,
            num_tasks=args.num_tasks,
            depth=args.depth,
            seed=seed,
            qwen_model=args.qwen_model,
            max_new_tokens=args.max_new_tokens,
            qwen_max_steps=args.qwen_max_steps,
            task_mode=args.task_mode,
            max_target_fraction=args.max_target_fraction,
        )
        summ = summarize_results(result)
        per_seed[str(seed)] = summ
        for cond, m in summ.items():
            row = {"seed": seed, "condition": cond}
            row.update(m)
            flat.append(row)
        print("Completed seed {}".format(seed))

    payload = {
        "config": vars(args),
        "aggregate": aggregate(flat),
        "per_seed": per_seed,
    }
    out_json = os.path.join(args.out_dir, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload["aggregate"], indent=2))
    print("Wrote:", out_json)


if __name__ == "__main__":
    main()
