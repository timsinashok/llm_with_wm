#!/usr/bin/env python3
"""CLI: multi-seed Phase 2 Fairy Chess sweep with aggregated reporting."""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from phase2.fairy_experiment_v2 import run_phase2_experiment, CONDITIONS


def _std(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / float(n)
    return (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 Fairy Chess multi-seed sweep"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(range(10)),
        help="List of seeds to run",
    )
    parser.add_argument("--n-tasks", type=int, default=100)
    parser.add_argument("--oracle-depth", type=int, default=5)
    parser.add_argument("--max-target-fraction", type=float, default=0.3)
    parser.add_argument(
        "--conditions", choices=CONDITIONS, nargs="+", default=None,
        help="Subset of conditions to run (default: all)",
    )
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--qwen-max-steps-1step", type=int, default=10)
    parser.add_argument("--qwen-max-steps-multistep", type=int, default=25)
    parser.add_argument("--random-tree-budget", type=int, default=25)
    parser.add_argument("--save-traces", action="store_true")
    args = parser.parse_args()

    conds = args.conditions or CONDITIONS

    print("=== Phase 2 Sweep: {} seeds x {} tasks, conditions: {} ===".format(
        len(args.seeds), args.n_tasks, conds), flush=True)

    all_results = []
    for seed in args.seeds:
        print("\n[sweep] ===== SEED {} =====".format(seed), flush=True)
        r = run_phase2_experiment(
            seed=seed,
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
        all_results.append(r)

        # Per-seed summary line
        if "conditions" in r:
            for c, m in r["conditions"].items():
                if isinstance(m, dict) and "success_rate" in m:
                    print(
                        "  [seed={}] {}: success={:.3f}, "
                        "avg_depth={:.1f}, states={:.1f}, calls={:.1f}".format(
                            seed, c,
                            m["success_rate"],
                            m.get("avg_max_depth", 0),
                            m.get("avg_states_explored", 0),
                            m.get("avg_tool_calls", 0),
                        ),
                        flush=True,
                    )

    # -----------------------------------------------------------------------
    # Aggregate across all seeds
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PHASE 2 SWEEP RESULTS ({} seeds x {} tasks, oracle_depth={})".format(
        len(args.seeds), args.n_tasks, args.oracle_depth))
    print("=" * 70)

    for cond in conds:
        success_rates = []
        depth_vals = []
        states_vals = []
        tc_vals = []
        strat_agg = {}

        for r in all_results:
            if "conditions" not in r:
                continue
            m = r["conditions"].get(cond)
            if not isinstance(m, dict) or "success_rate" not in m:
                continue
            success_rates.append(m["success_rate"])
            depth_vals.append(m.get("avg_max_depth", 0))
            states_vals.append(m.get("avg_states_explored", 0))
            tc_vals.append(m.get("avg_tool_calls", 0))
            for s, cnt in m.get("strategy_distribution", {}).items():
                strat_agg[s] = strat_agg.get(s, 0) + cnt

        if not success_rates:
            print("{}: no data".format(cond))
            continue

        mean_sr = sum(success_rates) / len(success_rates)
        std_sr = _std(success_rates)
        mean_depth = sum(depth_vals) / len(depth_vals) if depth_vals else 0.0
        mean_states = sum(states_vals) / len(states_vals) if states_vals else 0.0
        mean_tc = sum(tc_vals) / len(tc_vals) if tc_vals else 0.0

        print(
            "{}: success={:.3f}+-{:.3f}  "
            "avg_depth={:.2f}  avg_states={:.1f}  avg_calls={:.1f}".format(
                cond, mean_sr, std_sr, mean_depth, mean_states, mean_tc
            )
        )
        if strat_agg:
            total = float(sum(strat_agg.values()))
            strat_str = ", ".join(
                "{}:{:.0%}".format(s, c / total)
                for s, c in sorted(strat_agg.items(), key=lambda x: -x[1])
            )
            print("  strategies: {}".format(strat_str))

    # -----------------------------------------------------------------------
    # Task difficulty summary
    # -----------------------------------------------------------------------
    diff_vals = [
        r["task_difficulty"]["avg_difficulty"]
        for r in all_results
        if "task_difficulty" in r
    ]
    legal_vals = [
        r["task_difficulty"]["avg_n_legal"]
        for r in all_results
        if "task_difficulty" in r
    ]
    if diff_vals:
        print("\nTask difficulty: avg_fraction={:.3f}  avg_legal_moves={:.1f}".format(
            sum(diff_vals) / len(diff_vals),
            sum(legal_vals) / len(legal_vals),
        ))

    # -----------------------------------------------------------------------
    # Save full results to artifacts/
    # -----------------------------------------------------------------------
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "phase2_sweep_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nFull results saved to: {}".format(out_path))


if __name__ == "__main__":
    main()
