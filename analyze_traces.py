"""Qualitative inspection of qwen_react and related traces.

Usage:
    python analyze_traces.py --traces artifacts/fairy_sweep_planning/traces.json

Prints:
  1. Per-condition success / hallucination summary.
  2. qwen_react first-action distribution.
  3. Case A: qwen_react SUCCESS, qwen_no_tool FAILED  (tools helped).
  4. Case B: qwen_rules_no_tool SUCCESS, qwen_no_tool FAILED  (rules helped).
  5. Case C: ALL qwen conditions FAILED  (genuinely hard positions).
"""

import argparse
import json
import os
import sys
from collections import defaultdict, Counter


COLS = 8


def render_board(flat):
    if not flat or len(flat) != 64:
        return "  <no board data>"
    rows = []
    for r in range(8):
        cells = flat[r * 8: r * 8 + 8]
        rows.append("  {:d} | {}".format(r, " ".join(cells)))
    header = "      " + " ".join(str(c) for c in range(8))
    divider = "    " + "-" * 17
    return "\n".join([header, divider] + rows)


def move_str(m):
    if m is None:
        return "None"
    if isinstance(m, (list, tuple)) and len(m) == 4:
        return "({},{}) -> ({},{})".format(*m)
    return str(m)


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def per_condition_summary(data):
    print("\n" + "=" * 70)
    print("  PER-CONDITION SUMMARY")
    print("=" * 70)
    for cond, runs in sorted(data.items()):
        n = len(runs)
        if n == 0:
            continue
        successes = [r for r in runs if r.get("success")]
        hallucs = [r for r in runs if r.get("hallucinated_move")]
        calls_s = [r["tool_calls"] for r in successes if "tool_calls" in r]
        calls_f = [r["tool_calls"] for r in runs
                   if not r.get("success") and "tool_calls" in r]
        strategies = Counter(r.get("strategy", "unknown") for r in runs)

        print("\n  Condition : {}".format(cond))
        print("  Tasks     : {}".format(n))
        print("  Success   : {}/{} ({:.1f}%)".format(
            len(successes), n, 100 * len(successes) / n))
        print("  Hallucin. : {}/{} ({:.1f}%)".format(
            len(hallucs), n, 100 * len(hallucs) / n))
        if calls_s:
            print("  Avg calls (success) : {:.2f}".format(sum(calls_s) / len(calls_s)))
        if calls_f:
            print("  Avg calls (failure) : {:.2f}".format(sum(calls_f) / len(calls_f)))
        print("  Strategies: " + ", ".join(
            "{}:{:.0f}%".format(s, 100 * c / n) for s, c in strategies.most_common(5)))


# ---------------------------------------------------------------------------
# Tool-call transcript printer
# ---------------------------------------------------------------------------

def print_trace(trace_calls, indent=4):
    pad = " " * indent
    if not trace_calls:
        print(pad + "(no tool calls recorded)")
        return
    for i, call in enumerate(trace_calls):
        tool = call.get("tool", "?")
        args = {k: v for k, v in call.items() if k != "tool"}
        result_raw = args.pop("result", None)
        arg_str = ", ".join("{}={}".format(k, v) for k, v in args.items())
        print("{}{:2d}. {}({})".format(pad, i + 1, tool, arg_str))
        if result_raw is not None:
            rs = str(result_raw)
            if len(rs) > 120:
                rs = rs[:117] + "..."
            print("{}    => {}".format(pad, rs))


# ---------------------------------------------------------------------------
# Case printers
# ---------------------------------------------------------------------------

def _by_seed(runs):
    out = defaultdict(list)
    for r in runs:
        out[r.get("seed", 0)].append(r)
    return out


def _pair_by_task(cond_a, cond_b, data, match_fn):
    a_by_seed = _by_seed(data.get(cond_a, []))
    b_by_seed = _by_seed(data.get(cond_b, []))
    pairs = []
    for seed in sorted(set(a_by_seed) & set(b_by_seed)):
        for ra, rb in zip(a_by_seed[seed], b_by_seed[seed]):
            if match_fn(ra, rb):
                pairs.append((ra, rb))
    return pairs


def print_example_pair(header, ra, label_a, rb, label_b, idx):
    print("\n  --- Example {:d}: {} ---".format(idx + 1, header))
    board = ra.get("board") or rb.get("board")
    if board:
        print(render_board(board))
    target = ra.get("target_moves") or rb.get("target_moves")
    if target:
        print("  Oracle target(s): " + ", ".join(move_str(m) for m in target[:5]))
    print()
    print("  [{}]  chosen={} success={} hallucination={}".format(
        label_a, move_str(ra.get("chosen_move")),
        ra.get("success"), ra.get("hallucinated_move")))
    trace_a = ra.get("trace", [])
    if trace_a:
        print("  Tool calls ({:d}):".format(len(trace_a)))
        print_trace(trace_a, indent=4)
    print()
    print("  [{}]  chosen={} success={}".format(
        label_b, move_str(rb.get("chosen_move")), rb.get("success")))


def print_interesting_cases(data, n_examples):
    avail = set(data.keys())

    # Case A: qwen_react won, qwen_no_tool failed
    if "qwen_react" in avail and "qwen_no_tool" in avail:
        pairs = _pair_by_task(
            "qwen_react", "qwen_no_tool", data,
            lambda a, b: a.get("success") and not b.get("success"),
        )
        print("\n" + "=" * 70)
        print("  CASE A: qwen_react SUCCESS / qwen_no_tool FAILED  "
              "({:d} cases, showing {:d})".format(len(pairs), min(len(pairs), n_examples)))
        print("  (Tasks where tool use concretely helped)")
        print("=" * 70)
        for i, (ra, rb) in enumerate(pairs[:n_examples]):
            print_example_pair("tool-use win", ra, "qwen_react", rb, "qwen_no_tool", i)

    # Case B: qwen_rules_no_tool won, qwen_no_tool failed
    if "qwen_rules_no_tool" in avail and "qwen_no_tool" in avail:
        pairs = _pair_by_task(
            "qwen_rules_no_tool", "qwen_no_tool", data,
            lambda a, b: a.get("success") and not b.get("success"),
        )
        print("\n" + "=" * 70)
        print("  CASE B: qwen_rules_no_tool SUCCESS / qwen_no_tool FAILED  "
              "({:d} cases, showing {:d})".format(len(pairs), min(len(pairs), n_examples)))
        print("  (Tasks where rule knowledge alone helped)")
        print("=" * 70)
        for i, (ra, rb) in enumerate(pairs[:n_examples]):
            print_example_pair("rules win", ra, "qwen_rules_no_tool", rb, "qwen_no_tool", i)

    # Case C: all qwen conditions failed
    qwen_conds = [c for c in ["qwen_react", "qwen_rules_no_tool", "qwen_no_tool"] if c in avail]
    if len(qwen_conds) >= 2:
        grouped = {c: _by_seed(data.get(c, [])) for c in qwen_conds}
        primary = qwen_conds[0]
        hard_fails = []
        for seed, runs in grouped[primary].items():
            for idx, run in enumerate(runs):
                if run.get("success"):
                    continue
                others_fail = all(
                    idx < len(grouped[c].get(seed, [])) and
                    not grouped[c].get(seed, [])[idx].get("success")
                    for c in qwen_conds[1:]
                )
                if others_fail:
                    hard_fails.append(run)
        print("\n" + "=" * 70)
        print("  CASE C: ALL qwen conditions FAILED  "
              "({:d} cases, showing {:d})".format(
                  len(hard_fails), min(len(hard_fails), n_examples)))
        print("  (Genuinely hard positions)")
        print("=" * 70)
        for i, run in enumerate(hard_fails[:n_examples]):
            print("\n  --- Example {:d}: hard failure ---".format(i + 1))
            if run.get("board"):
                print(render_board(run["board"]))
            if run.get("target_moves"):
                print("  Oracle target(s): " + ", ".join(
                    move_str(m) for m in run["target_moves"][:5]))
            print("  Chosen={} hallucination={}".format(
                move_str(run.get("chosen_move")), run.get("hallucinated_move")))
            if run.get("trace"):
                print("  Tool calls ({:d}):".format(len(run["trace"])))
                print_trace(run["trace"], indent=4)


# ---------------------------------------------------------------------------
# First-action distribution
# ---------------------------------------------------------------------------

def first_action_dist(data):
    cond = "qwen_react"
    if cond not in data:
        return
    counter = Counter()
    for run in data[cond]:
        trace = run.get("trace", [])
        active = [c for c in trace if c.get("tool") != "submit_final_answer"]
        counter[active[0].get("tool", "?") if active else "(no calls)"] += 1
    total = sum(counter.values())
    print("\n" + "=" * 70)
    print("  qwen_react FIRST ACTION DISTRIBUTION (n={:d})".format(total))
    print("=" * 70)
    for tool, cnt in counter.most_common():
        print("  {:35s}: {:4d}  ({:.1f}%)".format(tool, cnt, 100 * cnt / total))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--traces",
        default="artifacts/fairy_sweep_planning/traces.json",
    )
    parser.add_argument("--n-examples", type=int, default=3)
    args = parser.parse_args()

    if not os.path.exists(args.traces):
        print("ERROR: {} not found.".format(args.traces))
        print("Run the fairy sweep with --save-traces to generate it.")
        sys.exit(1)

    with open(args.traces, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Loaded {} condition(s) from {}".format(len(data), args.traces))
    for cond, runs in sorted(data.items()):
        print("  {}: {:d} task records".format(cond, len(runs)))

    per_condition_summary(data)
    first_action_dist(data)
    print_interesting_cases(data, args.n_examples)
    print("\n[Done]")


if __name__ == "__main__":
    main()
