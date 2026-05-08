"""Phase 2 Fairy Chess experiment — multi-step simulation.

Conditions
----------
random          : Random legal move, no tools.
ab_depth3       : Scripted alpha-beta search at depth=3 (strong scripted baseline).
qwen_1step      : Qwen with 1-step probing (Phase 1 QwenReActPolicy, for comparison).
qwen_multistep  : Qwen with N-ply tree exploration via StatefulFairyWorldModel (Phase 2).
random_tree     : Budget-matched random tree exploration (isolates tree-access vs planning).

Task mode: planning_5ply
  Tasks labeled by alpha-beta at depth=5. No immediate wins at root.
  max_target_fraction filters out tasks where too many moves are oracle-best.
"""

import sys
import os
import random
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase1_baseline.fairy_chess import (
    legal_moves,
    apply_move,
    evaluate_position as fairy_eval,
    winner,
    is_terminal,
    random_task_state,
)
from phase1_baseline.world_model import ToolTrace
from phase1_baseline.fairy_world_model import FairyWorldModelAPI
from phase1_baseline.qwen_client import QwenReActPolicy
from phase2.stateful_world_model import StatefulFairyWorldModel
from phase2.qwen_policy_v2 import QwenReActPolicyV2


# ---------------------------------------------------------------------------
# Alpha-beta oracle (for task labeling at depth=5)
# ---------------------------------------------------------------------------

def _alpha_beta(state, depth, alpha, beta, maximizing):
    w = winner(state)
    if w == "X":
        return 10000.0
    if w == "O":
        return -10000.0
    if depth == 0:
        return fairy_eval(state)
    moves = legal_moves(state)
    if not moves:
        return 0.0
    if maximizing:
        v = -float("inf")
        for m in moves:
            v = max(v, _alpha_beta(apply_move(state, m), depth - 1, alpha, beta, False))
            alpha = max(alpha, v)
            if beta <= alpha:
                break
        return v
    else:
        v = float("inf")
        for m in moves:
            v = min(v, _alpha_beta(apply_move(state, m), depth - 1, alpha, beta, True))
            beta = min(beta, v)
            if beta <= alpha:
                break
        return v


def _oracle_best_moves(state, depth=5):
    """Return the list of oracle-best root moves at given depth using alpha-beta."""
    moves = legal_moves(state)
    if not moves:
        return []
    scores = []
    for m in moves:
        ns = apply_move(state, m)
        # After X plays m it is O's turn (minimizing)
        score = _alpha_beta(ns, depth - 1, -float("inf"), float("inf"), False)
        scores.append(score)
    best_score = max(scores)
    return [moves[i] for i, s in enumerate(scores) if s >= best_score - 1e-9]


# ---------------------------------------------------------------------------
# Task generation: planning_5ply
# ---------------------------------------------------------------------------

def generate_tasks(rng, n=50, oracle_depth=5, max_target_fraction=0.3,
                   min_legal=4, max_attempts=3000):
    """Generate planning tasks labeled by alpha-beta.

    Filters
    -------
    - Non-terminal root state.
    - No immediate 1-ply wins (no king capture at depth=1).
    - At least min_legal total legal moves.
    - best_count / total_legal <= max_target_fraction (ensures genuine difficulty).
    """
    tasks = []
    attempts = 0
    while len(tasks) < n and attempts < max_attempts:
        attempts += 1
        state = random_task_state(rng)
        if is_terminal(state):
            continue
        moves = legal_moves(state)
        if len(moves) < min_legal:
            continue
        # Skip positions with an immediate king-capture
        has_immediate = any(winner(apply_move(state, m)) == "X" for m in moves)
        if has_immediate:
            continue
        best = _oracle_best_moves(state, depth=oracle_depth)
        if not best:
            continue
        fraction = len(best) / float(len(moves))
        if fraction > max_target_fraction:
            continue
        tasks.append({
            "state": state,
            "best_moves": best,
            "n_legal": len(moves),
            "n_best": len(best),
            "difficulty": fraction,
        })
    return tasks


# ---------------------------------------------------------------------------
# Scripted conditions
# ---------------------------------------------------------------------------

def _random_move(state, rng):
    moves = legal_moves(state)
    return rng.choice(moves) if moves else None


def _ab_depth3_move(state):
    """Best root move by alpha-beta at depth=3."""
    moves = legal_moves(state)
    if not moves:
        return None
    scores = [
        _alpha_beta(apply_move(state, m), 2, -float("inf"), float("inf"), False)
        for m in moves
    ]
    best = max(scores)
    candidates = [moves[i] for i, s in enumerate(scores) if s >= best - 1e-9]
    return candidates[0]


# ---------------------------------------------------------------------------
# Phase 1 Qwen (1-step probing) — for backward-compatible comparison
# ---------------------------------------------------------------------------

def _run_qwen_1step(state, wm, rng, policy, max_steps=10):
    """Reimplements Phase 1 qwen_react logic inside Phase 2 experiment."""
    history = []
    moves = legal_moves(state)
    if not moves:
        return None

    for _ in range(max_steps):
        action, params = policy.next_action(state, history)

        if action == "get_legal_moves":
            got = wm.get_legal_moves(state)
            moves_str = "; ".join(
                "{}:{}".format(i, list(m)) for i, m in enumerate(got[:20])
            )
            history.append("get_legal_moves() => {} moves: {}".format(len(got), moves_str))

        elif action == "simulate_move":
            idx = params.get("index")
            if idx is None:
                history.append("simulate_move => ERROR: missing index")
                continue
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                history.append("simulate_move => ERROR: bad index")
                continue
            all_moves = legal_moves(state)
            if 0 <= idx < len(all_moves):
                ns = wm.simulate_move(state, all_moves[idx])
                w = winner(ns)
                rows = [
                    "row {}: {}".format(r, " ".join(row))
                    for r, row in enumerate(ns.as_rows())
                ]
                compact = " | ".join(rows)
                history.append(
                    "simulate_move(index={}) => board=[{}], winner={}".format(
                        idx, compact[:200], w
                    )
                )
            else:
                history.append(
                    "simulate_move(index={}) => ERROR: out of range ({}moves)".format(
                        idx, len(all_moves)
                    )
                )

        elif action == "evaluate_position":
            idx = params.get("index", 0)
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                idx = 0
            all_moves = legal_moves(state)
            if 0 <= idx < len(all_moves):
                ns = apply_move(state, all_moves[idx])
                score = wm.evaluate_position(ns)
                history.append(
                    "evaluate_position(index={}) => {:.3f}".format(idx, score)
                )
            else:
                history.append(
                    "evaluate_position(index={}) => ERROR: out of range".format(idx)
                )

        elif action == "submit_final_answer":
            idx = params.get("index")
            if idx is None:
                history.append("submit_final_answer => ERROR: missing index")
                continue
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                history.append("submit_final_answer => ERROR: bad index")
                continue
            all_moves = legal_moves(state)
            if 0 <= idx < len(all_moves):
                wm.submit_final_answer(all_moves[idx])
                return all_moves[idx]
            else:
                history.append(
                    "submit_final_answer(index={}) => ERROR: out of range".format(idx)
                )

        else:
            history.append("UNKNOWN action: {}".format(action))

    # Fallback: random legal move
    all_moves = legal_moves(state)
    return rng.choice(all_moves) if all_moves else None


# ---------------------------------------------------------------------------
# Phase 2 Qwen (multi-step tree exploration)
# ---------------------------------------------------------------------------

def _fallback_best_from_wm(wm, rng):
    """Fallback when Qwen exhausts steps: pick root move with best-scored leaf."""
    root_moves = legal_moves(wm.root_state())
    if not root_moves:
        return None

    # Find best-scoring explored state, trace back to its root-child move
    best_score = None
    best_root_idx = None
    for sid in range(1, wm._next_id):
        root_child_idx = wm._root_child_of(sid)
        if root_child_idx is None:
            continue
        state = wm.get_state(sid)
        if state is None:
            continue
        score = fairy_eval(state)
        if best_score is None or score > best_score:
            best_score = score
            best_root_idx = root_child_idx

    if best_root_idx is not None and 0 <= best_root_idx < len(root_moves):
        return root_moves[best_root_idx]
    return rng.choice(root_moves)


def _run_qwen_multistep(state, wm, rng, policy, max_steps=25):
    """Phase 2 multi-step loop: Qwen chains simulate_move to do N-ply planning."""
    history = []

    for _ in range(max_steps):
        action, params = policy.next_action(wm, history)

        if action == "get_legal_moves":
            state_id = params.get("state_id", 0)
            moves = wm.get_legal_moves(state_id)
            if moves:
                moves_str = "; ".join(
                    "{}:{}".format(i, list(m)) for i, m in enumerate(moves[:20])
                )
                history.append(
                    "get_legal_moves(state_id={}) => {} moves: {}".format(
                        state_id, len(moves), moves_str
                    )
                )
            else:
                history.append(
                    "get_legal_moves(state_id={}) => ERROR or empty".format(state_id)
                )

        elif action == "simulate_move":
            state_id = params.get("state_id", 0)
            idx = params.get("index")
            if idx is None:
                history.append("simulate_move => ERROR: missing index")
                continue
            new_id, board_str, w = wm.simulate_move(state_id, idx)
            if new_id is None:
                history.append(
                    "simulate_move(state_id={}, index={}) => ERROR".format(
                        state_id, idx
                    )
                )
            elif w is not None:
                history.append(
                    "simulate_move(state_id={}, index={}) => state_id={}, WINNER={}".format(
                        state_id, idx, new_id, w
                    )
                )
            else:
                board_compact = " | ".join(board_str.split("\n"))
                history.append(
                    "simulate_move(state_id={}, index={}) => state_id={}, board={}".format(
                        state_id, idx, new_id, board_compact[:300]
                    )
                )

        elif action == "evaluate_position":
            state_id = params.get("state_id", 0)
            score = wm.evaluate_position(state_id)
            history.append(
                "evaluate_position(state_id={}) => {:.3f}".format(state_id, score)
            )

        elif action == "submit_final_answer":
            idx = params.get("index")
            if idx is None:
                history.append("submit_final_answer => ERROR: missing index")
                continue
            move = wm.submit_final_answer(idx)
            if move is not None:
                return move
            history.append(
                "submit_final_answer(index={}) => ERROR: invalid root index".format(idx)
            )

        else:
            history.append("UNKNOWN action: {}".format(action))

    # Max steps exhausted — use best-evaluated fallback
    return _fallback_best_from_wm(wm, rng)


# ---------------------------------------------------------------------------
# Random tree baseline (budget-matched to qwen_multistep)
# ---------------------------------------------------------------------------

def _run_random_tree(state, wm, rng, budget=25):
    """Randomly explores the simulation tree, then returns the best root move.

    Provides the 'tree access but no LLM reasoning' control condition.
    Budget = max number of states to register (matches qwen_multistep's budget).
    """
    root_moves = legal_moves(state)
    if not root_moves:
        return None

    frontier = [0]  # state_ids available to expand from
    root_child_scores = {}  # root_move_idx -> list[float] of leaf scores

    while wm.states_explored() < budget and frontier:
        sid = rng.choice(frontier)
        moves = wm.get_legal_moves(sid)
        if not moves:
            frontier = [s for s in frontier if s != sid]
            continue
        idx = rng.randint(0, len(moves) - 1)
        new_id, _, w = wm.simulate_move(sid, idx)
        if new_id is None:
            continue
        frontier.append(new_id)

        # Score this leaf and credit its root ancestor
        leaf_state = wm.get_state(new_id)
        if leaf_state is None:
            continue
        score = fairy_eval(leaf_state)
        root_child_idx = wm._root_child_of(new_id)
        if root_child_idx is not None:
            if root_child_idx not in root_child_scores:
                root_child_scores[root_child_idx] = []
            root_child_scores[root_child_idx].append(score)

    if not root_child_scores:
        return rng.choice(root_moves)

    # Pick root move with the highest average leaf score
    best_idx = max(
        root_child_scores,
        key=lambda k: sum(root_child_scores[k]) / len(root_child_scores[k]),
    )
    return root_moves[best_idx]


# ---------------------------------------------------------------------------
# Strategy classification
# ---------------------------------------------------------------------------

def _classify_strategy(trace_calls):
    """Infer Qwen's exploration strategy from its trace.

    Categories
    ----------
    immediate_win    : Qwen found and submitted a winning simulation.
    dfs_like         : Chains at depth >= 3 from same subtree.
    bfs_like         : Explored >= 3 distinct root children at depth 1.
    greedy           : Used evaluate_position to compare options.
    minimal_random   : 0 or 1 simulations (barely explored).
    """
    non_submit = [c for c in trace_calls if c.get("tool") != "submit_final_answer"]
    sim_calls = [c for c in non_submit if c.get("tool") == "simulate_move"]

    if not sim_calls:
        return "minimal_random"

    # Immediate win: submitted right after finding a winning state
    for c in sim_calls:
        if c.get("winner") == "X":
            return "immediate_win"

    max_depth = max((c.get("depth", 0) for c in sim_calls), default=0)
    if max_depth >= 3:
        return "dfs_like"

    root_children = {
        c.get("move_index")
        for c in sim_calls
        if c.get("from_state_id") == 0
    }
    if len(root_children) >= 3:
        return "bfs_like"

    eval_calls = [c for c in non_submit if c.get("tool") == "evaluate_position"]
    if eval_calls:
        return "greedy"

    return "minimal_random"


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _std(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / float(n)
    return (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

CONDITIONS = ["random", "ab_depth3", "qwen_1step", "qwen_multistep", "random_tree"]


def run_phase2_experiment(
    seed=42,
    n_tasks=50,
    oracle_depth=5,
    max_target_fraction=0.3,
    qwen_model=None,
    qwen_max_steps_1step=10,
    qwen_max_steps_multistep=25,
    random_tree_budget=25,
    conditions=None,
    save_traces=False,
):
    """Run Phase 2 Fairy Chess experiment for a single seed.

    Returns a dict with per-condition metrics and per-seed metadata.
    """
    if conditions is None:
        conditions = CONDITIONS

    rng = random.Random(seed)

    print("[seed={}] generating tasks (oracle_depth={}, n_tasks={}) ...".format(
        seed, oracle_depth, n_tasks), flush=True)
    tasks = generate_tasks(
        rng, n=n_tasks, oracle_depth=oracle_depth,
        max_target_fraction=max_target_fraction,
    )
    if not tasks:
        return {"error": "no_tasks_generated", "seed": seed}
    print("[seed={}] generated {} tasks.".format(seed, len(tasks)), flush=True)

    # Lazy-load Qwen policies
    needs_1step = "qwen_1step" in conditions
    needs_multistep = "qwen_multistep" in conditions
    qwen_policy_1step = None
    qwen_policy_v2 = None

    if (needs_1step or needs_multistep) and qwen_model:
        if needs_1step:
            qwen_policy_1step = QwenReActPolicy(
                qwen_model, max_new_tokens=128, domain="fairy_chess"
            )
        if needs_multistep:
            qwen_policy_v2 = QwenReActPolicyV2(qwen_model, max_new_tokens=200)

    per_cond = {
        c: {
            "correct": 0, "total": 0,
            "tool_calls": [], "max_depth": [], "states_explored": [],
            "strategy": [], "traces": [],
        }
        for c in conditions
    }

    for task_i, task in enumerate(tasks):
        state = task["state"]
        best_moves = set(tuple(m) for m in task["best_moves"])

        for cond in conditions:
            trace = ToolTrace()
            chosen = None
            max_depth = 0
            states_exp = 0

            if cond == "random":
                chosen = _random_move(state, rng)

            elif cond == "ab_depth3":
                chosen = _ab_depth3_move(state)

            elif cond == "qwen_1step":
                if qwen_policy_1step:
                    wm = FairyWorldModelAPI(trace)
                    chosen = _run_qwen_1step(
                        state, wm, rng, qwen_policy_1step, qwen_max_steps_1step
                    )
                else:
                    moves = legal_moves(state)
                    chosen = rng.choice(moves) if moves else None

            elif cond == "qwen_multistep":
                if qwen_policy_v2:
                    wm = StatefulFairyWorldModel(
                        state, trace, max_states=qwen_max_steps_multistep * 3
                    )
                    chosen = _run_qwen_multistep(
                        state, wm, rng, qwen_policy_v2, qwen_max_steps_multistep
                    )
                    max_depth = wm.max_depth_reached()
                    states_exp = wm.states_explored()
                else:
                    moves = legal_moves(state)
                    chosen = rng.choice(moves) if moves else None

            elif cond == "random_tree":
                wm = StatefulFairyWorldModel(
                    state, trace, max_states=random_tree_budget * 3
                )
                chosen = _run_random_tree(state, wm, rng, budget=random_tree_budget)
                max_depth = wm.max_depth_reached()
                states_exp = wm.states_explored()

            correct = chosen is not None and tuple(chosen) in best_moves
            tc = len([c for c in trace.calls if c.get("tool") != "submit_final_answer"])
            strategy = _classify_strategy(trace.calls)

            per_cond[cond]["correct"] += int(correct)
            per_cond[cond]["total"] += 1
            per_cond[cond]["tool_calls"].append(tc)
            per_cond[cond]["max_depth"].append(max_depth)
            per_cond[cond]["states_explored"].append(states_exp)
            per_cond[cond]["strategy"].append(strategy)

            if save_traces:
                per_cond[cond]["traces"].append({
                    "task_idx": task_i,
                    "correct": correct,
                    "chosen": list(chosen) if chosen else None,
                    "best_moves": [list(m) for m in task["best_moves"]],
                    "calls": trace.calls,
                })

    # Aggregate results
    results = {
        "seed": seed,
        "n_tasks": len(tasks),
        "task_difficulty": {
            "avg_difficulty": sum(t["difficulty"] for t in tasks) / len(tasks),
            "avg_n_legal": sum(t["n_legal"] for t in tasks) / len(tasks),
            "avg_n_best": sum(t["n_best"] for t in tasks) / len(tasks),
        },
        "conditions": {},
    }

    for cond in conditions:
        d = per_cond[cond]
        n = d["total"]
        if n == 0:
            results["conditions"][cond] = {"error": "no_tasks"}
            continue

        tc_vals = d["tool_calls"]
        md_vals = d["max_depth"]
        se_vals = d["states_explored"]
        strat_counts = {}
        for s in d["strategy"]:
            strat_counts[s] = strat_counts.get(s, 0) + 1

        entry = {
            "success_rate": d["correct"] / float(n),
            "n_tasks": n,
            "avg_tool_calls": sum(tc_vals) / float(n) if tc_vals else 0.0,
            "avg_max_depth": sum(md_vals) / float(n) if md_vals else 0.0,
            "avg_states_explored": sum(se_vals) / float(n) if se_vals else 0.0,
            "strategy_distribution": strat_counts,
        }
        if save_traces:
            entry["traces"] = d["traces"]
        results["conditions"][cond] = entry

    return results
