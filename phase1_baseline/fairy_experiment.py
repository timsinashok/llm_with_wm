"""Fairy Chess experiment orchestration.

Conditions
----------
no_tool              : random blind pick (may hallucinate)
legal_only           : truly random pick from legal moves
one_step_sim         : simulate all moves, pick immediate king-capture else random
n_step_sim           : minimax at given depth
with_evaluator       : minimax + heuristic evaluation (oracle)
qwen_no_tool         : Qwen blind (no tools, no rules)
qwen_rules_no_tool   : Qwen with full rule description but no simulator
qwen_legal_only      : Qwen picks from a displayed legal-move list
qwen_react           : Qwen ReAct loop with standard tool access
qwen_react_deep_eval : Qwen ReAct loop where evaluate_position uses 2-ply minimax
"""

import random
from typing import Dict, List

from .fairy_chess import (
    FairyState, legal_moves, apply_move, winner, is_terminal,
    evaluate_position, random_task_state,
)
from .fairy_world_model import FairyWorldModelAPI, ToolTrace
from .qwen_client import QwenIndexSelector, QwenNoToolSelector, QwenReActPolicy


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------

class Task(object):
    def __init__(self, state, target_moves, mode):
        self.state = state
        self.target_moves = target_moves  # set of oracle-best moves (tuples)
        self.mode = mode


# ---------------------------------------------------------------------------
# Oracle helpers — pure Python, used only for task labeling (no WM tracing)
# ---------------------------------------------------------------------------

def _minimax(state, depth, maximizing):
    w = winner(state)
    if w == "X":
        return 10000.0
    if w == "O":
        return -10000.0
    if depth == 0:
        return evaluate_position(state)
    moves = legal_moves(state)
    if not moves:  # stalemate — treat as draw
        return 0.0
    scores = [_minimax(apply_move(state, m), depth - 1, not maximizing) for m in moves]
    return max(scores) if maximizing else min(scores)


# ---------------------------------------------------------------------------
# Agent search helpers — route ALL calls through the WM so every recursive
# node is counted in the tool-call trace (this is what gives n_step_sim its
# observed ~247 calls per task at depth=2).
# ---------------------------------------------------------------------------

def _minimax_wm(state, depth, maximizing, wm):
    """Minimax that routes through the WM API — all calls appear in the trace."""
    w = winner(state)
    if w == "X":
        return 10000.0
    if w == "O":
        return -10000.0
    if depth == 0:
        return evaluate_position(state)
    moves = wm.get_legal_moves(state)
    if not moves:
        return 0.0
    scores = [
        _minimax_wm(wm.simulate_move(state, m), depth - 1, not maximizing, wm)
        for m in moves
    ]
    return max(scores) if maximizing else min(scores)


def _eval_minimax_wm(state, depth, maximizing, wm):
    """Minimax + heuristic eval, fully WM-routed (used by with_evaluator)."""
    w = winner(state)
    if w == "X":
        return 10000.0
    if w == "O":
        return -10000.0
    if depth == 0:
        return wm.evaluate_position(state)
    moves = wm.get_legal_moves(state)
    if not moves:
        return 0.0
    scores = [
        _eval_minimax_wm(wm.simulate_move(state, m), depth - 1, not maximizing, wm)
        for m in moves
    ]
    return max(scores) if maximizing else min(scores)


def _oracle_best_moves(state, depth=3):
    """Return the set of moves with the highest minimax score at given depth."""
    moves = legal_moves(state)
    if not moves:
        return set()
    scored = [
        (m, _minimax(apply_move(state, m), depth - 1, False))
        for m in moves
    ]
    best_score = max(s for _, s in scored)
    return {m for m, s in scored if s == best_score}


# ---------------------------------------------------------------------------
# Task generation
# ---------------------------------------------------------------------------

def generate_tasks(num_tasks, seed, task_mode="planning_3ply",
                   max_target_fraction=1.0):
    rng = random.Random(seed)
    tasks = []
    attempts = 0
    while len(tasks) < num_tasks and attempts < num_tasks * 30:
        attempts += 1
        state = random_task_state(rng)
        all_moves = legal_moves(state)
        if not all_moves:
            continue

        if task_mode == "tactical_1ply":
            wins = [m for m in all_moves if winner(apply_move(state, m)) == "X"]
            if not wins:
                continue
            target = set(tuple(m) for m in wins)
        else:  # planning_3ply
            # Exclude states with an immediate 1-ply king capture
            immediate_wins = [m for m in all_moves if winner(apply_move(state, m)) == "X"]
            if immediate_wins:
                continue
            target = _oracle_best_moves(state, depth=3)
            if not target:
                continue
            # Difficulty filter
            if len(target) / max(1, len(all_moves)) > max_target_fraction:
                continue

        tasks.append(Task(state, set(tuple(m) for m in target), task_mode))
    return tasks


# ---------------------------------------------------------------------------
# Strategy classifier
# ---------------------------------------------------------------------------

def classify_strategy(trace_calls):
    active = [c for c in trace_calls if c.get("tool") != "submit_final_answer"]
    if not active:
        return "random"
    sims = [c for c in active if c.get("tool") == "simulate_move"]
    evals = [c for c in active if c.get("tool") == "evaluate_position"]
    if not sims and not evals:
        return "random"
    if evals and len(evals) >= len(sims):
        return "mcts_like"
    if len(sims) > 5:
        return "dfs_like"
    if len(sims) > 0:
        return "greedy"
    return "random"


# ---------------------------------------------------------------------------
# Qwen ReAct loop for Fairy Chess
# ---------------------------------------------------------------------------

def _qwen_react_move(state, wm, rng, policy, max_steps):
    history = []
    legal = wm.get_legal_moves(state)
    history.append("get_legal_moves => {} moves".format(len(legal)))
    simulated = 0
    chosen_idx = None

    for _ in range(max_steps):
        action, params = policy.next_action(state, history)

        if action == "get_legal_moves":
            legal = wm.get_legal_moves(state)
            history.append("get_legal_moves => {} moves".format(len(legal)))

        elif action == "simulate_move":
            idx = params.get("index")
            if isinstance(idx, int) and 0 <= idx < len(legal):
                new_state = wm.simulate_move(state, legal[idx])
                simulated += 1
                w = winner(new_state)
                history.append("simulate_move({}) => winner={}".format(idx, w))
                if w == "X":
                    # Found immediate king capture — submit immediately
                    wm.submit_final_answer(legal[idx])
                    return legal[idx]
            else:
                history.append("simulate_move({}) => INVALID INDEX".format(idx))

        elif action == "evaluate_position":
            idx = params.get("index")
            if isinstance(idx, int) and 0 <= idx < len(legal):
                new_state = apply_move(state, legal[idx])
                score = wm.evaluate_position(new_state)
                history.append("evaluate_position({}) => {:.2f}".format(idx, score))
            else:
                history.append("evaluate_position({}) => INVALID INDEX".format(idx))

        elif action == "submit_final_answer":
            idx = params.get("index")
            if isinstance(idx, int) and 0 <= idx < len(legal) and simulated >= 2:
                wm.submit_final_answer(legal[idx])
                chosen_idx = idx
                break
            elif simulated < 2:
                history.append("submit blocked: need at least 2 simulations first")
            else:
                history.append("submit_final_answer({}) => INVALID INDEX".format(idx))
        else:
            history.append("unknown action: {}".format(action))

    if chosen_idx is None:
        # Fallback: best legal move by heuristic
        if legal:
            best = max(legal, key=lambda m: wm.evaluate_position(apply_move(state, m)))
            wm.submit_final_answer(best)
            return best
        return (0, 0, 0, 0)
    return legal[chosen_idx]


# ---------------------------------------------------------------------------
# Move chooser
# ---------------------------------------------------------------------------

def _choose_move(cond, state, wm, rng, depth, qwen_selector, qwen_no_tool,
                 qwen_policy, qwen_max_steps):
    if cond == "no_tool":
        # Completely blind — pick random (from_r, from_c, to_r, to_c) on 8×8
        return (rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 7), rng.randint(0, 7))

    if cond == "qwen_no_tool":
        move = qwen_no_tool.pick_fairy_move(board_lines=["".join(r) for r in state.as_rows()])
        if move is None:
            lm = legal_moves(state)
            return rng.choice(lm) if lm else (0, 0, 0, 0)
        return move

    if cond == "qwen_rules_no_tool":
        move = qwen_no_tool.pick_fairy_move_with_rules(
            board_lines=["".join(r) for r in state.as_rows()]
        )
        if move is None:
            lm = legal_moves(state)
            return rng.choice(lm) if lm else (0, 0, 0, 0)
        return move

    # All remaining conditions use the world model
    moves = wm.get_legal_moves(state)
    if not moves:
        return (0, 0, 0, 0)

    if cond == "legal_only":
        # Truly random from legal moves (fair random baseline)
        return rng.choice(moves)

    if cond == "one_step_sim":
        for mv in moves:
            if winner(wm.simulate_move(state, mv)) == "X":
                return mv
        return rng.choice(moves)

    if cond == "n_step_sim":
        # Routes ALL recursive calls through WM so the full search tree is
        # counted in the trace (~branching_factor^depth calls at depth=2).
        return max(moves, key=lambda m: _minimax_wm(wm.simulate_move(state, m), depth - 1, False, wm))

    if cond == "with_evaluator":
        return max(moves, key=lambda m: _eval_minimax_wm(wm.simulate_move(state, m), depth - 1, False, wm))

    if cond == "random_sim_k":
        # Budget-matched random baseline: randomly pick the same number of moves
        # to probe as qwen_react's max_steps budget, simulate each once, pick
        # the best by heuristic evaluation.  Isolates "smart selection" (Qwen)
        # vs "random selection" at identical call cost.
        k = min(qwen_max_steps, len(moves))
        sampled = rng.sample(moves, k)
        return max(sampled, key=lambda m: wm.evaluate_position(wm.simulate_move(state, m)))

    if cond == "qwen_legal_only":
        indexed = [{"index": i, "move": list(mv)} for i, mv in enumerate(moves)]
        idx = qwen_selector.pick_index(
            board_lines=["".join(r) for r in state.as_rows()],
            indexed_moves=indexed,
        )
        if isinstance(idx, int) and 0 <= idx < len(moves):
            return moves[idx]
        # Fallback: best by heuristic evaluation
        return max(moves, key=lambda m: wm.evaluate_position(apply_move(state, m)))

    if cond in ("qwen_react", "qwen_react_deep_eval"):
        return _qwen_react_move(state, wm, rng, qwen_policy, qwen_max_steps)

    return rng.choice(moves)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_fairy_experiment(condition, num_tasks=50, depth=2, seed=42,
                         qwen_model=None, max_new_tokens=128,
                         qwen_max_steps=8, task_mode="planning_3ply",
                         max_target_fraction=1.0):

    conditions = _resolve_conditions(condition)
    tasks = generate_tasks(num_tasks, seed, task_mode, max_target_fraction)
    results = {c: [] for c in conditions}

    needs_qwen = any(c.startswith("qwen") for c in conditions)
    qwen_selector = None
    qwen_no_tool = None
    qwen_policy = None
    qwen_policy_deep = None
    if needs_qwen and qwen_model:
        qwen_selector = QwenIndexSelector(qwen_model, max_new_tokens)
        qwen_no_tool = QwenNoToolSelector(qwen_model, max_new_tokens)
        qwen_policy = QwenReActPolicy(qwen_model, max_new_tokens, domain="fairy_chess")
        if "qwen_react_deep_eval" in conditions:
            qwen_policy_deep = QwenReActPolicy(qwen_model, max_new_tokens, domain="fairy_chess")

    rng = random.Random(seed + 1000)

    for cond in conditions:
        for task in tasks:
            trace = ToolTrace()
            needs_wm = cond not in ("no_tool", "qwen_no_tool", "qwen_rules_no_tool")
            deep = (cond == "qwen_react_deep_eval")
            wm = FairyWorldModelAPI(trace, deep_eval=deep) if needs_wm else None
            policy = qwen_policy_deep if cond == "qwen_react_deep_eval" else qwen_policy

            move = _choose_move(cond, task.state, wm, rng, depth,
                                qwen_selector, qwen_no_tool, policy, qwen_max_steps)

            all_legal = legal_moves(task.state)
            legal_flag = tuple(move) in {tuple(m) for m in all_legal}
            success = legal_flag and tuple(move) in {tuple(m) for m in task.target_moves}
            reasoning_calls = len(
                [c for c in trace.calls if c.get("tool") != "submit_final_answer"]
            )
            task_difficulty = 1.0 - len(task.target_moves) / max(1, len(all_legal))

            results[cond].append({
                "success": success,
                "hallucinated_move": not legal_flag,
                "tool_calls": reasoning_calls,
                "strategy": classify_strategy(trace.calls),
                "task_difficulty": round(task_difficulty, 4),
                "board": task.state.flatten(),
                "target_moves": [list(m) for m in task.target_moves],
                "chosen_move": list(move) if isinstance(move, tuple) else move,
                "trace": trace.calls,
            })

    return results


def _resolve_conditions(condition):
    if condition == "all":
        return ["no_tool", "legal_only", "one_step_sim", "n_step_sim", "with_evaluator"]
    if condition == "all_with_qwen":
        return [
            "no_tool",
            "legal_only",
            "random_sim_k",       # budget-matched random search (same K as qwen_react)
            "one_step_sim",
            "n_step_sim",
            "with_evaluator",
            "qwen_no_tool",
            "qwen_rules_no_tool",
            "qwen_legal_only",
            "qwen_react",
            "qwen_react_deep_eval",
        ]
    return [condition]


# ---------------------------------------------------------------------------
# Result summarization
# ---------------------------------------------------------------------------

def summarize_results(results):
    summary = {}
    for cond, runs in results.items():
        if not runs:
            continue
        n = len(runs)
        successes = sum(1 for r in runs if r["success"])
        hallucs = sum(1 for r in runs if r["hallucinated_move"])
        calls = [r["tool_calls"] for r in runs]
        correct_calls = [r["tool_calls"] for r in runs if r["success"]]
        difficulties = [r["task_difficulty"] for r in runs if "task_difficulty" in r]
        avg_difficulty = sum(difficulties) / max(1, len(difficulties))
        strategies = {}
        for r in runs:
            s = r.get("strategy", "random")
            strategies[s] = strategies.get(s, 0) + 1
        avg_calls_correct = (
            sum(correct_calls) / len(correct_calls) if correct_calls else 0.0
        )
        summary[cond] = {
            "task_success_rate": round(successes / n, 4),
            "hallucination_rate": round(hallucs / n, 4),
            "avg_tool_calls_per_task": round(sum(calls) / n, 4),
            "tool_calls_per_correct_solution": round(avg_calls_correct, 4),
            "avg_task_difficulty": round(avg_difficulty, 4),
            "strategy_distribution": strategies,
        }
    return summary
