"""Phase 1 Tic-Tac-Toe experiment orchestration.

Conditions
----------
no_tool          : random blind pick (may hallucinate)
legal_only       : random pick from legal moves
one_step_sim     : simulate each move 1-ply, pick immediate win else random
n_step_sim       : minimax search at given depth
with_evaluator   : minimax + heuristic evaluation (oracle)
qwen_no_tool     : Qwen blind (no tools, no rules)
qwen_legal_only  : Qwen picks from a displayed legal-move list
qwen_react       : Qwen ReAct loop with full tool access
"""

import random
from typing import Dict, List

from .game import (
    BoardState, empty_state, legal_moves, apply_move, winner, is_terminal,
)
from .world_model import ToolTrace, WorldModelAPI, _heuristic_score
from .qwen_client import QwenMoveSelector, QwenNoToolSelector, QwenReActPolicy


# ---------------------------------------------------------------------------
# Task definition
# ---------------------------------------------------------------------------

class Task(object):
    def __init__(self, state, target_moves, mode):
        self.state = state
        self.target_moves = target_moves  # set of oracle-best moves
        self.mode = mode


# ---------------------------------------------------------------------------
# Oracle helpers for planning_3ply labeling
# ---------------------------------------------------------------------------

def _oracle_minimax(state, depth, maximizing):
    if is_terminal(state) or depth == 0:
        return _heuristic_score(state)
    moves = legal_moves(state)
    if not moves:
        return _heuristic_score(state)
    scores = [_oracle_minimax(apply_move(state, m), depth - 1, not maximizing) for m in moves]
    return max(scores) if maximizing else min(scores)


def _oracle_best_moves(state, depth=3):
    """Return the set of moves that achieve the maximum minimax score."""
    moves = legal_moves(state)
    if not moves:
        return set()
    scored = [
        (m, _oracle_minimax(apply_move(state, m), depth - 1, False))
        for m in moves
    ]
    best_score = max(s for _, s in scored)
    return {m for m, s in scored if s == best_score}


# ---------------------------------------------------------------------------
# Task generation
# ---------------------------------------------------------------------------

def _random_nonterminal_state(rng, max_moves=6):
    """Generate a non-terminal 4×4 TTT state by playing random moves."""
    state = empty_state()
    n = rng.randint(0, max_moves)
    for _ in range(n):
        moves = legal_moves(state)
        if not moves or is_terminal(state):
            break
        state = apply_move(state, rng.choice(moves))
    if is_terminal(state):
        return empty_state()
    return state


def generate_tasks(num_tasks, seed, task_mode="planning_3ply",
                   max_target_fraction=1.0):
    rng = random.Random(seed)
    tasks = []
    attempts = 0
    while len(tasks) < num_tasks and attempts < num_tasks * 20:
        attempts += 1
        state = _random_nonterminal_state(rng)
        all_moves = legal_moves(state)
        if not all_moves:
            continue

        if task_mode == "tactical_1ply":
            # Winning moves = immediate wins
            wins = [m for m in all_moves if winner(apply_move(state, m)) == "X"]
            if not wins:
                continue
            target = set(wins)
        else:  # planning_3ply
            # Filter out states with an immediate 1-ply win (force deeper search)
            immediate_wins = [m for m in all_moves if winner(apply_move(state, m)) == "X"]
            if immediate_wins:
                continue
            target = _oracle_best_moves(state, depth=3)
            if not target:
                continue
            # Difficulty filter: skip if too many moves are oracle-best
            if len(target) / max(1, len(all_moves)) > max_target_fraction:
                continue

        tasks.append(Task(state, target, task_mode))
    return tasks


# ---------------------------------------------------------------------------
# Agent search helpers — WM-routed so every node appears in the trace
# ---------------------------------------------------------------------------

def _minimax_wm(state, depth, maximizing, wm):
    if is_terminal(state) or depth == 0:
        return _heuristic_score(state)
    moves = wm.get_legal_moves(state)
    if not moves:
        return _heuristic_score(state)
    scores = [_minimax_wm(wm.simulate_move(state, m), depth - 1, not maximizing, wm) for m in moves]
    return max(scores) if maximizing else min(scores)


def _eval_minimax_wm(state, depth, maximizing, wm):
    if is_terminal(state) or depth == 0:
        return _heuristic_score(state)
    moves = wm.get_legal_moves(state)
    if not moves:
        return _heuristic_score(state)
    scores = [_eval_minimax_wm(wm.simulate_move(state, m), depth - 1, not maximizing, wm) for m in moves]
    return max(scores) if maximizing else min(scores)


# ---------------------------------------------------------------------------
# Qwen ReAct loop for TTT
# ---------------------------------------------------------------------------

def _qwen_react_move(state, wm, rng, policy, max_steps):
    history = []
    legal = wm.get_legal_moves(state)
    history.append("get_legal_moves => {}".format(legal))
    simulated = 0
    chosen = None

    for _ in range(max_steps):
        action, params = policy.next_action(state, history)

        if action == "get_legal_moves":
            legal = wm.get_legal_moves(state)
            history.append("get_legal_moves => {}".format(legal))

        elif action == "simulate_move":
            move = params.get("move")
            if isinstance(move, int) and move in legal:
                new_state = wm.simulate_move(state, move)
                simulated += 1
                result_snippet = new_state.cells[:]
                history.append("simulate_move({}) => {}".format(move, result_snippet))
            else:
                history.append("simulate_move({}) => INVALID".format(move))

        elif action == "evaluate_position":
            move = params.get("move")
            if isinstance(move, int) and move in legal:
                new_state = apply_move(state, move)
                score = wm.evaluate_position(new_state)
                history.append("evaluate_position({}) => {}".format(move, score))
            else:
                history.append("evaluate_position({}) => INVALID".format(move))

        elif action == "submit_final_answer":
            move = params.get("move")
            if isinstance(move, int) and move in legal and simulated >= 2:
                wm.submit_final_answer(move)
                chosen = move
                break
            elif simulated < 2:
                history.append("submit blocked: need at least 2 simulations first")
            else:
                history.append("submit_final_answer({}) => INVALID".format(move))
        else:
            history.append("unknown action: {}".format(action))

    if chosen is None:
        # Fallback: pick best legal move by heuristic evaluation
        chosen = max(legal, key=lambda m: _heuristic_score(apply_move(state, m)))
        wm.submit_final_answer(chosen)
    return chosen


# ---------------------------------------------------------------------------
# Strategy classifier
# ---------------------------------------------------------------------------

def classify_strategy(trace_calls):
    """Classify the search strategy from the tool-call trace."""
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
# Main experiment runner
# ---------------------------------------------------------------------------

def run_phase1_experiment(condition, num_tasks=50, depth=3, seed=42,
                          qwen_model=None, max_new_tokens=128,
                          qwen_max_steps=8, task_mode="planning_3ply",
                          max_target_fraction=1.0):

    conditions = _resolve_conditions(condition)
    tasks = generate_tasks(num_tasks, seed, task_mode, max_target_fraction)
    results = {c: [] for c in conditions}

    # Lazy-init Qwen clients only if needed
    qwen_selector = None
    qwen_no_tool = None
    qwen_policy = None
    needs_qwen = any(c.startswith("qwen") for c in conditions)
    if needs_qwen and qwen_model:
        qwen_selector = QwenMoveSelector(qwen_model, max_new_tokens)
        qwen_no_tool = QwenNoToolSelector(qwen_model, max_new_tokens)
        qwen_policy = QwenReActPolicy(qwen_model, max_new_tokens, domain="tictactoe")

    rng = random.Random(seed + 1000)

    for cond in conditions:
        for task in tasks:
            trace = ToolTrace()
            # Only create WM for conditions that use it
            needs_wm = cond not in ("no_tool", "qwen_no_tool")
            wm = WorldModelAPI(trace) if needs_wm else None

            move = _choose_move(cond, task.state, wm, rng, depth,
                                qwen_selector, qwen_no_tool, qwen_policy,
                                qwen_max_steps)

            all_legal = legal_moves(task.state)
            legal_flag = move in all_legal
            success = legal_flag and move in task.target_moves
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
                "board": task.state.cells[:],
                "target_moves": list(task.target_moves),
                "chosen_move": move,
                "trace": trace.calls,
            })

    return results


def _resolve_conditions(condition):
    if condition == "all":
        return ["no_tool", "legal_only", "one_step_sim", "n_step_sim", "with_evaluator"]
    if condition == "all_with_qwen":
        return [
            "no_tool", "legal_only", "random_sim_k",
            "one_step_sim", "n_step_sim", "with_evaluator",
            "qwen_no_tool", "qwen_legal_only", "qwen_react",
        ]
    return [condition]


def _choose_move(cond, state, wm, rng, depth, qwen_selector, qwen_no_tool,
                 qwen_policy, qwen_max_steps):
    if cond == "no_tool":
        # Completely blind: pick any index 0-15, may be illegal
        return rng.randint(0, 15)

    if cond == "qwen_no_tool":
        rows = [state.cells[r*4:(r+1)*4] for r in range(4)]
        move = qwen_no_tool.pick_tictactoe_move(board_lines=rows)
        if move is None:
            move = rng.randint(0, 15)
        return move

    moves = wm.get_legal_moves(state)
    if not moves:
        return rng.randint(0, 15)

    if cond == "legal_only":
        return rng.choice(moves)

    if cond == "one_step_sim":
        for mv in moves:
            if winner(wm.simulate_move(state, mv)) == "X":
                return mv
        return rng.choice(moves)

    if cond == "n_step_sim":
        return max(moves, key=lambda m: _minimax_wm(wm.simulate_move(state, m), depth - 1, False, wm))

    if cond == "with_evaluator":
        return max(moves, key=lambda m: _eval_minimax_wm(wm.simulate_move(state, m), depth - 1, False, wm))

    if cond == "random_sim_k":
        k = min(qwen_max_steps, len(moves))
        sampled = rng.sample(moves, k)
        return max(sampled, key=lambda m: wm.evaluate_position(wm.simulate_move(state, m)))

    if cond == "qwen_legal_only":
        rows = [state.cells[r*4:(r+1)*4] for r in range(4)]
        move = qwen_selector.pick_move(board_lines=rows, legal=moves)
        if isinstance(move, int) and move in moves:
            return move
        # Fallback: best by heuristic
        return max(moves, key=lambda m: _heuristic_score(apply_move(state, m)))

    if cond == "qwen_react":
        return _qwen_react_move(state, wm, rng, qwen_policy, qwen_max_steps)

    return rng.choice(moves)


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
