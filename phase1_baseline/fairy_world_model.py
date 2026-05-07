"""World Model API for Fairy Chess.

Imports ToolTrace from world_model to avoid duplication.
Supports an optional deep_eval mode where evaluate_position runs a 2-ply
minimax instead of the shallow 1-ply material heuristic — used by the
qwen_react_deep_eval condition.
"""

from .fairy_chess import (
    legal_moves, apply_move, evaluate_position, winner,
)
from .world_model import ToolTrace  # shared definition


class FairyWorldModelAPI(object):
    def __init__(self, trace, deep_eval=False):
        self.trace = trace
        self._deep_eval = deep_eval

    def get_legal_moves(self, state):
        moves = legal_moves(state)
        self.trace.calls.append({
            "tool": "get_legal_moves",
            "result": [list(m) for m in moves],
        })
        return moves

    def simulate_move(self, state, move):
        new_state = apply_move(state, move)
        self.trace.calls.append({
            "tool": "simulate_move",
            "move": list(move),
            "result": new_state.flatten(),
        })
        return new_state

    def evaluate_position(self, state):
        if self._deep_eval:
            score = _deep_minimax(state, depth=2)
        else:
            score = evaluate_position(state)
        self.trace.calls.append({"tool": "evaluate_position", "result": round(score, 4)})
        return score

    def submit_final_answer(self, move):
        self.trace.calls.append({"tool": "submit_final_answer", "move": list(move)})
        return move


def _deep_minimax(state, depth):
    """2-ply minimax for the deep_eval evaluate_position variant."""
    w = winner(state)
    if w == "X":
        return 10000.0
    if w == "O":
        return -10000.0
    if depth == 0:
        return evaluate_position(state)
    moves = legal_moves(state)
    if not moves:
        return 0.0
    child_scores = [_deep_minimax(apply_move(state, m), depth - 1) for m in moves]
    return max(child_scores) if state.turn == "X" else min(child_scores)
