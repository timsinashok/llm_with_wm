"""World Model API for 4×4 Tic-Tac-Toe."""

from .game import _LINES, legal_moves, apply_move, winner, EMPTY


class ToolTrace(object):
    """Records every tool call made during one task."""
    def __init__(self):
        self.calls = []


class WorldModelAPI(object):
    def __init__(self, trace):
        self.trace = trace

    def get_legal_moves(self, state):
        moves = legal_moves(state)
        self.trace.calls.append({"tool": "get_legal_moves", "result": moves})
        return moves

    def simulate_move(self, state, move):
        new_state = apply_move(state, move)
        self.trace.calls.append({
            "tool": "simulate_move",
            "move": move,
            "result": new_state.cells[:],
        })
        return new_state

    def evaluate_position(self, state):
        score = _heuristic_score(state)
        self.trace.calls.append({"tool": "evaluate_position", "result": round(score, 4)})
        return score

    def submit_final_answer(self, move):
        self.trace.calls.append({"tool": "submit_final_answer", "move": move})
        return move


def _heuristic_score(state):
    """Line-count heuristic for 4×4 TTT."""
    score = 0.0
    for line in _LINES:
        xs = sum(1 for i in line if state.cells[i] == "X")
        os = sum(1 for i in line if state.cells[i] == "O")
        if os == 0:
            score += xs ** 2
        if xs == 0:
            score -= os ** 2
    w = winner(state)
    if w == "X":
        score += 1000.0
    elif w == "O":
        score -= 1000.0
    return score
