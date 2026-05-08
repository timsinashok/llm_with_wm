"""Stateful World Model for Phase 2 multi-step simulation.

Unlike the Phase 1 FairyWorldModelAPI (which operates on explicit state objects
passed in by the caller), this class owns a session-based state store indexed by
integer state_ids.

State IDs
---------
    0   = root position (the position Qwen must solve)
    1+  = each call to simulate_move registers a new state and returns its id

This enables genuine N-ply tree exploration: Qwen can chain
    simulate_move(state_id=0, index=A) → state_id=1
    simulate_move(state_id=1, index=B) → state_id=2
    simulate_move(state_id=2, index=C) → state_id=3
to explore 3 moves deep before evaluating or submitting.
"""

import sys
import os

# Ensure dir_std is on path so phase1_baseline is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase1_baseline.fairy_chess import (
    legal_moves, apply_move, evaluate_position, winner,
)
from phase1_baseline.world_model import ToolTrace


def _board_display(state):
    return "\n".join(
        "row {}: {}".format(r, " ".join(row))
        for r, row in enumerate(state.as_rows())
    )


class StatefulFairyWorldModel(object):
    """Session-based world model that assigns state_ids to visited positions.

    Parameters
    ----------
    root_state : FairyState
        The initial position to solve.
    trace : ToolTrace
        Shared trace object used to log every tool interaction.
    max_states : int
        Upper bound on states that can be registered in one session.
        Prevents runaway exploration from consuming unbounded memory.
    """

    def __init__(self, root_state, trace, max_states=100):
        self._states = {0: root_state}
        # Maps child state_id → (parent_id, move_index) | None for root
        self._parent = {0: None}
        self._next_id = 1
        self._max_states = max_states
        self.trace = trace

    # ------------------------------------------------------------------
    # Tool API (these are the four calls Qwen can make)
    # ------------------------------------------------------------------

    def get_legal_moves(self, state_id=0):
        """Return the indexed legal move list for a state.

        Returns an empty list for invalid state_ids (logged as error).
        """
        try:
            state_id = int(state_id)
        except (TypeError, ValueError):
            state_id = 0

        if state_id not in self._states:
            self.trace.calls.append({
                "tool": "get_legal_moves",
                "state_id": state_id,
                "error": "invalid_state_id",
            })
            return []

        state = self._states[state_id]
        moves = legal_moves(state)
        self.trace.calls.append({
            "tool": "get_legal_moves",
            "state_id": state_id,
            "n_moves": len(moves),
            "result": [list(m) for m in moves[:30]],
        })
        return moves

    def simulate_move(self, state_id, move_index):
        """Apply move[move_index] to state_id, register the result, return its id.

        Returns
        -------
        (new_state_id, board_display_str, winner_or_None)
            or (None, None, None) on any error.
        """
        try:
            state_id = int(state_id)
            move_index = int(move_index)
        except (TypeError, ValueError):
            self.trace.calls.append({
                "tool": "simulate_move",
                "error": "bad_params",
            })
            return None, None, None

        if state_id not in self._states:
            self.trace.calls.append({
                "tool": "simulate_move",
                "state_id": state_id,
                "error": "invalid_state_id",
            })
            return None, None, None

        if self._next_id > self._max_states:
            self.trace.calls.append({
                "tool": "simulate_move",
                "state_id": state_id,
                "error": "max_states_exceeded",
            })
            return None, None, None

        state = self._states[state_id]
        moves = legal_moves(state)
        if not (0 <= move_index < len(moves)):
            self.trace.calls.append({
                "tool": "simulate_move",
                "state_id": state_id,
                "index": move_index,
                "error": "invalid_move_index",
                "n_legal": len(moves),
            })
            return None, None, None

        new_state = apply_move(state, moves[move_index])
        new_id = self._next_id
        self._states[new_id] = new_state
        self._parent[new_id] = (state_id, move_index)
        self._next_id += 1

        w = winner(new_state)
        board_str = _board_display(new_state)
        depth = self._depth_of(new_id)

        self.trace.calls.append({
            "tool": "simulate_move",
            "from_state_id": state_id,
            "move_index": move_index,
            "move": list(moves[move_index]),
            "new_state_id": new_id,
            "winner": w,
            "depth": depth,
        })
        return new_id, board_str, w

    def evaluate_position(self, state_id=0):
        """Return the material heuristic score for a state (positive = X ahead)."""
        try:
            state_id = int(state_id)
        except (TypeError, ValueError):
            state_id = 0

        if state_id not in self._states:
            self.trace.calls.append({
                "tool": "evaluate_position",
                "state_id": state_id,
                "error": "invalid_state_id",
            })
            return 0.0

        state = self._states[state_id]
        score = evaluate_position(state)
        self.trace.calls.append({
            "tool": "evaluate_position",
            "state_id": state_id,
            "result": round(score, 4),
        })
        return score

    def submit_final_answer(self, root_move_index):
        """Commit to root move at root_move_index (index into state_id=0's legal list).

        Returns the actual move tuple on success, None for an invalid index.
        """
        try:
            root_move_index = int(root_move_index)
        except (TypeError, ValueError):
            self.trace.calls.append({
                "tool": "submit_final_answer",
                "root_move_index": root_move_index,
                "error": "bad_index",
            })
            return None

        root_moves = legal_moves(self._states[0])
        valid = 0 <= root_move_index < len(root_moves)
        self.trace.calls.append({
            "tool": "submit_final_answer",
            "root_move_index": root_move_index,
            "valid": valid,
        })
        if valid:
            return root_moves[root_move_index]
        return None

    # ------------------------------------------------------------------
    # Introspection helpers (not exposed to Qwen)
    # ------------------------------------------------------------------

    def root_state(self):
        return self._states[0]

    def states_explored(self):
        """Number of non-root states registered so far."""
        return self._next_id - 1

    def max_depth_reached(self):
        if self._next_id == 1:
            return 0
        return max(self._depth_of(sid) for sid in range(1, self._next_id))

    def get_state(self, state_id):
        return self._states.get(state_id)

    def _depth_of(self, state_id):
        """Compute tree depth of state_id (root = 0)."""
        d = 0
        cur = state_id
        while self._parent.get(cur) is not None:
            cur = self._parent[cur][0]
            d += 1
        return d

    def _root_child_of(self, state_id):
        """Return the move_index from root (state_id=0) that leads to this state."""
        cur = state_id
        while self._parent.get(cur) is not None:
            parent_id, move_idx = self._parent[cur]
            if parent_id == 0:
                return move_idx
            cur = parent_id
        return None
