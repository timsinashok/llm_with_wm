"""Multi-step Qwen ReAct policy (Phase 2).

Key difference from Phase 1
----------------------------
Phase 1's QwenReActPolicy only sees the root board and simulates 1 level deep.

Phase 2's QwenReActPolicyV2 receives the *world model object* (not just a board),
so the prompt includes:
  - Root board (state_id=0)
  - Number of states explored / budget
  - Full history of tool calls and results (including discovered state_ids)

This lets Qwen understand the tree it has built and chain simulate_move calls
to go arbitrarily deep.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phase1_baseline.qwen_client import (
    _get_or_load_model,
    _generate_json_text,
    _extract_json_obj,
    _parse_action_json,
)


class QwenReActPolicyV2(object):
    """Multi-step ReAct policy supporting N-ply tree exploration via state_ids.

    Parameters
    ----------
    model_name : str
        HuggingFace model path or local directory.
    max_new_tokens : int
        Maximum tokens to generate per step (larger than Phase 1 to accommodate
        richer reasoning about the tree).
    """

    def __init__(self, model_name, max_new_tokens=200):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

    def next_action(self, wm, history):
        """Compute the next tool action given the world model and history.

        Parameters
        ----------
        wm : StatefulFairyWorldModel
            Current world model (used to read root board + exploration stats).
        history : list[str]
            Log of tool calls and their results so far.

        Returns
        -------
        action : str
        params : dict
        """
        tokenizer, model = _get_or_load_model(self.model_name)
        prompt = self._build_prompt(wm, history)
        system_msg = (
            "You are a Fairy Chess planning agent with access to a multi-step "
            "simulation tree. You can explore multiple moves ahead by chaining "
            "simulate_move calls using state_ids. Output exactly one JSON action."
        )
        text = _generate_json_text(
            tokenizer=tokenizer,
            model=model,
            system_msg=system_msg,
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        obj = _extract_json_obj(text)
        action, params = _parse_action_json(obj)
        return action, params

    def _build_prompt(self, wm, history):
        root_state = wm.root_state()
        board_lines = [
            "row {}: {}".format(r, " ".join(row))
            for r, row in enumerate(root_state.as_rows())
        ]
        history_blob = "".join("  {}\n".format(h) for h in history)
        states_used = wm.states_explored()
        max_states = wm._max_states

        static_header = (
            "TASK: Find the best first move for player X in Fairy Chess.\n\n"
            "PIECE RULES:\n"
            "  K/k = King: 1 step in any of 8 directions.\n"
            "  N/n = FairyKnight: jumps exactly 3+1 squares (NOT standard chess 2+1).\n"
            "  C/c = Crusher: slides diagonally up to 3 squares, OR 1 step orthogonally.\n"
            "  P/p = Pawn: no moves (passive material).\n"
            "  Win by capturing the opponent King (k). '.'=empty.\n\n"
            "ROOT BOARD (state_id=0, X to move):\n"
        )
        static_tools = (
            "\n\nTOOL INTERFACE — output ONE JSON object per turn:\n"
            '  {"action":"get_legal_moves","state_id":<int>}\n'
            "    Returns the numbered legal move list for that state.\n"
            '  {"action":"simulate_move","state_id":<int>,"index":<int>}\n'
            "    Applies move[index] to that state. Returns a NEW state_id + board.\n"
            "    You can simulate from any previously seen state_id.\n"
            '  {"action":"evaluate_position","state_id":<int>}\n'
            "    Returns material score (positive = X ahead).\n"
            '  {"action":"submit_final_answer","index":<int>}\n'
            "    Commits to ROOT move index (index into state_id=0's legal list).\n\n"
            "MULTI-STEP PLANNING — example of 3-ply search:\n"
            "  1. get_legal_moves(state_id=0)              <- see X's root options\n"
            "  2. simulate_move(state_id=0, index=A)  -> state_id=1  <- X plays A\n"
            "  3. get_legal_moves(state_id=1)              <- see O's replies\n"
            "  4. simulate_move(state_id=1, index=B)  -> state_id=2  <- O plays B\n"
            "  5. simulate_move(state_id=2, index=C)  -> state_id=3  <- X plays C\n"
            "  6. evaluate_position(state_id=3)            <- score this leaf\n"
            "  7. Repeat steps 2-6 for other root moves, then compare.\n"
            "  8. submit_final_answer(index=A_best)        <- A is root index\n\n"
            "IMPORTANT: submit_final_answer takes a ROOT index (state_id=0 move list).\n"
        )
        # Build dynamically without .format() to avoid conflicts with
        # literal JSON braces in the tool examples and history_blob
        budget_line = "States explored: {}/{} (budget)\n\n".format(
            states_used, max_states
        )
        return (
            static_header
            + "\n".join(board_lines)
            + static_tools
            + budget_line
            + "HISTORY:\n"
            + history_blob
            + "Your next action:"
        )
