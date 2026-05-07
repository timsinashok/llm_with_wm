"""Qwen 2.5 client for move selection and ReAct tool use.

Module-level model cache (_MODEL_CACHE) ensures that model weights are loaded
into GPU memory only once, regardless of how many client instances are created.
This prevents GPU OOM when multiple conditions share the same base model.
"""

import json
import re

# ---------------------------------------------------------------------------
# Shared model cache — prevents loading the model multiple times.
# ---------------------------------------------------------------------------

_MODEL_CACHE = {}


def _get_or_load_model(model_name):
    if model_name not in _MODEL_CACHE:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        _MODEL_CACHE[model_name] = (tokenizer, model)
    return _MODEL_CACHE[model_name]


# ---------------------------------------------------------------------------
# Low-level generation helpers
# ---------------------------------------------------------------------------

def _generate_json_text(tokenizer, model, system_msg, user_prompt,
                        max_new_tokens=128, retries=2):
    """Generate text from Qwen, retrying on JSON parse failure.

    Uses deterministic decoding (do_sample=False) for reproducibility.
    """
    import torch
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_prompt},
    ]
    text_input = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    for attempt in range(max(1, retries)):
        inputs = tokenizer(text_input, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = out[0][inputs["input_ids"].shape[1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if _extract_json_obj(text) is not None:
            return text
        if attempt < retries - 1:
            # Append a gentle hint and retry
            text_input = text_input + text + "\nPlease output valid JSON only.\n"
    return text


def _extract_json_obj(text):
    """Try to parse a JSON object or array from arbitrary text."""
    text = text.strip()
    # Try direct parse first
    try:
        return json.loads(text)
    except Exception:
        pass
    # Find the first {...} block
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return None


def _parse_action_json(obj):
    """Extract (action, params) from a parsed JSON dict."""
    if not isinstance(obj, dict):
        return None, {}
    action = obj.get("action", "")
    return action, obj


# ---------------------------------------------------------------------------
# Rule description for qwen_rules_no_tool
# ---------------------------------------------------------------------------

FAIRY_CHESS_RULES = (
    "Fairy Chess rules:\n"
    "- Board is 8x8. X plays uppercase pieces, O plays lowercase.\n"
    "- K/k = King: moves 1 step in any of the 8 directions.\n"
    "- N/n = FairyKnight: jumps exactly 3 squares in one direction THEN 1 square "
    "perpendicular (NOT the standard chess 2+1 knight).\n"
    "- C/c = Crusher: slides diagonally up to 3 squares (blocked by or captures "
    "first piece in path), OR moves exactly 1 square orthogonally.\n"
    "- P/p = Pawn: no moves (passive material only).\n"
    "- A piece captures by moving onto an opponent's square.\n"
    "- Win condition: capture the opponent's King.\n"
    "- You cannot move onto a square occupied by your own piece.\n"
    "- Rows 0-7 top-to-bottom, cols 0-7 left-to-right.\n"
)


# ---------------------------------------------------------------------------
# Tic-Tac-Toe: one-shot move selector
# ---------------------------------------------------------------------------

class QwenMoveSelector(object):
    """One-shot Qwen move selector for 4×4 Tic-Tac-Toe."""

    def __init__(self, model_name, max_new_tokens=64):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

    def pick_move(self, board_lines, legal):
        tokenizer, model = _get_or_load_model(self.model_name)
        board_str = "\n".join(
            "{}: {}".format(r, " ".join(line)) for r, line in enumerate(board_lines)
        )
        prompt = (
            "4x4 Tic-Tac-Toe. You are X. Legal cell indices: {}.\n"
            "Board (row 0=top, each row has 4 cells indexed left-to-right):\n"
            "{}\n"
            "Return JSON only: {{\"move\": <cell_index>}}"
        ).format(legal, board_str)
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg="You are a Tic-Tac-Toe player. Output one JSON object only.",
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        obj = _extract_json_obj(text)
        if isinstance(obj, dict):
            try:
                return int(obj["move"])
            except Exception:
                pass
        nums = re.findall(r"\d+", text)
        for n in nums:
            v = int(n)
            if v in legal:
                return v
        return None


# ---------------------------------------------------------------------------
# Fairy Chess: index-based selector
# ---------------------------------------------------------------------------

class QwenIndexSelector(object):
    """Qwen move selector for Fairy Chess — selects by index from a legal list."""

    def __init__(self, model_name, max_new_tokens=64):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

    def pick_index(self, board_lines, indexed_moves):
        tokenizer, model = _get_or_load_model(self.model_name)
        board_display = "\n".join(
            "{}: {}".format(r, " ".join(row)) for r, row in enumerate(board_lines)
        )
        moves_str = "\n".join(
            "{}: {}".format(m["index"], m["move"]) for m in indexed_moves[:30]
        )
        prompt = (
            "Fairy Chess. Choose the best move for player X.\n"
            "Board (row 0=top, '.'=empty):\n"
            "{}\nLegal moves (index: [from_r, from_c, to_r, to_c]):\n{}\n"
            "Return JSON only: {{\"index\": <int>}}"
        ).format(board_display, moves_str)
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg="You are a Fairy Chess player. Output one JSON object only.",
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        obj = _extract_json_obj(text)
        if isinstance(obj, dict):
            try:
                return int(obj["index"])
            except Exception:
                pass
        nums = re.findall(r"\d+", text)
        if nums:
            return int(nums[0])
        return None


# ---------------------------------------------------------------------------
# No-tool selectors (blind move prediction)
# ---------------------------------------------------------------------------

class QwenNoToolSelector(object):
    """Direct move prediction without any tool access."""

    def __init__(self, model_name, max_new_tokens=64):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

    def pick_tictactoe_move(self, board_lines):
        tokenizer, model = _get_or_load_model(self.model_name)
        board_str = "\n".join(
            "{}: {}".format(r, " ".join(row)) for r, row in enumerate(board_lines)
        )
        prompt = (
            "4x4 Tic-Tac-Toe. You are X. Board:\n{}\n"
            "Return JSON: {{\"move\": <cell_index_0_to_15>}}"
        ).format(board_str)
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg="You are a Tic-Tac-Toe player. Output one JSON object only.",
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        obj = _extract_json_obj(text)
        if isinstance(obj, dict):
            try:
                return int(obj["move"])
            except Exception:
                pass
        nums = re.findall(r"\d+", text)
        if nums:
            return int(nums[0])
        return None

    def pick_fairy_move(self, board_lines):
        """Predict a Fairy Chess move with no rule information."""
        tokenizer, model = _get_or_load_model(self.model_name)
        board_display = "\n".join(
            "{}: {}".format(r, " ".join(row)) for r, row in enumerate(board_lines)
        )
        prompt = (
            "Fairy Chess. Choose a move for player X.\n"
            "Board (row 0=top):\n{}\n"
            "Return JSON: {{\"from_row\": <int>, \"from_col\": <int>, "
            "\"to_row\": <int>, \"to_col\": <int>}}"
        ).format(board_display)
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg="You are a Fairy Chess player. Output one JSON object only.",
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        return self._parse_move(text)

    def pick_fairy_move_with_rules(self, board_lines):
        """Like pick_fairy_move but includes the full piece-rule description.

        Used for the qwen_rules_no_tool condition: Qwen knows the rules but has
        no simulator access. Isolates reasoning quality from tool-use quality.
        """
        tokenizer, model = _get_or_load_model(self.model_name)
        board_display = "\n".join(
            "{}: {}".format(r, " ".join(row)) for r, row in enumerate(board_lines)
        )
        prompt = (
            FAIRY_CHESS_RULES
            + "\nSelect the best move for player X.\n"
            "Board (row 0=top, '.'=empty):\n"
            + board_display
            + "\nReturn JSON only: "
            + "{\"from_row\": <int>, \"from_col\": <int>, "
            "\"to_row\": <int>, \"to_col\": <int>}"
        )
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg=(
                "You are a Fairy Chess player who knows the rules. "
                "Output exactly one valid JSON move object and nothing else."
            ),
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
            retries=1,
        )
        return self._parse_move(text)

    def _parse_move(self, text):
        obj = _extract_json_obj(text)
        if isinstance(obj, dict):
            try:
                return (
                    int(obj["from_row"]), int(obj["from_col"]),
                    int(obj["to_row"]), int(obj["to_col"]),
                )
            except Exception:
                pass
        ints = re.findall(r"-?\d+", text)
        if len(ints) >= 4:
            return int(ints[0]), int(ints[1]), int(ints[2]), int(ints[3])
        return None


# ---------------------------------------------------------------------------
# ReAct policy (iterative tool-use loop)
# ---------------------------------------------------------------------------

class QwenReActPolicy(object):
    """Iterative ReAct tool-use policy — domain-aware for TTT and Fairy Chess."""

    def __init__(self, model_name, max_new_tokens=128, domain="tictactoe"):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.domain = domain

    def next_action(self, state, history):
        """Given board state and tool-call history, return the next JSON action."""
        tokenizer, model = _get_or_load_model(self.model_name)
        if self.domain == "fairy_chess":
            prompt = self._build_fairy_prompt(state, history)
            system_msg = (
                "You are a Fairy Chess agent that uses tools to find the best move. "
                "Output exactly one JSON action object."
            )
        else:
            prompt = self._build_tictactoe_prompt(state, history)
            system_msg = (
                "You are a Tic-Tac-Toe agent that uses tools to find the best move. "
                "Output exactly one JSON action object."
            )
        text = _generate_json_text(
            tokenizer=tokenizer, model=model,
            system_msg=system_msg,
            user_prompt=prompt,
            max_new_tokens=self.max_new_tokens,
        )
        obj = _extract_json_obj(text)
        action, params = _parse_action_json(obj)
        return action, params

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    def _build_tictactoe_prompt(self, state, history):
        board_lines = []
        for r in range(4):
            board_lines.append("row {}: {}".format(r, " ".join(state.cells[r*4:(r+1)*4])))
        history_blob = ""
        for h in history:
            history_blob += "  {}\n".format(h)
        return (
            "Task: choose best move for player X in 4x4 Tic-Tac-Toe using tools.\n"
            "Board (row 0=top, col 0=left, cells indexed 0-15 row-major):\n"
            + "\n".join(board_lines)
            + "\nPolicy:\n"
            "- Call get_legal_moves first.\n"
            "- Simulate at least 2 moves before submitting.\n"
            "- If a simulated move wins immediately, submit it.\n"
            "Available actions (JSON only):\n"
            '1) {"action":"get_legal_moves"}\n'
            '2) {"action":"simulate_move","move":<cell_index>}\n'
            '3) {"action":"evaluate_position","move":<cell_index>}\n'
            '4) {"action":"submit_final_answer","move":<cell_index>}\n'
            "History:\n" + history_blob
            + "Output exactly one JSON object."
        )

    def _build_fairy_prompt(self, state, history):
        board_lines = []
        for r, row in enumerate(state.as_rows()):
            board_lines.append("row {}: {}".format(r, " ".join(row)))
        history_blob = ""
        for h in history:
            history_blob += "  {}\n".format(h)
        return (
            "Task: choose best move for player X in Fairy Chess using tools.\n"
            "Pieces: X=uppercase (K=King, N=FairyKnight 3+1 jump, C=Crusher diag-slide/ortho-1), "
            "O=lowercase. Win = capture opponent king (k).\n"
            "Policy:\n"
            "- First call get_legal_moves to get a numbered list.\n"
            "- Call simulate_move with an integer index to preview the board.\n"
            "- Try at least 2 different indices before submitting.\n"
            "- If a simulated move captures the opponent king, submit that index.\n"
            "Board (row 0=top, '.'=empty):\n"
            + "\n".join(board_lines)
            + "\nAvailable actions (JSON only):\n"
            '1) {"action":"get_legal_moves"}\n'
            '2) {"action":"simulate_move","index":<int>}\n'
            '3) {"action":"evaluate_position","index":<int>}\n'
            '4) {"action":"submit_final_answer","index":<int>}\n'
            "History:\n" + history_blob
            + "Output exactly one JSON object."
        )
