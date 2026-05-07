"""Fairy Chess game logic (8×8 board, custom piece set).

Pieces
------
K / k  King       : moves 1 step in any of 8 directions.
N / n  FairyKnight: jumps exactly 3 squares in one axis + 1 in the other
                    (the 3+1 variant, NOT the standard chess 2+1 knight).
C / c  Crusher    : slides diagonally up to 3 squares (first piece in path
                    blocks / is captured), OR moves exactly 1 orthogonally.
P / p  Pawn       : no movement (passive material only).

X plays uppercase, O plays lowercase.
Win condition: capture the opponent's King.
"""

import random

EMPTY = "."

_PIECE_VALUE = {
    "K": 100.0, "N": 3.0, "C": 5.0, "P": 1.0,
    "k": -100.0, "n": -3.0, "c": -5.0, "p": -1.0,
}

_KNIGHT_JUMPS = [
    (3, 1), (3, -1), (-3, 1), (-3, -1),
    (1, 3), (1, -3), (-1, 3), (-1, -3),
]

_KING_DIRS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),
    (1, 1), (1, -1), (-1, 1), (-1, -1),
]

_DIAG_DIRS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
_ORTHO_DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


class FairyState(object):
    def __init__(self, cells, turn):
        self.cells = list(cells)  # 64-element flat list, row-major
        self.turn = turn          # "X" or "O"

    def copy(self):
        return FairyState(self.cells[:], self.turn)

    def flatten(self):
        return self.cells[:]

    def as_rows(self):
        return [self.cells[r * 8:(r + 1) * 8] for r in range(8)]

    def at(self, r, c):
        if 0 <= r < 8 and 0 <= c < 8:
            return self.cells[r * 8 + c]
        return None

    def _set(self, r, c, v):
        self.cells[r * 8 + c] = v


def _is_own(piece, turn):
    return (piece.isupper() and turn == "X") or (piece.islower() and turn == "O")


def _is_opp(piece, turn):
    return piece != EMPTY and not _is_own(piece, turn)


def _king_moves(state, r, c):
    result = []
    for dr, dc in _KING_DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8:
            t = state.at(nr, nc)
            if t == EMPTY or _is_opp(t, state.turn):
                result.append((r, c, nr, nc))
    return result


def _knight_moves(state, r, c):
    result = []
    for dr, dc in _KNIGHT_JUMPS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8:
            t = state.at(nr, nc)
            if t == EMPTY or _is_opp(t, state.turn):
                result.append((r, c, nr, nc))
    return result


def _crusher_moves(state, r, c):
    result = []
    for dr, dc in _DIAG_DIRS:
        for steps in range(1, 4):
            nr, nc = r + dr * steps, c + dc * steps
            if not (0 <= nr < 8 and 0 <= nc < 8):
                break
            t = state.at(nr, nc)
            if t == EMPTY:
                result.append((r, c, nr, nc))
            elif _is_opp(t, state.turn):
                result.append((r, c, nr, nc))
                break
            else:
                break
    for dr, dc in _ORTHO_DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 8 and 0 <= nc < 8:
            t = state.at(nr, nc)
            if t == EMPTY or _is_opp(t, state.turn):
                result.append((r, c, nr, nc))
    return result


def legal_moves(state):
    result = []
    for r in range(8):
        for c in range(8):
            piece = state.at(r, c)
            if piece == EMPTY or not _is_own(piece, state.turn):
                continue
            pt = piece.upper()
            if pt == "K":
                result.extend(_king_moves(state, r, c))
            elif pt == "N":
                result.extend(_knight_moves(state, r, c))
            elif pt == "C":
                result.extend(_crusher_moves(state, r, c))
            # "P" — no moves
    return result


def apply_move(state, move):
    fr, fc, tr, tc = move
    new = state.copy()
    piece = new.at(fr, fc)
    new._set(fr, fc, EMPTY)
    new._set(tr, tc, piece)
    new.turn = "O" if state.turn == "X" else "X"
    return new


def winner(state):
    has_K = "K" in state.cells
    has_k = "k" in state.cells
    if not has_K:
        return "O"
    if not has_k:
        return "X"
    return None


def is_terminal(state):
    return winner(state) is not None


def evaluate_position(state):
    """Material heuristic: positive = X advantage."""
    return sum(_PIECE_VALUE.get(c, 0.0) for c in state.cells)


def random_task_state(rng, min_pieces=4, max_pieces=8):
    """Generate a random non-terminal FairyState with enough pieces to be interesting."""
    x_pool = ["K", "N", "N", "C", "C", "P", "P"]
    o_pool = ["k", "n", "n", "c", "c", "p", "p"]
    for _ in range(500):
        cells = [EMPTY] * 64
        n = rng.randint(min_pieces, max_pieces)
        positions = rng.sample(range(64), min(n * 2, 64))
        # place X pieces
        for i in range(min(n, len(positions) // 2)):
            cells[positions[i]] = x_pool[i % len(x_pool)]
        # place O pieces
        offset = min(n, len(positions) // 2)
        for i in range(min(n, len(positions) - offset)):
            cells[positions[offset + i]] = o_pool[i % len(o_pool)]
        # ensure both kings exist
        empty_idx = [i for i, c in enumerate(cells) if c == EMPTY]
        if "K" not in cells and empty_idx:
            pos = rng.choice(empty_idx)
            cells[pos] = "K"
            empty_idx.remove(pos)
        if "k" not in cells and empty_idx:
            pos = rng.choice(empty_idx)
            cells[pos] = "k"
        state = FairyState(cells, "X")
        if not is_terminal(state) and len(legal_moves(state)) > 1:
            return state
    # Minimal fallback
    cells = [EMPTY] * 64
    cells[0] = "K"; cells[7] = "k"; cells[20] = "N"; cells[40] = "n"; cells[30] = "C"
    return FairyState(cells, "X")


FAIRY_RULES = (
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
    "- A move is (from_row, from_col, to_row, to_col).\n"
)
