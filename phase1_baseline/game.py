"""4 × 4 Tic-Tac-Toe game logic."""

EMPTY = "."

# All winning lines on a 4×4 board
_LINES = (
    [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15],   # rows
    [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15],   # cols
    [0, 5, 10, 15], [3, 6, 9, 12],                                    # diagonals
)


class BoardState(object):
    def __init__(self, cells, turn):
        self.cells = list(cells)  # 16-element flat list
        self.turn = turn          # "X" or "O"

    def copy(self):
        return BoardState(self.cells[:], self.turn)


def empty_state():
    return BoardState([EMPTY] * 16, "X")


def legal_moves(state):
    return [i for i, c in enumerate(state.cells) if c == EMPTY]


def apply_move(state, move):
    new = state.copy()
    new.cells[move] = state.turn
    new.turn = "O" if state.turn == "X" else "X"
    return new


def winner(state):
    for line in _LINES:
        vals = {state.cells[i] for i in line}
        if len(vals) == 1 and EMPTY not in vals:
            return vals.pop()
    return None


def is_draw(state):
    return winner(state) is None and all(c != EMPTY for c in state.cells)


def is_terminal(state):
    return winner(state) is not None or is_draw(state)
