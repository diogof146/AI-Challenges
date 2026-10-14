"""Play against the agent in the terminal.

It plays the engine built from agent.py exactly as tic_tac_toe.py contains it (the teacher's
TicTacToe/Board and student_agent; the full layout, so --time and the agent's comments work).
It matches the submission whenever `python3 build_submission.py --check` passes.

    python3 play.py                         # 3x3, 3 in a row, you are X
    python3 play.py --size 5 --k 4 --me O   # 5x5, 4 in a row, you play O (the agent opens)
    python3 play.py --size 7 --k 5 --time 3 # give the agent 3 s per move instead of 8

Moves: column letter + row number (b3), or "row col" (3 2). "?" = ask the agent for a hint,
"q" = quit.
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def load_submission():
    sys.path.insert(0, HERE)
    import build_submission
    path = os.path.join(HERE, "runs", "_play_full_layout.py")
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(build_submission.build_text(function_only=False)[0])
    spec = importlib.util.spec_from_file_location("submission", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.remove(path)
    return mod


def show(board, last=None):
    n = len(board)
    print("\n    " + " ".join(chr(ord("a") + c) for c in range(n)))
    for r in range(n):
        cells = []
        for c in range(n):
            v = board[r][c] if board[r][c] != " " else "."
            cells.append(f"\033[1m{v}\033[0m" if (r, c) == last else v)
        print(f"{r + 1:>3} " + " ".join(cells))
    print()


def parse(text, n):
    """'b3' (column letter, row number) or 'row col' (1-based) -> (row, col) 0-based, or None."""
    t = text.strip().lower().replace(",", " ")
    try:
        if t and t[0].isalpha():
            return int(t[1:]) - 1, ord(t[0]) - ord("a")
        r, c = t.split()
        return int(r) - 1, int(c) - 1
    except ValueError:
        return None


def mood(info):
    """The agent's own view of the position (its expected tournament points: 3 win, 1 draw, 0 loss)."""
    v = info.get("safety_value", info.get("value"))
    reason = info.get("reason") or ""
    if reason == "exact3":
        return "plays 3x3 exactly"
    if reason in ("win", "block", "center", "only"):
        return {"win": "takes the win", "block": "blocks", "center": "opens in the centre", "only": "only move"}[reason]
    if v is None:
        return ""
    if v >= 2.99:
        return "sees a forced win"
    if v <= 0.01:
        return "knows it is lost (making it as hard as possible)"
    if v > 1.3:
        return f"thinks it is better ({v:.2f})"
    if v < 0.8:
        return f"thinks it is worse ({v:.2f})"
    return f"thinks it is balanced ({v:.2f})"


def main():
    ap = argparse.ArgumentParser(description="Play against the tournament agent.")
    ap.add_argument("--size", type=int, default=3, help="board size n (n x n)")
    ap.add_argument("--k", "--win-length", dest="k", type=int, default=None,
                    help="symbols in a row to win (default 3 on 3x3, else 4)")
    ap.add_argument("--me", choices=["X", "O", "x", "o"], default="X", help="your side (X moves first)")
    ap.add_argument("--time", type=float, default=None, help="agent seconds per move (default: its own 8 s)")
    a = ap.parse_args()
    k = a.k or (3 if a.size == 3 else 4)
    if not 1 <= k <= a.size:
        sys.exit(f"win length must be between 1 and {a.size}")
    me = a.me.upper()
    sub = load_submission()
    if a.time is not None:
        sub.TIME_LIMIT = a.time
    game = sub.TicTacToe(size=a.size, win_length=k)
    print(f"Agent {sub.AGENT_VERSION}, {a.size}x{a.size}, {k} in a row. You are {me}; the agent thinks up to "
          f"{sub.TIME_LIMIT:g} s per move. Moves like b3 or '3 2'; '?' for a hint, 'q' to quit.")
    turn, last = "X", None
    show(game.board)
    while True:
        if turn == me:
            text = input(f"your move ({me}): ").strip()
            if text.lower() in ("q", "quit", "exit"):
                return
            if text == "?":
                hint = sub.student_agent(game.board, me)
                print(f"hint: {chr(ord('a') + hint[1])}{hint[0] + 1}")
                continue
            mv = parse(text, a.size)
            if (mv is None or not (0 <= mv[0] < a.size and 0 <= mv[1] < a.size)
                    or game.board[mv[0]][mv[1]] != " "):
                print("not a free cell on the board, try again")
                continue
        else:
            t0 = time.perf_counter()
            mv = sub.student_agent(game.board, turn)
            note = mood(sub.LAST_INFO)
            print(f"agent ({turn}) plays {chr(ord('a') + mv[1])}{mv[0] + 1}  [{time.perf_counter() - t0:.1f} s"
                  f"{'; ' + note if note else ''}]")
        game.make_move(mv[0], mv[1], turn)
        last = mv
        show(game.board, last)
        result = game.check_winner()
        if result:
            print("Draw." if result == "Draw" else ("You win!" if result == me
                                                   else "The agent wins."))
            return
        turn = "O" if turn == "X" else "X"


if __name__ == "__main__":
    main()
