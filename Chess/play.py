"""Play against an agent in the terminal, under tournament rules.

    python play.py                      # you are White against ChessRL.py
    python play.py agents/material.py --black
    python play.py --no-cap             # keep playing after ply 80

Type moves as e4, Nf3, O-O, exd5, e8=Q, or as e2e4. Other commands:
undo (takes back your last move and the agent's reply), board, resign (or quit).
The agent moves with the tournament's own depth-2 search over its features.
"""
from __future__ import annotations

import argparse
import atexit
import math
import os
import random
import sys
import time

import chess
import chess.pgn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ChessRL_original as T  # noqa: E402
from arena import load_agent  # noqa: E402


def show(board: chess.Board, me: chess.Color, invert: bool) -> None:
    print()
    rows = board.unicode(invert_color=invert, borders=False, empty_square="·", orientation=me).split("\n")
    ranks = range(8, 0, -1) if me == chess.WHITE else range(1, 9)
    for rank, row in zip(ranks, rows):
        print(f"{rank} {row}")
    print("  " + ("a b c d e f g h" if me == chess.WHITE else "h g f e d c b a"))
    ply = len(board.move_stack)
    print(f"ply {ply}/{T.MAX_PLIES}   material (White - Black): {T._material(board):+d}")


def parse(board: chess.Board, text: str):
    tries = [(board.parse_san, text), (chess.Move.from_uci, text.lower())]
    if text:
        tries.append((board.parse_san, text[0].upper() + text[1:]))
        tries.append((board.parse_san, text.upper().replace("0", "O")))
    for parser, t in tries:
        try:
            move = parser(t)
        except ValueError:
            continue
        if move in board.legal_moves:
            return move
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent", nargs="?", default=os.path.join(HERE, "ChessRL.py"))
    ap.add_argument("--black", action="store_true", help="play the black pieces")
    ap.add_argument("--no-cap", action="store_true", help="ignore the 80-ply limit")
    ap.add_argument("--invert", action="store_true", help="swap piece colours (for light terminals)")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    features, weights = load_agent(args.agent)
    rng = random.Random(args.seed)
    me = chess.BLACK if args.black else chess.WHITE
    board = chess.Board()

    def save_game():
        if not board.move_stack:
            return
        game = chess.pgn.Game.from_board(board)
        game.headers["White"] = "you" if me == chess.WHITE else os.path.basename(args.agent)
        game.headers["Black"] = "you" if me == chess.BLACK else os.path.basename(args.agent)
        folder = os.path.join(HERE, "lab", "games")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("%Y-%m-%d_%H%M%S") + ".pgn")
        with open(path, "w") as fh:
            print(game, file=fh)
        print(f"game saved: {os.path.relpath(path)}")

    atexit.register(save_game)

    def value(b):
        if b.is_checkmate():
            return -1.0 if b.turn == chess.WHITE else 1.0
        return math.tanh(float(np.dot(weights, features(b))))

    print(f"You are {'Black' if args.black else 'White'} against {os.path.basename(args.agent)}.")
    while True:
        if args.no_cap:
            z = T._natural_result(board)
        else:
            z = T.game_result(board, len(board.move_stack))
        if z is not None:
            show(board, me, args.invert)
            if z == 0:
                print("Draw." + (" (ply limit, less than 3 points apart)" if len(board.move_stack) >= T.MAX_PLIES else ""))
            else:
                winner = chess.WHITE if z > 0 else chess.BLACK
                how = "checkmate" if board.is_checkmate() else "material at the ply limit"
                print(("You win" if winner == me else "The agent wins") + f" ({how}).")
            return
        if board.turn == me:
            show(board, me, args.invert)
            text = input("your move> ").strip()
            if text in ("quit", "exit", "q", "resign"):
                print("You resign, the agent wins.")
                return
            if text == "undo":
                for _ in range(2 if len(board.move_stack) >= 2 else len(board.move_stack)):
                    board.pop()
                continue
            if text == "board":
                continue
            move = parse(board, text)
            if move is None:
                print("not a legal move here")
                continue
            board.push(move)
        else:
            t0 = time.perf_counter()
            move = T._search(board, value, T.TOURNAMENT_DEPTH, rng, len(board.move_stack))
            print(f"agent plays {board.san(move)}  ({time.perf_counter() - t0:.2f} s)")
            board.push(move)


if __name__ == "__main__":
    main()
