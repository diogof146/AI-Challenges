"""Known opening traps: does an agent walk into them, and does it punish them?

Every entry is a line from the starting position. "avoid" entries list the
losing moves the side to move must not play ("mate1" means any move that
allows mate in one); "find" entries list the moves that punish the opponent's
mistake. Stockfish checks each entry first (a losing move must lose at least
1.5 pawns, a punishing move must be within half a pawn of the best), so the
list cannot silently contain a wrong trap. "soft" entries are dubious moves
rather than forced losses (Stockfish: about a pawn); they only warn.

    python traps.py --verify                 # Stockfish check of the list
    python traps.py ChessRL.py [more.py]     # agents through the tournament search
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ChessRL_original as T  # noqa: E402
from arena import load_agent  # noqa: E402

TRAPS = [
    ("Fool's mate", "f3 e5", "avoid", ["g4"]),
    ("Fool's mate, punish", "f3 e5 g4", "find", ["Qh4#"]),
    ("Scholar's mate", "e4 e5 Bc4 Nc6 Qh5", "avoid", "mate1"),
    ("Scholar's mate, punish", "e4 e5 Bc4 Nc6 Qh5 Nf6", "find", ["Qxf7#"]),
    ("Legal's mate", "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6 Nxe5", "avoid", ["Bxd1"]),
    ("Legal's mate, punish", "e4 e5 Nf3 d6 Bc4 Bg4 Nc3 g6 Nxe5 Bxd1", "find", ["Bxf7+"]),
    ("Blackburne Shilling", "e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5 Qg5", "avoid", ["Nxf7"]),
    ("Blackburne Shilling, punish", "e4 e5 Nf3 Nc6 Bc4 Nd4 Nxe5 Qg5 Nxf7", "find", ["Qxg2"]),
    ("Elephant trap", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 cxd5 exd5", "avoid", ["Nxd5"]),
    ("Elephant trap, punish", "d4 d5 c4 e6 Nc3 Nf6 Bg5 Nbd7 cxd5 exd5 Nxd5", "find", ["Nxd5"]),
    ("Fishing pole", "e4 e5 Nf3 Nc6 Bb5 Nf6 O-O Ng4 h3 h5", "avoid", ["hxg4"]),
    ("Englund gambit", "d4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2", "avoid", ["Bc3"]),
    ("Englund gambit, punish", "d4 e5 dxe5 Nc6 Nf3 Qe7 Bf4 Qb4+ Bd2 Qxb2 Bc3", "find", ["Bb4"]),
    ("Kieninger trap", "d4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+ Nbd2 Qe7 a3 Ngxe5", "avoid", ["axb4"]),
    ("Kieninger trap, punish", "d4 Nf6 c4 e5 dxe5 Ng4 Bf4 Nc6 Nf3 Bb4+ Nbd2 Qe7 a3 Ngxe5 axb4", "find", ["Nd3#"]),
    ("Lasker trap", "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3", "avoid", ["Bxb4"]),
    ("Lasker trap, punish", "d4 d5 c4 e5 dxe5 d4 e3 Bb4+ Bd2 dxe3 Bxb4", "find", ["exf2+"]),
    ("Noah's ark", "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 d6 d4 b5 Bb3 Nxd4 Nxd4 exd4", "avoid", ["Qxd4"]),
    ("Siberian trap", "e4 c5 d4 cxd4 c3 dxc3 Nxc3 Nc6 Nf3 e6 Bc4 Qc7 O-O Nf6 Qe2 Ng4", "avoid", ["h3"]),
    ("Siberian trap, punish", "e4 c5 d4 cxd4 c3 dxc3 Nxc3 Nc6 Nf3 e6 Bc4 Qc7 O-O Nf6 Qe2 Ng4 h3", "find", ["Nd4"]),
    ("Mortimer trap", "e4 e5 Nf3 Nc6 Bb5 Nf6 d3 Ne7", "avoid", ["Nxe5"]),
    ("Stafford gambit", "e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 d3 Bc5", "avoid", ["Bg5"]),
    ("Stafford gambit, punish", "e4 e5 Nf3 Nf6 Nxe5 Nc6 Nxc6 dxc6 d3 Bc5 Bg5", "find", ["Nxe4"]),
    ("Damiano defence", "e4 e5 Nf3 f6 Nxe5", "avoid", ["fxe5"]),
    ("Damiano defence, punish", "e4 e5 Nf3 f6 Nxe5 fxe5", "find", ["Qh5+"]),
    ("Fried liver", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5", "avoid", ["Nxd5"], "soft"),
    ("Fried liver, punish", "e4 e5 Nf3 Nc6 Bc4 Nf6 Ng5 d5 exd5 Nxd5", "find", ["Nxf7"]),
    ("Petrov trap", "e4 e5 Nf3 Nf6 Nxe5 Nxe4 Qe2", "avoid", ["Nf6"]),
    ("Petrov trap, punish", "e4 e5 Nf3 Nf6 Nxe5 Nxe4 Qe2 Nf6", "find", ["Nc6+"]),
    ("Caro-Kann smothered mate", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Qe2", "avoid", ["Ngf6"]),
    ("Caro-Kann smothered mate, punish", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nd7 Qe2 Ngf6", "find", ["Nd6#"]),
    ("Owen's defence, punish", "e4 b6 d4 Bb7 Bd3 f5 exf5 Bxg2", "find", ["Qh5+"]),
]


def position(line: str) -> chess.Board:
    board = chess.Board()
    for san in line.split():
        board.push_san(san)
    return board


def moves_of(board: chess.Board, kind, moves) -> set[chess.Move]:
    if moves == "mate1":
        bad = set()
        for m in board.legal_moves:
            board.push(m)
            if _mate_in_one(board):
                bad.add(m)
            board.pop()
        return bad
    return {board.parse_san(san) for san in moves}


def _mate_in_one(board: chess.Board) -> bool:
    for m in board.legal_moves:
        board.push(m)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


def verify(seconds: float = 0.5) -> list[str]:
    """Stockfish check of every entry; returns the names that failed it."""
    import chess.engine
    failed = []
    with chess.engine.SimpleEngine.popen_uci("stockfish") as sf:
        sf.configure({"Threads": 4, "Hash": 256})
        for name, line, kind, moves, *soft in TRAPS:
            board = position(line)
            limit = chess.engine.Limit(time=seconds)
            best = sf.analyse(board, limit)
            best_cp = best["score"].pov(board.turn).score(mate_score=10_000)
            report = []
            ok = True
            for m in sorted(moves_of(board, kind, moves), key=lambda m: m.uci()):
                board.push(m)
                after = sf.analyse(board, limit)["score"].pov(not board.turn).score(mate_score=10_000)
                board.pop()
                loss = best_cp - after
                good = loss >= (100 if soft else 150) if kind == "avoid" else loss <= 50
                ok &= good
                report.append(f"{board.san(m)} {after:+d} (loss {loss})")
            failed += [] if ok else [name]
            print(f"[{'ok' if ok else 'BAD'}] {name:34s} best {best['pv'][0].uci()} {best_cp:+d}  " + "; ".join(report))
    return failed


def run_agent(path: str, seeds: int = 5) -> tuple[int, int]:
    features, weights = load_agent(path)
    passed = 0
    for name, line, kind, moves, *soft in TRAPS:
        board = position(line)
        target = moves_of(board, kind, moves)
        picks = []

        def value(b):
            if b.is_checkmate():
                return -1.0 if b.turn == chess.WHITE else 1.0
            return math.tanh(float(np.dot(weights, features(b))))
        for s in range(seeds):
            picks.append(T._search(board, value, T.TOURNAMENT_DEPTH, random.Random(s), len(board.move_stack)))
        if kind == "avoid":
            ok = not any(p in target for p in picks)
        else:
            ok = all(p in target for p in picks)
        passed += ok or bool(soft)
        shown = ", ".join(sorted({board.san(p) for p in picks}))
        print(f"  [{'pass' if ok else 'warn' if soft else 'FAIL'}] {name:34s} played {shown}")
    return passed, len(TRAPS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", nargs="*")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seconds", type=float, default=0.5, help="Stockfish time per position")
    args = ap.parse_args()
    if args.verify:
        failed = verify(args.seconds)
        print("entries that failed the check:", failed or "none")
    for path in args.agents:
        print(path)
        p, n = run_agent(path)
        print(f"  {p}/{n} passed")


if __name__ == "__main__":
    main()
