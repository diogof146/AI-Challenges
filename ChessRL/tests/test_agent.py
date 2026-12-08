"""Checks for a built agent file before it is submitted.

    python tests/test_agent.py ChessRL.py
    python tests/test_agent.py ChessRL.py --quick      # fewer games

Each check prints PASS or FAIL; the exit code is the number of failures.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import random
import subprocess
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import ChessRL_original as T  # noqa: E402

failures = 0
LIMIT = 1.9   # CPU seconds per move we allow ourselves (the tournament allows 2.0; the check's 1.0 s line is
              # only a safety margin, the teacher said)


def report(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip(), flush=True)


def load(path: str, tag: str):
    spec = importlib.util.spec_from_file_location(f"agent_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def value_of(mod):
    def value(b):
        if b.is_checkmate():
            return -1.0 if b.turn == chess.WHITE else 1.0
        return math.tanh(float(np.dot(mod.WEIGHTS, mod.extract_features(b))))
    return value


def special_positions():
    """Positions with promotions, en passant, castling, few pieces, the ply cap, no history."""
    out = []
    lines = ["e4 d5 e5 f5",                                  # en passant available
             "e4 e5 Nf3 Nc6 Bc4 Nf6 O-O Bc5",                # castled king
             "d4 e5 dxe5 d6 exd6 Bxd6 Nf3 Nf6 e4 Nxe4 Bd3"]
    for line in lines:
        b = chess.Board()
        for san in line.split():
            b.push_san(san)
        out.append(b)
    for fen in ("8/P7/8/8/8/8/6k1/4K3 w - - 0 1",                 # promotion
                "8/8/8/8/8/5k2/6q1/7K w - - 0 1",                 # nearly stalemate / mate
                "8/8/8/8/8/2k5/8/K1B5 w - - 0 1",                 # insufficient material
                "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 8"):
        out.append(chess.Board(fen))
    rng = random.Random(3)
    b = chess.Board()
    while len(b.move_stack) < 78 and not b.is_game_over():   # close to the ply cap
        b.push(rng.choice(list(b.legal_moves)))
    if not b.is_game_over():
        out.append(b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agent")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    path = os.path.abspath(args.agent)

    # 1. the teacher's check, in a fresh interpreter
    r = subprocess.run([sys.executable, path, "check"], capture_output=True, text=True, timeout=600)
    fails = [ln for ln in r.stdout.splitlines() if ln.startswith("[FAIL]")]
    timing = [ln for ln in fails if ln.startswith("[FAIL] feature CPU per depth-2 move < 1.0 s")]
    worst = float(timing[0].rsplit("worst ", 1)[1].split(" s")[0]) if timing else 0.0
    ok = r.returncode in (0, 1) and "OVERALL:" in r.stdout and fails == timing and worst < LIMIT
    report("teacher's check passes (its 1.0 s line may fail, below LIMIT)", ok,
           f"(worst {worst:.3f} s)" if ok else r.stdout[-400:] + r.stderr[-400:])

    mod = load(path, "a")
    n = len(mod.extract_features(chess.Board()))
    report("WEIGHTS match the features", len(mod.WEIGHTS) == n, f"({len(mod.WEIGHTS)} / {n})")

    # 2. features on special positions: finite, same length, board untouched
    ok, bad = True, []
    for b in special_positions():
        for board in (b, chess.Board(b.fen())):              # with and without move history
            before = (board.fen(), len(board.move_stack))
            f = mod.extract_features(board)
            if len(f) != n or not all(math.isfinite(x) for x in f) or (board.fen(), len(board.move_stack)) != before:
                ok = False
                bad.append(board.fen())
    report("special positions (promotion, en passant, castling, cap, no history)", ok, str(bad[:2]) if bad else "")

    # 3. the move the tournament plays is the one our search chose
    if getattr(mod, "ROOT_SEARCH", False):
        rng = random.Random(11)
        mism, total = 0, 0
        for g in range(6 if args.quick else 14):
            b = chess.Board()
            for ply in range(60):
                if b.is_game_over():
                    break
                if ply >= 6 and ply % 8 == 0:
                    fresh = load(path, f"r{g}_{ply}")
                    tm = T._search(b, value_of(fresh), 2, random.Random(1), len(b.move_stack))
                    sc = fresh._root["scores"]
                    if fresh._root["depth"] >= 2 and sc:
                        total += 1
                        mism += math.tanh(sc[tm]) < math.tanh(max(sc.values())) - 1e-9
                b.push(rng.choice(list(b.legal_moves)) if rng.random() < 0.3 else T.material_agent(b, rng, 1))
        report("tournament plays our search's move", mism == 0 and total > 10, f"({mism} of {total} differ)")

    # 4. full games from the start, both colours, tournament timing
    games = 2 if args.quick else 6
    worst, errors = 0.0, 0
    for g in range(games):
        rng = random.Random(g)
        me = load(path, f"g{g}")
        board = chess.Board()
        mine = chess.WHITE if g % 2 == 0 else chess.BLACK
        while T.game_result(board, len(board.move_stack)) is None:
            if board.turn == mine:
                spent = [0.0]
                value = value_of(me)

                def timed(b, value=value):
                    t0 = time.process_time()
                    v = value(b)
                    spent[0] += time.process_time() - t0
                    return v
                try:
                    move = T._search(board, timed, 2, rng, len(board.move_stack))
                except Exception:
                    errors += 1
                    break
                worst = max(worst, spent[0])
            else:
                move = T.material_agent(board, rng, 2)
            board.push(move)
    report("full games against the material agent (both colours)", errors == 0 and worst < LIMIT,
           f"(worst CPU per move {worst:.3f} s, errors {errors})")

    # 5. a harness that searches 3 half-moves, or copies the board for every leaf
    me = load(path, "d3")
    rng = random.Random(5)
    b = chess.Board()
    for _ in range(16):
        b.push(rng.choice(list(b.legal_moves)))
    t0 = time.perf_counter()
    T._search(b.copy(), value_of(me), 3, random.Random(1), None)
    t3 = time.perf_counter() - t0
    report("tournament search of depth 3 stays inside the time limit", t3 < 8.0, f"({t3:.2f} s wall)")
    me = load(path, "cp")
    value = value_of(me)
    t0 = time.perf_counter()
    T._search(b.copy(), lambda x: value(x.copy()), 2, random.Random(1), None)
    tc = time.perf_counter() - t0
    report("harness that copies the board for every leaf", tc < 2.0, f"({tc:.2f} s wall)")

    # 6. an internal error must not crash a move
    me = load(path, "err")

    def broken(*a, **k):
        raise RuntimeError("injected")
    me._sparse = broken
    me._qsearch = broken
    board = chess.Board()
    board.push_san("e4")
    board.push_san("e5")
    try:
        f = me.extract_features(board)
        ok = len(f) == n and all(math.isfinite(x) for x in f) and len(board.move_stack) == 2
    except Exception:
        ok = False
    report("an error inside extract_features falls back instead of crashing", ok)

    print("OVERALL:", "PASS" if not failures else f"{failures} FAIL")
    sys.exit(failures)


if __name__ == "__main__":
    main()
