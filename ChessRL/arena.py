"""Games between agents in tournament conditions.

An agent is a .py file with extract_features(board) and WEIGHTS, loaded the
way the tournament loads a submission. Moves come from the teacher's own
_search (depth 2), games stop at 80 plies with the 3-point adjudication, and
the CPU time spent inside extract_features is measured for every move.

    python arena.py ChessRL.py agents/material.py --pairs 40
    python arena.py ChessRL.py agents/*.py --gauntlet --pairs 20 --out results/run.json

Each opening is played twice with colours swapped. "random" is a built-in
agent that plays a random legal move, and "stockfish:ELO[:SECONDS]" is Stockfish
limited to that Elo (1320 is its weakest), SECONDS per move (default 0.1).
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from multiprocessing import Pool

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ChessRL_original as T  # noqa: E402  (the teacher's search and rules)

CPU_LIMIT = 2.0
WALL_LIMIT = 8.0

OPENINGS = [
    "",
    "e4 e5 Nf3 Nc6 Bc4 Bc5", "e4 e5 Nf3 Nc6 Bc4 Nf6", "e4 e5 Nf3 Nc6 Bb5 a6", "e4 e5 Nf3 Nc6 Bb5 Nf6",
    "e4 e5 Nf3 Nc6 d4 exd4", "e4 e5 Nf3 Nf6 Nxe5 d6", "e4 e5 Nf3 d6 d4 Nf6", "e4 e5 Nc3 Nf6",
    "e4 e5 f4 exf4", "e4 e5 Nf3 Nc6 Nc3 Nf6", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6", "e4 c5 Nf3 Nc6 d4 cxd4",
    "e4 c5 Nf3 e6", "e4 c5 c3", "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6", "e4 e6 d4 d5 Nc3 Nf6",
    "e4 e6 d4 d5 e5 c5", "e4 c6 d4 d5 Nc3 dxe4", "e4 c6 d4 d5 e5 Bf5", "e4 d5 exd5 Qxd5 Nc3 Qa5",
    "e4 d6 d4 Nf6 Nc3 g6", "e4 Nf6 e5 Nd5", "e4 g6 d4 Bg7", "d4 d5 c4 e6 Nc3 Nf6", "d4 d5 c4 dxc4 Nf3 Nf6",
    "d4 d5 c4 c6 Nf3 Nf6", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6", "d4 Nf6 c4 e6 Nc3 Bb4", "d4 Nf6 c4 e6 Nf3 b6",
    "d4 Nf6 c4 g6 Nc3 d5", "d4 Nf6 c4 c5 d5 e6", "d4 f5 g3 Nf6", "d4 d5 Bf4 Nf6 e3 e6", "c4 e5 Nc3 Nf6",
    "c4 c5 Nf3 Nc6", "Nf3 d5 g3 Nf6", "f4 d5 Nf3 Nf6", "d4 Nf6 c4 e6 g3 d5", "d4 Nf6 Bg5 e6",
    "d4 d5 Nf3 Nf6 e3 e6",
]


def opening_moves(line: str) -> list[str]:
    board = chess.Board()
    out = []
    for san in line.split():
        move = board.parse_san(san)
        out.append(move.uci())
        board.push(move)
    return out


def load_agent(spec: str):
    """(extract_features, weights) of an agent, or None for the random agent.

    spec is a file path, optionally followed by +NAME=value settings that are
    applied to the module after loading (e.g. agent.py+ROOT_SEARCH=False).
    """
    if spec == "random":
        return None
    path, *settings = spec.split("+")
    path = os.path.abspath(path)
    name = "agent_" + re.sub(r"\W", "_", os.path.relpath(spec, HERE))
    module = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(module)
    module.loader.exec_module(mod)
    for setting in settings:
        key, value = setting.split("=", 1)
        setattr(mod, key, ast.literal_eval(value))
    return mod.extract_features, list(mod.WEIGHTS)


_cache: dict = {}
_engines: dict = {}


def stockfish(spec: str):
    """(engine, limit) for a 'stockfish:ELO[:SECONDS]' spec, one engine per worker process."""
    if spec not in _engines:
        import chess.engine
        parts = spec.split(":")
        elo = int(parts[1]) if len(parts) > 1 else 1320
        seconds = float(parts[2]) if len(parts) > 2 else 0.1
        engine = chess.engine.SimpleEngine.popen_uci("stockfish", setpgrp=True)
        options = {"Threads": 1, "Hash": 16}
        if elo < 3190:
            options.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
        engine.configure(options)
        _engines[spec] = (engine, chess.engine.Limit(time=seconds))
    return _engines[spec]


def agent(spec: str):
    if spec not in _cache:
        _cache[spec] = load_agent(spec)
    return _cache[spec]


def end_reason(board: chess.Board, plies: int) -> str:
    if board.is_checkmate():
        return "mate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "material"
    if board.is_fifty_moves():
        return "fifty"
    if board.is_repetition(3):
        return "repetition"
    return "cap"


def play(job):
    """One game; returns a record with the result from White's point of view."""
    white, black, line, seed = job
    rng = random.Random(seed)
    board = chess.Board()
    for uci in line:
        board.push(chess.Move.from_uci(uci))
    specs = {chess.WHITE: white, chess.BLACK: black}
    cpu = {chess.WHITE: [], chess.BLACK: []}
    wall = {chess.WHITE: [], chess.BLACK: []}
    z, reason = None, None
    while z is None:
        z = T.game_result(board, len(board.move_stack))
        if z is not None:
            reason = end_reason(board, len(board.move_stack))
            break
        side = board.turn
        if specs[side].startswith("stockfish"):
            engine, limit = stockfish(specs[side])
            board.push(engine.play(board, limit).move)
            continue
        a = agent(specs[side])
        if a is None:
            board.push(rng.choice(list(board.legal_moves)))
            continue
        features, weights = a
        spent = [0.0]

        def value(b, features=features, weights=weights):
            if b.is_checkmate():
                return -1.0 if b.turn == chess.WHITE else 1.0
            t0 = time.process_time()
            f = features(b)
            spent[0] += time.process_time() - t0
            return math.tanh(float(np.dot(weights, f)))

        fen = board.fen()
        t0 = time.perf_counter()
        try:
            move = T._search(board, value, T.TOURNAMENT_DEPTH, rng, len(board.move_stack))
        except Exception as exc:  # a crash loses the game
            z, reason = (-1.0 if side == chess.WHITE else 1.0), f"crash: {exc!r}"[:200]
            break
        wall[side].append(time.perf_counter() - t0)
        cpu[side].append(spent[0])
        if board.fen() != fen:
            z, reason = (-1.0 if side == chess.WHITE else 1.0), "board changed"
            break
        board.push(move)
    return {
        "white": white, "black": black, "seed": seed, "opening": line, "z": z, "reason": reason,
        "plies": len(board.move_stack), "moves": [m.uci() for m in board.move_stack[len(line):]],
        "cpu_white": cpu[chess.WHITE], "cpu_black": cpu[chess.BLACK],
        "wall_white": wall[chess.WHITE], "wall_black": wall[chess.BLACK],
    }


def short(spec: str) -> str:
    path, *settings = spec.split("+")
    parts = os.path.normpath(path).split(os.sep)
    name = "/".join(parts[-2:]) if parts[-1] == "ChessRL.py" else parts[-1]
    return "+".join([name.replace("/ChessRL.py", ""), *settings])


def elo(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / score - 1.0)


def summarise(games: list[dict], me: str, opp: str) -> dict:
    pts, w, d, l, cpu, wall, over = [], 0, 0, 0, [], [], 0
    reasons: dict = {}
    for g in games:
        if {g["white"], g["black"]} != {me, opp} or (me == opp):
            continue
        sign = 1.0 if g["white"] == me else -1.0
        s = sign * g["z"]
        w += s > 0
        d += s == 0
        l += s < 0
        pts.append((s + 1) / 2)
        mine_cpu = g["cpu_white"] if g["white"] == me else g["cpu_black"]
        mine_wall = g["wall_white"] if g["white"] == me else g["wall_black"]
        cpu += mine_cpu
        wall += mine_wall
        over += sum(c > CPU_LIMIT for c in mine_cpu) + sum(t > WALL_LIMIT for t in mine_wall)
        key = g["reason"] if not g["reason"].startswith("crash") else "crash"
        reasons[key] = reasons.get(key, 0) + 1
    n = len(pts)
    if not n:
        return {}
    mean = sum(pts) / n
    sd = (sum((p - mean) ** 2 for p in pts) / max(n - 1, 1)) ** 0.5
    half = 1.96 * sd / math.sqrt(n)
    cpu_sorted = sorted(cpu) or [0.0]
    return {
        "me": me, "opp": opp, "games": n, "w": w, "d": d, "l": l, "score": 100 * mean,
        "elo": elo(mean), "elo_lo": elo(mean - half), "elo_hi": elo(mean + half),
        "cpu_avg": sum(cpu) / max(len(cpu), 1), "cpu_p99": cpu_sorted[int(0.99 * (len(cpu_sorted) - 1))],
        "cpu_max": cpu_sorted[-1], "wall_max": max(wall or [0.0]), "over_limit": over, "reasons": reasons,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", nargs="+", help="agent files (or 'random')")
    ap.add_argument("--pairs", type=int, default=len(OPENINGS), help="openings per pairing (x2 games)")
    ap.add_argument("--gauntlet", action="store_true", help="first agent against each of the others only")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="write every game to this JSON file")
    args = ap.parse_args()

    names = args.agents
    if args.gauntlet:
        pairings = [(names[0], o) for o in names[1:]]
    else:
        pairings = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    lines = [opening_moves(OPENINGS[i % len(OPENINGS)]) for i in range(args.pairs)]
    jobs = []
    for a, b in pairings:
        for i, line in enumerate(lines):
            seed = args.seed * 1_000_003 + i
            jobs.append((a, b, line, seed))
            jobs.append((b, a, line, seed + 500_000))
    t0 = time.time()
    with Pool(args.workers) as pool:
        games = list(pool.imap_unordered(play, jobs, chunksize=1))
    print(f"{len(games)} games in {time.time() - t0:.0f} s ({args.workers} workers)")
    rows = [summarise(games, a, b) for a, b in pairings]
    for r in rows:
        if not r:
            continue
        print(f"{short(r['me']):>34} vs {short(r['opp']):<34} "
              f"{r['w']:3d}/{r['d']:3d}/{r['l']:3d}  {r['score']:5.1f}%  "
              f"Elo {r['elo']:+5.0f} [{r['elo_lo']:+5.0f}, {r['elo_hi']:+5.0f}]  "
              f"cpu avg {r['cpu_avg']:.3f} p99 {r['cpu_p99']:.3f} max {r['cpu_max']:.3f}  "
              f"over {r['over_limit']}  {r['reasons']}")
        opp = summarise(games, r["opp"], r["me"])
        if opp.get("over_limit"):
            print(f"{'':>34}    ({short(r['opp'])} went over the time limit {opp['over_limit']} times)")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "summary": rows, "games": games}, fh)


if __name__ == "__main__":
    main()
