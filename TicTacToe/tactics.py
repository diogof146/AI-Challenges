"""Tactical test suite: positions where some moves provably lose and others don't.

  python3 tactics.py build --logs runs/a.jsonl,runs/b.jsonl --per-config 15 --solve-time 8
  python3 tactics.py eval --ver v8 --tl 0.5 [--blind]

build: samples positions from game logs, solves every legal move with a long known-k
search (value 0 = proven loss for the mover), keeps positions with both losing and
non-losing moves. eval: fraction of positions where the agent avoids all losing moves.
--blind evaluates the agent without telling it k (it uses its prior), which measures
the belief layer as well as the search.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.join(HERE, "runs", "tactics_suite.json")


def load_ver(ver):
    path = os.path.join(HERE, "agent.py") if ver in (None, "cur") else os.path.join(HERE, "versions", f"agent_{ver}.py")
    spec = importlib.util.spec_from_file_location(f"tac_{ver}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def solve_position(args):
    size, k, cells, me, solve_time = args
    ag = load_ver("cur")
    eng = ag.BeliefEngine(size, size, [k], [1.0])
    eng.load(cells)
    eng.me, eng.me_key, eng.nodes = me, (eng.zob_me if me == 2 else 0), 0
    moves = [i for i in range(size * size) if cells[i] == 0]
    vals, depth_of = {}, {}
    per = solve_time / max(1, len(moves))
    for m in moves:
        best = None
        depth_of[m] = None
        # iterative deepening per move until per-move time is used
        t_end = time.perf_counter() + per
        for d in range(1, size * size + 1):
            eng.load(cells)
            eng.deadline = t_end
            try:
                best = eng.child_value(m, me, 0, d - 1, -ag.INF, ag.INF)
            except ag._Timeout:
                break
            if best <= 1e-9 or best >= 3 - 1e-9:
                depth_of[m] = d
                break
        vals[m] = best
    return size, k, cells, me, vals, depth_of


def build(a):
    rnd = random.Random(1)
    pos = []
    for log in a.logs.split(","):
        for line in open(log):
            g = json.loads(line)
            if g["k"] < 4:
                continue
            board = [0] * (g["size"] ** 2)
            for i, (p, r, c) in enumerate(g["moves"]):
                me = 1 if p == "X" else 2
                if 4 <= i <= len(g["moves"]) - 2:
                    pos.append((g["size"], g["k"], list(board), me))
                board[r * g["size"] + c] = me
    rnd.shuffle(pos)
    seen, tasks, per = set(), [], {}
    for size, k, cells, me in pos:
        key = (size, k, tuple(cells), me)
        if key in seen or per.get((size, k), 0) >= a.per_config * 6:
            continue
        seen.add(key)
        per[(size, k)] = per.get((size, k), 0) + 1
        tasks.append((size, k, cells, me, a.solve_time))
    print(f"solving {len(tasks)} candidate positions...", flush=True)
    suite, kept = [], {}
    with Pool(os.cpu_count() or 1) as pool:
        for size, k, cells, me, vals, depth_of in pool.imap_unordered(solve_position, tasks):
            known = {m: v for m, v in vals.items() if v is not None}
            if len(known) < len(vals):
                continue  # some move unresolved: don't trust this position
            losing = [m for m, v in known.items() if v <= 1e-9]
            good = [m for m, v in known.items() if v > 1e-9]
            # interesting = some moves lose, some don't, and at least two moves lose
            deep = [m for m in losing if (depth_of.get(m) or 0) >= a.min_depth]
            if good and deep and kept.get((size, k), 0) < a.per_config:
                kept[(size, k)] = kept.get((size, k), 0) + 1
                suite.append({"size": size, "k": k, "cells": cells, "me": me,
                              "good": sorted(good), "losing": sorted(losing),
                              "deep": sorted(deep)})
    json.dump(suite, open(SUITE, "w"))
    print(f"kept {len(suite)} positions: {kept}")


def eval_one(args):
    ver, item, tl, blind = args
    ag = load_ver(ver)
    ag.USE_FRAME_PROBE = False
    n = item["size"]
    sym = {0: " ", 1: "X", 2: "O"}
    board = [[sym[item["cells"][r * n + c]] for c in range(n)] for r in range(n)]
    p = "X" if item["me"] == 1 else "O"
    r, c = ag.choose_move(board, p, time_limit=tl, k_override=None if blind else item["k"])
    return (r * n + c) not in item["losing"], item["size"], item["k"]


def evaluate(a):
    suite = json.load(open(SUITE))
    tasks = [(a.ver, it, a.tl, a.blind) for it in suite]
    res = {}
    with Pool(os.cpu_count() or 1) as pool:
        for ok, size, k in pool.imap_unordered(eval_one, tasks):
            t = res.setdefault(f"{size}:{k}", [0, 0])
            t[0] += ok
            t[1] += 1
    tot = sum(v[0] for v in res.values()), sum(v[1] for v in res.values())
    print(f"{a.ver} tl={a.tl} blind={a.blind}: {tot[0]}/{tot[1]}  " +
          "  ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(res.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--logs", required=True)
    b.add_argument("--per-config", type=int, default=15)
    b.add_argument("--solve-time", type=float, default=8.0)
    b.add_argument("--min-depth", type=int, default=5, help="keep positions with a loss needing this depth")
    e = sub.add_parser("eval")
    e.add_argument("--ver", default="cur")
    e.add_argument("--tl", type=float, default=0.5)
    e.add_argument("--blind", action="store_true")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else evaluate(a)
