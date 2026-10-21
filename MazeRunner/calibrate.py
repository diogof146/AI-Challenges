"""Collect per-map timings of several agents on a broad random map set, for
choosing a dispatch rule between them (not part of the submission).

Timing: calls interleaved across agents (order rotated), this thread's CPU time,
minimum per map (robust while other programs run); medians are stored too.

    python3 calibrate.py collect --seed 1 --n 600 A B C      # -> results/calib_<seed>_<python>[_tag].json
    python3 calibrate.py analyze results/calib_1_3.14.json    # best single agent, oracle, rules
"""

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time

import mapgen
from common import Maze, load_agent, load_throwaway, oracle_cost


def random_map(rng):
    shape = rng.choice([(50, 50)] * 8 + [(40, 60), (60, 40), (30, 70), (64, 48), (45, 55),
                                         (25, 100), (20, 20), (35, 35), (80, 80), (100, 100)])
    R, C = shape
    fam = rng.choices(["open", "maze", "braided", "wide", "rooms", "prim", "kruskal", "division",
                       "bintree", "cave", "carved"], [10, 2, 2, 1, 1, 1, 1, 1, 0.5, 1, 1])[0]
    kw = {}
    if fam == "open":
        kw["p"] = rng.choice([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
    elif fam == "braided":
        kw["open_frac"] = rng.choice([0.05, 0.15, 0.3, 0.5])
    elif fam == "wide":
        kw["width"] = rng.choice([2, 3])
    elif fam == "rooms":
        kw["room"] = rng.randint(4, 12)
        kw["doors"] = rng.randint(1, 3)
    elif fam == "cave":
        kw["fill"] = rng.choice([0.40, 0.45, 0.48])
    elif fam == "carved":
        kw["p"] = rng.choice([0.3, 0.35, 0.4, 0.45])
    kw["cost"] = rng.choice(["uniform"] * 4 + ["terrain", "cheap", "dear", "flat1"])
    kw["ends"] = rng.choice(["random"] * 4 + ["corners", "corners", "near", "far"])
    if rng.random() < 0.1:
        kw["unreach"] = rng.choice(["goal_pocket", "start_pocket", "split"])
    return fam, R, C, kw


def collect(args):
    rng = random.Random(args.seed)
    # the first agent module loaded measures 0.2-0.3% slow (see pbench.py): load a throwaway first
    load_throwaway(args.agents[0])
    agents = [(a, load_agent(a)) for a in args.agents]
    rows = []
    clock = time.thread_time_ns
    for i in range(args.n):
        fam, R, C, kw = random_map(rng)
        try:
            _, grid, costs, s, g = mapgen.make_case(rng, fam, R, C, **kw)
        except ValueError:
            continue
        maze = Maze(grid, costs)
        opt = oracle_cost(grid, costs, s, g)
        row = {"fam": fam, "kw": kw, "R": R, "C": C, "s": s, "g": g, "opt": opt,
               "walls": sum(map(sum, grid)) / (R * C),
               "manh": abs(s[0] - g[0]) + abs(s[1] - g[1]),
               "free": R * C - sum(map(sum, grid)),
               "comp_s": len(mapgen.component(grid, s)), "comp_g": len(mapgen.component(grid, g)),
               "t": {}}
        for name, fn in agents:             # untimed warm-up
            fn(maze, s, g)
        gc.collect()
        samples = {name: [] for name, _ in agents}
        for rep in range(args.reps):        # calls interleaved across agents, order rotated:
            k = (i + rep) % len(agents)     # bursts of background load hit all alike
            for name, fn in agents[k:] + agents[:k]:
                t0 = clock()
                fn(maze, s, g)
                samples[name].append(clock() - t0)
        for name, _ in agents:
            row["t"][name] = min(samples[name]) / 1e9          # this thread's CPU time
            row.setdefault("med", {})[name] = statistics.median(samples[name]) / 1e9
        rows.append(row)
    out = os.path.join("results", "calib_%d_%d.%d%s.json" % (args.seed, *sys.version_info[:2],
                                                            "_" + args.tag if args.tag else ""))
    with open(out, "w") as f:
        json.dump({"python": sys.version, "agents": args.agents, "rows": rows}, f)
    print("saved", out, len(rows), "maps")


def analyze(args):
    with open(args.file) as f:
        data = json.load(f)
    rows, agents = data["rows"], data["agents"]
    tot = {a: sum(r["t"][a] for r in rows) for a in agents}
    oracle = sum(min(r["t"].values()) for r in rows)
    print("python", data["python"].split()[0], "|", len(rows), "maps")
    for a in sorted(agents, key=tot.get):
        wins = sum(1 for r in rows if min(r["t"], key=r["t"].get) == a)
        print("  %-14s %8.2f ms  wins %d" % (a, tot[a] * 1000, wins))
    print("  %-14s %8.2f ms" % ("oracle", oracle * 1000))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("agents", nargs="+")
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--n", type=int, default=600)
    c.add_argument("--reps", type=int, default=7, help="interleaved calls per agent per map")
    c.add_argument("--tag", default="")
    a = sub.add_parser("analyze")
    a.add_argument("file")
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else analyze(args)


if __name__ == "__main__":
    main()
