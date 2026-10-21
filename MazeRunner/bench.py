"""Tournament-style timing for Maze Runner agents.

    python3 bench.py ref_ucs dial_first bitpar             # likely suite, 3 rounds
    python3 bench.py --suite families --rounds 5 A B C
    python3 bench.py --suite stress A B
    python3 bench.py --isolated maze.py                     # function compiled alone

Like the tournament: perf_counter around each call, 5 calls per map, the median per
map, summed over the maps. Each call's answer is also checked (solved + optimal).
Candidates take turns on every map (rotating order); gc.collect() runs between
candidates, outside the timed region. Per-map numbers go to results/*.json.
"""

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict

import mapgen
from common import Maze, check, load_agent, load_isolated, oracle_cost, resolve

SUITES = {
    "likely": lambda: mapgen.likely_suite(1),
    "likely2": lambda: mapgen.likely_suite(101),
    "families": lambda: mapgen.family_suite(2),
    "families2": lambda: mapgen.family_suite(202),
    "stress": lambda: mapgen.stress_suite(3),
    "generators": lambda: mapgen.generators_suite(4),
}


class MethodsOnly:
    """A maze that exposes only the public methods (and the size), like a platform
    that wants the agent to use neighbors() / move_cost()."""

    def __init__(self, maze):
        self._m = maze
        self.rows, self.cols = maze.rows, maze.cols

    def is_free(self, pos):
        return self._m.is_free(pos)

    def neighbors(self, pos):
        return self._m.neighbors(pos)

    def move_cost(self, a, b):
        return self._m.move_cost(a, b)


def features(grid, costs, s, g, optimal):
    R, C = len(grid), len(grid[0])
    walls = sum(map(sum, grid))
    return {"R": R, "C": C, "walls": walls / (R * C),
            "manhattan": abs(s[0] - g[0]) + abs(s[1] - g[1]),
            "optimal": optimal}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--suite", default="likely", help=",".join(SUITES))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--methods-only-maze", action="store_true",
                    help="pass a wrapper exposing only is_free/neighbors/move_cost/rows/cols "
                         "(a platform that enforces the methods)")
    args = ap.parse_args()

    agents = []
    for spec in args.agents:
        fn = load_isolated(spec) if args.isolated else load_agent(spec)
        name = os.path.splitext(os.path.basename(resolve(spec)))[0]
        agents.append((name, fn))

    cases = []
    for suite in args.suite.split(","):
        for label, grid, costs, s, g in SUITES[suite]():
            opt = oracle_cost(grid, costs, s, g)
            maze = Maze(grid, costs)
            if args.methods_only_maze:
                maze = MethodsOnly(maze)
            cases.append((label, maze, s, g, opt, features(grid, costs, s, g, opt)))

    # times[agent][map] = list of per-round medians
    times = defaultdict(lambda: defaultdict(list))
    failures = defaultdict(list)
    perf = time.perf_counter
    for rnd in range(args.rounds):
        for mi, (label, maze, s, g, opt, _) in enumerate(cases):
            k = (mi + rnd) % len(agents)
            order = agents[k:] + agents[:k]
            for name, fn in order:
                gc.collect()
                ts = []
                for _ in range(args.reps):
                    t0 = perf()
                    try:
                        path = fn(maze, s, g)
                    except Exception as e:  # noqa: BLE001
                        path = e
                    ts.append(perf() - t0)
                    if isinstance(path, Exception):
                        solved, q, msg = False, 0.0, "raised %r" % path
                    else:
                        solved, q, msg = check(maze, s, g, path, opt)
                    if not solved or (q is not None and q != 1.0):
                        failures[name].append((label, mi, msg))
                times[name][mi].append(statistics.median(ts))
        if not args.quiet:
            print("round %d/%d done" % (rnd + 1, args.rounds), file=sys.stderr)

    # per-map value = median over rounds of the per-round medians
    per_map = {name: [statistics.median(times[name][mi]) for mi in range(len(cases))]
               for name, _ in agents}
    round_totals = {name: [sum(times[name][mi][r] for mi in range(len(cases)))
                           for r in range(args.rounds)] for name, _ in agents}
    totals = {name: sum(v) for name, v in per_map.items()}
    best = min(totals.values())

    fams = sorted({c[0].split("/")[-1] for c in cases})
    by_fam = {name: defaultdict(float) for name, _ in agents}
    for name, _ in agents:
        for mi, c in enumerate(cases):
            by_fam[name][c[0].split("/")[-1]] += per_map[name][mi]

    print("\nPython %s | %s | suite=%s | %d maps | %d reps x %d rounds" % (
        sys.version.split()[0], platform.machine(), args.suite, len(cases), args.reps, args.rounds))
    print("%-22s %10s %8s %10s %10s %6s" % ("agent", "total ms", "vs best", "worst ms", "rounds±", "fails"))
    for name, _ in sorted(agents, key=lambda a: totals[a[0]]):
        rt = round_totals[name]
        spread = (max(rt) - min(rt)) / 2 * 1000
        print("%-22s %10.3f %7.2fx %10.3f %10.3f %6d" % (
            name, totals[name] * 1000, totals[name] / best, max(per_map[name]) * 1000,
            spread, len(failures[name])))
    if len(fams) > 1:
        print("\nper family (ms, sum of per-map medians):")
        names = [a[0] for a in sorted(agents, key=lambda a: totals[a[0]])]
        print("%-16s" % "family" + "".join("%14s" % n[:13] for n in names))
        for f in fams:
            row = [by_fam[n][f] * 1000 for n in names]
            lo = min(row)
            print("%-16s" % f[:16] + "".join(
                ("%13.3f*" if v == lo else "%13.3f ") % v for v in row))
    for name, _ in agents:
        if failures[name]:
            print("\nFAILURES %s: %d, first: %s" % (name, len(failures[name]), failures[name][:3]))

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                   "bench_%s_%s.json" % (args.suite.replace(",", "+"),
                                                         time.strftime("%Y%m%d_%H%M%S")))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"python": sys.version, "suite": args.suite, "reps": args.reps,
                   "rounds": args.rounds,
                   "maps": [{"label": c[0], **c[5]} for c in cases],
                   "per_map": per_map, "totals": totals,
                   "failures": {k: v for k, v in failures.items()}}, f)
    if not args.quiet:
        print("\nsaved", os.path.relpath(out))


if __name__ == "__main__":
    main()
