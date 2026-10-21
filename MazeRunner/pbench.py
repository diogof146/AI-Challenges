"""Paired, noise-robust A/B timing for Maze Runner agents (works while the PC is in use).

    python3 pbench.py BASE CAND [CAND ...] --suite likely,families --aa
    python3 pbench.py hybrid11 hybrid12 --reps 11 --clock thread

Why not bench.py: that one reproduces the tournament metric (wall clock, 5 calls per map,
median, summed). With other programs running, its totals move by 1-3% between runs,
the size of the differences being decided. Here:
* agents alternate call by call on every map, in a freshly shuffled order for every
  round of calls, so a burst of background load hits all of them alike (a fixed cyclic
  order biased an A/A test by 0.6%: each agent inherits a CPU warmed by its predecessor);
* the default clock is this thread's CPU time (time.thread_time_ns, 41 ns steps on
  macOS): time spent descheduled while other programs run is not counted;
* per map we keep the minimum and the median of the calls; candidates are compared
  with the baseline map by map, with 95% bootstrap intervals over the maps and a
  sign test;
* --aa adds an identical copy of the baseline: its "difference" is the noise floor.
Every answer is checked (validate_path, optimal cost, [] when unreachable).
"""

import argparse
import gc
import importlib.util
import math
import os
import random
import statistics
import sys
import time

import mapgen
from bench import SUITES
from common import Maze, check, load_isolated, load_throwaway, oracle_cost, resolve


def fresh_agent(spec, tag):
    """Load an agent file as a new module (so an A/A copy is a distinct function)."""
    path = resolve(spec)
    name = "pb_%s_%s" % (os.path.splitext(os.path.basename(path))[0], tag)
    s = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod.student_agent


def boot_ci(pairs, stat, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(pairs)
    vals = sorted(stat([pairs[rng.randrange(k)] for _ in range(k)]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def sign_p(wins, losses):
    """Two-sided sign test p-value (normal approximation for large n)."""
    n = wins + losses
    if n == 0:
        return 1.0
    z = (abs(wins - losses) - 1) / math.sqrt(n)
    return math.erfc(max(z, 0) / math.sqrt(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+", help="first one is the baseline")
    ap.add_argument("--suite", default="likely,families")
    ap.add_argument("--reps", type=int, default=9, help="calls per agent per map")
    ap.add_argument("--clock", choices=("thread", "perf"), default="thread")
    ap.add_argument("--aa", action="store_true", help="add an identical copy of the baseline")
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--stat", choices=("min", "median"), default="min",
                    help="per-map statistic used for the comparison")
    args = ap.parse_args()

    clock = time.thread_time_ns if args.clock == "thread" else time.perf_counter_ns
    # The first agent module loaded measured 0.2-0.3% slower than identical later copies
    # (whichever copy it was). Load and discard one throwaway copy so no compared agent is first.
    load_throwaway(args.agents[0])
    agents = []
    for i, spec in enumerate(args.agents):
        fn = load_isolated(spec) if args.isolated else fresh_agent(spec, "a%d" % i)
        agents.append((os.path.splitext(os.path.basename(resolve(spec)))[0], fn))
    if args.aa:
        agents.insert(1, (agents[0][0] + "(copy)", fresh_agent(args.agents[0], "aa")))

    cases = []
    for suite in args.suite.split(","):
        for label, grid, costs, s, g in SUITES[suite]():
            cases.append((label, Maze(grid, costs), s, g, oracle_cost(grid, costs, s, g)))

    shuf = random.Random(12345)
    load0 = os.getloadavg()
    na = len(agents)
    tmin = [[0] * len(cases) for _ in agents]
    tmed = [[0] * len(cases) for _ in agents]
    fails = [0] * na
    t_start = time.perf_counter()
    for mi, (label, maze, s, g, opt) in enumerate(cases):
        for a, (name, fn) in enumerate(agents):          # warm-up + correctness, untimed
            path = fn(maze, s, g)
            ok, q, _ = check(maze, s, g, path, opt)
            if not ok or (q is not None and q != 1.0):
                fails[a] += 1
        gc.collect()
        samples = [[] for _ in agents]
        for rep in range(args.reps):
            order = list(range(na))
            shuf.shuffle(order)          # a fixed cyclic order lets each agent inherit a CPU
            for a in order:              # warmed by the one before it (measured: 0.6% A/A bias)
                fn = agents[a][1]
                t0 = clock()
                fn(maze, s, g)
                samples[a].append(clock() - t0)
        for a in range(na):
            tmin[a][mi] = min(samples[a])
            tmed[a][mi] = statistics.median(samples[a])
    elapsed = time.perf_counter() - t_start
    load1 = os.getloadavg()

    use = tmin if args.stat == "min" else tmed
    base = use[0]
    print("Python %s | suite=%s | %d maps | %d calls/agent/map, interleaved | clock=%s | stat=%s"
          % (sys.version.split()[0], args.suite, len(cases), args.reps, args.clock, args.stat))
    print("load average %.2f -> %.2f | %.0f s" % (load0[0], load1[0], elapsed))
    print("%-20s %10s %10s %24s %22s %9s %5s" % (
        "agent", "sum(min)", "sum(med)", "total vs base [95% CI]", "per-map gmean [95% CI]",
        "win/loss", "fails"))
    for a, (name, _) in enumerate(agents):
        cand = use[a]
        pairs = list(zip(cand, base))
        tot = sum(cand) / sum(base)
        tci = boot_ci(pairs, lambda ps: sum(c for c, _ in ps) / sum(b for _, b in ps))
        logs = [math.log(c / b) for c, b in pairs if c > 0 and b > 0]
        gm = math.exp(sum(logs) / len(logs))
        gci = boot_ci(logs, lambda xs: math.exp(sum(xs) / len(xs)))
        wins = sum(1 for c, b in pairs if c < b)
        losses = sum(1 for c, b in pairs if c > b)
        if a == 0:
            print("%-20s %8.3fms %8.3fms %24s %22s %9s %5d" % (
                name, sum(tmin[a]) / 1e6, sum(tmed[a]) / 1e6, "(baseline)", "", "", fails[a]))
        else:
            print("%-20s %8.3fms %8.3fms   %+6.2f%% [%+.2f, %+.2f]  %+6.2f%% [%+.2f, %+.2f] %4d/%-4d %5d   sign p=%.3g" % (
                name, sum(tmin[a]) / 1e6, sum(tmed[a]) / 1e6,
                (tot - 1) * 100, (tci[0] - 1) * 100, (tci[1] - 1) * 100,
                (gm - 1) * 100, (gci[0] - 1) * 100, (gci[1] - 1) * 100,
                wins, losses, fails[a], sign_p(wins, losses)))


if __name__ == "__main__":
    main()
