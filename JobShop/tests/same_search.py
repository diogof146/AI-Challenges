"""Check that two solver files run exactly the same search (not part of the submission).

    python3 tests/same_search.py approaches/sub7.py JobShopMH.py
    python3 tests/same_search.py approaches/sub7.py JobShopMH.py --suite ta,classic --iters 4000,25000

A change that should only make the code faster must not change the search. Both files get a fake
clock that advances 5 ms per call, so the search loop (which reads the clock once per iteration)
runs exactly the same number of iterations in both. They pass when the returned sequences decode
to the same schedule and the random generators end in the same state, for every instance, seed and
number of iterations (at least 40).
"""

import argparse
import importlib.util
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402


STEP = 0.005  # seconds per look at the clock: below the gaps that make the search stop earlier


class FakeClock:
    """perf_counter() returns 0, STEP, 2 * STEP, ...: the search stops 50 ms before time_limit, so
    time_limit = (K + 0.5) * STEP + 0.05 gives exactly K iterations."""

    def __init__(self):
        self.calls = 0

    def perf_counter(self):
        self.calls += 1
        return (self.calls - 1) * STEP


class RandomSpy:
    """Stands in for the random module inside a solver and remembers the generators it creates."""

    def __init__(self):
        self.made = []

    def Random(self, *args):
        self.made.append(random.Random(*args))
        return self.made[-1]

    def __getattr__(self, name):
        return getattr(random, name)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fingerprint(mod, problem, seed, iterations):
    """(makespan, start time of every operation, final state of the random generators)."""
    spy = RandomSpy()
    # the solver may use the module-level names or import the modules itself
    mod.time = sys.modules["time"] = FakeClock()
    mod.random = sys.modules["random"] = spy
    try:
        seq = mod.student_solver(problem, seed=seed, time_limit=(iterations + 0.5) * STEP + 0.05)
    finally:
        mod.time = sys.modules["time"] = time
        mod.random = sys.modules["random"] = random
    makespan, records = common.official.decode_sequence(problem, seq)
    starts = sorted((r["job"], r["operation"], r["start"]) for r in records)
    return makespan, starts, [g.getstate() for g in spy.made]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--suite", default="public")
    ap.add_argument("--seeds", default="7,42,2026")
    ap.add_argument("--iters", default="3000,30000")
    args = ap.parse_args()
    old, new = load(args.old, "old_solver"), load(args.new, "new_solver")
    runs = bad = 0
    t0 = time.time()
    for name, path in common.suite(args.suite):
        problem = common.official.load_instance(path)
        for seed in map(int, args.seeds.split(",")):
            for iterations in map(int, args.iters.split(",")):
                a = fingerprint(old, problem, seed, iterations)
                b = fingerprint(new, problem, seed, iterations)
                runs += 1
                if a != b:
                    bad += 1
                    print("DIFFERENT %s seed %d after %d iterations: makespan %d vs %d, %s schedule, "
                          "%s random state" % (name, seed, iterations, a[0], b[0],
                                               "same" if a[1] == b[1] else "other",
                                               "same" if a[2] == b[2] else "other"))
    print("%d runs compared, %d different (%.0f s)" % (runs, bad, time.time() - t0))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
