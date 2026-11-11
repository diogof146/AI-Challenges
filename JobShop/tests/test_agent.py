"""Safety suite for a solver file (not part of the submission).

    python3 tests/test_agent.py JobShopMH.py
    python3 tests/test_agent.py approaches/ts3.py --quick

Every case runs in a fresh interpreter that imports the file and calls student_solver, like the
classroom evaluator: odd sizes (1x1, one job, one machine, 20x15, 100x20), tiny, zero and negative
time limits, all three classroom seeds, input mutation, a tuple-free list of plain ints, the
official validator, and the call must return before time_limit (+ 10 ms) runs out.
"""

import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import JobShopMH_original as official  # noqa: E402

CHILD = r"""
import copy, importlib.util, json, sys, time
problem = json.loads(sys.stdin.read())
sys.path.insert(0, sys.argv[2])
spec = importlib.util.spec_from_file_location("solver_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
before = copy.deepcopy(problem)
t = time.perf_counter()
out = mod.student_solver(problem, seed=int(sys.argv[3]), time_limit=float(sys.argv[4]))
t = time.perf_counter() - t
ok = type(out) is list and all(type(j) is int for j in out)
print(json.dumps({"out": out if ok else None, "type": type(out).__name__, "call": t,
                  "mutated": before != problem}))
"""


def random_problem(rng, n, m, hi=99):
    jobs = []
    for _ in range(n):
        order = list(range(m))
        rng.shuffle(order)
        jobs.append([[mc, rng.randint(1, hi)] for mc in order])
    return {"name": "r%dx%d" % (n, m), "num_jobs": n, "num_machines": m, "jobs": jobs}


def run(path, problem, seed, limit, python=sys.executable):
    res = subprocess.run([python, "-c", CHILD, path, HERE, str(seed), repr(limit)],
                         input=json.dumps(problem), capture_output=True, text=True, timeout=30)
    if res.returncode != 0 or not res.stdout.strip():
        return "crash: " + res.stderr[-400:], None
    data = json.loads(res.stdout.strip().splitlines()[-1])
    if data["mutated"]:
        return "input mutated", None
    if data["out"] is None:
        return "returned %s, not a list of ints" % data["type"], None
    rep = official.validate_solution(problem, data["out"])
    if not rep["valid"]:
        return "invalid: %s" % rep["errors"], None
    if data["call"] > max(limit, 0) + 0.010:
        return "too slow: %.3f s for time_limit %.3f" % (data["call"], limit), rep["makespan"]
    return "", rep["makespan"]


def main():
    path = os.path.abspath(sys.argv[1])
    quick = "--quick" in sys.argv
    python = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--python=")), sys.executable)
    rng = random.Random(2026)
    cases = []
    for name in ["tiny3x3", "workshop6x6", "ta01", "ta11"]:
        p = official.load_instance(os.path.join(HERE, "instances", name + ".txt"))
        for seed in (7, 42, 2026):
            cases.append((p, seed, 0.3 if quick else 1.5))
    for n, m in [(1, 1), (1, 5), (5, 1), (2, 2), (3, 20), (20, 3), (20, 15), (15, 15), (100, 20), (30, 10)]:
        cases.append((random_problem(rng, n, m), 1, 0.3))
    for n, m in [(10, 10), (20, 15)]:
        p = random_problem(rng, n, m)
        for limit in (0.0, -1.0, 0.001, 0.01, 0.05):
            cases.append((p, 3, limit))
    small = random_problem(rng, 4, 4, hi=5)
    cases.append((small, 0, 0.2))
    cases.append(({"name": "dur1", "num_jobs": 6, "num_machines": 6,
                   "jobs": [[[mc, 1] for mc in rng.sample(range(6), 6)] for _ in range(6)]}, 5, 0.2))
    if not quick:
        for k in range(30):
            n, m = rng.randint(3, 20), rng.randint(3, 15)
            cases.append((random_problem(rng, n, m, hi=rng.choice([10, 30, 99])), k, 0.4))
    bad = 0
    for p, seed, limit in cases:
        err, ms = run(path, p, seed, limit, python)
        if err:
            bad += 1
            print("FAIL %s seed %d limit %s: %s" % (p["name"], seed, limit, err))
    print("%s: %d cases, %d failures (%s)" % (os.path.basename(path), len(cases), bad, os.path.basename(python)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
