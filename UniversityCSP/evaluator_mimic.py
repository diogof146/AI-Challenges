"""Mimic the classroom evaluator (not part of the submission).

    python3 evaluator_mimic.py UniversityCSP.py --suite huge --limit 40 --python python3.14

For every case: a fresh interpreter process imports the submission file, calls
student_scheduler(problem) on a JSON copy of the case and prints the result; the parent kills it
after 5 seconds. The total wall time (interpreter start + import + call) is what the 5-second limit
covers. Reports validity through the official validator, input mutation, and the time
distribution.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import bench
import common

CHILD = r"""
import copy, importlib.util, json, sys, time
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location("submission_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
t1 = time.perf_counter()
problem = json.load(open(sys.argv[2]))
before = copy.deepcopy(problem)
out = mod.student_scheduler(problem)
t2 = time.perf_counter()
print(json.dumps({"out": {k: list(v) for k, v in out.items()}, "import": t1 - t0, "call": t2 - t1,
                  "mutated": before != problem}))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--suite", default="huge")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=float, default=5.0)
    args = ap.parse_args()
    items = []
    for s in args.suite.split(","):
        items += bench.load_suite(s)[:args.limit] if s != "public" else bench.load_suite(s)
    path = os.path.abspath(args.submission)
    worst, invalid, timeouts, mutated = 0.0, 0, 0, 0
    totals = []
    excess = 0
    with tempfile.TemporaryDirectory() as tmp:
        for k, (problem, opt) in enumerate(items):
            pfile = os.path.join(tmp, "case%d.json" % k)
            with open(pfile, "w") as f:
                json.dump(problem, f)
            t0 = time.perf_counter()
            try:
                res = subprocess.run([args.python, "-c", CHILD, path, pfile], capture_output=True,
                                     text=True, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timeouts += 1
                print("  TIMEOUT case %d" % k)
                continue
            total = time.perf_counter() - t0
            totals.append(total)
            worst = max(worst, total)
            try:
                data = json.loads(res.stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                invalid += 1
                print("  CRASH case %d: %s" % (k, res.stderr[-500:]))
                continue
            out = {cid: (v[0], v[1]) for cid, v in data["out"].items()}
            rep = common.validate_schedule(problem, out)
            mutated += data["mutated"]
            if not rep["valid"]:
                invalid += 1
                print("  INVALID case %d: %s" % (k, rep["errors"][:2]))
            else:
                excess += rep["penalty"] - opt
    totals.sort()
    print("%s on %s (%d cases, %s): invalid %d, timeouts %d, mutated %d, excess %d | total wall "
          "time per case: median %.3fs, p95 %.3fs, max %.3fs" % (
              os.path.basename(path), args.suite, len(items), os.path.basename(args.python), invalid,
              timeouts, mutated, excess, totals[len(totals) // 2], totals[int(len(totals) * 0.95)],
              worst))


if __name__ == "__main__":
    main()
