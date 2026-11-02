"""Compare several submission files the way the classroom does (not part of the submission).

    python3 compare.py UniversityCSP.py ../their_file.py --suite public,likely,v_likely --limit 40
    python3 compare.py UniversityCSP.py a.py b.py --suite public --repeat 20

Every (file, case) runs in a fresh interpreter: import the file, deep-copy the case, time the
student_scheduler(problem) call with perf_counter (as the starter's main() does), and the parent
kills it after --timeout seconds (the classroom limit covers import + call). The parent checks
the result with the official validate_schedule from UniversityCSP_original.py, detects input
mutation, and compares the penalty with the CP-SAT optimum. The first file is the reference
for the head-to-head columns. Rows go to results/compare_<suites>.json.

Runs are sequential by default (--workers 1) so the times are comparable; --repeat N calls the
scheduler N more times in the same process and reports the fastest call as well.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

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
err = None
try:
    t2 = time.perf_counter()
    out = mod.student_scheduler(problem)
    call = time.perf_counter() - t2
except Exception as e:
    out, call, err = {}, time.perf_counter() - t2, "%s: %s" % (type(e).__name__, e)
mutated = before != problem
again = []
for _ in range(int(sys.argv[3])):
    p = copy.deepcopy(before)
    t3 = time.perf_counter()
    mod.student_scheduler(p)
    again.append(time.perf_counter() - t3)
try:
    out = {str(k): list(v) for k, v in out.items()} if isinstance(out, dict) else {"__bad__": repr(out)[:200]}
except Exception as e:
    out, err = {}, "unserialisable result: %s" % e
print("@@RESULT@@" + json.dumps({"out": out, "import": t1 - t0, "call": call, "again": again,
                                 "mutated": mutated, "error": err}))
"""


def run_one(python, path, pfile, timeout, repeat):
    t0 = time.perf_counter()
    try:
        res = subprocess.run([python, "-c", CHILD, path, pfile, str(repeat)], capture_output=True,
                             text=True, timeout=timeout + (timeout * repeat if repeat else 0))
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "wall": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("@@RESULT@@")]
    if not lines:
        return {"status": "CRASH", "wall": wall, "stderr": res.stderr[-400:]}
    data = json.loads(lines[-1][len("@@RESULT@@"):])
    data["status"] = "OK"
    data["wall"] = wall
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--suite", default="public,likely,v_likely")
    ap.add_argument("--limit", type=int, default=40, help="first N cases per suite (public: all 3)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    paths = [os.path.abspath(f) for f in args.files]
    names = [os.path.basename(p) for p in paths]
    cases = []
    for s in args.suite.split(","):
        items = bench.load_suite(s)
        if s != "public" and args.limit:
            items = items[:args.limit]
        cases += [(s, i, p, o) for i, (p, o) in enumerate(items)]
    print("%d cases x %d files, python %s" % (len(cases), len(paths), args.python))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for k, (s, i, p, o) in enumerate(cases):
            pfile = os.path.join(tmp, "case%d.json" % k)
            with open(pfile, "w") as f:
                json.dump(p, f)
            for path in paths:
                jobs.append((k, path, pfile))

        def work(job):
            k, path, pfile = job
            return k, path, run_one(args.python, path, pfile, args.timeout, args.repeat)

        with ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(work, jobs))
    per = {}
    for k, path, r in results:
        s, i, p, o = cases[k]
        valid, pen = False, None
        if r["status"] == "OK" and not r.get("error") and not r.get("mutated"):
            out = {cid: (v[0], v[1]) for cid, v in r["out"].items()} if "__bad__" not in r["out"] else r["out"]
            rep = common.validate_schedule(p, out)
            valid, pen = rep["valid"], rep["penalty"]
            if not valid:
                r["errors"] = rep["errors"][:3]
        r.update(valid=valid, penalty=pen, opt=o, suite=s, idx=i, file=os.path.basename(path))
        r.pop("out", None)
        per.setdefault(path, {})[k] = r
        rows.append(r)
    ref = paths[0]
    print("\n%-34s %6s %6s %7s %7s %10s %10s %9s %9s %8s" % (
        "file", "valid", "opt", "totalP", "excess", "call sum", "call max", "import", "best-of", "vs ref"))
    for path, name in zip(paths, names):
        rs = per[path]
        nval = sum(r["valid"] for r in rs.values())
        nopt = sum(1 for r in rs.values() if r["valid"] and r["penalty"] == r["opt"])
        totp = sum(r["penalty"] for r in rs.values() if r["valid"])
        exc = sum(r["penalty"] - r["opt"] for r in rs.values() if r["valid"])
        calls = [r["call"] for r in rs.values() if r["status"] == "OK"]
        imps = [r["import"] for r in rs.values() if r["status"] == "OK"]
        bests = [min([r["call"]] + r["again"]) for r in rs.values() if r["status"] == "OK"]
        better = sum(1 for k, r in rs.items() if r["valid"] and per[ref][k]["valid"]
                     and r["penalty"] < per[ref][k]["penalty"])
        worse = sum(1 for k, r in rs.items() if per[ref][k]["valid"]
                    and (not r["valid"] or r["penalty"] > per[ref][k]["penalty"]))
        print("%-34s %3d/%-3d %5d %7d %7d %9.4fs %9.4fs %8.4fs %8.4fs  +%d/-%d" % (
            name[:34], nval, len(rs), nopt, totp, exc, sum(calls), max(calls or [0]),
            sum(imps) / max(1, len(imps)), sum(bests), better, worse))
        for k, r in sorted(rs.items()):
            if not r["valid"]:
                print("    INVALID %s #%d: %s %s %s" % (r["suite"], r["idx"], r["status"], r.get("error") or "",
                                                       r.get("errors") or r.get("stderr", "")))
    print("\n(+better/-worse: cases where the file's P is lower/higher than %s's; call sum = the"
          " timed calls, import = mean import time, best-of = sum of each case's fastest call)" % names[0])
    out = os.path.join(common.HERE, "results", "compare_%s.json" % args.suite.replace(",", "+"))
    with open(out, "w") as f:
        json.dump(rows, f)
    print("rows ->", os.path.relpath(out, common.HERE))


if __name__ == "__main__":
    main()
