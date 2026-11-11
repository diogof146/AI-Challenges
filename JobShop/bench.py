"""Race solvers the way the classroom evaluator runs them (not part of the submission).

    python3 bench.py ts_n5,sa_seq --suite public --seeds 7,42,2026
    python3 bench.py ts_n5 --suite ta,classic:big --jobs 6 --scale 0.5 --tag ts_half
    python3 bench.py JobShopMH.py --suite public --python python3.10

A solver is a file in approaches/ (by name) or any .py path. Every run is a fresh interpreter: it
times the import of the file, passes time_limit = (2 - import - 0.15) * scale (or --fixed seconds)
and calls student_solver(problem, seed=..., time_limit=...). The parent kills a run after 2 s
(scale <= 1), then checks the returned list with the official validator and the input for changes.
The score is the official one: mean of 100 * (makespan / lower bound - 1), rounded to 3 decimals.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import common

CHILD = r"""
import copy, importlib.util, json, sys, time
problem = json.loads(sys.stdin.read())
sys.path.insert(0, sys.argv[3])
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location("submission_under_test", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
t1 = time.perf_counter()
mode = sys.argv[2]
limit = float(mode[6:]) if mode.startswith("fixed=") else (2.0 - (t1 - t0) - 0.15) * float(mode)
before = copy.deepcopy(problem)
out = mod.student_solver(problem, seed=int(sys.argv[4]), time_limit=limit)
t2 = time.perf_counter()
ok = type(out) is list and all(type(j) is int for j in out)
print(json.dumps({"out": out if ok else None, "type": type(out).__name__, "import": t1 - t0,
                  "call": t2 - t1, "limit": limit, "mutated": before != problem,
                  "stats": getattr(mod.student_solver, "stats", None)}))
"""


def solver_path(name):
    if name.endswith(".py"):
        return os.path.abspath(name)
    return os.path.join(common.HERE, "approaches", name + ".py")


def solver_opts(spec):
    """'ts1+nbr=n5+stall=2000' -> ('ts1', {'nbr': 'n5', 'stall': 2000})."""
    name, *parts = spec.split("+")
    opts = {}
    for part in parts:
        key, _, value = part.partition("=")
        try:
            opts[key] = json.loads(value)
        except ValueError:
            opts[key] = value
    return name, opts


def run_one(python, spec, problem, mode, seed, timeout):
    name, opts = solver_opts(spec)
    path = solver_path(name)
    env = dict(os.environ, JS_OPTS=json.dumps(opts))
    t0 = time.perf_counter()
    try:
        res = subprocess.run([python, "-c", CHILD, path, mode, common.HERE, str(seed)],
                             input=json.dumps(problem), capture_output=True, text=True,
                             timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall": time.perf_counter() - t0}
    wall = time.perf_counter() - t0
    try:
        data = json.loads(res.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"status": "crash", "wall": wall, "error": res.stderr[-600:]}
    rec = {"wall": wall, "import": data["import"], "call": data["call"], "limit": data["limit"],
           "stats": data["stats"]}
    if data["mutated"]:
        rec["status"] = "mutated"
    elif data["out"] is None:
        rec["status"] = "bad type %s" % data["type"]
    else:
        report = common.official.validate_solution(problem, data["out"])
        if report["valid"]:
            rec.update(status="valid", makespan=report["makespan"])
        else:
            rec.update(status="invalid", error=report["errors"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solvers", help="comma list of approach names or .py paths")
    ap.add_argument("--suite", default="public")
    ap.add_argument("--seeds", default="7,42,2026")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply the evaluator's time_limit")
    ap.add_argument("--fixed", type=float, help="pass this time_limit instead")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--tag", default="last")
    ap.add_argument("--per-instance", action="store_true")
    args = ap.parse_args()

    solvers = args.solvers.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    refs = common.load_refs()
    items = common.suite(args.suite)
    problems = {name: common.official.load_instance(path) for name, path in items}
    lbs = {name: common.official.lower_bound(p) for name, p in problems.items()}
    if args.fixed:
        mode, timeout = "fixed=%r" % args.fixed, max(2.0, args.fixed + 0.5)
    else:
        mode, timeout = repr(args.scale), 2.0 if args.scale <= 1 else 2.0 * args.scale + 0.5

    tasks = [(s, name, seed) for name, _ in items for seed in seeds for s in solvers]

    def work(task):
        s, name, seed = task
        rec = run_one(args.python, s, problems[name], mode, seed, timeout)
        rec.update(solver=s, instance=name, seed=seed, lb=lbs[name],
                   ref=(refs.get(name) or {}).get("upper"))
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(work, tasks))
    os.makedirs(os.path.join(common.HERE, "results"), exist_ok=True)
    with open(os.path.join(common.HERE, "results", args.tag + ".json"), "w") as f:
        json.dump({"args": vars(args), "runs": runs}, f)

    print("%s | suite %s | %d instances x %d seeds | %s | %.0f s" % (
        os.path.basename(args.python), args.suite, len(items), len(seeds),
        "time_limit %.2f s" % args.fixed if args.fixed else "scale %.2f" % args.scale, time.time() - t0))
    by = {s: [r for r in runs if r["solver"] == s] for s in solvers}
    base = {(r["instance"], r["seed"]): r for r in by[solvers[0]]}
    print("%-28s %7s %9s %9s %9s %8s %8s  %s" % ("solver", "valid", "score", "vs ref", "d mksp",
                                                "max call", "max wall", "iterations"))
    for s in solvers:
        rs = by[s]
        good = [r for r in rs if r["status"] == "valid"]
        score = common.official_score(good) if good else float("nan")
        withref = [r for r in good if r["ref"]]
        vsref = sum(common.gap(r["makespan"], r["ref"]) for r in withref) / max(1, len(withref))
        diffs = [r["makespan"] - base[(r["instance"], r["seed"])]["makespan"] for r in good
                 if base[(r["instance"], r["seed"])]["status"] == "valid"]
        its = [r["stats"]["iterations"] for r in good if r.get("stats") and "iterations" in r["stats"]]
        print("%-28s %3d/%-3d %8.3f%% %8.3f%% %+9.2f %7.3fs %7.3fs  %s" % (
            s, len(good), len(rs), score, vsref, sum(diffs) / max(1, len(diffs)),
            max(r.get("import", 0) + r.get("call", 0) for r in rs), max(r["wall"] for r in rs),
            "%.0f" % (sum(its) / len(its)) if its else "-"))
        for r in rs:
            if r["status"] != "valid":
                print("   %s %s seed %d: %s %s" % (s, r["instance"], r["seed"], r["status"],
                                                   str(r.get("error", ""))[:300]))
    if args.per_instance or len(items) <= 6:
        print("\n%-12s %6s %6s  " % ("instance", "LB", "ref") + "  ".join("%-18s" % s for s in solvers))
        for name, _ in items:
            cells = []
            for s in solvers:
                ms = [r["makespan"] for r in by[s] if r["instance"] == name and r["status"] == "valid"]
                cells.append("%-18s" % ("%.1f [%d-%d]" % (sum(ms) / len(ms), min(ms), max(ms)) if ms else "-"))
            ref = (refs.get(name) or {}).get("upper")
            print("%-12s %6d %6s  " % (name, lbs[name], ref or "?") + "  ".join(cells))


if __name__ == "__main__":
    main()
