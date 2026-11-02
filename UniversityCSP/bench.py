"""Tournament-style benchmark against the CP-SAT optima (not part of the submission).

    python3 bench.py bnb1 --suite likely,big --time 3
    python3 bench.py bnb1 lns1 --suite all --time 1 --workers 8 --isolated

For every instance: deep-copies the problem, calls student_scheduler(problem, time_limit=T),
checks the input was not modified, validates with the official validate_schedule and compares
the penalty with the reference optimum (results/<suite>.ref.json). Columns: valid cases,
cases at the optimum, total excess penalty over the optimum, time stats. Per-instance rows go
to results/bench_<agent>_<suites>_<T>.json.
"""

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time

import common

SUITES = ["likely", "big", "tight", "loose", "rooms", "huge", "wide"]
_agent = None
_agent_spec = None


def _init(spec, isolated):
    global _agent, _agent_spec
    if spec.startswith("const:"):
        _agent = common.load_constants(spec[6:])
    else:
        _agent = common.load_isolated(spec) if isolated else common.load_agent(spec)
    _agent_spec = spec


def _run(task):
    idx, problem, time_limit, kwargs = task
    before = copy.deepcopy(problem)
    t0 = time.perf_counter()
    try:
        if time_limit is None:
            out = _agent(problem, **kwargs)
        else:
            out = _agent(problem, time_limit=time_limit, **kwargs)
        err = None
    except Exception as e:  # noqa: BLE001
        out, err = {}, "%s: %s" % (type(e).__name__, e)
    dt = time.perf_counter() - t0
    mutated = before != problem
    rep = common.validate_schedule(before, out)
    info = getattr(_agent, "info", None)
    return {"idx": idx, "valid": rep["valid"] and not mutated and err is None,
            "penalty": rep["penalty"], "time": dt, "error": err, "mutated": mutated,
            "errors": rep["errors"][:3], "info": info}


def load_suite(name):
    if name == "public":
        probs = common.public_problems()
        refs = {"tiny": 10, "campus": 10, "busy": 13}
        return [(p, refs[k]) for k, p in probs.items()]
    with open(os.path.join(common.HERE, "results", name + ".json")) as f:
        data = json.load(f)
    with open(os.path.join(common.HERE, "results", name + ".ref.json")) as f:
        ref = json.load(f)
    return [(item["problem"], r["opt"]) for item, r in zip(data, ref)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--time", type=float, default=3.0, help="0: call student_scheduler(problem) only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N instances per suite")
    ap.add_argument("--kw", default="", help="extra kwargs as JSON")
    args = ap.parse_args()
    suites = SUITES if args.suite == "all" else args.suite.split(",")
    kwargs = json.loads(args.kw) if args.kw else {}
    for spec in args.agents:
        print("== %s  time_limit=%s%s" % (spec, args.time, " [isolated]" if args.isolated else ""))
        rows_all = {}
        tot = {"n": 0, "valid": 0, "opt": 0, "excess": 0, "tmax": 0.0, "tsum": 0.0}
        for suite in suites:
            items = load_suite(suite)
            if args.limit:
                items = items[:args.limit]
            tasks = [(i, p, args.time if args.time > 0 else None, kwargs) for i, (p, _) in enumerate(items)]
            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers, initializer=_init, initargs=(spec, args.isolated)) as pool:
                rows = pool.map(_run, tasks, chunksize=1)
            n = len(rows)
            valid = sum(r["valid"] for r in rows)
            opt = sum(1 for r, (_, o) in zip(rows, items) if r["valid"] and r["penalty"] == o)
            better = sum(1 for r, (_, o) in zip(rows, items) if r["valid"] and r["penalty"] < o)
            excess = sum(r["penalty"] - o for r, (_, o) in zip(rows, items) if r["valid"])
            tmax = max(r["time"] for r in rows)
            tsum = sum(r["time"] for r in rows)
            proven = sum(1 for r in rows if r["info"] and r["info"].get("proven"))
            print("  %-7s %4d cases  valid %4d  optimal %4d  excess %4d  proven %4d  "
                  "time max %.2fs mean %.3fs%s" % (
                      suite, n, valid, opt, excess, proven, tmax, tsum / n,
                      "  BETTER-THAN-REF %d" % better if better else ""))
            for r, (_, o) in zip(rows, items):
                r["opt"] = o
                if not r["valid"]:
                    print("    INVALID #%d: %s %s" % (r["idx"], r["error"], r["errors"]))
            rows_all[suite] = rows
            tot["n"] += n
            tot["valid"] += valid
            tot["opt"] += opt
            tot["excess"] += excess
            tot["tmax"] = max(tot["tmax"], tmax)
            tot["tsum"] += tsum
            sys.stdout.flush()
        print("  %-7s %4d cases  valid %4d  optimal %4d  excess %4d  time max %.2fs mean %.3fs" % (
            "TOTAL", tot["n"], tot["valid"], tot["opt"], tot["excess"], tot["tmax"],
            tot["tsum"] / max(1, tot["n"])))
        name = os.path.splitext(os.path.basename(spec))[0]
        out = os.path.join(common.HERE, "results", "bench_%s_%s_%s.json" % (
            name, args.suite.replace(",", "+"), args.time))
        with open(out, "w") as f:
            json.dump(rows_all, f)


if __name__ == "__main__":
    main()
