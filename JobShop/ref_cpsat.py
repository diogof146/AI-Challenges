"""Reference makespans with OR-Tools CP-SAT (testing only, never part of the submission).

    $REFPY ref_cpsat.py gen_s,gen_m --time 30

Interval model: one interval per operation, no overlap per machine, job order, minimise the
makespan. Writes optimum (if proven), upper and lower bound into cases/refs.json; the schedule is
re-checked with the official decoder (operations listed by start time).
"""

import argparse
import json
import os
import sys

from ortools.sat.python import cp_model

import common


def solve(problem, seconds):
    jobs = problem["jobs"]
    horizon = sum(d for job in jobs for _, d in job)
    model = cp_model.CpModel()
    starts, by_machine = {}, {}
    for j, job in enumerate(jobs):
        for k, (mc, d) in enumerate(job):
            s = model.NewIntVar(0, horizon, "s%d_%d" % (j, k))
            iv = model.NewIntervalVar(s, d, s + d, "i%d_%d" % (j, k))
            starts[j, k] = s
            by_machine.setdefault(mc, []).append(iv)
            if k:
                model.Add(s >= starts[j, k - 1] + job[k - 1][1])
    for ivs in by_machine.values():
        model.AddNoOverlap(ivs)
    cmax = model.NewIntVar(0, horizon, "cmax")
    for j, job in enumerate(jobs):
        model.Add(cmax >= starts[j, len(job) - 1] + job[-1][1])
    model.Minimize(cmax)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 8
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    ops = sorted(((solver.Value(starts[j, k]), j) for (j, k) in starts))
    seq = [j for _, j in ops]
    ms = common.official.compute_makespan(problem, seq)
    assert ms == solver.ObjectiveValue(), (ms, solver.ObjectiveValue())
    return {"optimum": ms if status == cp_model.OPTIMAL else None, "upper": ms,
            "lower": int(solver.BestObjectiveBound())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites")
    ap.add_argument("--time", type=float, default=30)
    args = ap.parse_args()
    path = os.path.join(common.HERE, "cases", "refs.json")
    with open(path) as f:
        refs = json.load(f)
    for name, p in common.suite(args.suites):
        if name in refs and refs[name].get("optimum"):
            continue
        problem = common.official.load_instance(p)
        res = solve(problem, args.time)
        res.update(jobs=problem["num_jobs"], machines=problem["num_machines"],
                   lb=common.official.lower_bound(problem), suite=os.path.basename(os.path.dirname(p)))
        refs[name] = res
        print(name, res, flush=True)
        with open(path, "w") as f:
            json.dump(refs, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    sys.exit(main())
