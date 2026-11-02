"""Reference optimum with OR-Tools CP-SAT (testing only, never part of the submission).

Run with the scratch venv that has ortools:
    $REFPY ref_cpsat.py results/likely.json            # writes results/likely.ref.json
    $REFPY ref_cpsat.py --public                       # the three public cases

Exact model of the official rules: one Boolean per legal placement (taken from the official
legal_placements), at most one course per room / teacher / group and slot, and the objective
days + gaps written with "occupied before" / "occupied after" indicators per block. Every
solution is re-checked with the official validate_schedule, and its penalty must equal the
CP-SAT objective.
"""

import argparse
import json
import sys
import time

from ortools.sat.python import cp_model

import common


def solve(problem, time_limit=60.0, workers=8):
    off = common.official
    courses = {c["id"]: c for c in problem["courses"]}
    slots = problem["slots"]
    n_slots = len(slots)
    m = cp_model.CpModel()
    x = {}
    cover = {}  # slot -> list of (course, var, room)
    for cid in courses:
        dom = off.legal_placements(problem, cid)
        if not dom:
            return {"status": "INFEASIBLE_DOMAIN"}
        vs = []
        for (room, start) in dom:
            v = m.NewBoolVar("x_%s_%s_%d" % (cid, room, start))
            x[cid, room, start] = v
            vs.append(v)
            for s in off.occupied_slots(problem, cid, (room, start)):
                cover.setdefault(s, []).append((cid, v, room))
        m.AddExactlyOne(vs)
    persons = {}
    for cid, c in courses.items():
        persons.setdefault(("T", c["teacher"]), set()).add(cid)
        persons.setdefault(("G", c["group"]), set()).add(cid)
    for s, items in cover.items():
        by_room = {}
        for cid, v, room in items:
            by_room.setdefault(room, []).append(v)
        for vs in by_room.values():
            if len(vs) > 1:
                m.AddAtMostOne(vs)
    occ = {}
    for p, cids in persons.items():
        for s in range(n_slots):
            vs = [v for cid, v, room in cover.get(s, []) if cid in cids]
            if len(vs) > 1:
                m.AddAtMostOne(vs)
            occ[p, s] = vs
    days = {}
    for s, slot in enumerate(slots):
        days.setdefault(slot["day"], []).append(s)
    obj = []
    for d, ss in days.items():
        ss = sorted(ss, key=lambda s: slots[s]["start"])
        hours = [slots[s]["start"] for s in ss]
        # the official gap formula counts 2-hour clock blocks between the first and the last
        # class, so a day is modelled on a virtual grid that includes hours without a slot
        # (e.g. a lunch break): those positions can never be occupied but can be gaps
        assert len(set(hours)) == len(hours) and len({h % 2 for h in hours}) == 1, "unsupported day"
        grid = list(range(hours[0], hours[-1] + 1, 2))
        at = {h: k for k, h in enumerate(grid)}
        for p in persons:
            ys = [0] * len(grid)
            for s in ss:
                if occ[p, s]:
                    ys[at[slots[s]["start"]]] = sum(occ[p, s])
            if all(isinstance(y, int) for y in ys):
                continue
            u = m.NewBoolVar("")
            for y in ys:
                if not isinstance(y, int):
                    m.Add(u >= y)
            obj.append(u)
            k = len(grid)
            for i in range(1, k - 1):
                before = m.NewBoolVar("")
                after = m.NewBoolVar("")
                for j in range(i):
                    if not isinstance(ys[j], int):
                        m.Add(before >= ys[j])
                for j in range(i + 1, k):
                    if not isinstance(ys[j], int):
                        m.Add(after >= ys[j])
                gap = m.NewBoolVar("")
                m.Add(gap >= before + after - 1 - ys[i])
                obj.append(gap)
    m.Minimize(sum(obj))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = workers
    t0 = time.perf_counter()
    st = solver.Solve(m)
    dt = time.perf_counter() - t0
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": solver.StatusName(st), "time": dt}
    assignment = {}
    for (cid, room, start), v in x.items():
        if solver.Value(v):
            assignment[cid] = (room, start)
    rep = common.validate_schedule(problem, assignment)
    assert rep["valid"], rep["errors"]
    assert rep["penalty"] == round(solver.ObjectiveValue()), (rep["penalty"], solver.ObjectiveValue())
    return {"status": solver.StatusName(st), "opt": rep["penalty"], "bound": round(solver.BestObjectiveBound()),
            "time": dt, "assignment": assignment, "metrics": rep["metrics"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", nargs="?")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--time", type=float, default=120.0)
    args = ap.parse_args()
    if args.public:
        for name, prob in common.public_problems().items():
            r = solve(prob, args.time)
            print(name, r["status"], r.get("opt"), "%.2fs" % r["time"], r.get("metrics"))
        return
    with open(args.suite) as f:
        data = json.load(f)
    out = []
    t0 = time.perf_counter()
    for i, item in enumerate(data):
        r = solve(item["problem"], args.time)
        out.append({"name": item["problem"]["name"], **r})
        if r["status"] != "OPTIMAL":
            print("  !", item["problem"]["name"], r["status"], file=sys.stderr)
    target = args.suite.replace(".json", ".ref.json")
    with open(target, "w") as f:
        json.dump(out, f)
    times = sorted(r["time"] for r in out)
    print("%d instances, %d optimal, max %.2fs, median %.3fs, total %.1fs -> %s" % (
        len(out), sum(r["status"] == "OPTIMAL" for r in out), times[-1], times[len(times) // 2],
        time.perf_counter() - t0, target))


if __name__ == "__main__":
    main()
