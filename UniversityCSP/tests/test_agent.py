"""Correctness and safety suite for a scheduler (not part of the submission).

    python3 tests/test_agent.py hyb1                     # approaches/hyb1.py
    python3 tests/test_agent.py UniversityCSP.py --isolated
    python3 tests/test_agent.py X --quick                # smaller samples

Every returned timetable goes through the official validate_schedule. Checks: public cases
at their optimum, random suites valid (and at the CP-SAT optimum when --opt is given), the
input never modified, every call back within its time limit, no exception on odd inputs
(missing availability, duplicate / non-string room ids, unsorted or irregular slots, lunch
breaks, odd hours, 3-block courses, no courses, infeasible and oversized instances), and an
exact brute-force optimum on tiny random instances.
"""

import argparse
import copy
import itertools
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bench  # noqa: E402
import common  # noqa: E402
import gen  # noqa: E402

TIME = 1.0
SLACK = 0.25  # seconds allowed beyond time_limit (model building + output)


class Failure(Exception):
    pass


def call(agent, problem, time_limit, label, kwargs):
    before = copy.deepcopy(problem)
    t0 = time.perf_counter()
    try:
        out = agent(problem, **kwargs)
    except Exception as e:  # noqa: BLE001
        raise Failure("%s: raised %s: %s" % (label, type(e).__name__, e))
    dt = time.perf_counter() - t0
    if problem != before:
        raise Failure("%s: input was modified" % label)
    if dt > time_limit + SLACK:
        raise Failure("%s: took %.3fs (limit %.2fs)" % (label, dt, time_limit))
    if not isinstance(out, dict):
        raise Failure("%s: returned %r" % (label, type(out)))
    for k, v in out.items():
        if not (isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str) and type(v[1]) is int):
            raise Failure("%s: bad value %r for %r" % (label, v, k))
    return out, dt


def kw(args, t):
    return {"time_limit": t} if args.kwargs else {}


def t_public(agent, args):
    refs = {"tiny": 10, "campus": 10, "busy": 13}
    for name, p in common.public_problems().items():
        out, dt = call(agent, p, args.time, name, kw(args, args.time))
        rep = common.validate_schedule(p, out)
        if not rep["valid"]:
            raise Failure("%s: invalid: %s" % (name, rep["errors"]))
        if rep["penalty"] != refs[name]:
            raise Failure("%s: penalty %s, optimum %d" % (name, rep["penalty"], refs[name]))
    return 3


def t_suites(agent, args):
    n = 0
    for suite in bench.SUITES:
        items = bench.load_suite(suite)
        if args.quick:
            items = items[:25]
        for i, (p, opt) in enumerate(items):
            out, dt = call(agent, p, args.time, "%s#%d" % (suite, i), kw(args, args.time))
            rep = common.validate_schedule(p, out)
            if not rep["valid"]:
                raise Failure("%s#%d: invalid: %s" % (suite, i, rep["errors"][:3]))
            if args.opt and rep["penalty"] != opt:
                raise Failure("%s#%d: penalty %d, optimum %d" % (suite, i, rep["penalty"], opt))
            n += 1
    return n


def brute_force(problem):
    """Exact optimum by enumerating every combination of legal placements (tiny cases)."""
    off = common.official
    ids = [c["id"] for c in problem["courses"]]
    doms = [off.legal_placements(problem, cid) for cid in ids]
    best = None
    for combo in itertools.product(*doms):
        a = dict(zip(ids, combo))
        rep = off.validate_schedule(problem, a)
        if rep["valid"] and (best is None or rep["penalty"] < best):
            best = rep["penalty"]
    return best


def t_bruteforce(agent, args):
    rng = random.Random(7)
    n = 0
    count = 40 if args.quick else 200
    while n < count:
        params = dict(n_days=rng.randint(1, 2), n_blocks=rng.randint(2, 4), n_courses=rng.randint(1, 5),
                      n_rooms=3, n_teachers=rng.randint(1, 3), n_groups=rng.randint(1, 3),
                      p_two=0.4, p_lab=0.3, p_extra=rng.random())
        p, _ = gen.make_instance(rng, "bf%d" % n, **params)
        if p is None:
            continue
        space = 1
        for c in p["courses"]:
            space *= max(1, len(common.official.legal_placements(p, c["id"])))
        if space > 60000:
            continue
        opt = brute_force(p)
        out, dt = call(agent, p, args.time, "bf%d" % n, kw(args, args.time))
        rep = common.validate_schedule(p, out)
        if opt is None:
            if out:
                raise Failure("bf%d: infeasible case returned %r" % (n, out))
        elif not rep["valid"] or rep["penalty"] != opt:
            raise Failure("bf%d: got %s, brute-force optimum %d" % (n, rep["penalty"], opt))
        n += 1
    return n


def base_problem():
    return copy.deepcopy(common.public_problems()["busy"])


def odd_cases():
    cases = []
    p = base_problem()
    p["courses"] = []
    cases.append(("no courses", p, True))
    p = base_problem()
    del p["availability"]["T1"]
    cases.append(("teacher missing from availability", p, False))
    p = base_problem()
    p["availability"]["T1"] = []
    cases.append(("empty availability", p, False))
    p = base_problem()
    p["rooms"].append({"id": "R40", "capacity": 10, "type": "lab"})
    cases.append(("duplicate room id", p, True))
    p = base_problem()
    p["rooms"].append({"id": 7, "capacity": 100, "type": "theory"})
    cases.append(("non-string room id", p, True))
    def permuted(order, one_block):
        p = base_problem()
        p["slots"] = [p["slots"][i] for i in order]
        where = {old: new for new, old in enumerate(order)}
        p["availability"] = {t: sorted(where[i] for i in av) for t, av in p["availability"].items()}
        if one_block:
            for c in p["courses"]:
                c["duration"] = 1
        return p

    rev = list(range(11, -1, -1))
    inter = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    # two-block courses become impossible (the next index is never the same day + 2 h)
    cases.append(("reversed slots, 2-block", permuted(rev, False), False))
    cases.append(("reversed slots, 1-block", permuted(rev, True), True))
    cases.append(("interleaved days, 2-block", permuted(inter, False), False))
    cases.append(("interleaved days, 1-block", permuted(inter, True), True))
    p = base_problem()
    for s in p["slots"]:
        if s["start"] >= 12:
            s["start"] += 2  # lunch break: 8, 10, 14, 16
    cases.append(("lunch break", p, True))
    p = base_problem()
    for s in p["slots"]:
        s["start"] += 1  # odd hours 9, 11, 13, 15
    cases.append(("odd hours", p, True))
    p = base_problem()
    p["slots"] = p["slots"] + [{"day": "Thu", "start": 8}]
    cases.append(("one-slot day", p, True))
    p = base_problem()
    p["courses"][0] = dict(p["courses"][0], duration=3)
    p["availability"][p["courses"][0]["teacher"]] = list(range(12))
    cases.append(("three-block course", p, True))
    p = base_problem()
    p["courses"].append({"id": "C99", "teacher": "T1", "group": "G9", "students": 500,
                         "room_type": "theory", "duration": 1})
    cases.append(("course with no room", p, False))
    p = base_problem()
    p["courses"].append(dict(p["courses"][0]))
    cases.append(("duplicate course id", p, True))
    p = base_problem()
    for c in p["courses"]:
        c["extra"] = "x"
    p["meta"] = {"k": 1}
    cases.append(("extra keys", p, True))
    # infeasible: three one-block courses of one group in two slots
    p = {"name": "infeasible", "slots": [{"day": "Mon", "start": 8}, {"day": "Mon", "start": 10}],
         "rooms": [{"id": "R1", "capacity": 50, "type": "theory"}, {"id": "R2", "capacity": 50, "type": "theory"}],
         "courses": [{"id": "A%d" % k, "teacher": "T%d" % k, "group": "G", "students": 20,
                      "room_type": "theory", "duration": 1} for k in range(3)],
         "availability": {"T0": [0, 1], "T1": [0, 1], "T2": [0, 1]}}
    cases.append(("infeasible", p, False))
    # oversized: beyond the announced limits
    rng = random.Random(3)
    big, _ = gen.make_instance(rng, "oversized", n_days=6, n_blocks=8, n_courses=30, n_rooms=5,
                               n_teachers=8, n_groups=8, p_two=0.4, p_lab=0.3, p_extra=0.7)
    if big is not None:
        cases.append(("oversized 30 courses 6x8", big, True))
    rng = random.Random(4)
    dense, _ = gen.make_instance(rng, "dense", n_days=2, n_blocks=4, n_courses=14, n_rooms=3,
                                 n_teachers=4, n_groups=4, p_two=0.3, p_lab=0.3, p_extra=0.0)
    if dense is not None:
        cases.append(("dense, no spare availability", dense, True))
    return cases


def t_odd(agent, args):
    n = 0
    for label, p, feasible_expected in odd_cases():
        # the official helpers may crash on some of these (KeyError); only our agent must not
        out, dt = call(agent, p, args.time, label, kw(args, args.time))
        try:
            rep = common.validate_schedule(p, out)
        except Exception:  # noqa: BLE001
            rep = None
        if rep is not None and feasible_expected and not rep["valid"]:
            raise Failure("%s: no valid timetable: %s" % (label, rep["errors"][:3]))
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--isolated", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--opt", action="store_true", help="suites must reach the CP-SAT optimum")
    ap.add_argument("--time", type=float, default=TIME)
    ap.add_argument("--no-kwargs", dest="kwargs", action="store_false",
                    help="call student_scheduler(problem) only (the submission's own budget)")
    args = ap.parse_args()
    tests = [("public cases", t_public), ("odd inputs", t_odd), ("brute force", t_bruteforce),
             ("random suites", t_suites)]
    ok = True
    for spec in args.agents:
        if spec.startswith("const:"):
            agent = common.load_constants(spec[6:])  # function alone, TIME_LIMIT patched
        else:
            agent = common.load_isolated(spec) if args.isolated else common.load_agent(spec)
        print("== %s%s (Python %s)" % (os.path.relpath(common.resolve(spec.replace("const:", ""))),
                                      " [isolated]" if args.isolated else "", sys.version.split()[0]))
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                n = fn(agent, args)
                print("  PASS  %-16s %5d cases  %6.1fs" % (name, n, time.perf_counter() - t0))
            except Failure as e:
                ok = False
                print("  FAIL  %-16s %s" % (name, e))
            sys.stdout.flush()
    print("ALL PASSED" if ok else "SOME TESTS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
