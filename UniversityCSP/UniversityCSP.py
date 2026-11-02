#!/usr/bin/env python3
"""Week 7 2026/27 — university timetabling as a CSP.

Python 3.10+, standard library only. Implement student_scheduler and any helpers
inside the STUDENT SECTION. The supplied scheduler is deliberately incomplete.

Contract: student_scheduler(problem) -> {course_id: (room_id, start_slot_index)}.
Every course has one fixed teacher and one student group. One slot is two hours.
Inputs are read-only. Do not hard-code the public instances.

Run: python UniversityCSP.py --case tiny --html tiny.html
The classroom evaluator uses this same validator, domains and objective.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
from pathlib import Path
import time


def occupied_slots(problem, course_id, placement):
    """Return the occupied slot indices, or () for a malformed placement.

    A two-slot course must remain in the same room and day and cover consecutive
    clock hours (e.g. 08:00 and 10:00, never Mon 14:00 and Tue 08:00).
    """
    courses = {c["id"]: c for c in problem["courses"]}
    if course_id not in courses:
        return ()
    if not isinstance(placement, (tuple, list)) or len(placement) != 2:
        return ()
    room, start = placement
    if not isinstance(room, str) or type(start) is not int:
        return ()
    if room not in {r["id"] for r in problem["rooms"]}:
        return ()
    duration = courses[course_id]["duration"]
    slots = problem["slots"]
    if not 0 <= start < len(slots) or start + duration > len(slots):
        return ()
    block = tuple(range(start, start + duration))
    first = slots[start]
    if any(slots[s]["day"] != first["day"] or
           slots[s]["start"] != first["start"] + 2 * offset
           for offset, s in enumerate(block)):
        return ()
    return block


def legal_placements(problem, course_id):
    """Unary domain: room suitability, capacity, duration and availability.

    These placements do not yet account for other courses. Teacher availability
    is a list of allowed slot INDICES, and must cover the whole course.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    c = courses[course_id]
    available = set(problem["availability"][c["teacher"]])
    values = []
    for room in problem["rooms"]:
        if room["type"] != c["room_type"] or room["capacity"] < c["students"]:
            continue
        for start in range(len(problem["slots"])):
            placement = (room["id"], start)
            block = occupied_slots(problem, course_id, placement)
            if block and set(block) <= available:
                values.append(placement)
    return values


def is_consistent(problem, assignment, course_id, placement):
    """Check one proposed value against an already valid PARTIAL assignment.

    Tests all hard constraints involving this course. It does not modify inputs.
    If course_id is already present, its old value is ignored (for local moves).
    """
    block = occupied_slots(problem, course_id, placement)
    if not block or tuple(placement) not in legal_placements(problem, course_id):
        return False
    courses = {c["id"]: c for c in problem["courses"]}
    c = courses[course_id]
    block = set(block)
    for other_id, other in assignment.items():
        if other_id == course_id:
            continue
        if other_id not in courses:
            return False
        other_block = occupied_slots(problem, other_id, other)
        if not other_block:
            return False
        if block.intersection(other_block):
            oc = courses[other_id]
            if placement[0] == other[0] or c["teacher"] == oc["teacher"] or c["group"] == oc["group"]:
                return False
    return True


# ======================== STUDENT SECTION ========================
def student_scheduler(problem):
    """Return a complete valid timetable {course_id: (room_id, start_slot)}, or {} if none found.

    One variable per course. The search branches on start slots and picks rooms on the side.
    It starts with a branch and bound (MRV, forward checking, a lower bound per person); if
    that can't finish quickly, large neighbourhood search keeps improving the timetable while
    two exact searches, the same branch and bound and one over the day of each course, try
    to prove it optimal. The answer is checked with a copy of the official validator.
    """
    import random
    import time

    TIME_LIMIT = 3.0
    BNB_SHARE = 0.05
    SUB_NODES = 50
    BNB_SLICES = ((0.25, 0.55),)
    SLICE_STALL = 500
    SEED = 20261027
    DAY_FIRST = 0.0    # LNS time before the first day-search turn
    DAY_TURN = 0.03    # seconds per day-search turn
    LNS_TURN = 0.015   # seconds of LNS between day-search turns
    clock = time.perf_counter
    t_begin = clock()
    deadline = t_begin + TIME_LIMIT

    def official_penalty(assignment):
        """Penalty if `assignment` is a valid complete timetable under the official rules,
        else None (same logic as validate_schedule and timetable_metrics)."""
        courses = {c["id"]: c for c in problem["courses"]}
        slots = problem["slots"]
        room_ids = {r["id"] for r in problem["rooms"]}

        def occupied(cid, placement):
            if cid not in courses:
                return ()
            if not isinstance(placement, (tuple, list)) or len(placement) != 2:
                return ()
            room, start = placement
            if not isinstance(room, str) or type(start) is not int:
                return ()
            if room not in room_ids:
                return ()
            duration = courses[cid]["duration"]
            if not 0 <= start < len(slots) or start + duration > len(slots):
                return ()
            block = tuple(range(start, start + duration))
            first = slots[start]
            if any(slots[s]["day"] != first["day"] or slots[s]["start"] != first["start"] + 2 * off
                   for off, s in enumerate(block)):
                return ()
            return block

        if not isinstance(assignment, dict) or set(assignment) != set(courses):
            return None
        blocks = {}
        for cid, placement in assignment.items():
            block = occupied(cid, placement)
            if not block:
                return None
            c = courses[cid]
            room = next((r for r in problem["rooms"] if r["id"] == placement[0]
                         and r["type"] == c["room_type"] and not r["capacity"] < c["students"]), None)
            if room is None or not set(block) <= set(problem["availability"][c["teacher"]]):
                return None
            blocks[cid] = set(block)
        ids = sorted(blocks)
        for k, a in enumerate(ids):
            for b in ids[k + 1:]:
                if blocks[a] & blocks[b]:
                    ca, cb = courses[a], courses[b]
                    if (assignment[a][0] == assignment[b][0] or ca["teacher"] == cb["teacher"]
                            or ca["group"] == cb["group"]):
                        return None
        total = 0
        for field in ("teacher", "group"):
            by_person_day = {}
            for cid, placement in assignment.items():
                for s in occupied(cid, placement):
                    slot = slots[s]
                    by_person_day.setdefault((courses[cid][field], slot["day"]), set()).add(slot["start"])
            total += len(by_person_day)
            total += sum((max(h) + 2 - min(h)) // 2 - len(h) for h in by_person_day.values())
        return total

    def fallback(until):
        """Plain MRV backtracking with the official rules: any complete timetable."""
        courses = {c["id"]: c for c in problem["courses"]}
        slots = problem["slots"]
        room_ids = {r["id"] for r in problem["rooms"]}
        domains = {}
        for cid, c in courses.items():
            avail = set(problem["availability"].get(c["teacher"], ()))
            values = []
            for r in problem["rooms"]:
                if r["type"] != c["room_type"] or r["capacity"] < c["students"]:
                    continue
                if not isinstance(r["id"], str) or r["id"] not in room_ids:
                    continue
                for start in range(len(slots)):
                    dur = c["duration"]
                    if start + dur > len(slots) or dur < 1:
                        continue
                    block = tuple(range(start, start + dur))
                    first = slots[start]
                    if any(slots[s]["day"] != first["day"] or slots[s]["start"] != first["start"] + 2 * o
                           for o, s in enumerate(block)):
                        continue
                    if set(block) <= avail:
                        values.append(((r["id"], start), block))
            if not values:
                return None
            domains[cid] = values
        used = set()
        assignment = {}

        def free(cid, value, block):
            c = courses[cid]
            return all(("r", value[0], s) not in used and ("t", c["teacher"], s) not in used
                       and ("g", c["group"], s) not in used for s in block)

        def bt():
            if clock() > until:
                raise TimeoutError
            if len(assignment) == len(courses):
                return True
            pick, options = None, None
            for cid in courses:
                if cid in assignment:
                    continue
                opts = [(v, b) for v, b in domains[cid] if free(cid, v, b)]
                if options is None or len(opts) < len(options):
                    pick, options = cid, opts
                    if not opts:
                        return False
            c = courses[pick]
            for value, block in options:
                keys = [k for s in block for k in (("r", value[0], s), ("t", c["teacher"], s),
                                                   ("g", c["group"], s))]
                used.update(keys)
                assignment[pick] = value
                if bt():
                    return True
                del assignment[pick]
                used.difference_update(keys)
            return False

        try:
            return dict(assignment) if bt() else None
        except TimeoutError:
            return None

    def engine(holder):
        """Branch and bound, then large neighbourhood search. Every new best timetable is
        also stored in holder["out"], so nothing is lost if a later step fails."""
        rng = random.Random(SEED)
        if hasattr(int, "bit_count"):
            popcount = int.bit_count
        else:
            def popcount(x):
                return bin(x).count("1")

        courses = {c["id"]: c for c in problem["courses"]}
        cids = list(courses)
        n = len(cids)
        if n == 0:
            return {}
        slots = problem["slots"]
        S = len(slots)
        availability = problem["availability"]

        def block_of(start, dur):
            # the official occupied_slots rule, on original slot indices
            if not 0 <= start < S or start + dur > S:
                return ()
            blk = tuple(range(start, start + dur))
            first = slots[start]
            for off, s in enumerate(blk):
                if slots[s]["day"] != first["day"] or slots[s]["start"] != first["start"] + 2 * off:
                    return ()
            return blk

        room_index, room_names, room_cap = {}, [], []
        for r in problem["rooms"]:
            if isinstance(r["id"], str) and r["id"] not in room_index:
                room_index[r["id"]] = len(room_names)
                room_names.append(r["id"])
                room_cap.append(r["capacity"])
        n_rooms = len(room_names)
        day_index = {}
        for s in slots:
            day_index.setdefault(s["day"], len(day_index))
        n_days = len(day_index)
        # internal slot order: grouped by day, original order inside a day, so a two-block
        # course always covers internal bits i and i+1
        order = sorted(range(S), key=lambda i: (day_index[slots[i]["day"]], i))
        pos = [0] * S
        for k, i in enumerate(order):
            pos[i] = k
        day_off, day_len = [0] * n_days, [0] * n_days
        for k, i in enumerate(order):
            d = day_index[slots[i]["day"]]
            if day_len[d] == 0:
                day_off[d] = k
            day_len[d] += 1
        day_full = [(1 << day_len[d]) - 1 for d in range(n_days)]
        day_hours = [[slots[i]["start"] for i in order[day_off[d]:day_off[d] + day_len[d]]]
                     for d in range(n_days)]
        slot_day = [0] * S
        for d in range(n_days):
            for k in range(day_off[d], day_off[d] + day_len[d]):
                slot_day[k] = d

        # courses: teacher / group person ids, duration, legal starts (internal bitmask), rooms
        persons = {}
        ct, cg, cd, cm, cs, celig, corig = [], [], [], [], [], [], []
        dur_blocks = {}  # duration -> [(start, set of its blocks)] for every legal block
        for cid in cids:
            c = courses[cid]
            dur = c["duration"]
            avail = set(availability.get(c["teacher"], ()))
            elig = 0
            for r in problem["rooms"]:
                if (r["type"] == c["room_type"] and not r["capacity"] < c["students"]
                        and r["id"] in room_index):
                    elig |= 1 << room_index[r["id"]]
            smask = 0
            orig = {}
            if elig and type(dur) is int and dur > 0:
                if dur not in dur_blocks:
                    dur_blocks[dur] = [(s, set(blk)) for s, blk in ((s, block_of(s, dur)) for s in range(S))
                                       if blk]
                for s, blk in dur_blocks[dur]:
                    if blk <= avail:
                        smask |= 1 << pos[s]
                        orig[pos[s]] = s
            if not smask:
                return {}
            ct.append(persons.setdefault(("t", c["teacher"]), len(persons)))
            cg.append(persons.setdefault(("g", c["group"]), len(persons)))
            cd.append(dur)
            cm.append((1 << dur) - 1)
            cs.append(smask)
            celig.append(elig)
            corig.append(orig)
        nP = len(persons)
        p_courses = [[] for _ in range(nP)]
        for c in range(n):
            p_courses[ct[c]].append(c)
            p_courses[cg[c]].append(c)
        p_load = [sum(cd[c] for c in p_courses[p]) for p in range(nP)]
        const_L = sum(p_load)
        crooms = [sorted((r for r in range(n_rooms) if celig[c] >> r & 1), key=lambda r: room_cap[r])
                  for c in range(n)]

        def expand(c, starts):
            m = starts
            for k in range(1, cd[c]):
                m |= starts << k
            return m

        p_avail = [0] * nP
        for c in range(n):
            u = expand(c, cs[c])
            p_avail[ct[c]] |= u
            p_avail[cg[c]] |= u

        def make_chains(members):
            # identical courses (same teacher, group, duration, starts, rooms) are
            # interchangeable: they must take increasing start slots
            sp, sn = [-1] * n, [-1] * n
            classes = {}
            for c in members:
                classes.setdefault((ct[c], cg[c], cd[c], cs[c], celig[c]), []).append(c)
            for ms in classes.values():
                for a, b in zip(ms, ms[1:]):
                    sn[a] = b
                    sp[b] = a
            return sp, sn

        # per-day tables: V[mask] = days + gaps + blocks of one person on that day, and
        # inc[(mask << k) | free][j] = least increase of V when j more blocks go into `free`
        table_cache = {}

        class LazyV(dict):
            # V for days with very many slots (never in the announced cases): on demand
            def __init__(self, hours):
                dict.__init__(self)
                self.hours = hours

            def __missing__(self, m):
                hs = {self.hours[j] for j in range(len(self.hours)) if m >> j & 1}
                v = 1 + (max(hs) + 2 - min(hs)) // 2 - len(hs) + popcount(m) if m else 0
                self[m] = v
                return v

        def day_tables(hours):
            key = tuple(hours)
            if key in table_cache:
                return table_cache[key]
            k = len(hours)
            if k > 12:
                table_cache[key] = (LazyV(list(hours)), None)
                return table_cache[key]
            size = 1 << k
            V = [0] * size
            for m in range(1, size):
                hs = {hours[j] for j in range(k) if m >> j & 1}
                V[m] = 1 + (max(hs) + 2 - min(hs)) // 2 - len(hs) + popcount(m)
            # inc entries are filled on first use: an easy case reads only a few of them
            inc = [None] * (size * size) if k <= 8 else None
            table_cache[key] = (V, inc)
            return table_cache[key]

        def fill_inc(V, inc, k, key):
            m, f = key >> k, key & ((1 << k) - 1)
            best = [None] * (popcount(f) + 1)
            x = f
            while True:
                j = popcount(x)
                v = V[m | x] - V[m]
                if best[j] is None or v < best[j]:
                    best[j] = v
                if x == 0:
                    break
                x = (x - 1) & f
            inc[key] = best = tuple(best)
            return best

        D_V, D_inc = [], []
        for d in range(n_days):
            V, inc = day_tables(day_hours[d])
            D_V.append(V)
            D_inc.append(inc)

        INF = float("inf")
        memo = {}

        def extra_dp(occ, free, rem):
            """Least increase of one person's V to fit `rem` > 0 more blocks into `free`
            (callers look in memo first)."""
            best = [0] + [INF] * rem
            for d in range(n_days):
                f = (free >> day_off[d]) & day_full[d]
                if not f:
                    continue
                inc = D_inc[d]
                if inc is None:
                    incs = (0,) * (popcount(f) + 1)
                else:
                    key = (((occ >> day_off[d]) & day_full[d]) << day_len[d]) | f
                    incs = inc[key]
                    if incs is None:
                        incs = fill_inc(D_V[d], inc, day_len[d], key)
                new = best[:]
                top = len(incs)
                for have in range(rem):
                    bh = best[have]
                    if bh == INF:
                        continue
                    lim = rem - have + 1
                    for j in range(1, top if top < lim else lim):
                        v = bh + incs[j]
                        if v < new[have + j]:
                            new[have + j] = v
                best = new
            r = best[rem]
            if len(memo) > 200000:
                memo.clear()
            memo[(occ, free, rem)] = r
            return r

        memo_get = memo.get

        def extra_of(occ, free, rem):
            if rem == 0:
                return 0
            r = memo_get((occ, free, rem))
            return extra_dp(occ, free, rem) if r is None else r

        # per-slot room counts (Hall's condition on eligibility sets): a necessary room check
        cons = [(e, popcount(e)) for e in sorted(set(celig))]
        ccons = [[j for j, (e, cap) in enumerate(cons) if celig[c] & ~e == 0] for c in range(n)]
        cons_cnt = [[0] * S for _ in cons]
        cons_full = [0] * len(cons)

        occ_p = [0] * nP
        rem_p = p_load[:]
        start_of = [-1] * n
        room_occ = [0] * n_rooms
        room_of = [-1] * n
        day_courses = [[] for _ in range(n_days)]
        unassigned = set()
        root_lb = sum(extra_of(0, p_avail[p], p_load[p]) for p in range(nP)) - const_L
        if root_lb == INF:
            return {}
        st = {"best": INF, "sol": None, "nodes": 0, "until": deadline, "node_cap": 1 << 62,
              "chains": make_chains(range(n)), "global": INF, "tie": False, "order": []}
        rnd = rng.random

        def output(starts, rooms):
            return {cids[c]: (room_names[rooms[c]], corig[c][starts[c]]) for c in range(n)}

        class Stop(Exception):
            pass

        def place_room(c, i, b, d):
            """Room for course c (block b, day d); re-solve day d exactly if no room is
            free. Returns an undo list, or None when the day has no valid room plan."""
            for r in crooms[c]:
                if not room_occ[r] & b:
                    room_occ[r] |= b
                    room_of[c] = r
                    return None, True
            items = day_courses[d] + [c]
            items.sort(key=lambda x: (len(crooms[x]), -cd[x]))
            blocks = [cm[x] << (start_of[x] if x != c else i) for x in items]
            used = [0] * n_rooms
            choice = [0] * len(items)
            budget = [2000]

            def bt(k):
                if k == len(items):
                    return True
                budget[0] -= 1
                if budget[0] < 0:
                    return False
                bx = blocks[k]
                for r in crooms[items[k]]:
                    if not used[r] & bx:
                        used[r] |= bx
                        choice[k] = r
                        if bt(k + 1):
                            return True
                        used[r] ^= bx
                return False

            if not bt(0):
                return None, False
            undo = []
            for x, bx in zip(items, blocks):
                old = room_of[x]
                if old >= 0:
                    room_occ[old] ^= bx
                undo.append((x, old, bx))
            for k, (x, bx) in enumerate(zip(items, blocks)):
                room_of[x] = choice[k]
                room_occ[choice[k]] |= bx
            return undo, True

        def unplace_room(undo, c):
            if undo is None:
                room_occ[room_of[c]] ^= cm[c] << start_of[c]
                room_of[c] = -1
                return
            for x, old, bx in undo:
                room_occ[room_of[x]] ^= bx
            for x, old, bx in undo:
                room_of[x] = old
                if old >= 0:
                    room_occ[old] |= bx

        cinfo = [(c, ct[c], cg[c], cd[c], cs[c], ccons[c]) for c in range(n)]
        V_tot = [0]

        def dfs():
            st["nodes"] += 1
            if st["nodes"] & 255 == 0 and clock() > st["until"]:
                raise Stop
            if st["nodes"] > st["node_cap"]:
                raise Stop
            if not unassigned:
                total = V_tot[0] - const_L
                if total < st["best"]:
                    st["best"] = total
                    st["sol"] = (start_of[:], room_of[:])
                    if total < st["global"]:
                        st["global"] = total
                        holder["out"] = output(start_of, room_of)
                return
            best = st["best"]
            sp, sn = st["chains"]
            occ = occ_p
            sto = start_of
            pick = None
            pick_dom = 0
            pick_size = 1 << 30
            free = [0] * nP
            for info in st["order"]:
                if sto[info[0]] >= 0:
                    continue
                c, pt, pg, dur, smask, cl = info
                B = occ[pt] | occ[pg]
                for j in cl:
                    B |= cons_full[j]
                if dur == 2:
                    B |= B >> 1
                elif dur > 2:
                    Bx = B
                    for k in range(1, dur):
                        Bx |= B >> k
                    B = Bx
                dom = smask & ~B
                a = sp[c]
                if a >= 0:
                    while a >= 0 and sto[a] < 0:
                        a = sp[a]
                    if a >= 0:
                        dom &= ~((2 << sto[a]) - 1)
                a = sn[c]
                if a >= 0:
                    while a >= 0 and sto[a] < 0:
                        a = sn[a]
                    if a >= 0:
                        dom &= (1 << sto[a]) - 1
                if not dom:
                    return
                if dur == 1:
                    u = dom
                elif dur == 2:
                    u = dom | dom << 1
                else:
                    u = expand(c, dom)
                free[pt] |= u
                free[pg] |= u
                sz = popcount(dom)
                if sz < pick_size:
                    pick, pick_dom, pick_size = info, dom, sz
            lb = V_tot[0] - const_L
            ex = [0] * nP
            rem = rem_p
            for p in range(nP):
                r = rem[p]
                if r:
                    o = occ[p]
                    f = free[p]
                    e = memo_get((o, f, r))
                    if e is None:
                        e = extra_dp(o, f, r)
                    ex[p] = e
                    lb += e
                    if lb >= best:
                        return
            c, pt, pg, dur, smask, cl = pick
            mk = cm[c]
            base = lb - ex[pt] - ex[pg]
            ft, fg = free[pt], free[pg]
            rt, rg = rem[pt] - dur, rem[pg] - dur
            ot, og = occ[pt], occ[pg]
            tie = st["tie"]
            cand = []
            dom = pick_dom
            while dom:
                low = dom & -dom
                dom ^= low
                i = low.bit_length() - 1
                b = mk << i
                d = slot_day[i]
                sh, fu, Vd = day_off[d], day_full[d], D_V[d]
                mt = (ot >> sh) & fu
                mg = (og >> sh) & fu
                bb = b >> sh
                dvt = Vd[mt | bb] - Vd[mt]
                dvg = Vd[mg | bb] - Vd[mg]
                v = base + dvt + dvg
                if v >= best:
                    continue
                if rt:
                    nt = ot | b
                    key = (nt, ft & ~nt, rt)
                    e = memo_get(key)
                    if e is None:
                        e = extra_dp(nt, ft & ~nt, rt)
                    v += e
                    if v >= best:
                        continue
                if rg:
                    ng = og | b
                    key = (ng, fg & ~ng, rg)
                    e = memo_get(key)
                    if e is None:
                        e = extra_dp(ng, fg & ~ng, rg)
                    v += e
                    if v >= best:
                        continue
                cand.append((v, rnd() if tie else i, i, dvt, dvg))
            cand.sort()
            unassigned.discard(c)
            try:
                for v, _tie, i, dvt, dvg in cand:
                    if v >= st["best"]:
                        break
                    d = slot_day[i]
                    b = mk << i
                    undo_r, ok = place_room(c, i, b, d)
                    if not ok:
                        continue
                    changed = []
                    for j in cl:
                        cap = cons[j][1]
                        cnt = cons_cnt[j]
                        for k in range(i, i + dur):
                            cnt[k] += 1
                            if cnt[k] == cap:
                                cons_full[j] |= 1 << k
                                changed.append((j, k))
                    occ[pt] = ot | b
                    occ[pg] = og | b
                    rem[pt] = rt
                    rem[pg] = rg
                    V_tot[0] += dvt + dvg
                    sto[c] = i
                    day_courses[d].append(c)
                    try:
                        dfs()
                    finally:
                        day_courses[d].pop()
                        unplace_room(undo_r, c)
                        sto[c] = -1
                        V_tot[0] -= dvt + dvg
                        rem[pt] = rt + dur
                        rem[pg] = rg + dur
                        occ[pt] = ot
                        occ[pg] = og
                        for j in cl:
                            cnt = cons_cnt[j]
                            for k in range(i, i + dur):
                                cnt[k] -= 1
                        for j, k in changed:
                            cons_full[j] &= ~(1 << k)
                    if st["best"] <= root_lb:
                        break
            finally:
                unassigned.add(c)

        def reset():
            for p in range(nP):
                occ_p[p] = 0
                rem_p[p] = p_load[p]
            V_tot[0] = 0
            for j in range(len(cons)):
                cons_full[j] = 0
                cnt = cons_cnt[j]
                for k in range(S):
                    cnt[k] = 0
            for r in range(n_rooms):
                room_occ[r] = 0
            for c in range(n):
                room_of[c] = -1
                start_of[c] = -1
            for d in range(n_days):
                day_courses[d].clear()

        def apply(c, i, r):
            b = cm[c] << i
            d = slot_day[i]
            sh, fu, Vd = day_off[d], day_full[d], D_V[d]
            for p in (ct[c], cg[c]):
                m = (occ_p[p] >> sh) & fu
                V_tot[0] += Vd[m | (b >> sh)] - Vd[m]
                occ_p[p] |= b
                rem_p[p] -= cd[c]
            for j in ccons[c]:
                cap = cons[j][1]
                cnt = cons_cnt[j]
                for k in range(i, i + cd[c]):
                    cnt[k] += 1
                    if cnt[k] == cap:
                        cons_full[j] |= 1 << k
            room_occ[r] |= b
            room_of[c] = r
            start_of[c] = i
            day_courses[d].append(c)

        # ---- 1. complete branch and bound for a short share of the time ----
        proven = False
        reset()
        unassigned.update(range(n))
        st["order"] = cinfo
        st["until"] = t_begin + TIME_LIMIT * BNB_SHARE
        try:
            dfs()
            proven = True
        except Stop:
            pass
        if st["sol"] is None and not proven:
            st["until"] = deadline  # no timetable yet: keep the complete search going
            try:
                dfs()
                proven = True
            except Stop:
                pass
        if st["sol"] is None:
            return {}
        def make_day_search(bound, until):
            """Branch and bound over the day of each course, run in short slices.

            Once every course has a day, each day can be solved on its own, so the search
            only needs person-days plus the fewest gaps of each day. run(until) returns True
            when the tree is exhausted; if a day sub-search gave up, `tainted` is set and an
            exhausted tree proves nothing."""
            DINF = 1 << 30
            # ---- static model on ORIGINAL slot indices ----
            day_slots = [[] for _ in range(n_days)]
            for s in range(S):
                day_slots[day_index[slots[s]["day"]]].append(s)
            nd, ns = n_days, S
            sday = [0] * ns
            sbit = [0] * ns
            daymask = [0] * nd
            gap_t = []
            for k, lst in enumerate(day_slots):
                lst.sort(key=lambda s: (slots[s]["start"], s))
                hours = [slots[s]["start"] for s in lst]
                width = len(lst)
                for b, s in enumerate(lst):
                    sday[s] = k
                    sbit[s] = b
                    daymask[k] |= 1 << s
                gt = [0] * (1 << width)
                for mask in range(1, 1 << width):
                    hs = {hours[b] for b in range(width) if mask >> b & 1}
                    gt[mask] = (max(hs) + 2 - min(hs)) // 2 - len(hs)
                gap_t.append(gt)
            tp, gp, dur = ct, cg, cd
            npers = nP
            sm, pl, elig, cls = [], [], [], []
            class_of = {}
            for c in range(n):
                d = cd[c]
                m = 0
                row = [None] * ns
                for s in sorted(corig[c].values()):
                    m |= 1 << s
                    lm = 0
                    for q in range(s, s + d):
                        lm |= 1 << sbit[q]
                    row[s] = (((1 << d) - 1) << s, sday[s], lm, tuple(range(s, s + d)))
                sm.append(m)
                pl.append(row)
                rs = tuple(crooms[c])
                elig.append(rs)
                cls.append(class_of.setdefault(frozenset(rs), len(class_of)))
            classes = [None] * len(class_of)
            for key, e in class_of.items():
                classes[e] = key
            nc = len(classes)
            csize = [len(e) for e in classes]
            live = []
            for f in range(nc):
                inside = [i for i in range(n) if classes[cls[i]] <= classes[f]]
                conc = min(len({tp[i] for i in inside}), len({gp[i] for i in inside}))
                if conc > csize[f]:
                    live.append(f)
            supc = [[f for f in live if classes[e] <= classes[f]] for e in range(nc)]
            csup = [supc[cls[i]] for i in range(n)]
            load = [0] * npers
            pcourses = [[] for _ in range(npers)]
            cov = [[0] * nd for _ in range(npers)]
            for i in range(n):
                for p in (tp[i], gp[i]):
                    load[p] += dur[i]
                    pcourses[p].append(i)
                    x = sm[i]
                    while x:
                        low = x & -x
                        s = low.bit_length() - 1
                        x ^= low
                        cov[p][sday[s]] |= pl[i][s][0]
            pcap = [[popcount(cm_) for cm_ in cov[p]] for p in range(npers)]
            mindays = []
            for p in range(npers):
                caps = sorted(pcap[p], reverse=True)
                need, j = load[p], 0
                while need > 0 and j < len(caps):
                    need -= caps[j]
                    j += 1
                mindays.append(max(j, 1 if load[p] else 0))
            dset = []
            for i in range(n):
                d = 0
                for k in range(nd):
                    if sm[i] & daymask[k]:
                        d |= 1 << k
                dset.append(d)
            durs = sorted(set(dur))
            widths = [popcount(daymask[k]) for k in range(nd)]

            def solo_of(p, cap):
                # exact optimum of person p scheduled alone (a static lower bound)
                cs_ = sorted(pcourses[p], key=lambda i: popcount(sm[i]))
                if not cs_:
                    return 0
                pd = [0] * nd
                tail_load = [0] * (len(cs_) + 1)
                for j in range(len(cs_) - 1, -1, -1):
                    tail_load[j] = tail_load[j + 1] + dur[cs_[j]]
                lo_bound = mindays[p]
                best = [DINF]
                nodes = [0]
                aborted = [False]

                def rec(j, occ, days, gaps):
                    nodes[0] += 1
                    if nodes[0] > cap or (not nodes[0] & 255 and clock() > until):
                        aborted[0] = True
                        return
                    if j == len(cs_):
                        if days + gaps < best[0]:
                            best[0] = days + gaps
                        return
                    g = gaps - tail_load[j]
                    if max(days, lo_bound) + (g if g > 0 else 0) >= best[0]:
                        return
                    i = cs_[j]
                    row = pl[i]
                    vals = []
                    x = sm[i]
                    while x:
                        low = x & -x
                        s = low.bit_length() - 1
                        x ^= low
                        gm, k, lm, _ = row[s]
                        if occ & gm:
                            continue
                        a = pd[k]
                        gt = gap_t[k]
                        vals.append(((not a) + gt[a | lm] - gt[a], s))
                    vals.sort()
                    for _, s in vals:
                        gm, k, lm, _ = row[s]
                        a = pd[k]
                        gt = gap_t[k]
                        pd[k] = a | lm
                        rec(j + 1, occ | gm, days + (not a), gaps + gt[a | lm] - gt[a])
                        pd[k] = a
                        if aborted[0] or best[0] <= lo_bound:
                            return

                rec(0, 0, 0, 0)
                return lo_bound if aborted[0] else best[0]

            solo = list(mindays)
            for p in range(npers):
                if clock() > until:
                    break
                solo[p] = max(solo_of(p, 20000), mindays[p])

            def hitting(sets):
                # fewest days meeting every day-set (exact up to 2, otherwise reports 3)
                if not sets:
                    return 0
                inter, union = -1, 0
                for x in sets:
                    inter &= x
                    union |= x
                if inter:
                    return 1
                k = 0
                while union >> k:
                    if union >> k & 1:
                        rest = -1
                        for x in sets:
                            if not x >> k & 1:
                                rest &= x
                        if rest:
                            return 2
                    k += 1
                return 3

            def person_day_gaps(k, cs_, cap=5000):
                # fewest gaps one person's courses can have alone on day k (0 if unsure)
                dm = daymask[k]
                gt = gap_t[k]
                cs_ = sorted(cs_, key=lambda i: popcount(sm[i] & dm))
                best = [DINF]
                nodes = [0]

                def rec(j, occ, loc):
                    nodes[0] += 1
                    if nodes[0] > cap:
                        return
                    if j == len(cs_):
                        if gt[loc] < best[0]:
                            best[0] = gt[loc]
                        return
                    i = cs_[j]
                    x = sm[i] & dm
                    while x:
                        low = x & -x
                        s = low.bit_length() - 1
                        x ^= low
                        gm, _, lm, _ = pl[i][s]
                        if occ & gm:
                            continue
                        rec(j + 1, occ | gm, loc | lm)
                        if best[0] == 0:
                            return

                rec(0, 0, 0)
                return 0 if nodes[0] > cap else best[0]

            class DaySolver:
                """Exact arrangement of one day's course set (starts and rooms), memoised."""

                def __init__(self, pgaps):
                    self.pgaps = pgaps
                    self.wit = {}
                    self.exact = True
                    self.opt = {}
                    self.tainted = False

                def gaps_of(self, k, starts):
                    loc = {}
                    for j, s in starts.items():
                        lm = pl[j][s][2]
                        for p in (tp[j], gp[j]):
                            loc[p] = loc.get(p, 0) | lm
                    gt = gap_t[k]
                    return sum(gt[m] for m in loc.values())

                def lower(self, k, cset):
                    bits = {}
                    x = cset
                    while x:
                        low = x & -x
                        j = low.bit_length() - 1
                        x ^= low
                        for p in (tp[j], gp[j]):
                            bits[p] = bits.get(p, 0) | low
                    return sum(self.pgaps(p, k, b) for p, b in bits.items())

                def insert(self, k, base, i):
                    w = self.wit.get((k, base))
                    if not w:
                        return None
                    starts, rooms = w
                    t, g = tp[i], gp[i]
                    busy = 0
                    lt = lg = 0
                    rocc = {}
                    for j, s in starts.items():
                        gm, _, lm, _ = pl[j][s]
                        if tp[j] == t or gp[j] == g:
                            busy |= gm
                        if tp[j] == t:
                            lt |= lm
                        if gp[j] == g:
                            lg |= lm
                        r = rooms[j]
                        rocc[r] = rocc.get(r, 0) | gm
                    gt = gap_t[k]
                    bestv = None
                    x = sm[i] & daymask[k]
                    while x:
                        low = x & -x
                        s = low.bit_length() - 1
                        x ^= low
                        gm, _, lm, _ = pl[i][s]
                        if gm & busy:
                            continue
                        for r in elig[i]:
                            if not rocc.get(r, 0) & gm:
                                v = gt[lt | lm] - gt[lt] + gt[lg | lm] - gt[lg]
                                if bestv is None or v < bestv[0]:
                                    bestv = (v, s, r)
                                break
                    if bestv is None:
                        return None
                    st_ = dict(starts)
                    rm = dict(rooms)
                    st_[i] = bestv[1]
                    rm[i] = bestv[2]
                    return st_, rm

                def search(self, k, cset, optimize, ub=DINF, lb=0, cap=200000):
                    dm = daymask[k]
                    cs_ = [i for i in range(n) if cset >> i & 1]
                    dom = {i: sm[i] & dm for i in cs_}
                    if not all(dom.values()):
                        return DINF, None, None
                    persons_ = sorted({tp[i] for i in cs_} | {gp[i] for i in cs_})
                    occ = {p: 0 for p in persons_}
                    loc = {p: 0 for p in persons_}
                    prem = {p: 0 for p in persons_}
                    for i in cs_:
                        prem[tp[i]] += dur[i]
                        prem[gp[i]] += dur[i]
                    gt = gap_t[k]
                    cnt, full, start = {}, {}, {}
                    width = widths[k]
                    cneed = {}
                    for i in cs_:
                        for e in csup[i]:
                            cneed[e] = cneed.get(e, 0) + dur[i]
                    for e, v in cneed.items():
                        if v > csize[e] * width:
                            return DINF, None, None
                    best = [ub, None, None]
                    nodes = [0]
                    aborted = [False]
                    free = list(cs_)

                    def rooms_ok():
                        lst = sorted(cs_, key=lambda i: (start[i], len(elig[i])))
                        rocc = {}
                        room = {}

                        def dfs_r(idx):
                            if idx == len(lst):
                                return True
                            i = lst[idx]
                            gm = pl[i][start[i]][0]
                            for r in elig[i]:
                                o = rocc.get(r, 0)
                                if not o & gm:
                                    rocc[r] = o | gm
                                    room[i] = r
                                    if dfs_r(idx + 1):
                                        return True
                                    rocc[r] = o
                            return False
                        return room if dfs_r(0) else None

                    def rec(nfree, g):
                        nodes[0] += 1
                        if nodes[0] > cap or (not nodes[0] & 255 and clock() > deadline):
                            aborted[0] = True
                            return True
                        if not nfree:
                            if g < best[0]:
                                room = rooms_ok()
                                if room is not None:
                                    best[0] = g
                                    best[1] = dict(start)
                                    best[2] = room
                                    if not optimize or g <= lb:
                                        return True
                            return False
                        h_lb = 0
                        for p in persons_:
                            h = gt[loc[p]] - prem[p]
                            if h > 0:
                                h_lb += h
                        if h_lb >= best[0]:
                            return False
                        cover = {}
                        ccov = {}
                        cfree = {}
                        bj, bc, bfs = -1, DINF, 0
                        for j in range(nfree):
                            i = free[j]
                            t, u = tp[i], gp[i]
                            F = occ[t] | occ[u]
                            for e in csup[i]:
                                F |= full.get(e, 0)
                            d = dur[i]
                            G = F
                            for q in range(1, d):
                                G |= F >> q
                            fs = dom[i] & ~G
                            if not fs:
                                return False
                            cv = fs
                            for q in range(1, d):
                                cv |= fs << q
                            cover[t] = cover.get(t, 0) | cv
                            cover[u] = cover.get(u, 0) | cv
                            for e in csup[i]:
                                ccov[e] = ccov.get(e, 0) | cv
                                cfree[e] = cfree.get(e, 0) + d
                            c_ = popcount(fs)
                            if c_ < bc:
                                bc, bj, bfs = c_, j, fs
                        for p, cv in cover.items():
                            if popcount(cv) < prem[p]:
                                return False
                        for e, need in cfree.items():
                            ce = cnt.get(e, {})
                            z = csize[e]
                            room_left = 0
                            x = ccov[e]
                            while x:
                                low = x & -x
                                q = low.bit_length() - 1
                                x ^= low
                                room_left += z - ce.get(q, 0)
                            if room_left < need:
                                return False
                        last = nfree - 1
                        free[bj], free[last] = free[last], free[bj]
                        i = free[last]
                        t, u = tp[i], gp[i]
                        vals = []
                        x = bfs
                        while x:
                            low = x & -x
                            s = low.bit_length() - 1
                            x ^= low
                            lm = pl[i][s][2]
                            a, b = loc[t], loc[u]
                            vals.append((gt[a | lm] - gt[a] + gt[b | lm] - gt[b], s))
                        vals.sort()
                        stop = False
                        d = dur[i]
                        for dg, s in vals:
                            gm, _, lm, block = pl[i][s]
                            occ[t] |= gm
                            occ[u] |= gm
                            lt, lu = loc[t], loc[u]
                            loc[t] = lt | lm
                            loc[u] = lu | lm
                            prem[t] -= d
                            prem[u] -= d
                            changed = []
                            for e in csup[i]:
                                ce = cnt.setdefault(e, {})
                                for q in block:
                                    v = ce.get(q, 0) + 1
                                    ce[q] = v
                                    if v == csize[e]:
                                        full[e] = full.get(e, 0) | (1 << q)
                                        changed.append((e, q))
                            start[i] = s
                            stop = rec(last, g + dg)
                            del start[i]
                            for e in csup[i]:
                                ce = cnt[e]
                                for q in block:
                                    ce[q] -= 1
                            for e, q in changed:
                                full[e] &= ~(1 << q)
                            prem[t] += d
                            prem[u] += d
                            loc[t] = lt
                            loc[u] = lu
                            occ[t] &= ~gm
                            occ[u] &= ~gm
                            if stop:
                                break
                        free[bj], free[last] = free[last], free[bj]
                        return stop

                    rec(len(free), 0)
                    self.exact = not aborted[0]
                    if aborted[0] and best[1] is None:
                        return None, None, None
                    return best[0], best[1], best[2]

                def feasible(self, k, cset, base=None, i=None):
                    key = (k, cset)
                    if key in self.wit:
                        return self.wit[key] is not None
                    w = self.insert(k, base, i) if base is not None else None
                    if w is None:
                        g, st_, rm = self.search(k, cset, optimize=False)
                        if g is None:
                            return True  # unknown: treat as feasible, do not cache
                        w = (st_, rm) if st_ is not None else None
                    self.wit[key] = w
                    return w is not None

                def best(self, k, cset):
                    key = (k, cset)
                    r = self.opt.get(key)
                    if r is not None:
                        return r
                    lb = self.lower(k, cset)
                    w = self.wit.get(key)
                    gw = self.gaps_of(k, w[0]) if w else DINF
                    if w and gw <= lb:
                        r = (gw, w[0], True)
                    else:
                        g, st_, rm = self.search(k, cset, optimize=True, ub=gw, lb=lb)
                        exact = self.exact
                        if not exact:
                            self.tainted = True
                        if st_ is not None:
                            r = (g, st_, exact)
                            self.wit[key] = (st_, rm)
                        elif w:
                            r = (gw, w[0], exact)
                        elif g is None:
                            self.tainted = True
                            return DINF, None, False
                        else:
                            r = (DINF, None, True)
                            self.wit[key] = None
                    self.opt[key] = r
                    return r

            class DaySearch:
                def __init__(self, bound):
                    self.best = [bound, None, 0]
                    self.done = False
                    self.slice_end = [0.0]
                    self.solver = None
                    self.gen = self.day_search()

                @property
                def tainted(self):
                    return self.solver is not None and self.solver.tainted

                def run(self, until_):
                    if not self.done:
                        self.slice_end[0] = until_
                        try:
                            next(self.gen)
                        except StopIteration:
                            self.done = True
                    return self.done

                def day_search(self):
                    best, slice_end = self.best, self.slice_end
                    pload = [[0] * nd for _ in range(npers)]
                    pcnt = [[0] * nd for _ in range(npers)]
                    used = [0] * npers
                    nday = [0] * npers
                    freecap = [0] * npers
                    prem = list(load)
                    pfull = [{d: 0 for d in durs} for _ in range(npers)]
                    rcap = [[csize[e] * widths[k] for k in range(nd)] for e in range(nc)]
                    rload = [[0] * nd for _ in range(nc)]
                    rfull = [{d: 0 for d in durs} for _ in range(nc)]
                    for p in range(npers):
                        for k in range(nd):
                            for d in durs:
                                if d > pcap[p][k]:
                                    pfull[p][d] |= 1 << k
                    for e in range(nc):
                        for k in range(nd):
                            for d in durs:
                                if d > rcap[e][k]:
                                    rfull[e][d] |= 1 << k
                    onday = [0] * nd
                    pset = [[0] * nd for _ in range(npers)]
                    mgv = [[0] * nd for _ in range(npers)]
                    mgsum = [0] * npers
                    pmemo = {}
                    posgap = set()
                    nodes = [0]
                    free = list(range(n))

                    def mg(p, k, cbits):
                        key = (p, k, cbits)
                        v = pmemo.get(key)
                        if v is None:
                            cs_ = [i for i in range(n) if cbits >> i & 1]
                            v = person_day_gaps(k, cs_) if cs_ else 0
                            pmemo[key] = v
                        return v

                    DS = self.solver = DaySolver(mg)

                    def rec(nfree):
                        nodes[0] += 1
                        if not nodes[0] & 63 and clock() > slice_end[0]:
                            yield
                        if not nfree:
                            total = sum(nday)
                            if total >= best[0]:
                                return
                            arr = {}
                            for k in range(nd):
                                if onday[k]:
                                    g, st_, _ = DS.best(k, onday[k])
                                    if g >= DINF:
                                        return
                                    total += g
                                    if total >= best[0]:
                                        return
                                    arr.update(st_)
                            best[0] = total
                            best[1] = arr
                            best[2] += 1
                            return
                        need = None
                        fill = None
                        couple = None
                        bj, bc, bdom = -1, DINF, 0
                        for j in range(nfree):
                            i = free[j]
                            t, g, d = tp[i], gp[i], dur[i]
                            blocked = pfull[t][d] | pfull[g][d]
                            for e in csup[i]:
                                blocked |= rfull[e][d]
                            dom = dset[i] & ~blocked
                            if not dom:
                                return
                            if posgap:
                                for (p, k) in posgap:
                                    if (p == t or p == g) and dom >> k & 1:
                                        if fill is None:
                                            fill = {}
                                        fill[(p, k)] = fill.get((p, k), 0) + d
                            ut = used[t]
                            ug = used[g]
                            if ut and not dom & ut:
                                if need is None:
                                    need = {}
                                need.setdefault(t, []).append(dom)
                            if ug and not dom & ug:
                                if need is None:
                                    need = {}
                                need.setdefault(g, []).append(dom)
                            if ut and ug and dom & ut and dom & ug and not dom & ut & ug:
                                if couple is None:
                                    couple = []
                                couple.append((t, g))
                            c_ = popcount(dom)
                            if c_ < bc:
                                bc, bj, bdom = c_, j, dom
                        lb = 0
                        plain = 0
                        for p in range(npers):
                            v = nday[p]
                            if need is not None and p in need:
                                v += hitting(need[p])
                            elif not v:
                                v = 1
                            elif prem[p] > freecap[p]:
                                v += 1
                            else:
                                plain |= 1 << p
                            if mgsum[p]:
                                for k in range(nd):
                                    m = mgv[p][k]
                                    if m:
                                        if fill is not None:
                                            m -= fill.get((p, k), 0)
                                        if m > 0:
                                            v += m
                                            plain &= ~(1 << p)
                            if v < solo[p]:
                                v = solo[p]
                                plain &= ~(1 << p)
                            lb += v
                        if couple is not None:
                            for (t, g) in couple:
                                if plain >> t & 1 and plain >> g & 1:
                                    plain &= ~((1 << t) | (1 << g))
                                    lb += 1
                        if lb >= best[0]:
                            return
                        last = nfree - 1
                        free[bj], free[last] = free[last], free[bj]
                        i = free[last]
                        t, g, d = tp[i], gp[i], dur[i]
                        vals = []
                        x = bdom
                        while x:
                            low = x & -x
                            k = low.bit_length() - 1
                            x ^= low
                            vals.append(((not used[t] >> k & 1) + (not used[g] >> k & 1), k))
                        vals.sort()
                        bit = 1 << i
                        sup = csup[i]
                        for _, k in vals:
                            if not DS.feasible(k, onday[k] | bit, onday[k], i):
                                continue
                            kb = 1 << k
                            onday[k] |= bit
                            prem[t] -= d
                            prem[g] -= d
                            saved = []
                            for p in (t, g):
                                ld = pload[p][k] + d
                                pload[p][k] = ld
                                pcnt[p][k] += 1
                                if pcnt[p][k] == 1:
                                    used[p] |= kb
                                    nday[p] += 1
                                    freecap[p] += pcap[p][k] - d
                                else:
                                    freecap[p] -= d
                                pf = pfull[p]
                                for dd in durs:
                                    if ld + dd > pcap[p][k]:
                                        pf[dd] |= kb
                                pset[p][k] |= bit
                                old = mgv[p][k]
                                new = mg(p, k, pset[p][k])
                                saved.append((p, old))
                                mgv[p][k] = new
                                mgsum[p] += new - old
                                if new:
                                    posgap.add((p, k))
                                else:
                                    posgap.discard((p, k))
                            for e in sup:
                                rl = rload[e][k] + d
                                rload[e][k] = rl
                                rf = rfull[e]
                                for dd in durs:
                                    if rl + dd > rcap[e][k]:
                                        rf[dd] |= kb
                            yield from rec(last)
                            for e in sup:
                                rl = rload[e][k] - d
                                rload[e][k] = rl
                                rf = rfull[e]
                                for dd in durs:
                                    if rl + dd <= rcap[e][k]:
                                        rf[dd] &= ~kb
                            for p, old in saved:
                                pset[p][k] &= ~bit
                                mgsum[p] += old - mgv[p][k]
                                mgv[p][k] = old
                                if old:
                                    posgap.add((p, k))
                                else:
                                    posgap.discard((p, k))
                            for p in (t, g):
                                ld = pload[p][k] - d
                                pload[p][k] = ld
                                pcnt[p][k] -= 1
                                if pcnt[p][k] == 0:
                                    used[p] &= ~kb
                                    nday[p] -= 1
                                    freecap[p] -= pcap[p][k] - d
                                else:
                                    freecap[p] += d
                                pf = pfull[p]
                                for dd in durs:
                                    if ld + dd <= pcap[p][k]:
                                        pf[dd] &= ~kb
                            prem[t] += d
                            prem[g] += d
                            onday[k] &= ~bit
                        free[bj], free[last] = free[last], free[bj]

                    yield from rec(n)

            def rooms_for(starts):
                # exact room matching of a full timetable (original starts), day by day
                by_day = [[] for _ in range(nd)]
                for i in range(n):
                    by_day[sday[starts[i]]].append(i)
                room = [None] * n

                def dfs_r(lst, idx, rocc):
                    if idx == len(lst):
                        return True
                    i = lst[idx]
                    gm = pl[i][starts[i]][0]
                    for r in elig[i]:
                        o = rocc.get(r, 0)
                        if not o & gm:
                            rocc[r] = o | gm
                            room[i] = r
                            if dfs_r(lst, idx + 1, rocc):
                                return True
                            rocc[r] = o
                    return False

                for lst in by_day:
                    lst.sort(key=lambda i: (starts[i], len(elig[i])))
                    if not dfs_r(lst, 0, {}):
                        return None
                return room

            ds = DaySearch(bound)
            ds.rooms_for = rooms_for
            return ds

        # ---- 2. large neighbourhood search ----
        if not proven and st["best"] > root_lb:
            cur_starts, cur_rooms = st["sol"]
            cur_cost = st["best"]
            best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
            size = min(n, 6)
            people = [p for p in range(nP) if p_courses[p]]
            slices = list(BNB_SLICES)
            stall = 0  # LNS iterations since the best penalty last improved
            day = None
            day_on = len(problem["courses"]) == n
            day_next = clock() + DAY_FIRST
            while clock() < deadline and best_cost > root_lb:
                if day_on and clock() >= day_next:
                    # exact day search, bounded by the best penalty so far; if its tree
                    # runs out (and no day sub-search gave up), best_cost is optimal
                    try:
                        if day is None:
                            day = make_day_search(best_cost, clock() + 0.05)
                        if day.best[0] > best_cost:
                            day.best[0] = best_cost
                        finds = day.best[2]
                        exhausted = day.run(min(deadline, clock() + DAY_TURN))
                        if day.best[2] != finds and day.best[0] < best_cost:
                            arr = day.best[1]
                            starts = [arr[c] for c in range(n)]
                            rooms = day.rooms_for(starts)
                            ok = False
                            if rooms is not None:
                                new_starts = [pos[s] for s in starts]
                                if official_penalty(output(new_starts, rooms)) == day.best[0]:
                                    ok = True
                                    cur_starts, cur_rooms, cur_cost = new_starts, rooms[:], day.best[0]
                                    best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
                                    holder["out"] = output(cur_starts, cur_rooms)
                                    stall = 0
                            if not ok:
                                day_on = False  # never expected: stop trusting it
                                continue
                        if exhausted:
                            if not day.tainted:
                                break
                            day_on = False
                    except Exception:  # noqa: BLE001 - the day search is only an extra
                        day_on = False
                    day_next = clock() + LNS_TURN
                    continue
                used = (clock() - t_begin) / TIME_LIMIT
                if slices and (used >= slices[0][0] or stall >= SLICE_STALL):
                    # complete branch and bound again, bounded by the best penalty so far;
                    # started early when LNS stalls, so a proof can end the search sooner
                    f0, f1 = slices.pop(0)
                    f1 = min(1.0, used + f1 - f0)
                    reset()
                    unassigned.clear()
                    unassigned.update(range(n))
                    st["chains"] = make_chains(range(n))
                    st["order"] = cinfo
                    st["tie"] = False
                    st["best"] = best_cost
                    st["sol"] = None
                    st["until"] = t_begin + TIME_LIMIT * f1
                    st["node_cap"] = 1 << 62
                    done = True
                    try:
                        dfs()
                    except Stop:
                        done = False
                    if st["sol"] is not None and st["best"] < best_cost:
                        best_cost = st["best"]
                        best_sol = (st["sol"][0][:], st["sol"][1][:])
                        cur_starts, cur_rooms, cur_cost = best_sol[0][:], best_sol[1][:], best_cost
                    if done:
                        break  # nothing better than best_cost exists: optimal
                    continue
                r = rng.random()
                free_set = set()
                if r < 0.4:
                    free_set.update(p_courses[rng.choice(people)])
                elif r < 0.7 and n_days > 1:
                    d1, d2 = rng.sample(range(n_days), 2)
                    on = [c for c in range(n) if slot_day[cur_starts[c]] in (d1, d2)]
                    rng.shuffle(on)
                    free_set.update(on[:size + 2])
                while len(free_set) < size:
                    free_set.add(rng.randrange(n))
                reset()
                for c in range(n):
                    if c not in free_set:
                        apply(c, cur_starts[c], cur_rooms[c])
                unassigned.clear()
                unassigned.update(free_set)
                st["chains"] = make_chains(sorted(free_set))
                st["order"] = [cinfo[c] for c in sorted(free_set)]
                st["tie"] = True
                st["best"] = cur_cost + 1
                st["sol"] = None
                st["until"] = deadline
                st["node_cap"] = st["nodes"] + SUB_NODES
                finished = True
                try:
                    dfs()
                except Stop:
                    finished = False
                stall += 1
                if st["sol"] is not None:
                    new_starts, new_rooms = st["sol"]
                    if st["best"] < cur_cost or new_starts != cur_starts:
                        cur_starts, cur_rooms, cur_cost = new_starts, new_rooms, st["best"]
                        if cur_cost < best_cost:
                            best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
                            stall = 0
                if finished and len(free_set) == n and st["best"] >= cur_cost:
                    break  # everything was free and nothing better exists: optimal
                if finished and size < n:
                    size += 1
                elif not finished and size > 4:
                    size -= 1
            st["best"], st["sol"] = best_cost, best_sol
        return output(*st["sol"])

    holder = {}
    result = None
    try:
        result = engine(holder)
    except Exception:  # noqa: BLE001 - keep the best timetable found so far
        result = None
    candidates = [x for x in (result, holder.get("out")) if x]
    if len(candidates) == 2 and candidates[0] == candidates[1]:
        del candidates[1]  # the same timetable: check it once
    best, best_pen = None, None
    for cand in candidates:
        try:
            pen = official_penalty(cand)
        except Exception:  # noqa: BLE001 - malformed input: cannot check, keep as a last resort
            pen = None
            if best is None:
                best = cand
            continue
        if pen is not None and (best_pen is None or pen < best_pen):
            best, best_pen = cand, pen
    if best_pen is None:
        try:
            found = fallback(max(deadline, clock() + 0.3))
            if found and official_penalty(found) is not None:
                return found
        except Exception:  # noqa: BLE001
            pass
    if best is None:
        return {}
    return dict(best)


# ====================== END STUDENT SECTION ======================


def timetable_metrics(problem, assignment):
    """For a VALID complete timetable, return days and internal idle 2h blocks.

    Days: sum distinct teaching/attendance days per teacher and per group.
    Gaps: for each teacher/group and each day separately, count empty two-hour
    blocks between the first occupied block and the END of the last one.
    Empty time before/after classes and overnight time do not count.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    metrics = {}
    for kind, field in (("teacher", "teacher"), ("group", "group")):
        by_person_day = {}
        for cid, placement in assignment.items():
            for s in occupied_slots(problem, cid, placement):
                slot = problem["slots"][s]
                key = (courses[cid][field], slot["day"])
                by_person_day.setdefault(key, set()).add(slot["start"])
        metrics[kind + "_days"] = len(by_person_day)
        metrics[kind + "_gaps"] = sum(
            (max(hours) + 2 - min(hours)) // 2 - len(hours)
            for hours in by_person_day.values()
        )
    return metrics


def validate_schedule(problem, assignment):
    """Single source of truth for local tests and classroom comparison.

    Partial results, extra course IDs, malformed output and every hard-constraint
    violation are invalid. Soft metrics are computed only for valid timetables.
    """
    courses = {c["id"]: c for c in problem["courses"]}
    total = len(courses)
    result = {"valid": False, "errors": [], "scheduled": 0, "total": total,
              "metrics": None, "penalty": None}
    errors = result["errors"]
    if not isinstance(assignment, dict):
        errors.append("Return a dictionary {course_id: (room_id, start_slot_index)}.")
        return result
    result["scheduled"] = len(set(assignment).intersection(courses))
    missing = set(courses) - set(assignment)
    extra = set(assignment) - set(courses)
    if missing:
        errors.append("Missing courses: " + ", ".join(sorted(missing)))
    if extra:
        errors.append("Unknown course IDs: " + ", ".join(sorted(map(str, extra))))
    valid_blocks = {}
    domains = {cid: legal_placements(problem, cid) for cid in courses}
    for cid, placement in assignment.items():
        if cid not in courses:
            continue
        block = occupied_slots(problem, cid, placement)
        if not block:
            errors.append(f"{cid}: malformed placement or non-consecutive/day-crossing slots.")
            continue
        if tuple(placement) not in domains[cid]:
            errors.append(f"{cid}: room type/capacity or teacher availability violated.")
        valid_blocks[cid] = set(block)
    ids = sorted(valid_blocks)
    for pos, cid in enumerate(ids):
        c = courses[cid]
        for oid in ids[pos + 1:]:
            if not valid_blocks[cid].intersection(valid_blocks[oid]):
                continue
            oc = courses[oid]
            shared = []
            if assignment[cid][0] == assignment[oid][0]:
                shared.append("room")
            if c["teacher"] == oc["teacher"]:
                shared.append("teacher")
            if c["group"] == oc["group"]:
                shared.append("student group")
            if shared:
                errors.append(f"{cid} / {oid}: overlapping " + ", ".join(shared) + ".")
    if not errors:
        result["valid"] = True
        result["metrics"] = timetable_metrics(problem, assignment)
        result["penalty"] = sum(result["metrics"].values())
    return result


def public_problems():
    """Independent copies of three public, verified feasible cases (6/10/14 courses)."""
    return copy.deepcopy(_PUBLIC_PROBLEMS)


def render_timetable(problem, assignment, path):
    """Write an offline, printable HTML timetable using the canonical validator."""
    report = validate_schedule(problem, assignment)
    esc = html.escape
    courses = {c["id"]: c for c in problem["courses"]}
    rows = []
    for s, slot in enumerate(problem["slots"]):
        cells = [f"<th>{esc(slot['day'])} {slot['start']:02d}:00–{slot['start']+2:02d}:00</th>"]
        for room in problem["rooms"]:
            events = []
            if isinstance(assignment, dict):
                for cid, value in assignment.items():
                    if cid in courses and s in occupied_slots(problem, cid, value) and value[0] == room["id"]:
                        c = courses[cid]
                        events.append(f"<b>{esc(cid)}</b><br>{esc(c['teacher'])} · {esc(c['group'])}")
            cells.append(f"<td class='{'collision' if len(events)>1 else 'occupied' if events else ''}'>" + "<hr>".join(events) + "</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    status = "VALID" if report["valid"] else "NOT VALID"
    details = (f"Penalty {report['penalty']} · " + esc(str(report["metrics"]))) if report["valid"] else "<br>".join(esc(e) for e in report["errors"])
    headers = "".join(f"<th>{esc(r['id'])}<br>{r['capacity']} · {esc(r['type'])}</th>" for r in problem["rooms"])
    page = f"""<!doctype html><html lang='en'><meta charset='utf-8'>
<meta name='viewport' content='width=device-width'><title>{esc(problem['name'])}</title>
<style>body{{font:17px system-ui;margin:30px;color:#15283b}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #becbd4;padding:10px;min-width:120px}}td{{height:42px}}th{{background:#edf2f6}}.occupied{{background:#e0f2ed}}.collision{{background:#ffcdcd}}p{{line-height:1.5}}@media print{{body{{margin:0;font-size:11px}}}}</style>
<h1>{esc(problem['name'])}</h1><p><b>{status}</b> · {report['scheduled']}/{report['total']} courses</p>
<p>{details}</p><table><thead><tr><th>Time</th>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Each row is one two-hour block. A two-block course appears in both rows. Teacher and group conflicts are listed above even when they occur in different rooms.</p></html>"""
    Path(path).write_text(page, encoding="utf-8")


_PUBLIC_PROBLEMS = {'tiny': {'name': '6 courses on 2 days',
          'slots': [{'day': 'Mon', 'start': 8},
                    {'day': 'Mon', 'start': 10},
                    {'day': 'Mon', 'start': 12},
                    {'day': 'Mon', 'start': 14},
                    {'day': 'Tue', 'start': 8},
                    {'day': 'Tue', 'start': 10},
                    {'day': 'Tue', 'start': 12},
                    {'day': 'Tue', 'start': 14}],
          'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                    {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                    {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
          'courses': [{'id': 'C01',
                       'teacher': 'T4',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C03',
                       'teacher': 'T3',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C04',
                       'teacher': 'T2',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C02',
                       'teacher': 'T3',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C06',
                       'teacher': 'T1',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C05',
                       'teacher': 'T2',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'lab',
                       'duration': 2}],
          'availability': {'T1': [5],
                           'T2': [3, 4, 6, 7],
                           'T3': [0, 1, 3, 4, 6, 7],
                           'T4': [0, 2, 3, 4, 6, 7]}},
 'campus': {'name': '10 courses on 3 days',
            'slots': [{'day': 'Mon', 'start': 8},
                      {'day': 'Mon', 'start': 10},
                      {'day': 'Mon', 'start': 12},
                      {'day': 'Mon', 'start': 14},
                      {'day': 'Tue', 'start': 8},
                      {'day': 'Tue', 'start': 10},
                      {'day': 'Tue', 'start': 12},
                      {'day': 'Tue', 'start': 14},
                      {'day': 'Wed', 'start': 8},
                      {'day': 'Wed', 'start': 10},
                      {'day': 'Wed', 'start': 12},
                      {'day': 'Wed', 'start': 14}],
            'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                      {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                      {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
            'courses': [{'id': 'C07',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C06',
                         'teacher': 'T4',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C09',
                         'teacher': 'T2',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C03',
                         'teacher': 'T2',
                         'group': 'G3',
                         'students': 38,
                         'room_type': 'theory',
                         'duration': 2},
                        {'id': 'C02',
                         'teacher': 'T1',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C08',
                         'teacher': 'T1',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C01',
                         'teacher': 'T1',
                         'group': 'G2',
                         'students': 30,
                         'room_type': 'lab',
                         'duration': 1},
                        {'id': 'C04',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C10',
                         'teacher': 'T2',
                         'group': 'G1',
                         'students': 28,
                         'room_type': 'theory',
                         'duration': 1},
                        {'id': 'C05',
                         'teacher': 'T2',
                         'group': 'G3',
                         'students': 38,
                         'room_type': 'theory',
                         'duration': 2}],
            'availability': {'T1': [3, 4, 9, 10], 'T2': [0, 1, 2, 3, 5, 6, 7, 8, 9, 10], 'T4': [5, 6, 7]}},
 'busy': {'name': '14 courses on 3 days',
          'slots': [{'day': 'Mon', 'start': 8},
                    {'day': 'Mon', 'start': 10},
                    {'day': 'Mon', 'start': 12},
                    {'day': 'Mon', 'start': 14},
                    {'day': 'Tue', 'start': 8},
                    {'day': 'Tue', 'start': 10},
                    {'day': 'Tue', 'start': 12},
                    {'day': 'Tue', 'start': 14},
                    {'day': 'Wed', 'start': 8},
                    {'day': 'Wed', 'start': 10},
                    {'day': 'Wed', 'start': 12},
                    {'day': 'Wed', 'start': 14}],
          'rooms': [{'id': 'R40', 'capacity': 40, 'type': 'theory'},
                    {'id': 'R80', 'capacity': 80, 'type': 'theory'},
                    {'id': 'Lab32', 'capacity': 32, 'type': 'lab'}],
          'courses': [{'id': 'C01',
                       'teacher': 'T4',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C13',
                       'teacher': 'T2',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C05',
                       'teacher': 'T1',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C09',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C07',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C10',
                       'teacher': 'T1',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C04',
                       'teacher': 'T4',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C12',
                       'teacher': 'T3',
                       'group': 'G1',
                       'students': 28,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C08',
                       'teacher': 'T3',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C11',
                       'teacher': 'T1',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C14',
                       'teacher': 'T4',
                       'group': 'G4',
                       'students': 24,
                       'room_type': 'lab',
                       'duration': 1},
                      {'id': 'C02',
                       'teacher': 'T3',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1},
                      {'id': 'C06',
                       'teacher': 'T2',
                       'group': 'G2',
                       'students': 30,
                       'room_type': 'theory',
                       'duration': 2},
                      {'id': 'C03',
                       'teacher': 'T4',
                       'group': 'G3',
                       'students': 38,
                       'room_type': 'theory',
                       'duration': 1}],
          'availability': {'T1': [5, 9, 10, 11],
                           'T2': [0, 1, 3, 4, 5, 6, 7, 10],
                           'T3': [0, 1, 2, 5, 7, 8, 9, 10, 11],
                           'T4': [0, 2, 3, 5, 7, 8, 10]}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("tiny", "campus", "busy", "all"), default="all")
    parser.add_argument("--html", help="Export one case to an offline HTML file (requires --case != all).")
    parser.add_argument("--json", help="Export one case, assignment and validation report as JSON.")
    args = parser.parse_args()
    if (args.html or args.json) and args.case == "all":
        parser.error("Select one case when exporting HTML/JSON.")
    cases = public_problems()
    for name, problem in cases.items():
        if args.case not in ("all", name):
            continue
        before = copy.deepcopy(problem)
        started = time.perf_counter()
        try:
            assignment = student_scheduler(problem)
            elapsed = time.perf_counter() - started
            report = validate_schedule(before, assignment)
            if before != problem:
                report.update(valid=False, metrics=None, penalty=None)
                report["errors"].append("Input was modified; treat problem as read-only.")
        except Exception as exc:
            assignment = {}
            elapsed = time.perf_counter() - started
            report = {"valid": False, "errors": [f"{type(exc).__name__}: {exc}"],
                      "scheduled": 0, "total": len(before["courses"]), "metrics": None, "penalty": None}
        print(f"{name}: {'VALID' if report['valid'] else 'NOT VALID'} · {report['scheduled']}/{report['total']} · {elapsed:.4f}s")
        if report["valid"]:
            print("  Penalty:", report["penalty"], report["metrics"])
        else:
            for error in report["errors"]:
                print(" ", error)
        if args.html:
            render_timetable(before, assignment, args.html)
        if args.json:
            Path(args.json).write_text(json.dumps({"problem": before, "assignment": assignment,
                                                  "report": report}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
