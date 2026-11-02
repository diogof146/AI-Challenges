"""Submission source: only student_scheduler is copied into the starter by build_submission.py."""


def student_scheduler(problem):
    """Return a COMPLETE valid timetable, or {} if none was found.

    CSP model
      Variables: one per course. Value: (room, start slot). Room and start are kept apart:
        the search branches on the start slot, and rooms are assigned exactly on the side.
      Domains: the official unary domain (room type and capacity, duration, consecutive
        same-day blocks, teacher availability), as in legal_placements.
      Constraints: courses that share a room, a teacher or a group never overlap.
      Objective: P = teacher/group days + gaps. Per person and day it is written as
        V = 1 + span (in blocks), so P = sum(V) - total load. V only grows when classes are
        added, which gives valid lower bounds for branch and bound.

    Search (all inside this function, standard library only)
      1. Depth-first branch and bound: MRV variable order, forward checking on teacher /
         group / per-slot room counts, values tried in order of their lower bound, identical
         courses forced into increasing start slots (symmetry breaking), and an exact room
         assignment kept for every day (greedy, else that day is re-solved exactly). Bound:
         for every person, the cheapest way to fit their remaining load into the slots their
         remaining courses can still use (exact per-day tables + a small DP over days). If
         this search finishes, the timetable is optimal.
      2. Otherwise, large neighbourhood search: free most courses (a person's courses, two
         days or random ones, plus random fill), re-solve them with the same branch and bound
         under a small node limit and random tie-breaking, accept equal-or-better timetables.
         Once, for 30% of the time, the complete branch and bound runs again, bounded by the
         best penalty found: at 25% of the time, or earlier when LNS stops improving. If it
         finishes, the timetable is proven optimal and the search ends.
      3. The best timetable is checked with a copy of the official validator before it is
         returned. A simple independent backtracking solver is kept as a fallback.
    The search stops after TIME_LIMIT seconds (the evaluator allows five per case).
    """
    import random
    import time

    TIME_LIMIT = 3.0
    BNB_SHARE = 0.03
    SUB_NODES = 50
    BNB_SLICES = ((0.25, 0.55),)
    SLICE_STALL = 500
    PROBE_STALL = 50
    PROBE_NODES = 3000
    PROBE_GROW = 1
    PROBE_SHARE = 0.0
    SEED = 20261027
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
        # ---- 2. large neighbourhood search ----
        if not proven and st["best"] > root_lb:
            cur_starts, cur_rooms = st["sol"]
            cur_cost = st["best"]
            best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
            size = min(n, 6)
            people = [p for p in range(nP) if p_courses[p]]
            slices = list(BNB_SLICES)
            stall = 0  # LNS iterations since the best penalty last improved
            since = 0  # LNS iterations since the last improvement or proof probe
            probe_nodes = PROBE_NODES
            probe_left = TIME_LIMIT * PROBE_SHARE
            while clock() < deadline and best_cost > root_lb:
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
                if slices and since >= PROBE_STALL and probe_left > 0:
                    # a short complete branch and bound under a node budget: an easy proof
                    # ends the search long before the slice; a failed probe costs little
                    t_probe = clock()
                    reset()
                    unassigned.clear()
                    unassigned.update(range(n))
                    st["chains"] = make_chains(range(n))
                    st["order"] = cinfo
                    st["tie"] = False
                    st["best"] = best_cost
                    st["sol"] = None
                    st["until"] = min(deadline, t_probe + probe_left)
                    st["node_cap"] = st["nodes"] + probe_nodes
                    done = True
                    try:
                        dfs()
                    except Stop:
                        done = False
                    if st["sol"] is not None and st["best"] < best_cost:
                        best_cost = st["best"]
                        best_sol = (st["sol"][0][:], st["sol"][1][:])
                        cur_starts, cur_rooms, cur_cost = best_sol[0][:], best_sol[1][:], best_cost
                        stall = 0
                    if done:
                        break  # nothing better than best_cost exists: optimal
                    probe_nodes *= PROBE_GROW
                    probe_left -= clock() - t_probe
                    since = 0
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
                since += 1
                if st["sol"] is not None:
                    new_starts, new_rooms = st["sol"]
                    if st["best"] < cur_cost or new_starts != cur_starts:
                        cur_starts, cur_rooms, cur_cost = new_starts, new_rooms, st["best"]
                        if cur_cost < best_cost:
                            best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
                            stall = 0
                            since = 0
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
