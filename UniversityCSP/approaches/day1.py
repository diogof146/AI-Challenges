"""day1: exact day-first branch and bound.

Level 1 assigns each course a DAY. The days are independent once their course sets are known,
so each day's set is solved exactly on its own (level 2: a small branch and bound over start
slots with exact rooms) and memoised by (day, set). Bound at a level-1 node:
    sum over days of the exact cost of the courses already given to that day
  + for every person, the cheapest way to fit their undecided load: free on days they already
    use (up to capacity), one extra unit per block plus one per new day otherwise.
Costs use V = 1 + span per person-day (P = sum V - total load), which only grows when
courses are added, so a day's exact cost for a subset is a lower bound for any superset.
"""


def student_scheduler(problem, time_limit=3.0, seed=0, stats=None):
    import time
    clock = time.perf_counter
    t_begin = clock()
    deadline = t_begin + time_limit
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

    persons = {}
    ct, cg, cd, cm, celig, corig = [], [], [], [], [], []
    cday = []  # per course: list of local start masks per day
    for cid in cids:
        c = courses[cid]
        dur = c["duration"]
        avail = set(availability.get(c["teacher"], ()))
        elig = 0
        for r in problem["rooms"]:
            if r["type"] == c["room_type"] and not r["capacity"] < c["students"] and r["id"] in room_index:
                elig |= 1 << room_index[r["id"]]
        smask = 0
        orig = {}
        if elig and type(dur) is int and dur > 0:
            for s in range(S):
                blk = block_of(s, dur)
                if blk and set(blk) <= avail:
                    smask |= 1 << pos[s]
                    orig[pos[s]] = s
        if not smask:
            return {}
        ct.append(persons.setdefault(("t", c["teacher"]), len(persons)))
        cg.append(persons.setdefault(("g", c["group"]), len(persons)))
        cd.append(dur)
        cm.append((1 << dur) - 1)
        celig.append(elig)
        corig.append(orig)
        cday.append([(smask >> day_off[d]) & day_full[d] for d in range(n_days)])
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

    # per person and day: slots usable by any of the person's courses (local bits)
    p_day_avail = [[0] * n_days for _ in range(nP)]
    for c in range(n):
        for d in range(n_days):
            u = expand(c, cday[c][d]) & day_full[d]
            p_day_avail[ct[c]][d] |= u
            p_day_avail[cg[c]][d] |= u
    p_day_cap = [[popcount(m) for m in row] for row in p_day_avail]

    table_cache = {}

    def day_tables(hours):
        key = tuple(hours)
        if key in table_cache:
            return table_cache[key]
        k = len(hours)
        size = 1 << k
        V = [0] * size
        for m in range(1, size):
            hs = {hours[j] for j in range(k) if m >> j & 1}
            V[m] = 1 + (max(hs) + 2 - min(hs)) // 2 - len(hs) + popcount(m)
        inc = None
        if k <= 8:
            inc = [None] * (size * size)
            for m in range(size):
                comp = (size - 1) & ~m
                f = comp
                while True:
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
                    inc[(m << k) | f] = tuple(best)
                    if f == 0:
                        break
                    f = (f - 1) & comp
        table_cache[key] = (V, inc)
        return table_cache[key]

    D_V, D_inc = [], []
    for d in range(n_days):
        V, inc = day_tables(day_hours[d])
        D_V.append(V)
        D_inc.append(inc)

    INF = float("inf")
    cons = [(e, popcount(e)) for e in sorted(set(celig))]
    ccons = [[j for j, (e, cap) in enumerate(cons) if celig[c] & ~e == 0] for c in range(n)]

    class Stop(Exception):
        pass

    st = {"nodes": 0, "dnodes": 0, "best": INF, "sol": None, "t_best": 0.0, "solves": 0}

    # ---------------- level 2: one day, exact ----------------
    day_memo = {}

    def solve_day(d, members):
        """Exact min sum of V over the persons of `members` on day d, or INF.
        members: sorted tuple of courses. Returns (cost, {course: (local start, room)})."""
        key = (d, members)
        r = day_memo.get(key)
        if r is not None:
            return r
        st["solves"] += 1
        V, inc, L = D_V[d], D_inc[d], day_len[d]
        full = day_full[d]
        occ = {}
        rem = {}
        for c in members:
            for p in (ct[c], cg[c]):
                occ[p] = 0
                rem[p] = rem.get(p, 0) + cd[c]
        plist = list(occ)
        cnt = [[0] * L for _ in cons]
        cfull = [0] * len(cons)
        start = {}
        best = [INF, None]
        # chains among identical members on this day
        prev = {}
        seen = {}
        for c in members:
            k2 = (ct[c], cg[c], cd[c], cday[c][d], celig[c])
            if k2 in seen:
                prev[c] = seen[k2]
            seen[k2] = c
        nxt = {v: k for k, v in prev.items()}
        unplaced = set(members)
        Vcur = {p: 0 for p in plist}

        def rooms_ok():
            items = sorted(members, key=lambda x: (len(crooms[x]), -cd[x]))
            used = [0] * n_rooms
            choice = {}
            budget = [3000]

            def bt(k):
                if k == len(items):
                    return True
                budget[0] -= 1
                if budget[0] < 0:
                    return False
                x = items[k]
                bx = cm[x] << start[x]
                for rr in crooms[x]:
                    if not used[rr] & bx:
                        used[rr] |= bx
                        choice[x] = rr
                        if bt(k + 1):
                            return True
                        used[rr] ^= bx
                return False

            return choice if bt(0) else None

        def dfs2():
            st["dnodes"] += 1
            if st["dnodes"] & 1023 == 0 and clock() > deadline:
                raise Stop
            if not unplaced:
                tot = sum(Vcur.values())
                if tot < best[0]:
                    ch = rooms_ok()
                    if ch is not None:
                        best[0] = tot
                        best[1] = {c: (start[c], ch[c]) for c in members}
                return
            pick, pdom, psz = -1, 0, 99
            free = {p: 0 for p in plist}
            for c in unplaced:
                B = occ[ct[c]] | occ[cg[c]]
                for j in ccons[c]:
                    B |= cfull[j]
                if cd[c] == 2:
                    B |= B >> 1
                elif cd[c] > 2:
                    Bx = B
                    for k in range(1, cd[c]):
                        Bx |= B >> k
                    B = Bx
                dom = cday[c][d] & ~B
                a = prev.get(c)
                while a is not None and a in unplaced:
                    a = prev.get(a)
                if a is not None:
                    dom &= ~((2 << start[a]) - 1)
                a = nxt.get(c)
                while a is not None and a in unplaced:
                    a = nxt.get(a)
                if a is not None:
                    dom &= (1 << start[a]) - 1
                if not dom:
                    return
                u = expand(c, dom) & full
                free[ct[c]] |= u
                free[cg[c]] |= u
                sz = popcount(dom)
                if sz < psz:
                    pick, pdom, psz = c, dom, sz
            lb = 0
            for p in plist:
                if rem[p]:
                    if inc is None:
                        e = 0
                    else:
                        incs = inc[(occ[p] << L) | free[p]]
                        if rem[p] >= len(incs):
                            return
                        e = incs[rem[p]]
                    lb += Vcur[p] + e
                else:
                    lb += Vcur[p]
                if lb >= best[0]:
                    return
            c = pick
            pt, pg = ct[c], cg[c]
            cand = []
            dom = pdom
            while dom:
                low = dom & -dom
                dom ^= low
                i = low.bit_length() - 1
                b = cm[c] << i
                dvt = V[occ[pt] | b] - V[occ[pt]]
                dvg = V[occ[pg] | b] - V[occ[pg]]
                cand.append((dvt + dvg, i, dvt, dvg))
            cand.sort()
            unplaced.discard(c)
            for dv, i, dvt, dvg in cand:
                b = cm[c] << i
                changed = []
                for j in ccons[c]:
                    cap = cons[j][1]
                    cc = cnt[j]
                    for k in range(i, i + cd[c]):
                        cc[k] += 1
                        if cc[k] == cap:
                            cfull[j] |= 1 << k
                            changed.append((j, k))
                ot, og = occ[pt], occ[pg]
                occ[pt] = ot | b
                occ[pg] = og | b
                rem[pt] -= cd[c]
                rem[pg] -= cd[c]
                Vcur[pt] += dvt
                Vcur[pg] += dvg
                start[c] = i
                try:
                    dfs2()
                finally:
                    del start[c]
                    Vcur[pt] -= dvt
                    Vcur[pg] -= dvg
                    rem[pt] += cd[c]
                    rem[pg] += cd[c]
                    occ[pt] = ot
                    occ[pg] = og
                    for j in ccons[c]:
                        cc = cnt[j]
                        for k in range(i, i + cd[c]):
                            cc[k] -= 1
                    for j, k in changed:
                        cfull[j] &= ~(1 << k)
            unplaced.add(c)

        dfs2()
        r = (best[0], best[1])
        day_memo[key] = r
        return r

    # ---------------- level 1: days ----------------
    day_of = [-1] * n
    day_set = [[] for _ in range(n_days)]
    day_cost = [0] * n_days
    p_dload = [[0] * n_days for _ in range(nP)]
    p_rem = p_load[:]
    # identical courses: non-decreasing days
    chain_prev = [-1] * n
    chain_next = [-1] * n
    classes = {}
    for c in range(n):
        classes.setdefault((ct[c], cg[c], cd[c], tuple(cday[c]), celig[c]), []).append(c)
    for ms in classes.values():
        for a, b in zip(ms, ms[1:]):
            chain_next[a] = b
            chain_prev[b] = a

    def extra_days(p):
        """Least extra cost of p's undecided load: free on used days up to capacity, else
        one per block plus one per newly opened day."""
        rem = p_rem[p]
        if rem == 0:
            return 0
        cap_used = 0
        new_caps = []
        for d in range(n_days):
            cap = p_day_cap[p][d] - p_dload[p][d]
            if p_dload[p][d]:
                cap_used += cap
            elif cap > 0:
                new_caps.append(cap)
        left = rem - cap_used
        if left <= 0:
            return 0
        new_caps.sort(reverse=True)
        cost = 0
        for cap in new_caps:
            cost += 1 + (cap if cap < left else left)
            left -= cap
            if left <= 0:
                return cost
        return INF

    def lower_bound():
        return sum(day_cost) + sum(extra_days(p) for p in range(nP)) - const_L

    def dfs1():
        st["nodes"] += 1
        if st["nodes"] & 63 == 0 and clock() > deadline:
            raise Stop
        undecided = [c for c in range(n) if day_of[c] < 0]
        if not undecided:
            total = sum(day_cost) - const_L
            if total < st["best"]:
                st["best"] = total
                st["sol"] = [solve_day(d, tuple(sorted(day_set[d])))[1] for d in range(n_days)]
                st["t_best"] = clock() - t_begin
            return
        # pick the course with the fewest days that fit both persons' capacity
        pick, pdays = -1, None
        for c in undecided:
            lo = 0
            a = chain_prev[c]
            while a >= 0 and day_of[a] < 0:
                a = chain_prev[a]
            if a >= 0:
                lo = day_of[a]
            hi = n_days - 1
            a = chain_next[c]
            while a >= 0 and day_of[a] < 0:
                a = chain_next[a]
            if a >= 0:
                hi = day_of[a]
            ds = [d for d in range(lo, hi + 1) if cday[c][d]
                  and p_day_cap[ct[c]][d] - p_dload[ct[c]][d] >= cd[c]
                  and p_day_cap[cg[c]][d] - p_dload[cg[c]][d] >= cd[c]]
            if not ds:
                return
            if pdays is None or len(ds) < len(pdays):
                pick, pdays = c, ds
        c = pick
        pt, pg = ct[c], cg[c]
        base_days = sum(day_cost)
        cand = []
        for d in pdays:
            members = tuple(sorted(day_set[d] + [c]))
            cost_d, _ = solve_day(d, members)
            if cost_d == INF:
                continue
            day_of[c] = d
            p_dload[pt][d] += cd[c]
            p_dload[pg][d] += cd[c]
            p_rem[pt] -= cd[c]
            p_rem[pg] -= cd[c]
            lb = base_days - day_cost[d] + cost_d + sum(extra_days(p) for p in range(nP)) - const_L
            p_rem[pt] += cd[c]
            p_rem[pg] += cd[c]
            p_dload[pt][d] -= cd[c]
            p_dload[pg][d] -= cd[c]
            day_of[c] = -1
            if lb < st["best"]:
                cand.append((lb, d, cost_d))
        cand.sort()
        for lb, d, cost_d in cand:
            if lb >= st["best"]:
                break
            old = day_cost[d]
            day_of[c] = d
            day_set[d].append(c)
            day_cost[d] = cost_d
            p_dload[pt][d] += cd[c]
            p_dload[pg][d] += cd[c]
            p_rem[pt] -= cd[c]
            p_rem[pg] -= cd[c]
            try:
                dfs1()
            finally:
                p_rem[pt] += cd[c]
                p_rem[pg] += cd[c]
                p_dload[pt][d] -= cd[c]
                p_dload[pg][d] -= cd[c]
                day_cost[d] = old
                day_set[d].pop()
                day_of[c] = -1
            if st["best"] <= root_lb:
                break

    root_lb = lower_bound()
    proven = False
    if root_lb < INF:
        try:
            dfs1()
            proven = True
        except Stop:
            pass
    if st["sol"] is None:
        return {}
    out = {}
    for d in range(n_days):
        for c, (i, r) in (st["sol"][d] or {}).items():
            out[cids[c]] = (room_names[r], corig[c][day_off[d] + i])
    student_scheduler.info = {"nodes": st["nodes"], "dnodes": st["dnodes"], "solves": st["solves"],
                              "proven": proven, "best": st["best"], "root_lb": root_lb,
                              "t_best": st["t_best"], "time": clock() - t_begin}
    return out
