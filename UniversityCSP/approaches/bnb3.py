"""bnb3: bnb2 + exact room assignment kept during the search (greedy, else re-solve that day).

bnb2: bnb1 + symmetry breaking (identical courses take increasing starts) + a node bound
that only counts slots where the person's remaining courses can still go.

bnb1: depth-first branch and bound over start slots (rooms checked exactly at leaves).

Model: one variable per course; value = start slot (room decided separately). Bitmask state
per teacher / group; forward checking on teacher, group and per-slot room counts; MRV.
Bound: per person, current days+span cost plus the cheapest way to fit the remaining load
into that person's free slots (per-day increment tables + a small DP over days).
"""


def student_scheduler(problem, time_limit=3.0):
    import time
    clock = time.perf_counter
    t_begin = clock()
    deadline = t_begin + time_limit

    courses = {c["id"]: c for c in problem["courses"]}
    cids = list(courses)
    n = len(cids)
    if n == 0:
        return {}
    slots = problem["slots"]
    S = len(slots)
    availability = problem["availability"]

    # ---- official unary domain, rebuilt faithfully ----
    def block_of(start, dur):
        if not 0 <= start < S or start + dur > S:
            return ()
        blk = tuple(range(start, start + dur))
        first = slots[start]
        for off, s in enumerate(blk):
            if slots[s]["day"] != first["day"] or slots[s]["start"] != first["start"] + 2 * off:
                return ()
        return blk

    room_index = {}
    room_names = []
    for r in problem["rooms"]:
        if isinstance(r["id"], str) and r["id"] not in room_index:
            room_index[r["id"]] = len(room_names)
            room_names.append(r["id"])
    day_index = {}
    for s in slots:
        day_index.setdefault(s["day"], len(day_index))
    order = sorted(range(S), key=lambda i: (day_index[slots[i]["day"]], i))
    pos = [0] * S
    for k, i in enumerate(order):
        pos[i] = k
    n_days = len(day_index)
    day_off = [0] * n_days
    day_len = [0] * n_days
    for k, i in enumerate(order):
        d = day_index[slots[i]["day"]]
        if day_len[d] == 0:
            day_off[d] = k
        day_len[d] += 1
    day_full = [(1 << day_len[d]) - 1 for d in range(n_days)]
    day_hours = [[slots[i]["start"] for i in order[day_off[d]:day_off[d] + day_len[d]]]
                 for d in range(n_days)]
    slot_day = [0] * S  # internal index -> day
    for d in range(n_days):
        for k in range(day_off[d], day_off[d] + day_len[d]):
            slot_day[k] = d

    teachers, groups = {}, {}
    c_t, c_g, c_dur, c_start, c_elig, c_orig = [], [], [], [], [], []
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
        c_t.append(teachers.setdefault(c["teacher"], len(teachers)))
        c_g.append(groups.setdefault(c["group"], len(groups)))
        c_dur.append(dur)
        c_start.append(smask)
        c_elig.append(elig)
        c_orig.append(orig)
    nT, nG = len(teachers), len(groups)
    nP = nT + nG
    # persons: teachers 0..nT-1, groups nT..nP-1
    c_pt = c_t
    c_pg = [nT + g for g in c_g]
    p_courses = [[] for _ in range(nP)]
    for c in range(n):
        p_courses[c_pt[c]].append(c)
        p_courses[c_pg[c]].append(c)
    p_load = [sum(c_dur[c] for c in p_courses[p]) for p in range(nP)]
    # interchangeable courses: same teacher, group, duration, starts and rooms
    sym_key = {}
    for c in range(n):
        sym_key.setdefault((c_t[c], c_g[c], c_dur[c], c_start[c], c_elig[c]), []).append(c)
    sym_prev = [-1] * n
    sym_next = [-1] * n
    for members in sym_key.values():
        for a, b in zip(members, members[1:]):
            sym_next[a] = b
            sym_prev[b] = a

    def occ_bits(c, i):
        return ((1 << c_dur[c]) - 1) << i

    def expand(c, starts):
        m = starts
        for k in range(1, c_dur[c]):
            m |= starts << k
        return m

    p_avail = [0] * nP
    for c in range(n):
        u = expand(c, c_start[c])
        p_avail[c_pt[c]] |= u
        p_avail[c_pg[c]] |= u

    # ---- per-day cost tables ----
    def popcount(x):
        return bin(x).count("1")

    table_cache = {}

    def day_tables(hours):
        key = tuple(hours)
        if key in table_cache:
            return table_cache[key]
        k = len(hours)
        size = 1 << k
        cost = [0] * size
        V = [0] * size
        for m in range(1, size):
            hs = {hours[j] for j in range(k) if m >> j & 1}
            cost[m] = 1 + (max(hs) + 2 - min(hs)) // 2 - len(hs)
            V[m] = cost[m] + popcount(m)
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
        table_cache[key] = (cost, V, inc)
        return table_cache[key]

    D_cost, D_V, D_inc = [], [], []
    for d in range(n_days):
        cst, V, inc = day_tables(day_hours[d])
        D_cost.append(cst)
        D_V.append(V)
        D_inc.append(inc)

    INF = float("inf")
    memo = {}

    def extra_of(occ, free, rem):
        if rem == 0:
            return 0
        key = (occ, free, rem)
        r = memo.get(key)
        if r is not None:
            return r
        best = [0] + [INF] * rem
        for d in range(n_days):
            f = (free >> day_off[d]) & day_full[d]
            if not f:
                continue
            m = (occ >> day_off[d]) & day_full[d]
            inc = D_inc[d]
            if inc is None:
                incs = (0,) * (popcount(f) + 1)
            else:
                incs = inc[(m << day_len[d]) | f]
            new = best[:]
            for have in range(rem):
                bh = best[have]
                if bh == INF:
                    continue
                for j in range(1, len(incs)):
                    if have + j > rem:
                        break
                    v = bh + incs[j]
                    if v < new[have + j]:
                        new[have + j] = v
            best = new
        r = best[rem]
        memo[key] = r
        return r

    def person_V(occ):
        tot = 0
        for d in range(n_days):
            m = (occ >> day_off[d]) & day_full[d]
            if m:
                tot += D_V[d][m]
        return tot

    # ---- per-slot room counting (Hall condition on eligibility sets) ----
    elig_sets = sorted(set(c_elig))
    cons = []  # (mask, capacity)
    for e in elig_sets:
        cons.append((e, popcount(e)))
    c_cons = [[j for j, (e, cap) in enumerate(cons) if c_elig[c] & ~e == 0] for c in range(n)]
    cons_cnt = [[0] * S for _ in cons]
    cons_full = [0] * len(cons)

    # ---- search state ----
    occ_p = [0] * nP
    rem_p = p_load[:]
    V_p = [0] * nP
    ex_p = [extra_of(0, p_avail[p], rem_p[p]) for p in range(nP)]
    if any(e == INF for e in ex_p):
        return {}
    start_of = [-1] * n
    n_rooms = len(room_names)
    room_occ = [0] * n_rooms
    room_of = [-1] * n
    day_courses = [[] for _ in range(n_days)]
    c_rooms = []
    for c in range(n):
        rs = [r for r in range(n_rooms) if c_elig[c] >> r & 1]
        c_rooms.append(rs)
    const_L = sum(p_load)
    root_lb = sum(ex_p) - const_L
    state = {"best": INF, "sol": None, "nodes": 0, "proven": False}
    unassigned = set(range(n))

    class Timeout(Exception):
        pass

    def place_room(c, i, b, d):
        """Give course c (block b on day d) a room, re-solving day d exactly if needed.
        Returns an undo list of (course, old_room) or None if the day has no room plan."""
        for r in c_rooms[c]:
            if not room_occ[r] & b:
                room_occ[r] |= b
                room_of[c] = r
                return [(c, -1)]
        items = day_courses[d] + [c]
        items.sort(key=lambda x: (len(c_rooms[x]), -c_dur[x]))
        used = [0] * n_rooms
        choice = {}

        def bt(k):
            if k == len(items):
                return True
            x = items[k]
            bx = occ_bits(x, start_of[x] if x != c else i)
            for r in c_rooms[x]:
                if not used[r] & bx:
                    used[r] |= bx
                    choice[x] = r
                    if bt(k + 1):
                        return True
                    used[r] ^= bx
            return False

        if not bt(0):
            return None
        undo = []
        for x in items:
            bx = occ_bits(x, start_of[x] if x != c else i)
            old = room_of[x]
            if old >= 0:
                room_occ[old] ^= bx
            undo.append((x, old))
        for x in items:
            bx = occ_bits(x, start_of[x] if x != c else i)
            room_of[x] = choice[x]
            room_occ[choice[x]] |= bx
        return undo

    def unplace_room(undo, c, i):
        for x, old in undo:
            bx = occ_bits(x, start_of[x] if x != c else i)
            room_occ[room_of[x]] ^= bx
        for x, old in undo:
            bx = occ_bits(x, start_of[x] if x != c else i)
            room_of[x] = old
            if old >= 0:
                room_occ[old] |= bx

    def dfs():
        state["nodes"] += 1
        if state["nodes"] & 255 == 0 and clock() > deadline:
            raise Timeout
        if not unassigned:
            total = sum(V_p) - const_L
            if total < state["best"]:
                state["best"] = total
                state["sol"] = (start_of[:], room_of[:])
            return
        # MRV with forward checking
        pick = -1
        pick_dom = 0
        pick_size = 1 << 30
        free = [0] * nP
        for c in unassigned:
            B = occ_p[c_pt[c]] | occ_p[c_pg[c]]
            for j in c_cons[c]:
                B |= cons_full[j]
            Bx = B
            for k in range(1, c_dur[c]):
                Bx |= B >> k
            dom = c_start[c] & ~Bx
            a = sym_prev[c]
            while a >= 0 and start_of[a] < 0:
                a = sym_prev[a]
            if a >= 0:
                dom &= ~((2 << start_of[a]) - 1)
            a = sym_next[c]
            while a >= 0 and start_of[a] < 0:
                a = sym_next[a]
            if a >= 0:
                dom &= (1 << start_of[a]) - 1
            if not dom:
                return
            u = expand(c, dom)
            free[c_pt[c]] |= u
            free[c_pg[c]] |= u
            sz = popcount(dom)
            if sz < pick_size:
                pick, pick_dom, pick_size = c, dom, sz
        lb_dyn = sum(V_p) - const_L
        for p in range(nP):
            if rem_p[p]:
                lb_dyn += extra_of(occ_p[p], free[p], rem_p[p])
                if lb_dyn >= state["best"]:
                    return
        c = pick
        pt, pg = c_pt[c], c_pg[c]
        base = sum(V_p) + sum(ex_p) - const_L
        cand = []
        dom = pick_dom
        while dom:
            low = dom & -dom
            i = low.bit_length() - 1
            dom ^= low
            b = occ_bits(c, i)
            d = slot_day[i]
            sh, fu, Vd = day_off[d], day_full[d], D_V[d]
            mt = (occ_p[pt] >> sh) & fu
            mg = (occ_p[pg] >> sh) & fu
            bb = b >> sh
            dvt = Vd[mt | bb] - Vd[mt]
            dvg = Vd[mg | bb] - Vd[mg]
            nt = occ_p[pt] | b
            ng = occ_p[pg] | b
            et = extra_of(nt, p_avail[pt] & ~nt, rem_p[pt] - c_dur[c])
            eg = extra_of(ng, p_avail[pg] & ~ng, rem_p[pg] - c_dur[c])
            lb = base + dvt + dvg + et + eg - ex_p[pt] - ex_p[pg]
            if lb < state["best"]:
                cand.append((lb, i, dvt, dvg, et, eg))
        cand.sort()
        unassigned.discard(c)
        for lb, i, dvt, dvg, et, eg in cand:
            if lb >= state["best"]:
                break
            b = occ_bits(c, i)
            d = slot_day[i]
            undo_r = place_room(c, i, b, d)
            if undo_r is None:
                continue
            # room counters
            changed = []
            for j in c_cons[c]:
                cap = cons[j][1]
                cnt = cons_cnt[j]
                for k in range(i, i + c_dur[c]):
                    cnt[k] += 1
                    if cnt[k] == cap:
                        cons_full[j] |= 1 << k
                        changed.append((j, k))
            old_t, old_g = ex_p[pt], ex_p[pg]
            occ_p[pt] |= b
            occ_p[pg] |= b
            rem_p[pt] -= c_dur[c]
            rem_p[pg] -= c_dur[c]
            V_p[pt] += dvt
            V_p[pg] += dvg
            ex_p[pt], ex_p[pg] = et, eg
            start_of[c] = i
            day_courses[d].append(c)
            try:
                dfs()
            finally:
                day_courses[d].pop()
                unplace_room(undo_r, c, i)
                start_of[c] = -1
                ex_p[pt], ex_p[pg] = old_t, old_g
                V_p[pt] -= dvt
                V_p[pg] -= dvg
                rem_p[pt] += c_dur[c]
                rem_p[pg] += c_dur[c]
                occ_p[pt] ^= b
                occ_p[pg] ^= b
                for j in c_cons[c]:
                    cnt = cons_cnt[j]
                    for k in range(i, i + c_dur[c]):
                        cnt[k] -= 1
                for j, k in changed:
                    cons_full[j] &= ~(1 << k)
            if state["best"] <= root_lb:
                break
        unassigned.add(c)

    try:
        dfs()
        state["proven"] = True
    except Timeout:
        pass
    if state["sol"] is None:
        return {}
    starts, rooms = state["sol"]
    out = {}
    for c in range(n):
        out[cids[c]] = (room_names[rooms[c]], c_orig[c][starts[c]])
    student_scheduler.info = {"nodes": state["nodes"], "proven": state["proven"],
                              "best": state["best"], "root_lb": root_lb,
                              "time": clock() - t_begin}
    return out
