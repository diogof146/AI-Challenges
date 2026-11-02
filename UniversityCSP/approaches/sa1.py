"""sa1: hyb1's branch and bound for a first solution, then simulated annealing (relocate one
course / swap two same-length courses; clashes allowed with a penalty).

hyb1: rewritten engine (faster bnb3) + LNS, with day symmetry breaking and safety caps.

Phase 1: complete depth-first branch and bound (MRV, forward checking, per-person bound,
symmetry breaking for identical courses and identical empty days, exact rooms kept during
the search). If it finishes, the result is optimal. Phase 2 (if time remains and the bound
is not reached): large neighbourhood search that frees a few courses and re-solves them
exactly with the same branch and bound, accepting equal-cost moves.
"""


def student_scheduler(problem, time_limit=3.0, bnb_share=0.03, seed=12345, sub_nodes=3000,
                      t0=1.5, t1=0.08, clash_w=4, restart=60000,
                      stats=None):
    import random
    import time
    clock = time.perf_counter
    t_begin = clock()
    deadline = t_begin + time_limit
    rng = random.Random(seed)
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

    # ---------------- model ----------------
    def block_of(start, dur):
        # the official occupied_slots rule on original slot indices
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

    persons = {}
    ct, cg, cd, cm, cs, celig, corig = [], [], [], [], [], [], []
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

    # interchangeable courses (same teacher, group, duration, starts, rooms)
    def make_chains(members_of):
        sp, sn = [-1] * n, [-1] * n
        classes = {}
        for c in members_of:
            classes.setdefault((ct[c], cg[c], cd[c], cs[c], celig[c]), []).append(c)
        for ms in classes.values():
            for a, b in zip(ms, ms[1:]):
                sn[a] = b
                sp[b] = a
        return sp, sn

    # identical days: same hours and the same legal-start pattern for every course
    day_sig = {}
    day_twin_before = [[] for _ in range(n_days)]
    for d in range(n_days):
        sig = (tuple(day_hours[d]),) + tuple((cs[c] >> day_off[d]) & day_full[d] for c in range(n))
        for d2 in day_sig.get(sig, []):
            day_twin_before[d].append(d2)
        day_sig.setdefault(sig, []).append(d)

    # ---------------- cost tables ----------------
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
    memo = {}

    def extra_of(occ, free, rem):
        """Least increase of a person's V-cost to fit `rem` more blocks into `free`."""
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
            inc = D_inc[d]
            if inc is None:
                incs = (0,) * (popcount(f) + 1)
            else:
                incs = inc[(((occ >> day_off[d]) & day_full[d]) << day_len[d]) | f]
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
        if len(memo) > 400000:
            memo.clear()
        memo[key] = r
        return r

    # per-slot room counts (Hall condition on eligibility sets): a necessary room check
    cons = [(e, popcount(e)) for e in sorted(set(celig))]
    ccons = [[j for j, (e, cap) in enumerate(cons) if celig[c] & ~e == 0] for c in range(n)]
    cons_cnt = [[0] * S for _ in cons]
    cons_full = [0] * len(cons)

    # ---------------- search state ----------------
    occ_p = [0] * nP
    rem_p = p_load[:]
    V_p = [0] * nP
    start_of = [-1] * n
    room_occ = [0] * n_rooms
    room_of = [-1] * n
    day_courses = [[] for _ in range(n_days)]
    unassigned = set()
    root_lb = sum(extra_of(0, p_avail[p], p_load[p]) for p in range(nP)) - const_L
    if root_lb == INF:
        return {}
    st = {"best": INF, "sol": None, "nodes": 0, "until": deadline, "node_cap": 1 << 62,
          "chains": make_chains(range(n)), "room_fail": 0, "twins": False,
          "global": INF, "t_best": 0.0}

    def set_chains(members):
        # day-twin pruning is only sound without course chains (the two rules can conflict)
        st["chains"] = make_chains(members)
        st["twins"] = all(x < 0 for x in st["chains"][1]) and any(day_twin_before)

    class Stop(Exception):
        pass

    def place_room(c, i, b, d):
        """Room for course c (block b, day d); re-solve day d exactly if no room is free.
        Returns an undo list or None when the day has no valid room plan."""
        for r in crooms[c]:
            if not room_occ[r] & b:
                room_occ[r] |= b
                room_of[c] = r
                return [(c, -1)]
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
            st["room_fail"] += 1
            return None
        undo = []
        for x, bx in zip(items, blocks):
            old = room_of[x]
            if old >= 0:
                room_occ[old] ^= bx
            undo.append((x, old, bx))
        for k, (x, bx) in enumerate(zip(items, blocks)):
            room_of[x] = choice[k]
            room_occ[choice[k]] |= bx
        return undo

    def unplace_room(undo, c):
        if len(undo) == 1 and undo[0][0] == c and len(undo[0]) == 2:
            room_occ[room_of[c]] ^= cm[c] << start_of[c]
            room_of[c] = -1
            return
        for x, old, bx in undo:
            room_occ[room_of[x]] ^= bx
        for x, old, bx in undo:
            room_of[x] = old
            if old >= 0:
                room_occ[old] |= bx

    def dfs():
        st["nodes"] += 1
        if st["nodes"] & 255 == 0 and clock() > st["until"]:
            raise Stop
        if st["nodes"] > st["node_cap"]:
            raise Stop
        if not unassigned:
            total = sum(V_p) - const_L
            if total < st["best"]:
                st["best"] = total
                st["sol"] = (start_of[:], room_of[:])
                if total < st["global"]:
                    st["global"] = total
                    st["t_best"] = clock() - t_begin
            return
        best = st["best"]
        sp, sn = st["chains"]
        twins = st["twins"]
        pick = -1
        pick_dom = 0
        pick_size = 1 << 30
        free = [0] * nP
        for c in unassigned:
            B = occ_p[ct[c]] | occ_p[cg[c]]
            for j in ccons[c]:
                B |= cons_full[j]
            if cd[c] == 2:
                B |= B >> 1
            elif cd[c] > 2:
                Bx = B
                for k in range(1, cd[c]):
                    Bx |= B >> k
                B = Bx
            dom = cs[c] & ~B
            a = sp[c]
            if a >= 0:
                while a >= 0 and start_of[a] < 0:
                    a = sp[a]
                if a >= 0:
                    dom &= ~((2 << start_of[a]) - 1)
            a = sn[c]
            if a >= 0:
                while a >= 0 and start_of[a] < 0:
                    a = sn[a]
                if a >= 0:
                    dom &= (1 << start_of[a]) - 1
            if not dom:
                return
            u = dom
            if cd[c] == 2:
                u |= dom << 1
            elif cd[c] > 2:
                u = expand(c, dom)
            free[ct[c]] |= u
            free[cg[c]] |= u
            sz = popcount(dom)
            if sz < pick_size:
                pick, pick_dom, pick_size = c, dom, sz
        lb = sum(V_p) - const_L
        ex = [0] * nP
        for p in range(nP):
            if rem_p[p]:
                e = extra_of(occ_p[p], free[p], rem_p[p])
                ex[p] = e
                lb += e
                if lb >= best:
                    return
        c = pick
        pt, pg = ct[c], cg[c]
        mk = cm[c]
        dur = cd[c]
        base = lb - ex[pt] - ex[pg]
        ft, fg = free[pt], free[pg]
        rt, rg = rem_p[pt] - dur, rem_p[pg] - dur
        ot, og = occ_p[pt], occ_p[pg]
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
            nt = ot | b
            ng = og | b
            v = base + dvt + dvg
            if v >= best:
                continue
            v += extra_of(nt, ft & ~nt, rt)
            if v >= best:
                continue
            v += extra_of(ng, fg & ~ng, rg)
            if v < best:
                cand.append((v, i, dvt, dvg))
        cand.sort()
        unassigned.discard(c)
        try:
            for v, i, dvt, dvg in cand:
                if v >= st["best"]:
                    break
                d = slot_day[i]
                if twins and not day_courses[d] and day_twin_before[d]:
                    if any(not day_courses[d2] for d2 in day_twin_before[d]):
                        continue
                b = mk << i
                undo_r = place_room(c, i, b, d)
                if undo_r is None:
                    continue
                changed = []
                for j in ccons[c]:
                    cap = cons[j][1]
                    cnt = cons_cnt[j]
                    for k in range(i, i + dur):
                        cnt[k] += 1
                        if cnt[k] == cap:
                            cons_full[j] |= 1 << k
                            changed.append((j, k))
                occ_p[pt] = ot | b
                occ_p[pg] = og | b
                rem_p[pt] = rt
                rem_p[pg] = rg
                V_p[pt] += dvt
                V_p[pg] += dvg
                start_of[c] = i
                day_courses[d].append(c)
                try:
                    dfs()
                finally:
                    day_courses[d].pop()
                    unplace_room(undo_r, c)
                    start_of[c] = -1
                    V_p[pt] -= dvt
                    V_p[pg] -= dvg
                    rem_p[pt] = rt + dur
                    rem_p[pg] = rg + dur
                    occ_p[pt] = ot
                    occ_p[pg] = og
                    for j in ccons[c]:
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
            V_p[p] = 0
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
            V_p[p] += Vd[m | (b >> sh)] - Vd[m]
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

    # ---------------- phase 1: complete branch and bound ----------------
    proven = False
    reset()
    unassigned.update(range(n))
    set_chains(range(n))
    st["until"] = t_begin + time_limit * bnb_share
    try:
        dfs()
        proven = True
    except Stop:
        pass
    if st["sol"] is None and not proven:
        st["until"] = deadline
        try:
            dfs()
            proven = True
        except Stop:
            pass
    phase1_best = st["best"]

    # ---------------- phase 2: simulated annealing ----------------
    lns_iters = 0
    kinds = {}
    if st["sol"] is not None and not proven and st["best"] > root_lb:
        cur_s, cur_r = st["sol"]
        cur_s, cur_r = cur_s[:], cur_r[:]
        best_cost, best_sol = st["best"], (cur_s[:], cur_r[:])
        starts_list = []
        for c in range(n):
            lst = []
            m = cs[c]
            while m:
                low = m & -m
                m ^= low
                lst.append(low.bit_length() - 1)
            starts_list.append(lst)
        cntP = [[0] * S for _ in range(nP)]
        occP = [0] * nP
        cntR = [[0] * S for _ in range(n_rooms)]
        clash = [0]

        def put(c, i, r, sgn):
            for p in (ct[c], cg[c]):
                cnt = cntP[p]
                for k in range(i, i + cd[c]):
                    if sgn > 0:
                        cnt[k] += 1
                        if cnt[k] == 1:
                            occP[p] |= 1 << k
                        else:
                            clash[0] += 1
                    else:
                        cnt[k] -= 1
                        if cnt[k] == 0:
                            occP[p] &= ~(1 << k)
                        else:
                            clash[0] -= 1
            cnt = cntR[r]
            for k in range(i, i + cd[c]):
                if sgn > 0:
                    cnt[k] += 1
                    if cnt[k] > 1:
                        clash[0] += 1
                else:
                    cnt[k] -= 1
                    if cnt[k] >= 1:
                        clash[0] -= 1

        def pcost(p, d):
            return D_V[d][(occP[p] >> day_off[d]) & day_full[d]]

        for c in range(n):
            put(c, cur_s[c], cur_r[c], 1)
        cost = sum(sum(pcost(p, d) for d in range(n_days)) for p in range(nP)) - const_L
        W = clash_w
        energy = cost + W * clash[0]
        it = 0
        T = t0
        total_iters = 0
        since = 0
        rnd = rng.random
        while True:
            it += 1
            if it & 1023 == 0:
                now = clock()
                if now > deadline:
                    break
                frac = (now - t_begin) / (deadline - t_begin)
                T = t0 * (t1 / t0) ** frac
            c = int(rnd() * n)
            if rnd() < 0.7:
                # relocate c
                i_old, r_old = cur_s[c], cur_r[c]
                lst = starts_list[c]
                i_new = lst[int(rnd() * len(lst))]
                rs = crooms[c]
                r_new = rs[int(rnd() * len(rs))]
                if i_new == i_old and r_new == r_old:
                    continue
                aff = {slot_day[i_old], slot_day[i_new]}
                before = 0
                for p in (ct[c], cg[c]):
                    for d in aff:
                        before += pcost(p, d)
                cl0 = clash[0]
                put(c, i_old, r_old, -1)
                put(c, i_new, r_new, 1)
                after = 0
                for p in (ct[c], cg[c]):
                    for d in aff:
                        after += pcost(p, d)
                if ct[c] == cg[c]:
                    pass
                delta = (after - before) + W * (clash[0] - cl0)
                if delta <= 0 or rnd() < 2.718281828 ** (-delta / T):
                    cur_s[c], cur_r[c] = i_new, r_new
                    energy += delta
                else:
                    put(c, i_new, r_new, -1)
                    put(c, i_old, r_old, 1)
                    continue
            else:
                # swap the slots of two courses of the same length
                c2 = int(rnd() * n)
                if c2 == c or cd[c2] != cd[c]:
                    continue
                i1, i2 = cur_s[c], cur_s[c2]
                if i1 == i2 or not (cs[c] >> i2 & 1) or not (cs[c2] >> i1 & 1):
                    continue
                r1, r2 = cur_r[c], cur_r[c2]
                n1 = r2 if celig[c] >> r2 & 1 else r1
                n2 = r1 if celig[c2] >> r1 & 1 else r2
                aff = {slot_day[i1], slot_day[i2]}
                ps = {ct[c], cg[c], ct[c2], cg[c2]}
                before = 0
                for p in ps:
                    for d in aff:
                        before += pcost(p, d)
                cl0 = clash[0]
                put(c, i1, r1, -1)
                put(c2, i2, r2, -1)
                put(c, i2, n1, 1)
                put(c2, i1, n2, 1)
                after = 0
                for p in ps:
                    for d in aff:
                        after += pcost(p, d)
                delta = (after - before) + W * (clash[0] - cl0)
                if delta <= 0 or rnd() < 2.718281828 ** (-delta / T):
                    cur_s[c], cur_r[c] = i2, n1
                    cur_s[c2], cur_r[c2] = i1, n2
                    energy += delta
                else:
                    put(c, i2, n1, -1)
                    put(c2, i1, n2, -1)
                    put(c, i1, r1, 1)
                    put(c2, i2, r2, 1)
                    continue
            if clash[0] == 0:
                e = energy
                if e < best_cost:
                    best_cost = e
                    best_sol = (cur_s[:], cur_r[:])
                    st["t_best"] = clock() - t_begin
                    if best_cost <= root_lb:
                        break
        lns_iters = it
        st["best"], st["sol"] = best_cost, best_sol

    if st["sol"] is None:
        return {}
    starts, rooms = st["sol"]
    out = {cids[c]: (room_names[rooms[c]], corig[c][starts[c]]) for c in range(n)}
    student_scheduler.info = {"nodes": st["nodes"], "proven": proven, "best": st["best"],
                              "phase1": phase1_best, "root_lb": root_lb, "lns": lns_iters,
                              "kinds": kinds, "room_fail": st["room_fail"], "t_best": st["t_best"],
                              "time": clock() - t_begin}
    return out
