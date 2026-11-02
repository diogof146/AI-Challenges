"""hyb1: rewritten engine (faster bnb3) + LNS, with day symmetry breaking and safety caps.

Phase 1: complete depth-first branch and bound (MRV, forward checking, per-person bound,
symmetry breaking for identical courses and identical empty days, exact rooms kept during
the search). If it finishes, the result is optimal. Phase 2 (if time remains and the bound
is not reached): large neighbourhood search that frees a few courses and re-solves them
exactly with the same branch and bound, accepting equal-cost moves.
"""


def student_scheduler(problem, time_limit=3.0, bnb_share=0.3, seed=12345, sub_nodes=3000,
                      stats=None, max_size=99, min_size=4, tie_random=False, var_random=False,
                      noise=0.0, worse_p=0.0, p_person=0.4, p_days=0.3, cap_lo=0, cap_hi=0,
                      node_budget=0, node_rate=150000.0, cap_log=False, portfolio=None,
                      stag_iters=0, jump_nodes=3000, jump_worse=0, ub0=None, slice_stag=0):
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
          "global": INF, "t_best": 0.0, "t_first": None}

    def set_chains(members):
        # day-twin pruning is only sound without course chains (the two rules can conflict)
        st["chains"] = make_chains(members)
        st["twins"] = all(x < 0 for x in st["chains"][1]) and any(day_twin_before)

    class Stop(Exception):
        pass

    rnd_tie = rng.random
    st["tie"] = False
    st["noise"] = 0.0
    st["order"] = list(range(n))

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
                    now = st["nodes"] / node_rate if node_budget else clock() - t_begin
                    if st["global"] == INF:
                        st["t_first"] = now
                    st["global"] = total
                    st["t_best"] = now
            return
        best = st["best"]
        sp, sn = st["chains"]
        twins = st["twins"]
        pick = -1
        pick_dom = 0
        pick_size = 1 << 30
        free = [0] * nP
        for c in st["order"]:
            if start_of[c] >= 0:
                continue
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
                if st["noise"]:
                    cand.append((v + st["noise"] * rnd_tie(), 0, i, dvt, dvg, v))
                else:
                    cand.append((v, rnd_tie() if st["tie"] else i, i, dvt, dvg, v))
        cand.sort()
        unassigned.discard(c)
        try:
            for _key, _tie, i, dvt, dvg, v in cand:
                if v >= st["best"]:
                    if st["noise"]:
                        continue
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
    if ub0 is not None:
        st["best"] = ub0  # experiments: start with a known upper bound
    st["until"] = t_begin + time_limit * bnb_share
    if node_budget:
        st["until"] = deadline
        st["node_cap"] = int(node_budget * bnb_share)
    try:
        dfs()
        proven = True
    except Stop:
        pass
    st["node_cap"] = 1 << 62
    if st["sol"] is None and not proven:
        st["until"] = deadline
        try:
            dfs()
            proven = True
        except Stop:
            pass
    phase1_best = st["best"]

    # ---------------- phase 2: large neighbourhood search ----------------
    lns_iters = 0
    kinds = {}
    if st["sol"] is not None and not proven and st["best"] > root_lb:
        cur_starts, cur_rooms = st["sol"]
        cur_cost = st["best"]
        best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
        size = min(n, 6)
        people = [p for p in range(nP) if p_courses[p]]
        since_improve = 0
        phases = list(portfolio or [])  # [(start_fraction, end_fraction)] of complete B&B slices
        while clock() < deadline and best_cost > root_lb and (not node_budget or st["nodes"] < node_budget):
            if phases:
                f0, f1 = phases[0]
                used = st["nodes"] / node_budget if node_budget else (clock() - t_begin) / time_limit
                if used >= f0 or (slice_stag and since_improve >= slice_stag):
                    phases.pop(0)
                    f1 = min(1.0, used + (f1 - f0))  # same length, possibly earlier
                    reset()
                    unassigned.clear()
                    unassigned.update(range(n))
                    set_chains(range(n))
                    st["order"] = list(range(n))
                    st["tie"] = False
                    st["noise"] = 0.0
                    st["best"] = best_cost
                    st["sol"] = None
                    if node_budget:
                        st["until"] = deadline
                        st["node_cap"] = int(node_budget * f1)
                    else:
                        st["until"] = t_begin + time_limit * f1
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
                        proven = True
                        break
                    continue
            lns_iters += 1
            if stag_iters and since_improve >= stag_iters:
                # restart elsewhere on the plateau: re-solve everything, random ties
                since_improve = 0
                reset()
                unassigned.clear()
                unassigned.update(range(n))
                set_chains(range(n))
                st["order"] = list(range(n))
                st["tie"] = True
                st["noise"] = 0.0
                st["best"] = best_cost + 1 + jump_worse
                st["sol"] = None
                st["until"] = deadline
                st["node_cap"] = st["nodes"] + jump_nodes
                if node_budget:
                    st["node_cap"] = min(st["node_cap"], node_budget)
                try:
                    dfs()
                except Stop:
                    pass
                if st["sol"] is not None:
                    cur_starts, cur_rooms = st["sol"][0][:], st["sol"][1][:]
                    cur_cost = st["best"]
                    if cur_cost < best_cost:
                        best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
                continue
            r = rng.random()
            free_set = set()
            if r < p_person:
                kind = "person"
                free_set.update(p_courses[rng.choice(people)])
            elif r < p_person + p_days and n_days > 1:
                kind = "days"
                d1, d2 = rng.sample(range(n_days), 2)
                on = [c for c in range(n) if slot_day[cur_starts[c]] in (d1, d2)]
                rng.shuffle(on)
                free_set.update(on[:size + 2])
            else:
                kind = "random"
            while len(free_set) < size:
                free_set.add(rng.randrange(n))
            reset()
            for c in range(n):
                if c not in free_set:
                    apply(c, cur_starts[c], cur_rooms[c])
            unassigned.clear()
            unassigned.update(free_set)
            set_chains(sorted(free_set))
            worse = worse_p and rng.random() < worse_p
            st["best"] = cur_cost + (2 if worse else 1)
            st["sol"] = None
            st["tie"] = tie_random
            st["noise"] = noise
            order = sorted(free_set)
            if var_random:
                rng.shuffle(order)
            st["order"] = order
            st["until"] = deadline
            if cap_hi and cap_log:
                cap_now = int(cap_lo * (cap_hi / cap_lo) ** rng.random())
            elif cap_hi:
                cap_now = rng.randint(cap_lo, cap_hi)
            else:
                cap_now = sub_nodes
            st["node_cap"] = st["nodes"] + cap_now
            if node_budget:
                st["node_cap"] = min(st["node_cap"], node_budget)
            finished = True
            try:
                dfs()
            except Stop:
                finished = False
            k = kinds.setdefault(kind, [0, 0, 0])
            k[0] += 1
            if st["sol"] is not None:
                new_starts, new_rooms = st["sol"]
                if st["best"] < cur_cost:
                    k[1] += 1
                if st["best"] < cur_cost or new_starts != cur_starts:
                    k[2] += 1
                    cur_starts, cur_rooms, cur_cost = new_starts, new_rooms, st["best"]
                    if cur_cost < best_cost:
                        best_cost, best_sol = cur_cost, (cur_starts[:], cur_rooms[:])
                        since_improve = -1
            since_improve += 1
            if finished and size < min(n, max_size):
                size += 1
            elif not finished and size > min_size:
                size -= 1
        st["best"], st["sol"] = best_cost, best_sol

    if st["sol"] is None:
        return {}
    starts, rooms = st["sol"]
    out = {cids[c]: (room_names[rooms[c]], corig[c][starts[c]]) for c in range(n)}
    student_scheduler.info = {"nodes": st["nodes"], "proven": proven, "best": st["best"],
                              "phase1": phase1_best, "root_lb": root_lb, "lns": lns_iters,
                              "kinds": kinds, "room_fail": st["room_fail"], "t_best": st["t_best"], "t_first": st["t_first"],
                              "time": clock() - t_begin}
    return out
