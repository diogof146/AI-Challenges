"""ts7: ts5 with the index ranges of every move precomputed as tuples in the move templates.

E[o] = head + duration (end time) and Q[o] = tail + duration replace r and q, which removes two
look-ups and two additions per node in every pass. Candidate moves per block come from a table
keyed by (block length, first block, last block). Options (JS_OPTS):
  nbr      n5 | n6 | n7
  restart  pert: back to the best + a few random critical swaps after `stall` idle iterations
           bjt: back-jump tracking, return to a stored elite and take its next-best move
  max_it   iteration cap (for deterministic comparisons)
"""
import json as _json
import os as _os
from JobShopMH_original import *  # noqa: F401,F403

OPTS = _json.loads(_os.environ.get("JS_OPTS") or "{}")

# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5):
    t0 = time.perf_counter()
    O = OPTS
    rng = random.Random(seed)
    n, m = problem["num_jobs"], problem["num_machines"]
    jobs = problem["jobs"]
    N = n * m
    S = N
    P = [0] * (N + 1)
    MCH = [-1] * (N + 1)
    JP = [S] * (N + 1)
    JS = [S] * (N + 1)
    for j in range(n):
        for k in range(m):
            o = j * m + k
            MCH[o], P[o] = jobs[j][k][0], jobs[j][k][1]
            if k:
                JP[o] = o - 1
            if k < m - 1:
                JS[o] = o + 1
    ends = [j * m + m - 1 for j in range(n)]
    lb = lower_bound(problem)
    deadline = t0 + time_limit - O.get("margin", 0.02)
    max_it = O.get("max_it", 1 << 60)

    # Giffler-Thompson start, most work remaining first, random ties
    rem = [0] * (N + 1)
    for j in range(n):
        s = 0
        for k in range(m - 1, -1, -1):
            s += P[j * m + k]
            rem[j * m + k] = s
    nxt = [j * m for j in range(n)]
    jr = [0] * n
    mr = [0] * m
    seqs = [[] for _ in range(m)]
    for _ in range(N):
        bc = 1 << 60
        mstar = -1
        for j in range(n):
            o = nxt[j]
            if o < (j + 1) * m:
                mc = MCH[o]
                s = jr[j] if jr[j] > mr[mc] else mr[mc]
                if s + P[o] < bc:
                    bc = s + P[o]
                    mstar = mc
        bo, bk = -1, None
        for j in range(n):
            o = nxt[j]
            if o < (j + 1) * m and MCH[o] == mstar and (jr[j] if jr[j] > mr[mstar] else mr[mstar]) < bc:
                key = (rem[o], rng.random())
                if bk is None or key > bk:
                    bk, bo = key, o
        j = bo // m
        e = (jr[j] if jr[j] > mr[mstar] else mr[mstar]) + P[bo]
        jr[j] = mr[mstar] = e
        nxt[j] += 1
        seqs[mstar].append(bo)
    MP = [S] * (N + 1)
    MS = [S] * (N + 1)
    for sq in seqs:
        for i in range(1, len(sq)):
            MP[sq[i]] = sq[i - 1]
            MS[sq[i - 1]] = sq[i]

    E = [0] * (N + 1)
    Q = [0] * (N + 1)
    order = list(range(N))
    pos = [-1] * (N + 1)
    mark = [0] * (N + 1)

    def full(E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order, pos=pos, ends=ends, S=S, N=N):
        deg = [0] * (N + 1)
        for o in range(N):
            deg[o] = (JP[o] != S) + (MP[o] != S)
        queue = [o for o in range(N) if not deg[o]]
        i = 0
        while i < len(queue):
            o = queue[i]
            i += 1
            a = JS[o]
            if a != S:
                deg[a] -= 1
                if not deg[a]:
                    queue.append(a)
            a = MS[o]
            if a != S:
                deg[a] -= 1
                if not deg[a]:
                    queue.append(a)
        if len(queue) < N:
            raise ValueError("cycle")
        for o in queue:
            a = E[JP[o]]
            b = E[MP[o]]
            E[o] = (a if a > b else b) + P[o]
        key = [0] * N
        for o in queue:
            key[o] = E[o] - P[o]
        queue.sort(key=key.__getitem__)
        order[:] = queue
        for i in range(N):
            pos[order[i]] = i
        for o in reversed(queue):
            a = Q[JS[o]]
            b = Q[MS[o]]
            Q[o] = (a if a > b else b) + P[o]
        cm = 0
        for e in ends:
            if E[e] > cm:
                cm = E[e]
        return cm

    stampc = [0]
    T = [0] * (N * N)

    def apply(B, d, s, f, ttl, _it, E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order, pos=pos,
              mark=mark, ends=ends, stampc=stampc, S=S, N=N, T=T):
        """Apply the move, mark its reversed pairs tabu until ttl, repair the order, E and Q."""
        stampc[0] += 1
        stamp = stampc[0]
        u = B[s]
        v = B[f]
        lo = pos[u]
        hi = pos[v]
        if d:
            # u goes right after v: a u x1 .. v b -> a x1 .. v u b
            a = MP[u]
            b = MS[v]
            x1 = MS[u]
            MS[a] = x1
            MP[x1] = a
            MS[v] = u
            MP[u] = v
            MS[u] = b
            MP[b] = u
            for i in range(s + 1, f + 1):
                T[u * N + B[i]] = ttl
            mark[u] = stamp
            st = [u]
            while st:
                x = st.pop()
                y = JS[x]
                if y != S and mark[y] != stamp and pos[y] <= hi:
                    mark[y] = stamp
                    st.append(y)
                y = MS[x]
                if y != S and mark[y] != stamp and pos[y] <= hi:
                    mark[y] = stamp
                    st.append(y)
            seg = order[lo:hi + 1]
            order[lo:hi + 1] = [x for x in seg if mark[x] != stamp] + [x for x in seg if mark[x] == stamp]
        else:
            # v goes right before u: a u .. y v b -> a v u .. y b
            a = MP[u]
            b = MS[v]
            y0 = MP[v]
            MS[a] = v
            MP[v] = a
            MS[v] = u
            MP[u] = v
            MS[y0] = b
            MP[b] = y0
            for i in range(s, f):
                T[B[i] * N + v] = ttl
            mark[v] = stamp
            st = [v]
            while st:
                x = st.pop()
                y = JP[x]
                if y != S and mark[y] != stamp and pos[y] >= lo:
                    mark[y] = stamp
                    st.append(y)
                y = MP[x]
                if y != S and mark[y] != stamp and pos[y] >= lo:
                    mark[y] = stamp
                    st.append(y)
            seg = order[lo:hi + 1]
            order[lo:hi + 1] = [x for x in seg if mark[x] == stamp] + [x for x in seg if mark[x] != stamp]
        i = lo
        for x in order[lo:hi + 1]:
            pos[x] = i
            i += 1
        for o in order[lo:]:
            a = E[JP[o]]
            b = E[MP[o]]
            E[o] = (a if a > b else b) + P[o]
        for o in order[hi::-1]:
            a = Q[JS[o]]
            b = Q[MS[o]]
            Q[o] = (a if a > b else b) + P[o]
        cm = 0
        for x in ends:
            if E[x] > cm:
                cm = E[x]
        return cm

    nbr = O.get("nbr", "n6")
    front_in = nbr == "n7"
    n5 = nbr == "n5"
    templ = {}

    maxchain = O.get("maxchain", 1 << 30)

    def template(L, first, last, templ=templ, n5=n5, front_in=front_in, maxchain=maxchain):
        c = []
        if not first:
            c.append((0, 0, 1))
            if not n5:
                for i in range(2, L):
                    c.append((0, 0, i))
                if front_in:
                    for i in range(2, L):
                        c.append((1, 0, i))
        if not last:
            if n5:
                if first or L > 2:
                    c.append((1, L - 2, L - 1))
            else:
                for i in range(L - 2, -1, -1):
                    if i == 0 and not first and (front_in or L == 2):
                        continue
                    c.append((1, i, L - 1))
                if front_in:
                    for i in range(L - 3, -1, -1):
                        if i == 0 and not first:
                            continue
                        c.append((0, i, L - 1))
        c = [(d, s, f, tuple(range(s + 1, f + 1)) if d else tuple(range(s, f)), tuple(range(f, s, -1)) if d else tuple(range(f - 1, s - 1, -1))) for d, s, f in c if f - s <= maxchain]
        templ[(L, first, last)] = c
        return c

    cmax = full()
    best = cmax
    bMP, bMS = MP[:], MS[:]
    tl_lo = O.get("tmin", 10 + n // m)
    tl_hi = O.get("tmax", int(tl_lo * (1.4 if n <= 2 * m else 1.5)))
    stall = O.get("stall", 3000)
    mode = O.get("restart", "pert")
    pert_lo, pert_hi = O.get("plo", 2), O.get("phi", 6)
    ptabu = O.get("ptabu", 0)
    grow = O.get("grow", 0)
    prune = O.get("prune", 0)
    tie_mode = {"rand": 0, "first": 1, "last": 2}[O.get("tie", "rand")]
    gcap = O.get("gcap", 3.0)
    fails = 0
    cur_lo, cur_hi = tl_lo, tl_hi
    maxl = O.get("maxl", 5)
    nalt = O.get("nalt", 3)
    elite = []
    store = False
    tt = 0
    it = 0
    last = 0
    restarts = 0
    jumps = 0
    t_best = time.perf_counter() - t0
    perf = time.perf_counter
    rr = [0] * (n + 2)
    rand = rng.random

    while best > lb and it < max_it:
        if perf() > deadline:
            break
        it += 1
        tt += 1
        # one critical path, walked back from a last operation, cut into blocks
        e = -1
        for x in ends:
            if E[x] == cmax:
                e = x
                break
        blocks = []
        cur = [e]
        x = e
        while True:
            b = MP[x]
            if b != S and E[b] == E[x] - P[x]:
                cur.append(b)
                x = b
                continue
            if E[x] == P[x]:
                break
            if len(cur) > 1:
                cur.reverse()
                blocks.append(cur)
            x = JP[x]
            cur = [x]
        first_block = None
        if len(cur) > 1:
            cur.reverse()
            blocks.append(cur)
            first_block = cur
        last_block = blocks[0] if blocks and blocks[0][-1] == e else None
        blocks.reverse()

        bm = None
        bv = 1 << 60
        nb = 0
        tm = None
        tv = 1 << 60
        alts = [] if store else None
        for B in blocks:
            first = B is first_block
            lst = B is last_block
            L = len(B)
            cands = templ.get((L, first, lst)) or template(L, first, lst)
            for d, s, f, ia, ib in cands:
                if d:
                    u = B[s]
                    v = B[f]
                    if Q[v] < Q[JS[u]]:
                        continue
                    tabu = False
                    for i in ia:
                        if T[B[i] * N + u] > tt:
                            tabu = True
                            break
                    lim = (bv if not tabu else (best if best > tv else tv) - 1) if prune else 1 << 62
                    end = E[MP[u]]
                    cut = False
                    for i in ia:
                        x = B[i]
                        h = E[JP[x]]
                        if end > h:
                            h = end
                        end = h + P[x]
                        if end + Q[JS[x]] > lim:
                            cut = True
                            break
                        rr[i] = end
                    if cut:
                        continue
                    h = E[JP[u]]
                    if end > h:
                        h = end
                    eu = h + P[u]
                    tu = Q[JS[u]]
                    t2 = Q[MS[v]]
                    if t2 > tu:
                        tu = t2
                    est = eu + tu
                    if est > lim:
                        continue
                    nt = tu + P[u]
                    for i in ib:
                        x = B[i]
                        t = Q[JS[x]]
                        if nt > t:
                            t = nt
                        c = rr[i] + t
                        if c > est:
                            est = c
                            if c > lim:
                                break
                        nt = t + P[x]
                    if est > lim:
                        continue
                else:
                    u = B[s]
                    v = B[f]
                    y = JP[v]
                    if E[u] < E[y]:
                        continue
                    tabu = False
                    for i in ia:
                        if T[v * N + B[i]] > tt:
                            tabu = True
                            break
                    lim = (bv if not tabu else (best if best > tv else tv) - 1) if prune else 1 << 62
                    h = E[y]
                    t2 = E[MP[u]]
                    if t2 > h:
                        h = t2
                    ev = h + P[v]
                    if ev + Q[JS[v]] > lim:
                        continue
                    end = ev
                    cut = False
                    for i in ia:
                        x = B[i]
                        h = E[JP[x]]
                        if end > h:
                            h = end
                        end = h + P[x]
                        if end + Q[JS[x]] > lim:
                            cut = True
                            break
                        rr[i] = end
                    if cut:
                        continue
                    nt = Q[MS[v]]
                    est = 0
                    for i in ib:
                        x = B[i]
                        t = Q[JS[x]]
                        if nt > t:
                            t = nt
                        c = rr[i] + t
                        if c > est:
                            est = c
                            if c > lim:
                                break
                        nt = t + P[x]
                    if est > lim:
                        continue
                    t = Q[JS[v]]
                    if nt > t:
                        t = nt
                    c = ev + t
                    if c > est:
                        est = c
                    if est > lim:
                        continue
                if tabu and est >= best:
                    if est < tv:
                        tv = est
                        tm = (B, d, s, f)
                    continue
                if alts is not None:
                    alts.append((est, rand(), B, d, s, f))
                if est < bv:
                    bv = est
                    bm = (B, d, s, f)
                    nb = 1
                elif est == bv:
                    if tie_mode == 0:
                        nb += 1
                        if rand() * nb < 1:
                            bm = (B, d, s, f)
                    elif tie_mode == 2:
                        bm = (B, d, s, f)
        if store:
            store = False
            alts.sort()
            rest = [a[2:] for a in alts if a[2:] != bm][:nalt]
            if rest:
                elite.append((bMP[:], bMS[:], rest))
                if len(elite) > maxl:
                    del elite[0]
        if bm is None:
            bm = tm
        if bm is None:
            last = it - stall - 1
        else:
            cmax = apply(bm[0], bm[1], bm[2], bm[3], tt + rng.randint(cur_lo, cur_hi), it)
            if cmax < best:
                best = cmax
                bMP[:] = MP
                bMS[:] = MS
                last = it
                t_best = perf() - t0
                store = mode == "bjt"
                if fails:
                    fails = 0
                    cur_lo, cur_hi = tl_lo, tl_hi
        if it - last > stall:
            last = it
            tt += tl_hi + 1
            if mode == "bjt" and elite:
                jumps += 1
                mp, ms, rest = elite[-1]
                mv = rest.pop(0)
                if not rest:
                    elite.pop()
                MP[:] = mp
                MS[:] = ms
                full()
                cmax = apply(mv[0], mv[1], mv[2], mv[3], tt + rng.randint(tl_lo, tl_hi), it)
                if cmax < best:
                    best = cmax
                    bMP[:] = MP
                    bMS[:] = MS
                    t_best = perf() - t0
                continue
            # back to the best schedule, shaken by a few random critical swaps
            restarts += 1
            if grow:
                fails += 1
                g = min(gcap, 1 + grow * fails)
                cur_lo, cur_hi = int(tl_lo * g), int(tl_hi * g)
            MP[:] = bMP
            MS[:] = bMS
            cmax = full()
            for _ in range(rng.randint(pert_lo, pert_hi)):
                e = -1
                for x in ends:
                    if E[x] == cmax:
                        e = x
                        break
                x = e
                pairs = []
                while E[x] != P[x]:
                    b = MP[x]
                    if b != S and E[b] == E[x] - P[x]:
                        pairs.append((b, x))
                        x = b
                    else:
                        x = JP[x]
                if not pairs:
                    break
                u, v = pairs[rng.randrange(len(pairs))]
                a = MP[u]
                b = MS[v]
                MS[a] = v
                MP[v] = a
                MS[v] = u
                MP[u] = v
                MS[u] = b
                MP[b] = u
                if ptabu:
                    T[u * N + v] = tt + int(ptabu * rng.randint(tl_lo, tl_hi))
                cmax = full()

    MP[:] = bMP
    MS[:] = bMS
    full()
    key = [0] * N
    for o in range(N):
        key[o] = E[o] - P[o]
    seq = [o // m for o in sorted(range(N), key=key.__getitem__)]
    student_solver.stats = {"iterations": it, "best": best, "restarts": restarts, "jumps": jumps,
                            "t_best": round(t_best, 3)}
    return seq


# ====================== END STUDENT SECTION ======================
