"""ts_pop: population of tabu-search schedules recombined by precedence-preserving merges (memetic / path relinking).

E[o] = head + duration (end time) and Q[o] = tail + duration replace r and q, which removes two
look-ups and two additions per node in every pass. Candidate moves per block come from a table
keyed by (block length, first block, last block). Options (JS_OPTS):
  nbr      n5 | n6 | n7
  restart  pert: back to the best + a few random critical swaps after `stall` idle iterations
           bjt: back-jump tracking, return to a stored elite and take its next-best move
  max_it   iteration cap (for deterministic comparisons)
  cp       first: walk back from the first last operation, machine arcs first; rand: random ties
  pool     restart from a random schedule among the `pool` best distinct ones found (1 = best)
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

    def full():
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
        queue.sort(key=lambda o: E[o] - P[o])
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

    def apply(B, d, s, f, ttl, _it):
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

    def template(L, first, last):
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
        templ[(L, first, last)] = c
        return c

    tl_lo = O.get("tmin", 10 + n // m)
    tl_hi = O.get("tmax", int(tl_lo * (1.4 if n <= 2 * m else 1.5)))
    mode = O.get("restart", "pert")
    pert_lo, pert_hi = O.get("plo", 2), O.get("phi", 6)
    maxl = O.get("maxl", 5)
    nalt = O.get("nalt", 3)
    cp_rand = O.get("cp", "first") == "rand"
    pool_k = 1
    T = [0] * (N * N)
    tt = 0
    t_best = 0.0
    restarts = 0
    jumps = 0
    perf = time.perf_counter
    rr = [0] * (n + 2)
    rand = rng.random

    def tabu(limit_it, stall, deadline):
        """Tabu search from the current MP/MS; returns (best, MP copy, MS copy, iterations)."""
        nonlocal tt
        restarts = jumps = 0
        t_best = 0.0
        cmax = full()
        best = cmax
        bMP, bMS = MP[:], MS[:]
        it = 0
        last = 0
        store = False
        elite = []
        pool = []
        tt += tl_hi + 1
        while best > lb and it < limit_it:
            if perf() > deadline:
                break
            it += 1
            tt += 1
            # one critical path, walked back from a last operation, cut into blocks
            e = -1
            if cp_rand:
                k = 0
                for x in ends:
                    if E[x] == cmax:
                        k += 1
                        if rand() * k < 1:
                            e = x
            else:
                for x in ends:
                    if E[x] == cmax:
                        e = x
                        break
            blocks = []
            cur = [e]
            x = e
            while True:
                b = MP[x]
                if b != S and E[b] == E[x] - P[x] and not (cp_rand and E[JP[x]] == E[b] and rand() < 0.5):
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
                for d, s, f in cands:
                    if d:
                        u = B[s]
                        v = B[f]
                        if Q[v] < Q[JS[u]]:
                            continue
                        tabu = False
                        for i in range(s + 1, f + 1):
                            if T[B[i] * N + u] > tt:
                                tabu = True
                                break
                        end = E[MP[u]]
                        for i in range(s + 1, f + 1):
                            x = B[i]
                            h = E[JP[x]]
                            if end > h:
                                h = end
                            end = h + P[x]
                            rr[i] = end
                        h = E[JP[u]]
                        if end > h:
                            h = end
                        eu = h + P[u]
                        tu = Q[JS[u]]
                        t2 = Q[MS[v]]
                        if t2 > tu:
                            tu = t2
                        est = eu + tu
                        nt = tu + P[u]
                        for i in range(f, s, -1):
                            x = B[i]
                            t = Q[JS[x]]
                            if nt > t:
                                t = nt
                            c = rr[i] + t
                            if c > est:
                                est = c
                            nt = t + P[x]
                    else:
                        u = B[s]
                        v = B[f]
                        y = JP[v]
                        if E[u] < E[y]:
                            continue
                        tabu = False
                        for i in range(s, f):
                            if T[v * N + B[i]] > tt:
                                tabu = True
                                break
                        h = E[y]
                        t2 = E[MP[u]]
                        if t2 > h:
                            h = t2
                        ev = h + P[v]
                        end = ev
                        for i in range(s, f):
                            x = B[i]
                            h = E[JP[x]]
                            if end > h:
                                h = end
                            end = h + P[x]
                            rr[i] = end
                        nt = Q[MS[v]]
                        est = 0
                        for i in range(f - 1, s - 1, -1):
                            x = B[i]
                            t = Q[JS[x]]
                            if nt > t:
                                t = nt
                            c = rr[i] + t
                            if c > est:
                                est = c
                            nt = t + P[x]
                        t = Q[JS[v]]
                        if nt > t:
                            t = nt
                        c = ev + t
                        if c > est:
                            est = c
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
                        nb += 1
                        if rand() * nb < 1:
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
                cmax = apply(bm[0], bm[1], bm[2], bm[3], tt + rng.randint(tl_lo, tl_hi), it)
                if cmax < best:
                    best = cmax
                    bMP[:] = MP
                    bMS[:] = MS
                    last = it
                    t_best = perf() - t0
                    store = mode == "bjt"
                if pool_k > 1 and (len(pool) < pool_k or cmax < pool[-1][0]) and all(c != cmax or ms != MS for c, ms, _ in pool):
                    pool.append((cmax, MS[:], MP[:]))
                    pool.sort(key=lambda z: z[0])
                    del pool[pool_k:]
            if it - last > stall:
                break
        return best, bMP, bMS, it

    def from_sequence(ops):
        """Machine orders from an operation list that respects job order."""
        last_on = [S] * m
        for o in ops:
            mc = MCH[o]
            p = last_on[mc]
            MP[o] = p
            MS[p] = o
            last_on[mc] = o
        for mc in range(m):
            MS[last_on[mc]] = S

    def to_sequence():
        full()
        return sorted(range(N), key=lambda o: E[o] - P[o])

    def merge(a, b, lam):
        """Precedence preservative crossover: take the next unused op of b with probability lam."""
        used = [False] * N
        ia = ib = 0
        out = []
        for _ in range(N):
            if rand() < lam:
                while used[b[ib]]:
                    ib += 1
                o = b[ib]
            else:
                while used[a[ia]]:
                    ia += 1
                o = a[ia]
            used[o] = True
            out.append(o)
        return out

    psize = O.get("psize", 6)
    init_stall = O.get("istall", 2000)
    child_stall = O.get("cstall", 2000)
    lam_lo, lam_hi = O.get("llo", 0.3), O.get("lhi", 0.7)
    big = 1 << 60
    popl = []
    total_it = 0
    children = 0
    start_ops = to_sequence()
    for k in range(psize):
        if perf() > deadline:
            break
        if k:
            ops = start_ops[:]
            # a random but precedence-respecting shuffle: random keys on start times
            keyv = [E[o] - P[o] + rand() * O.get("noise", 200) for o in range(N)]
            ops = sorted(range(N), key=keyv.__getitem__)
            # repair job order
            seen = [0] * n
            fixed = []
            for o in ops:
                j = o // m
                fixed.append(j * m + seen[j])
                seen[j] += 1
            from_sequence(fixed)
        else:
            from_sequence(start_ops)
        c, mp, ms, its = tabu(big, init_stall, deadline)
        total_it += its
        MP[:] = mp
        MS[:] = ms
        popl.append((c, to_sequence(), mp, ms))
    popl.sort(key=lambda z: z[0])
    while perf() < deadline and popl[0][0] > lb and len(popl) > 1:
        i1, i2 = rng.sample(range(len(popl)), 2)
        child = merge(popl[i1][1], popl[i2][1], lam_lo + (lam_hi - lam_lo) * rand())
        from_sequence(child)
        c, mp, ms, its = tabu(big, child_stall, deadline)
        total_it += its
        children += 1
        if c < popl[-1][0] and all(z[0] != c or z[3] != ms for z in popl):
            MP[:] = mp
            MS[:] = ms
            popl[-1] = (c, to_sequence(), mp, ms)
            popl.sort(key=lambda z: z[0])
    best, _, bmp, bms = popl[0]
    MP[:] = bmp
    MS[:] = bms
    full()
    seq = [o // m for o in sorted(range(N), key=lambda o: E[o] - P[o])]
    student_solver.stats = {"iterations": total_it, "best": best, "children": children,
                            "pop": [z[0] for z in popl]}
    return seq


# ====================== END STUDENT SECTION ======================
