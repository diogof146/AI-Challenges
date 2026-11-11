"""sa_n1: simulated annealing on the same graph engine as ts2 (critical-block moves).

E[o] = head + duration (end time) and Q[o] = tail + duration replace r and q, which removes two
look-ups and two additions per node in every pass. Candidate moves per block come from a table
keyed by (block length, first block, last block). Options (JS_OPTS):
  nbr      n1: swap any two adjacent operations of a critical block; n6: also move an operation
           to the front or back of its block
  t0, t1   start and end temperature as fractions of the first makespan (geometric cooling)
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

    n1 = O.get("nbr", "n1") == "n1"
    T = [0] * (N * N)
    cmax = full()
    best = cmax
    bMP, bMS = MP[:], MS[:]
    temp_hi = O.get("t0", 0.01) * cmax
    temp_lo = O.get("t1", 0.0005) * cmax
    temp = temp_hi
    it = 0
    acc = 0
    perf = time.perf_counter
    rand = rng.random
    rr = [0] * (n + 2)
    span = deadline - t0
    while best > lb:
        if not it & 15:
            now = perf()
            if now > deadline:
                break
            temp = temp_hi * (temp_lo / temp_hi) ** ((now - t0) / span)
        it += 1
        e = -1
        k = 0
        for x in ends:
            if E[x] == cmax:
                k += 1
                if rand() * k < 1:
                    e = x
        blocks = []
        cur = [e]
        x = e
        while True:
            b = MP[x]
            if b != S and E[b] == E[x] - P[x] and not (E[JP[x]] == E[b] and rand() < 0.5):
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
        if len(cur) > 1:
            cur.reverse()
            blocks.append(cur)
        if not blocks:
            break
        B = blocks[rng.randrange(len(blocks))]
        L = len(B)
        if n1 or L == 2 or rand() < 0.5:
            i = rng.randrange(L - 1)
            d, s, f = 1, i, i + 1
        else:
            i = rng.randrange(1, L)
            if rand() < 0.5:
                d, s, f = 0, 0, i
            else:
                d, s, f = 1, i - 1, L - 1
        u = B[s]
        v = B[f]
        if d:
            if Q[v] < Q[JS[u]]:
                continue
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
            y = JP[v]
            if E[u] < E[y]:
                continue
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
        if est > cmax and rand() >= math.exp((cmax - est) / temp):
            continue
        acc += 1
        cmax = apply(B, d, s, f, 0, it)
        if cmax < best:
            best = cmax
            bMP[:] = MP
            bMS[:] = MS

    MP[:] = bMP
    MS[:] = bMS
    full()
    seq = [o // m for o in sorted(range(N), key=lambda o: E[o] - P[o])]
    student_solver.stats = {"iterations": it, "best": best, "accepted": acc}
    return seq


import math  # noqa: E402


# ====================== END STUDENT SECTION ======================
