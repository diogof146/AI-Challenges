"""ts_n5: textbook tabu search with the N5 neighbourhood (the quick prototype, kept as a reference).

Giffler-Thompson start with most-work-remaining, swaps of the first/last two operations of the
critical blocks, Taillard's estimate, arc tabu list, full Kahn recomputation after every move,
restart from the best with a few random critical swaps after 2,500 iterations without progress.
"""
from JobShopMH_original import *  # noqa: F401,F403

# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5, stall=2500):
    t0 = time.perf_counter(); rng = random.Random(seed)
    n = problem["num_jobs"]; m = problem["num_machines"]; jobs = problem["jobs"]; N = n * m
    mach = [0] * N; p = [0] * N
    for j in range(n):
        for k in range(m):
            mach[j * m + k], p[j * m + k] = jobs[j][k]
    jp = [o - 1 if o % m else -1 for o in range(N)]
    js = [o + 1 if o % m != m - 1 else -1 for o in range(N)]
    rem = [0] * N
    for j in range(n):
        s = 0
        for k in range(m - 1, -1, -1):
            s += p[j * m + k]; rem[j * m + k] = s
    nxt = [j * m for j in range(n)]; jr = [0] * n; mr = [0] * m; seqs = [[] for _ in range(m)]
    for _ in range(N):
        bc = 1 << 60; mstar = -1
        for j in range(n):
            o = nxt[j]
            if o < (j + 1) * m:
                mc = mach[o]; s = max(jr[j], mr[mc])
                if s + p[o] < bc: bc = s + p[o]; mstar = mc
        bo = -1; bk = None
        for j in range(n):
            o = nxt[j]
            if o < (j + 1) * m and mach[o] == mstar and max(jr[j], mr[mstar]) < bc:
                key = (rem[o], rng.random())
                if bk is None or key > bk: bk = key; bo = o
        j = bo // m; e = max(jr[j], mr[mstar]) + p[bo]; jr[j] = e; mr[mstar] = e; nxt[j] += 1
        seqs[mstar].append(bo)
    mp = [-1] * N; ms = [-1] * N
    for sq in seqs:
        for i in range(1, len(sq)): mp[sq[i]] = sq[i - 1]; ms[sq[i - 1]] = sq[i]
    r = [0] * N; q = [0] * N; ends = [j * m + m - 1 for j in range(n)]
    def evaluate():
        indeg = [(jp[o] >= 0) + (mp[o] >= 0) for o in range(N)]
        order = [o for o in range(N) if not indeg[o]]; i = 0
        while i < len(order):
            o = order[i]; i += 1
            a = js[o]
            if a >= 0:
                indeg[a] -= 1
                if not indeg[a]: order.append(a)
            a = ms[o]
            if a >= 0:
                indeg[a] -= 1
                if not indeg[a]: order.append(a)
        if len(order) < N: return -1
        for o in order:
            a = jp[o]; b = mp[o]
            x = r[a] + p[a] if a >= 0 else 0; y = r[b] + p[b] if b >= 0 else 0
            r[o] = x if x > y else y
        for o in reversed(order):
            a = js[o]; b = ms[o]
            x = q[a] + p[a] if a >= 0 else 0; y = q[b] + p[b] if b >= 0 else 0
            q[o] = x if x > y else y
        return max(r[o] + p[o] for o in ends)
    def blocks_of(cmax):
        o = next(o for o in ends if r[o] + p[o] == cmax); path = [o]
        while r[o] > 0:
            b = mp[o]
            o = b if b >= 0 and r[b] + p[b] == r[o] else jp[o]; path.append(o)
        path.reverse(); bl = []; cur = [path[0]]
        for o in path[1:]:
            if mach[o] == mach[cur[-1]]: cur.append(o)
            else: bl.append(cur); cur = [o]
        bl.append(cur); return bl
    def est(u, v):
        a = mp[u]; b = ms[v]; ju = jp[u]; jv = jp[v]; su = js[u]; sv = js[v]
        rv = max(r[jv] + p[jv] if jv >= 0 else 0, r[a] + p[a] if a >= 0 else 0)
        ru = max(r[ju] + p[ju] if ju >= 0 else 0, rv + p[v])
        qu = max(q[su] + p[su] if su >= 0 else 0, q[b] + p[b] if b >= 0 else 0)
        qv = max(q[sv] + p[sv] if sv >= 0 else 0, qu + p[u])
        return max(rv + p[v] + qv, ru + p[u] + qu)
    def swap(u, v):
        a = mp[u]; b = ms[v]
        if a >= 0: ms[a] = v
        mp[v] = a; ms[v] = u; mp[u] = v; ms[u] = b
        if b >= 0: mp[b] = u
    cmax = evaluate(); best = cmax; bmp = mp[:]; bms = ms[:]
    forbid = [0] * (N * N); it = 0; last = 0; L = 10 + n // m
    lb = lower_bound(problem); deadline = t0 + time_limit - 0.02
    while best > lb:
        if time.perf_counter() > deadline: break
        it += 1
        bl = blocks_of(cmax); K = len(bl); moves = []
        for bi in range(K):
            B = bl[bi]
            if len(B) < 2: continue
            if bi > 0: moves.append((B[0], B[1]))
            if bi < K - 1 and (bi == 0 or len(B) > 2): moves.append((B[-2], B[-1]))
        if not moves: break
        bm = None; bv = 1 << 60; tm = None; tv = 1 << 60
        for (u, v) in moves:
            c = est(u, v)
            if forbid[v * N + u] > it and c >= best:
                if c < tv: tv = c; tm = (u, v)
                continue
            if c < bv or (c == bv and rng.random() < 0.5): bv = c; bm = (u, v)
        u, v = bm if bm else tm
        swap(u, v); forbid[u * N + v] = it + L + rng.randrange(3)
        cmax = evaluate()
        if cmax < best: best = cmax; bmp = mp[:]; bms = ms[:]; last = it
        elif it - last > stall:
            mp[:] = bmp; ms[:] = bms; cmax = evaluate()
            for _ in range(rng.randint(2, 6)):
                c2 = [(B[i], B[i + 1]) for B in blocks_of(cmax) for i in range(len(B) - 1)]
                if not c2: break
                u, v = rng.choice(c2); swap(u, v); cmax = evaluate()
            last = it
    mp[:] = bmp; ms[:] = bms; evaluate()
    student_solver.stats = {"iterations": it, "best": best}
    return [o // m for o in sorted(range(N), key=lambda o: r[o])]


# ====================== END STUDENT SECTION ======================
