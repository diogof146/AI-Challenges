"""ts1: tabu search on the critical blocks of the disjunctive graph.

Operations are nodes (job j, k-th operation = j * m + k) plus a sentinel node S with zero duration,
so missing job or machine neighbours need no branches. Heads r (earliest start) and tails q
(longest path after the end) come from a topological order that is repaired locally after each
move: only the window between the moved block's first and last operation is re-partitioned, heads
are recomputed from that window to the end and tails from it back to the start.

Neighbourhoods (option nbr): n5 swaps the first/last two operations of a block, n6 moves an
operation to the front or back of its block, n7 also moves the first/last operation inwards.
Moves are scored with the Balas-Vazacopoulos estimate and must pass their no-cycle conditions.
Options come from the JS_OPTS environment variable (JSON) for the experiments.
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

    r = [0] * (N + 1)
    q = [0] * (N + 1)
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
            a = JP[o]
            b = MP[o]
            x = r[a] + P[a]
            y = r[b] + P[b]
            r[o] = x if x > y else y
        queue.sort(key=r.__getitem__)
        order[:] = queue
        for i in range(N):
            pos[order[i]] = i
        for i in range(N - 1, -1, -1):
            o = order[i]
            a = JS[o]
            b = MS[o]
            x = q[a] + P[a]
            y = q[b] + P[b]
            q[o] = x if x > y else y
        cm = 0
        for e in ends:
            x = r[e] + P[e]
            if x > cm:
                cm = x
        return cm

    def apply(B, d, s, f, it, ten, stamp):
        """Apply the move, update the tabu list, repair the order, heads and tails; return Cmax."""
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
                T[u * N + B[i]] = it + ten
            # nodes reachable from u inside the window move behind the rest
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
                T[B[i] * N + v] = it + ten
            # nodes that reach v inside the window move in front of the rest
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
        for i in range(lo, hi + 1):
            pos[order[i]] = i
        for i in range(lo, N):
            o = order[i]
            a = JP[o]
            b = MP[o]
            x = r[a] + P[a]
            y = r[b] + P[b]
            r[o] = x if x > y else y
        for i in range(hi, -1, -1):
            o = order[i]
            a = JS[o]
            b = MS[o]
            x = q[a] + P[a]
            y = q[b] + P[b]
            q[o] = x if x > y else y
        cm = 0
        for x in ends:
            y = r[x] + P[x]
            if y > cm:
                cm = y
        return cm

    cmax = full()
    best = cmax
    bMP, bMS = MP[:], MS[:]
    nbr = O.get("nbr", "n7")
    front_in = nbr == "n7"
    n5 = nbr == "n5"
    tl_lo = O.get("tmin", 10 + n // m)
    tl_hi = O.get("tmax", int(tl_lo * (1.4 if n <= 2 * m else 1.5)))
    stall = O.get("stall", 3000)
    pert_lo, pert_hi = O.get("plo", 2), O.get("phi", 6)
    T = [0] * (N * N)
    it = 0
    last = 0
    restarts = 0
    t_best = time.perf_counter() - t0
    perf = time.perf_counter
    rr = [0] * (n + 2)

    max_it = O.get("max_it", 1 << 60)
    while best > lb and it < max_it:
        if perf() > deadline:
            break
        it += 1
        # one critical path, walked back from a last operation, as blocks
        e = -1
        for x in ends:
            if r[x] + P[x] == cmax:
                e = x
                break
        path = [e]
        x = e
        while r[x]:
            b = MP[x]
            if b != S and r[b] + P[b] == r[x]:
                x = b
            else:
                x = JP[x]
            path.append(x)
        path.reverse()
        blocks = []
        cur = [path[0]]
        for x in path[1:]:
            if MCH[x] == MCH[cur[-1]]:
                cur.append(x)
            else:
                if len(cur) > 1:
                    blocks.append((cur, len(blocks) == 0 and cur[0] == path[0]))
                cur = [x]
        if len(cur) > 1:
            blocks.append((cur, len(blocks) == 0 and cur[0] == path[0]))
        last_block = cur if len(cur) > 1 else None

        # evaluate the moves; (d, s, f): d = 1 moves B[s] right after B[f], d = 0 moves B[f] right before B[s]
        bm = None
        bv = 1 << 60
        nb = 0
        tm = None
        tv = 1 << 60
        for B, first in blocks:
            L = len(B)
            cands = []
            if not first:
                cands.append((0, 0, 1))
                if not n5:
                    for i in range(2, L):
                        cands.append((0, 0, i))
                    if front_in:
                        for i in range(2, L):
                            cands.append((1, 0, i))
            if B is not last_block:
                if n5:
                    if first or L > 2:
                        cands.append((1, L - 2, L - 1))
                else:
                    for i in range(L - 2, -1, -1):
                        if i == 0 and not first and (front_in or L == 2):
                            continue
                        cands.append((1, i, L - 1))
                    if front_in:
                        for i in range(L - 3, -1, -1):
                            if i == 0 and not first:
                                continue
                            cands.append((0, i, L - 1))
            for d, s, f in cands:
                if d:
                    u = B[s]
                    v = B[f]
                    y = JS[u]
                    if P[v] + q[v] < P[y] + q[y]:
                        continue
                    tabu = False
                    for i in range(s + 1, f + 1):
                        if T[B[i] * N + u] > it:
                            tabu = True
                            break
                    a = MP[u]
                    end = r[a] + P[a]
                    for i in range(s + 1, f + 1):
                        x = B[i]
                        y = JP[x]
                        h = r[y] + P[y]
                        if end > h:
                            h = end
                        rr[i] = h
                        end = h + P[x]
                    y = JP[u]
                    hu = r[y] + P[y]
                    if end > hu:
                        hu = end
                    y = JS[u]
                    tu = q[y] + P[y]
                    y = MS[v]
                    t2 = q[y] + P[y]
                    if t2 > tu:
                        tu = t2
                    est = hu + P[u] + tu
                    nt = tu + P[u]
                    for i in range(f, s, -1):
                        x = B[i]
                        y = JS[x]
                        t = q[y] + P[y]
                        if nt > t:
                            t = nt
                        c = rr[i] + P[x] + t
                        if c > est:
                            est = c
                        nt = t + P[x]
                else:
                    u = B[s]
                    v = B[f]
                    y = JP[v]
                    if r[u] + P[u] < r[y] + P[y]:
                        continue
                    tabu = False
                    for i in range(s, f):
                        if T[v * N + B[i]] > it:
                            tabu = True
                            break
                    a = MP[u]
                    hv = r[y] + P[y]
                    t2 = r[a] + P[a]
                    if t2 > hv:
                        hv = t2
                    end = hv + P[v]
                    for i in range(s, f):
                        x = B[i]
                        y = JP[x]
                        h = r[y] + P[y]
                        if end > h:
                            h = end
                        rr[i] = h
                        end = h + P[x]
                    y = MS[v]
                    nt = q[y] + P[y]
                    est = 0
                    for i in range(f - 1, s - 1, -1):
                        x = B[i]
                        y = JS[x]
                        t = q[y] + P[y]
                        if nt > t:
                            t = nt
                        c = rr[i] + P[x] + t
                        if c > est:
                            est = c
                        nt = t + P[x]
                    y = JS[v]
                    tv2 = q[y] + P[y]
                    if nt > tv2:
                        tv2 = nt
                    c = hv + P[v] + tv2
                    if c > est:
                        est = c
                if tabu and est >= best:
                    if est < tv:
                        tv = est
                        tm = (B, d, s, f)
                    continue
                if est < bv:
                    bv = est
                    bm = (B, d, s, f)
                    nb = 1
                elif est == bv:
                    nb += 1
                    if rng.random() * nb < 1:
                        bm = (B, d, s, f)
        if bm is None:
            bm = tm
        if bm is None:
            last = it - stall - 1
        else:
            cmax = apply(bm[0], bm[1], bm[2], bm[3], it, rng.randint(tl_lo, tl_hi), it)
            if O.get("check"):
                r0, q0 = r[:], q[:]
                c0 = full()
                assert c0 == cmax and r0 == r and q0 == q, ("incremental mismatch", it)
            if cmax < best:
                best = cmax
                bMP[:] = MP
                bMS[:] = MS
                last = it
                t_best = perf() - t0
        if it - last > stall:
            # back to the best schedule, shaken by a few random critical swaps
            restarts += 1
            MP[:] = bMP
            MS[:] = bMS
            cmax = full()
            for _ in range(rng.randint(pert_lo, pert_hi)):
                e = -1
                for x in ends:
                    if r[x] + P[x] == cmax:
                        e = x
                        break
                x = e
                pairs = []
                while r[x]:
                    b = MP[x]
                    if b != S and r[b] + P[b] == r[x]:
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
                cmax = full()
            last = it

    MP[:] = bMP
    MS[:] = bMS
    full()
    seq = [o // m for o in sorted(range(N), key=r.__getitem__)]
    student_solver.stats = {"iterations": it, "best": best, "restarts": restarts, "t_best": round(t_best, 3)}
    return seq


# ====================== END STUDENT SECTION ======================
