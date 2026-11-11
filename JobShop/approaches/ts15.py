"""ts15: ts14 + size-dependent restarts (JS_OPTS); defaults = the submission's search.

    stalln   idle iterations per restart = stalln * number of operations (0: use stall)
    eqmin    eqbest only on instances with at least this many operations
    stallnb  stalln for the instances with at least eqmin operations

    eqmix    with eqbest: probability that a restart uses the latest schedule as good as the
             best one; otherwise it uses the first one found (1: always the latest)

    ktabu    1: restarts keep the tabu list instead of clearing it
    eqtol    with eqbest: a schedule within eqtol permille of the trajectory best also becomes
             the restart point

    stallf   idle iterations per restart = stallf * (iterations the whole run will make,
             estimated from the speed of the first 1000 iterations); 0: fixed stall

    msq      probability that a restart re-sequences one machine of the critical path with
             Schrage's rule (heads and tails computed without that machine) instead of the
             random swaps
    msqn     noise on the Schrage priority, as a fraction of the longest job
    msqs     random swaps added after a re-sequencing

    race     number of short trajectories at the start (each from its own start schedule);
             after them the search continues from the best one
    rlen     iterations per racing trajectory

    acc      restart from the best schedule of the last segment (between two restarts) when it
             is within acc percent of the trajectory best (-1: never, the submission)
    endg     after this fraction of the time: no more fresh starts, and the restarts go back to
             the overall best

    eqbest   1: a schedule equal to the trajectory best becomes the restart point
    smin/smax, stall, fresh, tmin/tmax: shake size, idle iterations per restart, failed
             restarts per fresh start, tabu tenure
    grow     extra shake swaps per failed restart in a row
    rev      1: fresh starts alternate with Giffler-Thompson on the reversed problem
    max_it   iteration cap (for same-trajectory checks)
"""
import json as _json
import os as _os
from JobShopMH_original import *  # noqa: F401,F403

OPTS = _json.loads(_os.environ.get("JS_OPTS") or "{}")

# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5):
    """Tabu search on the critical path of the disjunctive graph; returns the best job-ID list.

    The search works on machine orders. At the end the operations are listed by start time,
    which the official decoder turns back into exactly the same schedule.
    """
    start = time.perf_counter()
    rng = random.Random(seed)
    fallback = baseline_sequence(problem)
    if time_limit < 0.02:
        return fallback
    try:
        seq = _tabu_search(problem, rng, start + time_limit - min(0.02, 0.2 * time_limit))
        if compute_makespan(problem, seq) <= compute_makespan(problem, fallback):
            return seq
    except Exception:
        pass
    return fallback


def _tabu_search(problem, rng, deadline):
    """Tabu search with the N6 neighbourhood, restarts and fresh starts; runs until deadline."""
    n, m = problem["num_jobs"], problem["num_machines"]
    jobs = problem["jobs"]
    N = n * m
    S = N  # sentinel: a zero-length node standing for "no neighbour"

    # operation o = j * m + k; job and machine neighbours are S when missing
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
    O = OPTS
    o_eqbest = O.get("eqbest", 0)
    o_smin, o_smax = O.get("smin", 2), O.get("smax", 6)
    o_stall = O.get("stall", 3000)
    o_fresh = O.get("fresh", 12)
    o_tmin, o_tmax = O.get("tmin", 7), O.get("tmax", 11)
    o_grow = O.get("grow", 0)
    o_rev = O.get("rev", 0)
    max_it = O.get("max_it", 1 << 60)
    o_acc = O.get("acc", -1)
    o_endg = O.get("endg", 2.0)
    o_race = O.get("race", 0)
    o_msq = O.get("msq", 0.0)
    o_msqn = O.get("msqn", 0.0)
    o_msqs = O.get("msqs", 0)
    o_stallf = O.get("stallf", 0)
    o_ktabu = O.get("ktabu", 0)
    o_eqtol = O.get("eqtol", 0)
    o_eqmix = O.get("eqmix", 1.0)
    if O.get("stalln"):
        o_stall = max(1000, int(O["stalln"] * N))
    if O.get("stallnb") and N >= O.get("eqmin", 0):
        o_stall = max(1000, int(O["stallnb"] * N))
    if N < O.get("eqmin", 0):
        o_eqbest = 0
    o_rlen = O.get("rlen", 3000)

    MP = [S] * (N + 1)
    MS = [S] * (N + 1)
    rem = [0] * (N + 1)
    span = 0
    for j in range(n):
        total = 0
        for k in range(m - 1, -1, -1):
            total += P[j * m + k]
            rem[j * m + k] = total
        span = max(span, total)

    def build_start(noise, rng=rng, MCH=MCH, MP=MP, MS=MS, P=P, rem=rem, span=span, S=S, N=N,
                    n=n, m=m):
        """Giffler-Thompson active schedule into MP/MS. Priority: work left in the job, plus up
        to noise * (longest job) at random; noise 0 is the plain most-work-remaining rule."""
        nxt = [j * m for j in range(n)]
        job_end = [0] * n
        mach_end = [0] * m
        seqs = [[] for _ in range(m)]
        for _ in range(N):
            first_end = 1 << 60
            mstar = -1
            for j in range(n):
                o = nxt[j]
                if o < (j + 1) * m:
                    ready = max(job_end[j], mach_end[MCH[o]])
                    if ready + P[o] < first_end:
                        first_end = ready + P[o]
                        mstar = MCH[o]
            pick, key = -1, None
            for j in range(n):
                o = nxt[j]
                if (o < (j + 1) * m and MCH[o] == mstar
                        and max(job_end[j], mach_end[mstar]) < first_end):
                    cand = (rem[o] + noise * span * rng.random(), rng.random())
                    if key is None or cand > key:
                        key, pick = cand, o
            j = pick // m
            job_end[j] = mach_end[mstar] = max(job_end[j], mach_end[mstar]) + P[pick]
            nxt[j] += 1
            seqs[mstar].append(pick)
        for seq in seqs:
            for i in range(len(seq)):
                MP[seq[i]] = seq[i - 1] if i else S
                MS[seq[i]] = seq[i + 1] if i + 1 < len(seq) else S

    def build_start_rev(noise, rng=rng, MCH=MCH, MP=MP, MS=MS, P=P, span=span, S=S, N=N, n=n,
                        m=m):
        """Giffler-Thompson on the mirrored problem (jobs run backwards); machine sequences reversed."""
        head = [0] * (N + 1)  # work done before the op in its job = priority in the mirror
        for j in range(n):
            total = 0
            for k in range(m):
                head[j * m + k] = total + P[j * m + k]
                total += P[j * m + k]
        nxt = [j * m + m - 1 for j in range(n)]
        job_end = [0] * n
        mach_end = [0] * m
        seqs = [[] for _ in range(m)]
        for _ in range(N):
            first_end = 1 << 60
            mstar = -1
            for j in range(n):
                o = nxt[j]
                if o >= j * m:
                    ready = max(job_end[j], mach_end[MCH[o]])
                    if ready + P[o] < first_end:
                        first_end = ready + P[o]
                        mstar = MCH[o]
            pick, key = -1, None
            for j in range(n):
                o = nxt[j]
                if (o >= j * m and MCH[o] == mstar
                        and max(job_end[j], mach_end[mstar]) < first_end):
                    cand = (head[o] + noise * span * rng.random(), rng.random())
                    if key is None or cand > key:
                        key, pick = cand, o
            j = pick // m
            job_end[j] = mach_end[mstar] = max(job_end[j], mach_end[mstar]) + P[pick]
            nxt[j] -= 1
            seqs[mstar].append(pick)
        for seq in seqs:
            seq.reverse()
            for i in range(len(seq)):
                MP[seq[i]] = seq[i - 1] if i else S
                MS[seq[i]] = seq[i + 1] if i + 1 < len(seq) else S

    build_start(0.0)

    # E[o]: end time (head + duration); Q[o]: tail + duration; both 0 on the sentinel
    E = [0] * (N + 1)
    Q = [0] * (N + 1)
    order = list(range(N))
    pos = [-1] * (N + 1)
    mark = [0] * (N + 1)
    stamp = [0]
    tabu = [0] * (N * N)

    # the lists are bound as default arguments: plain locals are faster than closure cells
    def evaluate(E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order, pos=pos, ends=ends,
                 S=S, N=N):
        """Full recomputation: topological order sorted by start time, E, Q; returns Cmax."""
        deg = [0] * (N + 1)
        for o in range(N):
            deg[o] = (JP[o] != S) + (MP[o] != S)
        queue = [o for o in range(N) if not deg[o]]
        i = 0
        while i < len(queue):
            o = queue[i]
            i += 1
            for a in (JS[o], MS[o]):
                if a != S:
                    deg[a] -= 1
                    if not deg[a]:
                        queue.append(a)
        if len(queue) < N:
            raise ValueError("cycle in the machine orders")
        for o in queue:
            a = E[JP[o]]
            b = E[MP[o]]
            E[o] = (a if a > b else b) + P[o]
        start = [0] * N
        for o in queue:
            start[o] = E[o] - P[o]
        queue.sort(key=start.__getitem__)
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

    def apply(B, forward, s, f, until, E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order,
              pos=pos, mark=mark, stamp=stamp, tabu=tabu, ends=ends, S=S, N=N):
        """Move B[s] right after B[f] (forward) or B[f] right before B[s]; repair order, E, Q."""
        stamp[0] += 1
        st = stamp[0]
        u = B[s]
        v = B[f]
        lo = pos[u]
        hi = pos[v]
        if forward:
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
                tabu[u * N + B[i]] = until
            # what u now reaches inside the window moves behind the rest of the window
            mark[u] = st
            todo = [u]
            while todo:
                x = todo.pop()
                for y in (JS[x], MS[x]):
                    if y != S and mark[y] != st and pos[y] <= hi:
                        mark[y] = st
                        todo.append(y)
            seg = order[lo:hi + 1]
            order[lo:hi + 1] = [x for x in seg if mark[x] != st] + [x for x in seg if mark[x] == st]
        else:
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
                tabu[B[i] * N + v] = until
            # what reaches v inside the window moves in front of the rest of the window
            mark[v] = st
            todo = [v]
            while todo:
                x = todo.pop()
                for y in (JP[x], MP[x]):
                    if y != S and mark[y] != st and pos[y] >= lo:
                        mark[y] = st
                        todo.append(y)
            seg = order[lo:hi + 1]
            order[lo:hi + 1] = [x for x in seg if mark[x] == st] + [x for x in seg if mark[x] != st]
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

    def resequence(k_ops, noise, rng=rng, MP=MP, MS=MS, E=E, Q=Q, P=P, S=S, span=span):
        """Schrage on one machine: release = head and delivery = tail without its machine arcs."""
        old = [(x, MP[x], MS[x]) for x in k_ops]
        for x in k_ops:
            MP[x] = S
            MS[x] = S
        evaluate()
        r = {x: E[x] - P[x] for x in k_ops}
        q = {x: Q[x] - P[x] for x in k_ops}
        todo = sorted(k_ops, key=r.__getitem__)
        seq = []
        t = 0
        avail = []
        i = 0
        while len(seq) < len(k_ops):
            if not avail and i < len(todo) and r[todo[i]] > t:
                t = r[todo[i]]
            while i < len(todo) and r[todo[i]] <= t:
                avail.append(todo[i])
                i += 1
            pick = max(avail, key=lambda x: (q[x] + noise * span * rng.random(), -r[x]))
            avail.remove(pick)
            seq.append(pick)
            t += P[pick]
        for i in range(len(seq)):
            MP[seq[i]] = seq[i - 1] if i else S
            MS[seq[i]] = seq[i + 1] if i + 1 < len(seq) else S
        try:
            return evaluate()
        except ValueError:
            for x, a, b in old:
                MP[x] = a
                MS[x] = b
            return evaluate()

    # moves per critical block, by (length, first block, last block): (forward, s, f) and the
    # positions a move shifts, in both directions
    templates = {}

    def moves_for(L, first, last, templates=templates):
        c = []
        if not first:
            for i in range(1, L):
                c.append((False, 0, i))
        if not last:
            for i in range(L - 2, -1, -1):
                if not (i == 0 and not first and L == 2):
                    c.append((True, i, L - 1))
        c = [(fw, s, f, tuple(range(s + 1, f + 1) if fw else range(s, f)),
              tuple(range(f, s, -1) if fw else range(f - 1, s - 1, -1))) for fw, s, f in c]
        templates[(L, first, last)] = c
        return c

    cmax = evaluate()
    best = cmax  # best of the current trajectory, where the restarts return to
    best_MP, best_MS = MP[:], MS[:]
    overall = best  # best schedule of the whole run, the one returned
    overall_MP, overall_MS = MP[:], MS[:]
    fails = 0
    clock = 0
    it = 0
    last_gain = 0
    hi_end = [0] * (n + 2)
    rand = rng.random
    perf = time.perf_counter

    nfresh = 0
    eq_MP, eq_MS = best_MP[:], best_MS[:]
    STALL = [o_stall]
    t_begin = perf()
    t_endg = t_begin + o_endg * (deadline - t_begin)
    seg_best = 1 << 60
    seg_MP, seg_MS = MP[:], MS[:]
    while overall > lb and perf() < deadline and it < max_it:
        it += 1
        clock += 1
        # one critical path, walked back from a last operation and cut into blocks
        for e in ends:
            if E[e] == cmax:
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

        chosen = None
        chosen_est = 1 << 60
        ties = 0
        fallback = None
        fallback_est = 1 << 60
        for B in reversed(blocks):
            first = B is first_block
            last = B is last_block
            L = len(B)
            moves = templates.get((L, first, last)) or moves_for(L, first, last)
            for forward, s, f, chain, back in moves:
                u = B[s]
                v = B[f]
                # the estimate is a running maximum: stop once it cannot be chosen any more
                # (above the best estimate so far, or for a tabu move unable to aspire or
                # to be the fallback)
                if forward:
                    # u right after v: no cycle if v's tail is at least that of u's job successor
                    if Q[v] < Q[JS[u]]:
                        continue
                    is_tabu = False
                    for i in chain:
                        if tabu[B[i] * N + u] > clock:
                            is_tabu = True
                            break
                    if is_tabu:
                        lim = (best if best > fallback_est else fallback_est) - 1
                    else:
                        lim = chosen_est
                    est = lim + 1
                    end = E[MP[u]]
                    for i in chain:
                        x = B[i]
                        h = E[JP[x]]
                        if end > h:
                            h = end
                        end = h + P[x]
                        if end + Q[JS[x]] > lim:
                            break
                        hi_end[i] = end
                    else:
                        h = E[JP[u]]
                        if end > h:
                            h = end
                        tail = Q[JS[u]]
                        t = Q[MS[v]]
                        if t > tail:
                            tail = t
                        est = h + P[u] + tail
                        nt = tail + P[u]
                        for i in back:
                            if est > lim:
                                break
                            x = B[i]
                            t = Q[JS[x]]
                            if nt > t:
                                t = nt
                            c = hi_end[i] + t
                            if c > est:
                                est = c
                            nt = t + P[x]
                    if est > lim:
                        continue
                else:
                    # v right before u: no cycle if u ends after v's job predecessor
                    y = JP[v]
                    if E[u] < E[y]:
                        continue
                    is_tabu = False
                    for i in chain:
                        if tabu[v * N + B[i]] > clock:
                            is_tabu = True
                            break
                    if is_tabu:
                        lim = (best if best > fallback_est else fallback_est) - 1
                    else:
                        lim = chosen_est
                    h = E[y]
                    t = E[MP[u]]
                    if t > h:
                        h = t
                    ev = h + P[v]
                    if ev + Q[JS[v]] > lim:
                        continue
                    est = lim + 1
                    end = ev
                    for i in chain:
                        x = B[i]
                        h = E[JP[x]]
                        if end > h:
                            h = end
                        end = h + P[x]
                        if end + Q[JS[x]] > lim:
                            break
                        hi_end[i] = end
                    else:
                        nt = Q[MS[v]]
                        est = 0
                        for i in back:
                            x = B[i]
                            t = Q[JS[x]]
                            if nt > t:
                                t = nt
                            c = hi_end[i] + t
                            if c > est:
                                est = c
                                if c > lim:
                                    break
                            nt = t + P[x]
                        else:
                            t = Q[JS[v]]
                            if nt > t:
                                t = nt
                            if ev + t > est:
                                est = ev + t
                    if est > lim:
                        continue
                if is_tabu and est >= best:
                    if est < fallback_est:
                        fallback_est = est
                        fallback = (B, forward, s, f)
                    continue
                if est < chosen_est:
                    chosen_est = est
                    chosen = (B, forward, s, f)
                    ties = 1
                elif est == chosen_est:
                    ties += 1
                    if rand() * ties < 1:
                        chosen = (B, forward, s, f)
        if chosen is None:
            chosen = fallback
        if chosen is not None:
            cmax = apply(chosen[0], chosen[1], chosen[2], chosen[3], clock + rng.randint(o_tmin, o_tmax))
            if o_acc >= 0 and cmax < seg_best:
                seg_best = cmax
                seg_MP[:] = MP
                seg_MS[:] = MS
            if o_eqbest and best <= cmax <= best + best * o_eqtol // 1000:
                eq_MP[:] = MP
                eq_MS[:] = MS
            elif cmax < best:
                best = cmax
                best_MP[:] = MP
                best_MS[:] = MS
                eq_MP[:] = MP
                eq_MS[:] = MS
                last_gain = it
                if best < overall:
                    overall = best
                    overall_MP[:] = MP
                    overall_MS[:] = MS
                    fails = 0
        else:
            last_gain = it - o_stall - 1
        if o_race and it % o_rlen == 0 and it <= o_race * o_rlen:
            fails = 0
            last_gain = it
            clock += 12
            if it == o_race * o_rlen:
                # racing over: continue from the best trajectory
                MP[:] = overall_MP
                MS[:] = overall_MS
            else:
                build_start(1.0)
            cmax = evaluate()
            best = cmax
            best_MP[:] = MP
            best_MS[:] = MS
            eq_MP[:] = MP
            eq_MS[:] = MS
            seg_best = 1 << 60
            continue
        if o_stallf and it == 1000:
            o_stall = max(1000, int(o_stallf * 1000 * (deadline - t_begin) / (perf() - t_begin)))
            STALL[0] = o_stall
        if it - last_gain > o_stall:
            last_gain = it
            if not o_ktabu:
                clock += 12
            fails += 1
            if perf() > t_endg:
                fails = 0
                if best > overall:
                    best = overall
                    best_MP[:] = overall_MP
                    best_MS[:] = overall_MS
                    eq_MP[:] = overall_MP
                    eq_MS[:] = overall_MS
            if fails >= o_fresh:
                # stuck for 12 restarts in a row: start again from a fresh random schedule
                fails = 0
                nfresh += 1
                seg_best = 1 << 60
                if o_rev and nfresh % 2:
                    build_start_rev(1.0)
                else:
                    build_start(1.0)
                cmax = evaluate()
                best = cmax
                best_MP[:] = MP
                best_MS[:] = MS
                eq_MP[:] = MP
                eq_MS[:] = MS
                if best < overall:
                    overall = best
                    overall_MP[:] = MP
                    overall_MS[:] = MS
                continue
            # back to the best schedule, shaken by a few random swaps on its critical path
            if o_acc >= 0 and seg_best <= best * (1 + o_acc / 100.0):
                MP[:] = seg_MP
                MS[:] = seg_MS
            elif o_eqbest and rng.random() < o_eqmix:
                MP[:] = eq_MP
                MS[:] = eq_MS
            else:
                MP[:] = best_MP
                MS[:] = best_MS
            seg_best = 1 << 60
            cmax = evaluate()
            nswaps = rng.randint(o_smin, o_smax) + o_grow * (fails - 1)
            if o_msq and rng.random() < o_msq:
                # one machine of the critical path, re-sequenced as a whole
                for x in ends:
                    if E[x] == cmax:
                        break
                crit = []
                while E[x] != P[x]:
                    b = MP[x]
                    if b != S and E[b] == E[x] - P[x]:
                        crit.append(x)
                        x = b
                    else:
                        x = JP[x]
                if crit:
                    k = MCH[crit[rng.randrange(len(crit))]]
                    cmax = resequence([o for o in range(N) if MCH[o] == k], o_msqn)
                nswaps = o_msqs
            for _ in range(nswaps):
                for x in ends:
                    if E[x] == cmax:
                        break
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
                cmax = evaluate()

    student_solver.stats = {"iterations": it, "fresh": nfresh, "stall": STALL[0]}
    MP[:] = overall_MP
    MS[:] = overall_MS
    evaluate()
    start = [0] * N
    for o in range(N):
        start[o] = E[o] - P[o]
    return [o // m for o in sorted(range(N), key=start.__getitem__)]


# ====================== END STUDENT SECTION ======================
