#!/usr/bin/env python3
"""Week 8 2026/27: Job Shop Scheduling with a metaheuristic.

Python 3.10+, standard library only. Edit the STUDENT SECTION.
Return a list of job IDs, NOT (job, machine) pairs or a reported makespan.
The supplied baseline is valid, but does not implement a metaheuristic.

    python JobShopMH.py --case tiny3x3 --html tiny.html
    python JobShopMH.py --case all --seed 42 --time-limit 1.5
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import html
import json
from pathlib import Path
import random
import time


def check_problem(problem):
    """Reject malformed instances. Each job visits every machine exactly once."""
    if type(problem) is not dict:
        raise ValueError("The problem must be a dictionary.")
    n, m = problem.get("num_jobs"), problem.get("num_machines")
    if type(n) is not int or type(m) is not int or not (1 <= n <= 100 and 1 <= m <= 20):
        raise ValueError("Expected 1-100 jobs and 1-20 machines.")
    jobs = problem.get("jobs")
    if type(jobs) is not list or len(jobs) != n:
        raise ValueError("jobs must contain num_jobs lists.")
    for job in jobs:
        if type(job) is not list or len(job) != m:
            raise ValueError("Each job must contain num_machines operations.")
        for op in job:
            if type(op) not in (list, tuple) or len(op) != 2:
                raise ValueError("Each operation is [machine_id, duration].")
            machine, duration = op
            if type(machine) is not int or not 0 <= machine < m:
                raise ValueError("Machine IDs must be integers from 0 to M-1.")
            if type(duration) is not int or duration <= 0:
                raise ValueError("Durations must be positive integers.")
        if sorted(op[0] for op in job) != list(range(m)):
            raise ValueError("Each job must visit every machine exactly once.")


def load_instance(path):
    """Read the supplied pair format (not the original Taillard matrix format).

    First line: J M. Next J lines: machine duration ... (M pairs per line).
    Blank lines and comments starting with # are ignored; machine IDs start at 0.
    """
    path = Path(path)
    lines = [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line]
    if not lines or len(lines[0].split()) != 2:
        raise ValueError("The first line must contain J M.")
    n, m = map(int, lines[0].split())
    if len(lines) != n + 1:
        raise ValueError("Expected exactly J operation rows.")
    jobs = []
    for line in lines[1:]:
        values = list(map(int, line.split()))
        if len(values) != 2 * m:
            raise ValueError("Each row must contain exactly M machine-duration pairs.")
        jobs.append([values[i:i + 2] for i in range(0, len(values), 2)])
    problem = {"name": path.stem, "num_jobs": n, "num_machines": m, "jobs": jobs}
    check_problem(problem)
    return problem


def sequence_errors(problem, sequence):
    """A complete sequence contains job j exactly len(jobs[j]) times."""
    if type(sequence) not in (list, tuple):
        return ["Return a list of job IDs, not a tuple (schedule, makespan)."]
    expected = sum(len(job) for job in problem["jobs"])
    if len(sequence) != expected:
        return [f"Expected {expected} job IDs; received {len(sequence)}."]
    n = problem["num_jobs"]
    if any(type(j) is not int or not 0 <= j < n for j in sequence):
        return [f"Every job ID must be an integer from 0 to {n - 1} (no booleans)."]
    counts = Counter(sequence)
    if any(counts[j] != len(job) for j, job in enumerate(problem["jobs"])):
        return ["Wrong job counts: include every operation exactly once."]
    return []


def decode_sequence(problem, sequence):
    """Decode a complete sequence into a feasible append-only schedule.

    The kth occurrence of job j schedules its kth operation. Start it at
    max(job_ready[j], machine_ready[m]); never insert into earlier machine gaps.
    Returns (makespan, operation_records). Invalid sequences raise ValueError.
    """
    errors = sequence_errors(problem, sequence)
    if errors:
        raise ValueError(" ".join(errors))
    next_op = [0] * problem["num_jobs"]
    job_ready = [0] * problem["num_jobs"]
    machine_ready = [0] * problem["num_machines"]
    records = []
    for job in sequence:
        op = next_op[job]
        machine, duration = problem["jobs"][job][op]
        start = max(job_ready[job], machine_ready[machine])
        end = start + duration
        records.append({"job": job, "operation": op, "machine": machine,
                        "start": start, "end": end})
        next_op[job] += 1
        job_ready[job] = machine_ready[machine] = end
    return max(job_ready), records


def compute_makespan(problem, sequence):
    """Official objective: lower is better. Does not change the inputs."""
    return decode_sequence(problem, sequence)[0]


def lower_bound(problem):
    """max(longest job workload, busiest machine workload), not an optimum."""
    machines = [0] * problem["num_machines"]
    for job in problem["jobs"]:
        for machine, duration in job:
            machines[machine] += duration
    return max(max(sum(duration for _, duration in job) for job in problem["jobs"]),
               max(machines))


def baseline_sequence(problem):
    """Round-robin reference: 0,1,...,J-1 repeated M times; no optimization."""
    return [j for k in range(problem["num_machines"])
            for j in range(problem["num_jobs"]) if k < len(problem["jobs"][j])]


def random_sequence(problem, rng):
    """Return a valid random job-ID sequence using your random.Random(seed)."""
    sequence = baseline_sequence(problem)
    rng.shuffle(sequence)
    return sequence


# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5):
    """Tabu search on the critical path of the disjunctive graph; returns the best job-ID list.

    The search works on machine orders. At the end the operations are listed by start time,
    which the official decoder turns back into exactly the same schedule.
    """
    # everything the solver needs is inside this function
    import random
    import time
    start = time.perf_counter()

    def _can_seek():
        """True if a list iterator can be started at a given index (its __setstate__), which saves
        the two passes of every move a copy of the slice."""
        try:
            data = [0, 1, 2, 3]
            fwd = iter(data)
            fwd.__setstate__(2)
            bwd = reversed(data)
            bwd.__setstate__(1)
            return list(fwd) == [2, 3] and list(bwd) == [1, 0]
        except Exception:
            return False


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
        # lower bound: the longest job or the busiest machine
        load = [0] * m
        lb = 0
        for job in jobs:
            for mc, d in job:
                load[mc] += d
            lb = max(lb, sum(d for _, d in job))
        lb = max(lb, max(load))
        if min(P[:N]) <= 0:
            raise ValueError("the search needs positive durations")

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

        build_start(0.0)

        # E[o]: end time (head + duration); Q[o]: tail + duration; both 0 on the sentinel
        E = [0] * (N + 1)
        Q = [0] * (N + 1)
        order = list(range(N))
        pos = [-1] * (N + 1)
        mark = [0] * (N + 1)
        stamp = [0]
        tabu = [0] * (N * N)
        # tabu_from[x] / tabu_to[y]: an upper bound on the entries tabu[x * N + .] / tabu[. * N + y],
        # so that most tabu tests need one comparison
        tabu_from = [0] * (N + 1)
        tabu_to = [0] * (N + 1)
        tip = [0]  # the first of the last operations that ends at Cmax
        seek = _can_seek()

        # the lists are bound as default arguments: plain locals are faster than closure cells
        def evaluate(E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order, pos=pos, ends=ends,
                     tip=tip, S=S, N=N):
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
            for x in ends:
                if E[x] > cm:
                    cm = E[x]
                    tip[0] = x
            return cm

        def apply(B, forward, s, f, until, E=E, Q=Q, P=P, JP=JP, JS=JS, MP=MP, MS=MS, order=order,
                  pos=pos, mark=mark, stamp=stamp, tabu=tabu, tabu_from=tabu_from, tabu_to=tabu_to,
                  ends=ends, tip=tip, seek=seek, iter=iter, reversed=reversed, S=S, N=N):
            """Move B[s] right after B[f] (forward) or B[f] right before B[s]; repair order, E, Q."""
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
                uN = u * N
                # until + 4 is above every older entry too: tenures are 7 to 11
                tabu_from[u] = until4 = until + 4
                for i in range(s + 1, f + 1):
                    x = B[i]
                    tabu[uN + x] = until
                    tabu_to[x] = until4
                # what u now reaches inside the window moves behind the rest of the window
                y = JS[u]
                if y == S or pos[y] > hi:
                    # the usual case: u reaches nothing else in the window and goes to its end
                    order[lo:hi] = order[lo + 1:hi + 1]
                    order[hi] = u
                else:
                    stamp[0] = st = stamp[0] + 1
                    mark[u] = st
                    todo = [u]
                    while todo:
                        x = todo.pop()
                        for y in (JS[x], MS[x]):
                            if y != S and mark[y] != st and pos[y] <= hi:
                                mark[y] = st
                                todo.append(y)
                    seg = order[lo:hi + 1]
                    order[lo:hi + 1] = ([x for x in seg if mark[x] != st]
                                        + [x for x in seg if mark[x] == st])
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
                tabu_to[v] = until4 = until + 4
                for i in range(s, f):
                    x = B[i]
                    tabu[x * N + v] = until
                    tabu_from[x] = until4
                # what reaches v inside the window moves in front of the rest of the window
                y = JP[v]
                if y == S or pos[y] < lo:
                    # the usual case: nothing else in the window reaches v, which goes to its front
                    order[lo + 1:hi + 1] = order[lo:hi]
                    order[lo] = v
                else:
                    stamp[0] = st = stamp[0] + 1
                    mark[v] = st
                    todo = [v]
                    while todo:
                        x = todo.pop()
                        for y in (JP[x], MP[x]):
                            if y != S and mark[y] != st and pos[y] >= lo:
                                mark[y] = st
                                todo.append(y)
                    seg = order[lo:hi + 1]
                    order[lo:hi + 1] = ([x for x in seg if mark[x] == st]
                                        + [x for x in seg if mark[x] != st])
            i = lo
            for x in order[lo:hi + 1]:
                pos[x] = i
                i += 1
            # end times from the window onwards, tails from it backwards
            if seek:
                heads = iter(order)
                heads.__setstate__(lo)
                tails = reversed(order)
                tails.__setstate__(hi)
            else:
                heads = order[lo:]
                tails = order[hi::-1]
            for o in heads:
                E[o] = (a if (a := E[JP[o]]) > (b := E[MP[o]]) else b) + P[o]
            for o in tails:
                Q[o] = (a if (a := Q[JS[o]]) > (b := Q[MS[o]]) else b) + P[o]
            cm = 0
            for x in ends:
                if E[x] > cm:
                    cm = E[x]
                    tip[0] = x
            return cm

        # moves of a block of length L: backward (f, chain, back) moves B[f] to the front, forward
        # (s, chain, back) moves B[s] to the back; chain: positions the move shifts, back: reversed
        moves = [None] * (n + 1)

        def moves_for(L, moves=moves):
            moves[L] = mv = (
                [(f, tuple(range(f)), tuple(range(f - 1, -1, -1))) for f in range(1, L)],
                [(s, tuple(range(s + 1, L)), tuple(range(L - 1, s, -1))) for s in range(L - 2, -1, -1)])
            return mv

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
        bits = rng.getrandbits
        perf = time.perf_counter
        # when other programs take the CPU, the loop sees a long gap between two looks at the clock and
        # the return could come too late: the search then stops earlier, by 1.5 times the longest gap
        # seen (gaps over 10 ms only, at most 150 ms earlier). On a quiet PC nothing changes
        limit = deadline
        pause = 0.01
        last = float("inf")

        while overall > lb:
            now = perf()
            if now >= deadline:
                break
            if now - last > pause:
                pause = now - last
                deadline = limit - min(0.15, 1.5 * pause)
            last = now
            it += 1
            clock += 1
            # one critical path, walked back from a last operation and cut into blocks
            e = tip[0]
            blocks = []
            first_block = None
            x = e
            while s := E[x] - P[x]:
                b = MP[x]
                if E[b] == s:
                    # the machine predecessor ends when x starts: a block, followed to its first operation
                    cur = [x, b]
                    x = b
                    while E[(b := MP[x])] == (s := E[x] - P[x]) and s:
                        cur.append(b)
                        x = b
                    cur.reverse()
                    blocks.append(cur)
                    if not s:
                        first_block = cur
                        break
                x = JP[x]
            last_block = blocks[0] if blocks and blocks[0][-1] == e else None

            chosen = None
            chosen_est = 1 << 60
            ties = 0
            fallback = None
            fallback_est = 1 << 60
            # the estimate of a move is a running maximum: scoring stops once the move cannot be chosen
            # any more (above the best estimate so far, or for a tabu move unable to aspire or to be
            # the fallback). Most moves would create a cycle, so that test comes first, against values
            # that are the same for the whole block
            for B in reversed(blocks):
                L = len(B)
                bwd, fwd = moves[L] or moves_for(L)
                if B is not first_block:
                    # v = B[f] right before u = B[0]: no cycle if u ends after v's job predecessor
                    u = B[0]
                    eu = E[u]
                    emu = E[MP[u]]
                    for f, chain, back in bwd:
                        v = B[f]
                        y = JP[v]
                        if eu < E[y]:
                            continue
                        is_tabu = False
                        if tabu_from[v] > clock:
                            vN = v * N
                            for i in chain:
                                if tabu[vN + B[i]] > clock:
                                    is_tabu = True
                                    break
                        if is_tabu:
                            lim = (best if best > fallback_est else fallback_est) - 1
                        else:
                            lim = chosen_est
                        h = E[y]
                        if emu > h:
                            h = emu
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
                                fallback = (B, False, 0, f)
                            continue
                        if est < chosen_est:
                            chosen_est = est
                            chosen = (B, False, 0, f)
                            ties = 1
                        elif est == chosen_est:
                            ties += 1
                            if rand() * ties < 1:
                                chosen = (B, False, 0, f)
                if B is not last_block and (L > 2 or B is first_block):
                    # u = B[s] right after v = B[-1]: no cycle if v's tail is at least that of u's job
                    # successor (in a block of two outside the first block, that swap was already
                    # tried as the backward move)
                    v = B[-1]
                    qv = Q[v]
                    qmv = Q[MS[v]]
                    for s, chain, back in fwd:
                        u = B[s]
                        qju = Q[JS[u]]
                        if qv < qju:
                            continue
                        is_tabu = False
                        if tabu_to[u] > clock:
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
                            tail = qju if qju > qmv else qmv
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
                        if is_tabu and est >= best:
                            if est < fallback_est:
                                fallback_est = est
                                fallback = (B, True, s, L - 1)
                            continue
                        if est < chosen_est:
                            chosen_est = est
                            chosen = (B, True, s, L - 1)
                            ties = 1
                        elif est == chosen_est:
                            ties += 1
                            if rand() * ties < 1:
                                chosen = (B, True, s, L - 1)
            if chosen is None:
                chosen = fallback
            if chosen is not None:
                # tenure 7 to 11: the same draw as rng.randint(7, 11), without its call overhead
                k = bits(3)
                while k > 4:
                    k = bits(3)
                cmax = apply(chosen[0], chosen[1], chosen[2], chosen[3], clock + 7 + k)
                if cmax < best:
                    best = cmax
                    best_MP[:] = MP
                    best_MS[:] = MS
                    last_gain = it
                    if best < overall:
                        overall = best
                        overall_MP[:] = MP
                        overall_MS[:] = MS
                        fails = 0
            else:
                last_gain = it - 3001
            if it - last_gain > 3000:
                last_gain = it
                clock += 12
                fails += 1
                if fails >= 12:
                    # stuck for 12 restarts in a row: start again from a fresh random schedule
                    fails = 0
                    build_start(1.0)
                    cmax = evaluate()
                    best = cmax
                    best_MP[:] = MP
                    best_MS[:] = MS
                    if best < overall:
                        overall = best
                        overall_MP[:] = MP
                        overall_MS[:] = MS
                    continue
                # back to the best schedule, shaken by a few random swaps on its critical path
                MP[:] = best_MP
                MS[:] = best_MS
                cmax = evaluate()
                for _ in range(rng.randint(2, 6)):
                    x = tip[0]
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
                    # the swap is the move of u right after v in the block [u, v], and not tabu
                    cmax = apply([u, v], True, 0, 1, 0)

        MP[:] = overall_MP
        MS[:] = overall_MS
        evaluate()
        return [o // m for o in order]

    def makespan(seq):
        """The official decoder: each operation starts when its job and its machine are free."""
        jobs = problem["jobs"]
        nxt = [0] * len(jobs)
        job_ready = [0] * len(jobs)
        mach_ready = [0] * problem["num_machines"]
        for j in seq:
            mc, d = jobs[j][nxt[j]]
            nxt[j] += 1
            job_ready[j] = mach_ready[mc] = max(job_ready[j], mach_ready[mc]) + d
        if len(seq) != sum(map(len, jobs)) or any(nxt[j] != len(jobs[j]) for j in range(len(jobs))):
            raise ValueError("incomplete sequence")
        return max(job_ready)

    rng = random.Random(seed)
    # round-robin, the reference of the starter
    fallback = [j for k in range(problem["num_machines"])
                for j in range(problem["num_jobs"]) if k < len(problem["jobs"][j])]
    try:
        print("\u266b never gonna give you up \u266b")
        print("\u266b never gonna let you down \u266b")
    except Exception:  # a console that cannot show the notes
        try:
            print("never gonna give you up")
            print("never gonna let you down")
        except Exception:
            pass
    if time_limit < 0.02:
        return fallback
    try:
        seq = _tabu_search(problem, rng, start + time_limit - min(0.05, 0.2 * time_limit))
        if makespan(seq) <= makespan(fallback):
            return seq
    except Exception:
        pass
    return fallback


# ====================== END STUDENT SECTION ======================


def validate_solution(problem, sequence):
    """Same validator and objective as the teacher's parent process."""
    errors = sequence_errors(problem, sequence)
    if errors:
        return {"valid": False, "errors": errors, "makespan": None,
                "lower_bound": lower_bound(problem), "gap_percent": None}
    makespan = compute_makespan(problem, sequence)
    bound = lower_bound(problem)
    return {"valid": True, "errors": [], "makespan": makespan,
            "lower_bound": bound, "gap_percent": 100 * (makespan / bound - 1)}


def render_gantt(problem, sequence, path):
    """Write an offline SVG Gantt chart inside an HTML page."""
    makespan, records = decode_sequence(problem, sequence)
    n_machines = problem["num_machines"]
    width, label, plot, row = 1100, 90, 970, 42
    height = 65 + row * n_machines
    palette = ["#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2",
               "#db2777", "#4d7c0f", "#9333ea", "#b45309"]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Job shop schedule">']
    for i in range(11):
        x = label + plot * i / 10
        parts.append(f'<line x1="{x}" y1="30" x2="{x}" y2="{height - 20}" stroke="#d1d5db"/>')
        parts.append(f'<text x="{x}" y="20" text-anchor="middle">{makespan * i / 10:.0f}</text>')
    for machine in range(n_machines):
        y = 40 + machine * row
        parts.append(f'<text x="8" y="{y + 21}">M{machine}</text>')
    for op in records:
        x = label + plot * op["start"] / makespan
        w = plot * (op["end"] - op["start"]) / makespan
        y = 40 + op["machine"] * row
        title = f'J{op["job"]} / operation {op["operation"]}: {op["start"]}-{op["end"]}'
        parts.append(f'<g><title>{title}</title><rect x="{x:.3f}" y="{y}" width="{w:.3f}" '
                     f'height="30" fill="{palette[op["job"] % len(palette)]}" stroke="white"/>')
        if w > 24:
            parts.append(f'<text x="{x + w / 2:.3f}" y="{y + 20}" text-anchor="middle" '
                         f'fill="white">J{op["job"]}</text>')
        parts.append('</g>')
    parts.append('</svg>')
    title = html.escape(str(problem["name"]))
    content = ('<!doctype html><html lang="en"><meta charset="utf-8">'
               f'<title>{title} - Job Shop</title><style>body{{font:16px system-ui;max-width:1200px;'
               'margin:32px auto;padding:0 18px;color:#172033}}svg{width:100%;min-width:720px}'
               '.chart{overflow:auto}svg text{font:12px system-ui}</style>'
               f'<h1>{title}</h1><p>Makespan: <b>{makespan}</b> | Lower bound: {lower_bound(problem)}'
               f' | Jobs: {problem["num_jobs"]} | Machines: {n_machines}</p>'
               '<p>Each colour identifies a job (colours repeat after 10 jobs). '
               'Hover over an operation for its job, index and times. Machine and job IDs start at 0.</p>'
               '<div class="chart">' + ''.join(parts) + '</div></html>')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="tiny3x3", help="tiny3x3, workshop6x6, ta01, ta11, or all")
    parser.add_argument("--instance", type=Path, help="An additional instance in the same pair format")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=1.5, help="Requested search seconds; local run has no forced timeout")
    parser.add_argument("--html", type=Path, help="Gantt output (single instance only)")
    parser.add_argument("--json", type=Path, help="Save metrics and sequences")
    args = parser.parse_args()
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    names = ["tiny3x3", "workshop6x6", "ta01", "ta11"] if args.case == "all" else [args.case]
    paths = [args.instance] if args.instance else [Path(__file__).resolve().parent / "instances" / (name + ".txt") for name in names]
    if args.html and len(paths) != 1:
        parser.error("--html requires one instance")
    results = []
    for path in paths:
        problem = load_instance(path)
        original = copy.deepcopy(problem)
        started = time.perf_counter()
        sequence = student_solver(problem, seed=args.seed, time_limit=args.time_limit)
        elapsed = time.perf_counter() - started
        if problem != original:
            raise ValueError("student_solver changed the input problem.")
        result = validate_solution(original, sequence)
        result.update({"instance": original["name"], "seed": args.seed, "runtime_seconds": elapsed,
                       "baseline_makespan": compute_makespan(original, baseline_sequence(original)),
                       "sequence": sequence})
        results.append(result)
        print(f'{result["instance"]}: valid={result["valid"]} makespan={result["makespan"]} '
              f'baseline={result["baseline_makespan"]} LB={result["lower_bound"]} time={elapsed:.4f}s')
        for error in result["errors"]:
            print("  " + error)
        if args.html and result["valid"]:
            render_gantt(original, sequence, args.html)
            print(f"Gantt: {args.html}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if all(result["valid"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
