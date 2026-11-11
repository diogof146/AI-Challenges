"""sa_seq: simulated annealing on the job-ID list (swap or insert two positions), fast decoder.

The typical team solution: what the assignment suggests, written carefully.
"""
from JobShopMH_original import *  # noqa: F401,F403

# ======================== STUDENT SECTION ========================
def student_solver(problem, seed=42, time_limit=1.5):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    n, m = problem["num_jobs"], problem["num_machines"]
    mach = [[op[0] for op in job] for job in problem["jobs"]]
    dur = [[op[1] for op in job] for job in problem["jobs"]]

    def makespan(seq):
        nxt = [0] * n
        jr = [0] * n
        mr = [0] * m
        for j in seq:
            k = nxt[j]
            nxt[j] = k + 1
            mc = mach[j][k]
            a = jr[j]
            b = mr[mc]
            e = (a if a > b else b) + dur[j][k]
            jr[j] = e
            mr[mc] = e
        return max(jr)

    cur = baseline_sequence(problem)
    cost = makespan(cur)
    best, best_cost = cur[:], cost
    size = len(cur)
    deadline = t0 + time_limit - 0.02
    t_hi, t_lo = 0.02 * cost, 0.001 * cost
    temp = t_hi
    it = 0
    while True:
        if not it & 63:
            now = time.perf_counter()
            if now >= deadline:
                break
            temp = t_hi * (t_lo / t_hi) ** ((now - t0) / (deadline - t0))
        it += 1
        i, k = rng.randrange(size), rng.randrange(size)
        if cur[i] == cur[k]:
            continue
        cand = cur[:]
        if rng.random() < 0.5:
            cand[i], cand[k] = cand[k], cand[i]
        else:
            cand.insert(k, cand.pop(i))
        c = makespan(cand)
        if c <= cost or rng.random() < math.exp((cost - c) / temp):
            cur, cost = cand, c
            if c < best_cost:
                best, best_cost = cand[:], c
    student_solver.stats = {"iterations": it, "best": best_cost}
    return best


import math  # noqa: E402


# ====================== END STUDENT SECTION ======================
