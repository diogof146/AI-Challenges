"""ga_list: genetic algorithm on the job-ID list (the typical GA team solution, no local search).

Population of random lists plus the round-robin one, tournament selection, POX crossover (a random
subset of jobs keeps its positions from one parent, the rest follow the other parent's order),
swap or insert mutation, elitism; fast decoder for the fitness.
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
    mach = [[op[0] for op in job] for job in problem["jobs"]]
    dur = [[op[1] for op in job] for job in problem["jobs"]]
    deadline = t0 + time_limit - 0.02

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

    size = O.get("pop", 40)
    pmut = O.get("pmut", 0.3)
    base = baseline_sequence(problem)
    pop = [base[:]]
    while len(pop) < size:
        s = base[:]
        rng.shuffle(s)
        pop.append(s)
    fit = [makespan(s) for s in pop]
    L = len(base)
    gens = 0

    def pick():
        a, b = rng.randrange(size), rng.randrange(size)
        return pop[a] if fit[a] <= fit[b] else pop[b]

    while time.perf_counter() < deadline:
        gens += 1
        order = sorted(range(size), key=fit.__getitem__)
        new = [pop[order[0]], pop[order[1]]]
        newf = [fit[order[0]], fit[order[1]]]
        while len(new) < size:
            p1, p2 = pick(), pick()
            keep = [rng.random() < 0.5 for _ in range(n)]
            rest = iter([j for j in p2 if not keep[j]])
            child = [j if keep[j] else next(rest) for j in p1]
            if rng.random() < pmut:
                i, k = rng.randrange(L), rng.randrange(L)
                if rng.random() < 0.5:
                    child[i], child[k] = child[k], child[i]
                else:
                    child.insert(k, child.pop(i))
            new.append(child)
            newf.append(makespan(child))
        pop, fit = new, newf
    b = min(range(size), key=fit.__getitem__)
    student_solver.stats = {"iterations": gens, "best": fit[b]}
    return pop[b]


# ====================== END STUDENT SECTION ======================
