import math
import time
import random
from collections import deque
import matplotlib.pyplot as plt


class TSPEnvironment:
    def __init__(self, cities):
        self.cities = cities  # list of (x, y) coordinates
        self.n = len(cities)
        self.dist_matrix = self._compute_distances()

    def _compute_distances(self):
        n = self.n
        dist = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    xi, yi = self.cities[i]
                    xj, yj = self.cities[j]
                    dist[i][j] = math.hypot(xi - xj, yi - yj)
        return dist

    def evaluate(self, tour):
        """Compute total distance of a tour (must visit all cities and return)."""
        total = 0
        for i in range(len(tour)):
            j = (i + 1) % len(tour)
            total += self.dist_matrix[tour[i]][tour[j]]
        return total

    def plot(self, tour=None):
        xs, ys = zip(*self.cities)
        plt.scatter(xs, ys, c="blue")

        for i, (x, y) in enumerate(self.cities):
            plt.text(x + 1, y + 1, str(i), fontsize=9)

        if tour:
            for i in range(len(tour)):
                j = (i + 1) % len(tour)
                x1, y1 = self.cities[tour[i]]
                x2, y2 = self.cities[tour[j]]
                plt.plot([x1, x2], [y1, y2], "r-")
        plt.show()


# ==============================================================
# ADAPT THIS FUNCTION
# ==============================================================


def student_solver(env, time_limit=6.0, extra_kicks=True):
    """Same plan as the submitted solver (farthest insertion from every start city, local search,
    double-bridge kicks while they find records), but the local search is 2-opt + Or-opt on
    neighbour lists instead of a full 3-opt scan."""
    n = env.n
    dist = env.dist_matrix
    start_time = time.time()
    if n <= 3:
        return list(range(n))

    def out_of_time():
        return time.time() - start_time > time_limit

    K = min(10, n - 1)
    nbrs = [sorted((j for j in range(n) if j != i), key=lambda j: dist[i][j])[:K] for i in range(n)]

    # ---------- farthest insertion, O(n^2) with a "distance to the tour" array ----------
    def farthest_insertion(s):
        far = max((x for x in range(n) if x != s), key=lambda x: dist[s][x])
        tour = [s, far]
        in_tour = [False] * n
        in_tour[s] = in_tour[far] = True
        near = [min(dist[x][s], dist[x][far]) for x in range(n)]
        for _ in range(n - 2):
            u = max((x for x in range(n) if not in_tour[x]), key=lambda x: near[x])
            best_inc, idx = float("inf"), 0
            for i in range(len(tour)):
                a, b = tour[i], tour[(i + 1) % len(tour)]
                inc = dist[a][u] + dist[u][b] - dist[a][b]
                if inc < best_inc:
                    best_inc, idx = inc, i + 1
            tour.insert(idx, u)
            in_tour[u] = True
            du = dist[u]
            for x in range(n):
                if du[x] < near[x]:
                    near[x] = du[x]
        return tour

    # ---------- local search: 2-opt + Or-opt with don't-look bits ----------
    def local_search(tour):
        pos = [0] * n
        for i, c in enumerate(tour):
            pos[c] = i
        queue = deque(tour)
        queued = [True] * n

        def push(*cs):
            for c in cs:
                if not queued[c]:
                    queued[c] = True
                    queue.append(c)

        def reindex(lo, hi):
            for i in range(lo, hi + 1):
                pos[tour[i]] = i

        while queue:
            if out_of_time():
                break
            a = queue.popleft()
            queued[a] = False
            improved = False

            # 2-opt: edges (a, succ a) and (c, succ c) -> (a, c) and (succ a, succ c); same with predecessors
            for direction in (1, -1):
                i = pos[a]
                b = tour[(i + direction) % n]
                dab = dist[a][b]
                for c in nbrs[a]:
                    dac = dist[a][c]
                    if dac >= dab:
                        break
                    j = pos[c]
                    d = tour[(j + direction) % n]
                    if c == b or d == a:
                        continue
                    delta = dac + dist[b][d] - dab - dist[c][d]
                    if delta < -1e-9:
                        if direction == 1:
                            lo, hi = (i, j) if i < j else (j, i)
                        else:
                            lo, hi = (i - 1, j - 1) if i < j else (j - 1, i - 1)
                            lo %= n
                            hi %= n
                            if lo > hi:
                                lo, hi = hi, lo
                        tour[lo + 1:hi + 1] = tour[lo + 1:hi + 1][::-1]
                        reindex(lo + 1, hi)
                        push(a, b, c, d)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

            # Or-opt: move a segment of 1 to 3 cities starting at a to between c and a neighbour of c
            i = pos[a]
            for L in (1, 2, 3):
                if i + L > n - 1 or n < L + 3:
                    break
                seg = tour[i:i + L]
                p, q = tour[i - 1], tour[i + L]
                s0, sl = seg[0], seg[-1]
                gain_out = dist[p][s0] + dist[sl][q] - dist[p][q]
                if gain_out <= 1e-9:
                    continue
                best = None
                for end in (s0, sl):
                    for c in nbrs[end]:
                        if dist[end][c] >= gain_out:
                            break
                        if c in seg:
                            continue
                        j = pos[c]
                        for e in (tour[(j + 1) % n], tour[j - 1]):
                            if e in seg:
                                continue
                            # insert between c and e, with the segment end next to c
                            other = sl if end == s0 else s0
                            add = dist[c][end] + dist[other][e] - dist[c][e]
                            if add < gain_out - 1e-9 and (best is None or add < best[0]):
                                best = (add, c, e, end)
                if best:
                    _, c, e, end = best
                    rest = tour[:i] + tour[i + L:]
                    jc = rest.index(c)
                    je = (jc + 1) % len(rest)
                    piece = seg if end == s0 else seg[::-1]  # piece starts with the city next to c
                    if rest[je] == e:
                        new = rest[:jc + 1] + piece + rest[jc + 1:]
                    else:  # e is before c
                        new = rest[:jc] + piece[::-1] + rest[jc:]
                    tour[:] = new
                    reindex(0, n - 1)
                    push(p, q, c, e, *seg)
                    improved = True
                    break
        return tour

    def length(t):
        return sum(dist[t[k - 1]][t[k]] for k in range(n))

    best_tour, best_dist = None, float("inf")
    for start_node in range(n):
        if out_of_time():
            break
        tour = local_search(farthest_insertion(start_node))
        while True:
            d = length(tour)
            if d < best_dist - 1e-9:
                best_dist, best_tour = d, list(tour)
                if out_of_time():
                    break
                p1, p2, p3 = sorted(random.sample(range(1, n), 3))
                tour = local_search(best_tour[:p1] + best_tour[p3:] + best_tour[p2:p3] + best_tour[p1:p2])
            else:
                break

    # Time left after every start city: keep kicking the best tour until the budget runs out
    while extra_kicks and best_tour and not out_of_time():
        p1, p2, p3 = sorted(random.sample(range(1, n), 3))
        tour = local_search(best_tour[:p1] + best_tour[p3:] + best_tour[p2:p3] + best_tour[p1:p2])
        d = length(tour)
        if d < best_dist - 1e-9:
            best_dist, best_tour = d, list(tour)
    return best_tour or list(range(n))


# ==============================================================
# Do not Touch;
# ==============================================================

if __name__ == "__main__":
    MODE = "fixed"

    if MODE == "fixed":
        # Static cities so that you can compare with other groups
        cities = [
            (10, 10), (20, 30), (40, 20), (50, 50), (30, 70),
            (60, 80), (90, 40), (70, 10), (80, 60), (20, 80),
            (15, 55), (25, 15), (35, 90), (45, 40), (55, 65),
            (65, 25), (75, 75), (85, 20), (95, 55), (50, 10),
            (10, 90), (30, 50), (60, 30), (80, 90), (100, 50)
        ]
    else:
        # Random instance (different each run)
        cities = [(random.randint(0, 100), random.randint(0, 100)) for _ in range(25)]

    env = TSPEnvironment(cities)

    # Run student solver
    tour = student_solver(env)
    distance = env.evaluate(tour)

    print("Tour:", tour)
    print("Distance:", distance)

    # Plot solution
    env.plot(tour)
