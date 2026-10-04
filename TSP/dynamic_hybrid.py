import math
import time
import random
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


def student_solver(env):
    n = env.n
    dist = env.dist_matrix
    best_tour = None
    best_dist = float('inf')

    start_time = time.time()
    TIME_LIMIT = 55.0  # 55-second safety switch for unknown large datasets

    # ==========================================
    # STRATEGY 1: SMALL DATASET (Heavy 3-Opt)
    # Used for <= 50 cities. Prioritizes absolute perfection.
    # ==========================================
    if n <= 50:
        for start_node in range(n):
            # Farthest Insertion Build
            unvisited = set(range(n))
            unvisited.remove(start_node)
            farthest = max(unvisited, key=lambda x: dist[start_node][x])
            unvisited.remove(farthest)
            tour = [start_node, farthest]

            while unvisited:
                farthest_node = max(unvisited, key=lambda u: min(dist[u][v] for v in tour))
                best_inc = float('inf')
                insert_idx = None
                for i in range(len(tour)):
                    n1, n2 = tour[i], tour[(i + 1) % len(tour)]
                    inc = dist[n1][farthest_node] + dist[farthest_node][n2] - dist[n1][n2]
                    if inc < best_inc:
                        best_inc = inc
                        insert_idx = i + 1
                tour.insert(insert_idx, farthest_node)
                unvisited.remove(farthest_node)

            # 3-Opt + Double Bridge (10 Kicks per node)
            for attempt in range(10):
                improved = True
                while improved:
                    improved = False
                    for i in range(1, n - 2):
                        for j in range(i + 1, n - 1):
                            for k in range(j + 1, n):
                                n1, n2 = tour[i - 1], tour[i]
                                n3, n4 = tour[j - 1], tour[j]
                                n5, n6 = tour[k - 1], tour[k % n]

                                d0 = dist[n1][n2] + dist[n3][n4] + dist[n5][n6]
                                d1 = dist[n1][n3] + dist[n2][n4] + dist[n5][n6]
                                d2 = dist[n1][n2] + dist[n3][n5] + dist[n4][n6]
                                d3 = dist[n1][n3] + dist[n2][n5] + dist[n4][n6]
                                d4 = dist[n1][n4] + dist[n5][n2] + dist[n3][n6]
                                d5 = dist[n1][n4] + dist[n5][n3] + dist[n2][n6]
                                d6 = dist[n1][n5] + dist[n4][n2] + dist[n3][n6]
                                d7 = dist[n1][n5] + dist[n4][n3] + dist[n2][n6]

                                if d0 - min(d1, d2, d3, d4, d5, d6, d7) > 1e-6:
                                    if d1 < d2 and d1 < d3 and d1 < d4 and d1 < d5 and d1 < d6 and d1 < d7: tour[i:j] = tour[i:j][::-1]
                                    elif d2 < d3 and d2 < d4 and d2 < d5 and d2 < d6 and d2 < d7: tour[j:k] = tour[j:k][::-1]
                                    elif d3 < d4 and d3 < d5 and d3 < d6 and d3 < d7: tour[i:k] = tour[i:j][::-1] + tour[j:k][::-1]
                                    elif d4 < d5 and d4 < d6 and d4 < d7: tour[i:k] = tour[j:k] + tour[i:j]
                                    elif d5 < d6 and d5 < d7: tour[i:k] = tour[j:k] + tour[i:j][::-1]
                                    elif d6 < d7: tour[i:k] = tour[j:k][::-1] + tour[i:j]
                                    else: tour[i:k] = tour[j:k][::-1] + tour[i:j][::-1]
                                    improved = True

                                if improved: break
                            if improved: break
                        if improved: break

                current_dist = env.evaluate(tour)
                if current_dist < best_dist:
                    best_dist = current_dist
                    best_tour = list(tour)

                if attempt < 9:
                    p1, p2, p3 = sorted(random.sample(range(1, n), 3))
                    tour = best_tour[:p1] + best_tour[p3:] + best_tour[p2:p3] + best_tour[p1:p2]

    # ==========================================
    # STRATEGY 2: MASSIVE DATASET (Fast 2-Opt ILS)
    # Used for > 50 cities. Prioritizes execution speed and timeout survival.
    # ==========================================
    else:
        for start_node in range(n):
            if time.time() - start_time > TIME_LIMIT: return best_tour

            unvisited = set(range(n))
            unvisited.remove(start_node)
            farthest = max(unvisited, key=lambda x: dist[start_node][x])
            unvisited.remove(farthest)
            tour = [start_node, farthest]

            while unvisited:
                if time.time() - start_time > TIME_LIMIT: return best_tour
                farthest_node = max(unvisited, key=lambda u: min(dist[u][v] for v in tour))
                best_inc = float('inf')
                insert_idx = None
                for i in range(len(tour)):
                    n1, n2 = tour[i], tour[(i + 1) % len(tour)]
                    inc = dist[n1][farthest_node] + dist[farthest_node][n2] - dist[n1][n2]
                    if inc < best_inc:
                        best_inc = inc
                        insert_idx = i + 1
                tour.insert(insert_idx, farthest_node)
                unvisited.remove(farthest_node)

            search_active = True
            while search_active:
                if time.time() - start_time > TIME_LIMIT: return best_tour

                improved = True
                while improved:
                    if time.time() - start_time > TIME_LIMIT: return best_tour
                    improved = False
                    for i in range(1, n - 1):
                        for j in range(i + 1, n):
                            n1, n2 = tour[i - 1], tour[i]
                            n3, n4 = tour[j - 1], tour[j % n]
                            if dist[n1][n2] + dist[n3][n4] - (dist[n1][n3] + dist[n2][n4]) > 1e-6:
                                tour[i:j] = tour[i:j][::-1]
                                improved = True

                current_dist = env.evaluate(tour)
                if current_dist < best_dist:
                    best_dist = current_dist
                    best_tour = list(tour)
                    p1, p2, p3 = sorted(random.sample(range(1, n), 3))
                    tour = best_tour[:p1] + best_tour[p3:] + best_tour[p2:p3] + best_tour[p1:p2]
                else:
                    search_active = False

    return best_tour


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

