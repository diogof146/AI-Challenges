import math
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
    best_tour = None
    best_dist = float("inf")

    for start_node in range(env.n):
        # Nearest Neighbor
        unvisited = set(range(env.n))
        unvisited.remove(start_node)
        tour = [start_node]
        curr = start_node

        while unvisited:
            next_node = min(unvisited, key=lambda x: env.dist_matrix[curr][x])
            unvisited.remove(next_node)
            tour.append(next_node)
            curr = next_node

        # 3-Opt Local Search
        improved = True
        while improved:
            improved = False

            # 3 nested loops to cut 3 edges
            for i in range(1, env.n - 2):
                for j in range(i + 1, env.n - 1):
                    for k in range(j + 1, env.n):
                        # Define the 6 nodes bordering the 3 severed edges
                        n1, n2 = tour[i - 1], tour[i]
                        n3, n4 = tour[j - 1], tour[j]
                        n5, n6 = tour[k - 1], tour[k % env.n]

                        # Current distance of the 3 target edges
                        d0 = (
                            env.dist_matrix[n1][n2]
                            + env.dist_matrix[n3][n4]
                            + env.dist_matrix[n5][n6]
                        )

                        # Distances for the 7 possible valid reconnections
                        d1 = (
                            env.dist_matrix[n1][n3]
                            + env.dist_matrix[n2][n4]
                            + env.dist_matrix[n5][n6]
                        )
                        d2 = (
                            env.dist_matrix[n1][n2]
                            + env.dist_matrix[n3][n5]
                            + env.dist_matrix[n4][n6]
                        )
                        d3 = (
                            env.dist_matrix[n1][n3]
                            + env.dist_matrix[n2][n5]
                            + env.dist_matrix[n4][n6]
                        )
                        d4 = (
                            env.dist_matrix[n1][n4]
                            + env.dist_matrix[n5][n2]
                            + env.dist_matrix[n3][n6]
                        )
                        d5 = (
                            env.dist_matrix[n1][n4]
                            + env.dist_matrix[n5][n3]
                            + env.dist_matrix[n2][n6]
                        )
                        d6 = (
                            env.dist_matrix[n1][n5]
                            + env.dist_matrix[n4][n2]
                            + env.dist_matrix[n3][n6]
                        )
                        d7 = (
                            env.dist_matrix[n1][n5]
                            + env.dist_matrix[n4][n3]
                            + env.dist_matrix[n2][n6]
                        )

                        # Execute the first reconnection that yields a distance reduction
                        if d1 < d0:
                            tour[i:j] = tour[i:j][::-1]
                            improved = True
                        elif d2 < d0:
                            tour[j:k] = tour[j:k][::-1]
                            improved = True
                        elif d3 < d0:
                            tour[i:k] = tour[i:j][::-1] + tour[j:k][::-1]
                            improved = True
                        elif d4 < d0:
                            tour[i:k] = tour[j:k] + tour[i:j]
                            improved = True
                        elif d5 < d0:
                            tour[i:k] = tour[j:k] + tour[i:j][::-1]
                            improved = True
                        elif d6 < d0:
                            tour[i:k] = tour[j:k][::-1] + tour[i:j]
                            improved = True
                        elif d7 < d0:
                            tour[i:k] = tour[j:k][::-1] + tour[i:j][::-1]
                            improved = True

                        # Break cascade to restart the search on the updated array
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break

        current_dist = env.evaluate(tour)
        if current_dist < best_dist:
            best_dist = current_dist
            best_tour = tour

    return best_tour


# ==============================================================
# Do not Touch;
# ==============================================================

if __name__ == "__main__":
    MODE = "fixed"

    if MODE == "fixed":
        # Static cities so that you can compare with other groups
        cities = [
            (36, 12),
            (18, 93),
            (45, 67),
            (71, 23),
            (89, 54),
            (12, 40),
            (55, 88),
            (94, 15),
            (22, 75),
            (63, 31),
            (81, 79),
            (8, 52),
            (47, 9),
            (76, 62),
            (33, 85),
            (98, 41),
            (15, 27),
            (59, 14),
            (84, 96),
            (29, 48),
            (68, 83),
            (5, 66),
            (42, 34),
            (74, 7),
            (91, 69),
            (25, 18),
            (53, 45),
            (87, 28),
            (10, 81),
            (65, 57),
            (39, 95),
            (96, 73),
            (19, 6),
            (51, 77),
            (82, 36),
            (6, 21),
            (48, 59),
            (77, 91),
            (31, 38),
            (92, 4),
            (14, 60),
            (60, 99),
            (85, 46),
            (27, 87),
            (67, 19),
            (4, 43),
            (44, 82),
            (72, 49),
            (37, 71),
            (97, 25),
            (21, 53),
            (56, 26),
            (88, 86),
            (11, 35),
            (64, 74),
            (35, 3),
            (95, 58),
            (17, 72),
            (54, 37),
            (79, 11),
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

