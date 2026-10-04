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
    n = env.n
    dist = env.dist_matrix

    best_tour = None
    best_dist = float("inf")

    # PHASE 1: Multi-Start Wrapper
    for start_node in range(n):
        # PHASE 2: Cheapest Insertion Initialization
        unvisited = set(range(n))
        unvisited.remove(start_node)

        # Create an initial 2-node closed loop
        first_neighbor = min(unvisited, key=lambda x: dist[start_node][x])
        unvisited.remove(first_neighbor)
        tour = [start_node, first_neighbor]

        while unvisited:
            best_increase = float("inf")
            best_node = None
            insert_index = None

            # Evaluate every unvisited node against every existing edge
            for u in unvisited:
                for i in range(len(tour)):
                    n1 = tour[i]
                    n2 = tour[(i + 1) % len(tour)]

                    increase = dist[n1][u] + dist[u][n2] - dist[n1][n2]

                    if increase < best_increase:
                        best_increase = increase
                        best_node = u
                        insert_index = i + 1

            # Execute the cheapest global insertion
            tour.insert(insert_index, best_node)
            unvisited.remove(best_node)

        # PHASE 3: 2-Opt Local Search
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    n1, n2 = tour[i - 1], tour[i]
                    n3, n4 = tour[j - 1], tour[j % n]

                    d_old = dist[n1][n2] + dist[n3][n4]
                    d_new = dist[n1][n3] + dist[n2][n4]

                    if d_old - d_new > 1e-6:
                        tour[i:j] = reversed(tour[i:j])
                        improved = True
                        break
                if improved:
                    break

        # PHASE 4: Evaluate and track global minimum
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
            # Cities 60-99
            (2, 14),
            (24, 63),
            (41, 21),
            (69, 68),
            (90, 33),
            (13, 98),
            (57, 5),
            (78, 43),
            (30, 79),
            (99, 88),
            (7, 32),
            (46, 51),
            (83, 17),
            (20, 44),
            (62, 92),
            (93, 64),
            (34, 56),
            (73, 35),
            (16, 84),
            (50, 18),
            (86, 72),
            (28, 10),
            (58, 63),
            (9, 90),
            (70, 52),
            (40, 76),
            (80, 2),
            (23, 36),
            (66, 11),
            (100, 50),
            (32, 69),
            (52, 97),
            (75, 84),
            (3, 74),
            (43, 42),
            (61, 16),
            (26, 58),
            (49, 73),
            (1, 49),
            (90, 91),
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
