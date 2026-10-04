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
        # cities = [
        #     (10, 10), (20, 30), (40, 20), (50, 50), (30, 70),
        #     (60, 80), (90, 40), (70, 10), (80, 60), (20, 80),
        #     (15, 55), (25, 15), (35, 90), (45, 40), (55, 65),
        #     (65, 25), (75, 75), (85, 20), (95, 55), (50, 10),
        #     (10, 90), (30, 50), (60, 30), (80, 90), (100, 50),
        # ]

        datasets = {
            "20 Cities": [
                (12, 88),
                (45, 21),
                (76, 90),
                (3, 34),
                (55, 66),
                (89, 12),
                (32, 54),
                (67, 78),
                (91, 43),
                (14, 15),
                (50, 80),
                (23, 67),
                (77, 23),
                (8, 95),
                (41, 11),
                (60, 49),
                (84, 37),
                (29, 72),
                (96, 5),
                (18, 59),
            ],
            "40 Cities": [
                (2, 45),
                (88, 12),
                (34, 76),
                (65, 29),
                (19, 93),
                (52, 14),
                (77, 58),
                (11, 84),
                (43, 37),
                (95, 62),
                (27, 8),
                (60, 91),
                (83, 44),
                (7, 70),
                (39, 21),
                (71, 85),
                (49, 53),
                (16, 6),
                (90, 79),
                (31, 33),
                (80, 17),
                (5, 99),
                (57, 25),
                (22, 68),
                (68, 41),
                (93, 10),
                (36, 87),
                (14, 50),
                (47, 96),
                (74, 30),
                (9, 73),
                (62, 55),
                (86, 2),
                (28, 89),
                (54, 18),
                (1, 64),
                (41, 75),
                (78, 38),
                (25, 94),
                (98, 22),
            ],
            "60 Cities": [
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
            ],
            "80 Cities": [
                (12, 85),
                (44, 21),
                (76, 94),
                (3, 40),
                (58, 67),
                (89, 15),
                (31, 55),
                (69, 78),
                (92, 43),
                (15, 12),
                (52, 81),
                (25, 68),
                (79, 26),
                (9, 96),
                (42, 10),
                (61, 50),
                (86, 36),
                (28, 71),
                (97, 6),
                (17, 57),
                (5, 49),
                (82, 19),
                (36, 75),
                (67, 28),
                (21, 91),
                (50, 13),
                (75, 59),
                (10, 87),
                (40, 34),
                (94, 63),
                (26, 7),
                (63, 90),
                (85, 41),
                (6, 72),
                (38, 22),
                (73, 86),
                (48, 52),
                (18, 5),
                (90, 77),
                (33, 31),
                (81, 16),
                (4, 98),
                (56, 24),
                (23, 69),
                (65, 42),
                (95, 11),
                (35, 88),
                (13, 51),
                (46, 95),
                (72, 32),
                (8, 74),
                (64, 56),
                (88, 3),
                (27, 89),
                (55, 17),
                (2, 65),
                (41, 76),
                (77, 39),
                (24, 93),
                (99, 20),
                (19, 37),
                (59, 83),
                (91, 54),
                (11, 29),
                (45, 61),
                (74, 9),
                (30, 48),
                (62, 92),
                (83, 73),
                (7, 14),
                (51, 35),
                (29, 82),
                (93, 27),
                (39, 66),
                (70, 84),
                (16, 45),
                (49, 18),
                (84, 53),
                (32, 99),
                (68, 5),
            ],
            "100 Cities": [
                (42, 11),
                (78, 64),
                (15, 89),
                (55, 23),
                (91, 47),
                (24, 76),
                (63, 8),
                (37, 52),
                (88, 31),
                (6, 95),
                (49, 71),
                (12, 38),
                (73, 82),
                (28, 17),
                (96, 59),
                (58, 44),
                (84, 13),
                (31, 92),
                (69, 27),
                (2, 68),
                (46, 53),
                (81, 9),
                (19, 85),
                (51, 36),
                (93, 75),
                (22, 14),
                (65, 98),
                (34, 41),
                (86, 62),
                (9, 29),
                (53, 87),
                (17, 51),
                (76, 25),
                (39, 79),
                (98, 4),
                (61, 66),
                (26, 33),
                (89, 93),
                (5, 57),
                (44, 21),
                (71, 74),
                (13, 8),
                (83, 49),
                (32, 96),
                (94, 28),
                (56, 16),
                (21, 61),
                (67, 84),
                (10, 42),
                (48, 91),
                (85, 37),
                (27, 72),
                (62, 19),
                (38, 56),
                (92, 88),
                (14, 24),
                (54, 78),
                (79, 5),
                (3, 65),
                (47, 34),
                (74, 97),
                (18, 46),
                (87, 22),
                (29, 81),
                (97, 54),
                (59, 12),
                (25, 69),
                (68, 39),
                (7, 83),
                (43, 26),
                (82, 73),
                (33, 15),
                (72, 94),
                (16, 58),
                (95, 35),
                (52, 86),
                (23, 7),
                (66, 48),
                (35, 99),
                (90, 67),
                (11, 28),
                (57, 77),
                (80, 14),
                (4, 59),
                (45, 92),
                (75, 43),
                (20, 89),
                (70, 21),
                (30, 62),
                (99, 18),
                (60, 55),
                (36, 10),
                (87, 80),
                (8, 45),
                (50, 70),
                (77, 32),
                (1, 82),
                (64, 20),
                (41, 98),
                (93, 3),
            ],
        }

    else:
        # Dynamic datasets for random mode
        datasets = {
            "Random 20": [
                (random.randint(0, 100), random.randint(0, 100)) for _ in range(20)
            ],
            "Random 40": [
                (random.randint(0, 100), random.randint(0, 100)) for _ in range(40)
            ],
            "Random 60": [
                (random.randint(0, 100), random.randint(0, 100)) for _ in range(60)
            ],
            "Random 80": [
                (random.randint(0, 100), random.randint(0, 100)) for _ in range(80)
            ],
            "Random 100": [
                (random.randint(0, 100), random.randint(0, 100)) for _ in range(100)
            ],
        }

    # Execute and plot each dataset sequentially
    for label, cities in datasets.items():
        print(f"\n{'=' * 40}")
        print(f"Executing Dataset: {label}")
        print(f"{'=' * 40}")

        env = TSPEnvironment(cities)

        # Run student solver
        tour = student_solver(env)
        distance = env.evaluate(tour)

        print("Tour:", tour)
        print(f"Distance: {distance:.2f}")

        # The script pauses while the plot is open.
        print(f"--> CLOSE the plot window to calculate the next dataset.")
        env.plot(tour)
