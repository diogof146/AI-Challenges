import math
import random
import time
import matplotlib.pyplot as plt


# ==============================================================
# TSP ENVIRONMENT
# ==============================================================

class TSPEnvironment:

    def __init__(self, cities):
        self.cities = cities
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

                    dist[i][j] = math.hypot(
                        xi - xj,
                        yi - yj
                    )

        return dist

    def evaluate(self, tour):
        """
        Compute total distance of a tour.
        The tour returns to the starting city.
        """

        total = 0

        for i in range(len(tour)):
            j = (i + 1) % len(tour)

            total += self.dist_matrix[
                tour[i]
            ][
                tour[j]
            ]

        return total

    def plot(self, tour=None):

        xs, ys = zip(*self.cities)

        plt.scatter(xs, ys, c="blue")

        for i, (x, y) in enumerate(self.cities):
            plt.text(
                x + 1,
                y + 1,
                str(i),
                fontsize=9
            )

        if tour:

            for i in range(len(tour)):
                j = (i + 1) % len(tour)

                x1, y1 = self.cities[tour[i]]
                x2, y2 = self.cities[tour[j]]

                plt.plot(
                    [x1, x2],
                    [y1, y2],
                    "r-"
                )

        plt.show()


# ==============================================================
# COMMON SOLVER COMPONENTS
# ==============================================================

def create_random_tour(env):
    tour = list(range(env.n))

    random.shuffle(tour)

    return tour


def select_parent(env, population):
    """
    Tournament selection.
    Pick 5 individuals and return the best.
    """

    candidates = random.sample(
        population,
        5
    )

    candidates.sort(
        key=env.evaluate
    )

    return candidates[0]


def crossover(parent1, parent2):
    """
    Order Crossover (OX).
    """

    size = len(parent1)

    start, end = sorted(
        random.sample(
            range(size),
            2
        )
    )

    child = [None] * size

    # Copy a section from parent 1
    child[start:end + 1] = (
        parent1[start:end + 1]
    )

    # Begin reading parent 2 immediately
    # after the copied section
    parent2_index = (end + 1) % size
    child_index = (end + 1) % size

    while None in child:

        city = parent2[parent2_index]

        if city not in child:

            child[child_index] = city

            child_index = (
                child_index + 1
            ) % size

        parent2_index = (
            parent2_index + 1
        ) % size

    return child


def mutate(tour, mutation_rate=0.1):
    """
    Inversion mutation.
    """

    # Work with a copy
    tour = tour[:]

    if random.random() < mutation_rate:

        i, j = sorted(
            random.sample(
                range(len(tour)),
                2
            )
        )

        tour[i:j + 1] = reversed(
            tour[i:j + 1]
        )

    return tour


def two_opt(env, tour):
    """
    2-opt local search.
    """

    best = tour[:]

    best_distance = env.evaluate(best)

    improved = True

    while improved:

        improved = False

        for i in range(1, len(best) - 1):

            for j in range(
                i + 1,
                len(best)
            ):

                new_tour = best[:]

                new_tour[i:j + 1] = reversed(
                    new_tour[i:j + 1]
                )

                new_distance = env.evaluate(
                    new_tour
                )

                if new_distance < best_distance:

                    best = new_tour
                    best_distance = new_distance

                    improved = True

    return best


def double_bridge(tour):
    """
    Perturb a tour so ILS can escape
    from the current local optimum.
    """

    n = len(tour)

    a, b, c, d = sorted(
        random.sample(
            range(1, n),
            4
        )
    )

    part1 = tour[:a]
    part2 = tour[a:b]
    part3 = tour[b:c]
    part4 = tour[c:d]
    part5 = tour[d:]

    return (
        part1
        + part3
        + part2
        + part4
        + part5
    )


# ==============================================================
# SOLVER 1
# RAW 2-OPT
# ==============================================================

def solve_two_opt(env):

    tour = create_random_tour(env)

    tour = two_opt(
        env,
        tour
    )

    return tour


# ==============================================================
# SOLVER 2
# ITERATED LOCAL SEARCH + 2-OPT
# ==============================================================

def solve_ils(env, iterations=100):

    # Start from a random route
    best = create_random_tour(env)

    # Find the first local optimum
    best = two_opt(
        env,
        best
    )

    best_distance = env.evaluate(best)

    for _ in range(iterations):

        # Perturb current best route
        candidate = double_bridge(best)

        # Find another local optimum
        candidate = two_opt(
            env,
            candidate
        )

        candidate_distance = env.evaluate(
            candidate
        )

        # Only keep improvements
        if candidate_distance < best_distance:

            best = candidate

            best_distance = candidate_distance

    return best


# ==============================================================
# SOLVER 3
# GENETIC ALGORITHM
# ==============================================================

def solve_ga(
    env,
    population_size=100,
    generations=500
):

    # ----------------------------------
    # INITIAL POPULATION
    # ----------------------------------

    population = []

    for _ in range(population_size):

        population.append(
            create_random_tour(env)
        )

    population.sort(
        key=env.evaluate
    )

    best_distance = float("inf")

    stagnation = 0

    stagnation_limit = 50

    # ----------------------------------
    # GENERATIONS
    # ----------------------------------

    for generation in range(generations):

        population.sort(
            key=env.evaluate
        )

        current_distance = env.evaluate(
            population[0]
        )

        # ----------------------------------
        # STAGNATION TRACKING
        # ----------------------------------

        if current_distance < best_distance:

            best_distance = current_distance

            stagnation = 0

        else:

            stagnation += 1

        # ----------------------------------
        # CREATE NEXT GENERATION
        # ----------------------------------

        new_population = []

        # Elitism:
        # preserve the best 5 individuals
        new_population.extend(
            population[:5]
        )

        while (
            len(new_population)
            < population_size
        ):

            parent1 = select_parent(
                env,
                population
            )

            parent2 = select_parent(
                env,
                population
            )

            child = crossover(
                parent1,
                parent2
            )

            child = mutate(child)

            new_population.append(
                child
            )

        # ----------------------------------
        # STAGNATION RESPONSE
        # ----------------------------------

        if stagnation >= stagnation_limit:

            new_population.sort(
                key=env.evaluate
            )

            # Keep strongest 20%
            survivors = (
                new_population[:20]
            )

            # Introduce new random routes
            while (
                len(survivors)
                < population_size
            ):

                survivors.append(
                    create_random_tour(env)
                )

            new_population = survivors

            stagnation = 0

        population = new_population

    # ----------------------------------
    # RETURN BEST
    # ----------------------------------

    population.sort(
        key=env.evaluate
    )

    return population[0]


# ==============================================================
# SOLVER 4
# GENETIC ALGORITHM + 2-OPT
# ==============================================================

def solve_ga_two_opt(
    env,
    population_size=100,
    generations=500
):

    # ----------------------------------
    # INITIAL POPULATION
    # ----------------------------------

    population = []

    for _ in range(population_size):

        population.append(
            create_random_tour(env)
        )

    population.sort(
        key=env.evaluate
    )

    best_distance = float("inf")

    stagnation = 0

    stagnation_limit = 50

    # ----------------------------------
    # GENERATIONS
    # ----------------------------------

    for generation in range(generations):

        population.sort(
            key=env.evaluate
        )

        current_distance = env.evaluate(
            population[0]
        )

        # ----------------------------------
        # STAGNATION TRACKING
        # ----------------------------------

        if current_distance < best_distance:

            best_distance = current_distance

            stagnation = 0

        else:

            stagnation += 1

        # ----------------------------------
        # CREATE NEXT GENERATION
        # ----------------------------------

        new_population = []

        # Elitism
        new_population.extend(
            population[:5]
        )

        while (
            len(new_population)
            < population_size
        ):

            parent1 = select_parent(
                env,
                population
            )

            parent2 = select_parent(
                env,
                population
            )

            child = crossover(
                parent1,
                parent2
            )

            child = mutate(child)

            # Apply 2-opt to roughly
            # every tenth generated child
            if (
                len(new_population) % 10
                == 0
            ):

                child = two_opt(
                    env,
                    child
                )

            new_population.append(
                child
            )

        # ----------------------------------
        # STAGNATION RESPONSE
        # ----------------------------------

        if stagnation >= stagnation_limit:

            new_population.sort(
                key=env.evaluate
            )

            # Keep strongest 20%
            survivors = (
                new_population[:20]
            )

            # Introduce new random routes
            while (
                len(survivors)
                < population_size
            ):

                survivors.append(
                    create_random_tour(env)
                )

            new_population = survivors

            stagnation = 0

        population = new_population

    # ----------------------------------
    # FINAL OPTIMIZATION
    # ----------------------------------

    population.sort(
        key=env.evaluate
    )

    best_tour = population[0]

    # Apply one final 2-opt
    best_tour = two_opt(
        env,
        best_tour
    )

    return best_tour


# ==============================================================
# MAIN
# ==============================================================

if __name__ == "__main__":

    MODE = "fixed"

    if MODE == "fixed":
        cities = [
            (10, 10), (20, 30), (40, 20), (50, 50), (30, 70),
            (60, 80), (90, 40), (70, 10), (80, 60), (20, 80),
            (15, 55), (25, 15), (35, 90), (45, 40), (55, 65),
            (65, 25), (75, 75), (85, 20), (95, 55), (50, 10),
            (10, 90), (30, 50), (60, 30), (80, 90), (100, 50)
        ]

    else:

        # Random 100-city dataset

        cities = [
            (
                random.randint(0, 100),
                random.randint(0, 100)
            )
            for _ in range(100)
        ]

    env = TSPEnvironment(cities)

    print(
        f"\nDataset contains "
        f"{env.n} cities."
    )


    # ==========================================================
    # BENCHMARK
    # ==========================================================

    # Keep this small for now.
    # GA + 2-opt can be expensive with 100 cities.
    RUNS = 3

    solvers = {
        "2-opt": solve_two_opt,
        "ILS + 2-opt": solve_ils,
        "GA": solve_ga,
        "GA + 2-opt": solve_ga_two_opt
    }

    benchmark_results = {}


    # ==========================================================
    # RUN EVERY SOLVER
    # ==========================================================

    for solver_name, solver in solvers.items():

        print("\n====================================")
        print(f"Testing: {solver_name}")
        print("====================================")

        distances = []
        times = []

        # Track best tour for this solver
        best_tour_for_solver = None
        best_dist_for_solver = float('inf')

        for seed in range(RUNS):

            # Same seeds for every algorithm
            random.seed(seed)

            start_time = time.perf_counter()

            tour = solver(env)

            end_time = time.perf_counter()

            distance = env.evaluate(tour)

            elapsed = (
                end_time - start_time
            )

            distances.append(distance)
            times.append(elapsed)

            # Save if it's the best for this solver
            if distance < best_dist_for_solver:
                best_dist_for_solver = distance
                best_tour_for_solver = list(tour)

            print(
                f"Seed {seed:2d} | "
                f"Distance: {distance:.6f} | "
                f"Time: {elapsed:.4f}s"
            )

        # Save statistics for this algorithm

        benchmark_results[
            solver_name
        ] = {

            "best": min(distances),

            "average":
                sum(distances)
                / len(distances),

            "worst": max(distances),

            "average_time":
                sum(times)
                / len(times),

            "best_tour": best_tour_for_solver
        }


    # ==========================================================
    # FINAL COMPARISON
    # ==========================================================

    # Find the absolute best tour globally
    global_best_distance = float('inf')
    global_best_tour = None
    global_best_solver = ""

    for solver_name, result in benchmark_results.items():
        if result['best'] < global_best_distance:
            global_best_distance = result['best']
            global_best_tour = result['best_tour']
            global_best_solver = solver_name

    print("\n")
    print("=" * 85)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 85)

    print(
        f"{'Algorithm':<20}"
        f"{'Best':>15}"
        f"{'Average':>15}"
        f"{'Worst':>15}"
        f"{'Avg Time':>15}"
    )

    print("-" * 85)

    for (
        solver_name,
        result
    ) in benchmark_results.items():

        print(
            f"{solver_name:<20}"
            f"{result['best']:>15.3f}"
            f"{result['average']:>15.3f}"
            f"{result['worst']:>15.3f}"
            f"{result['average_time']:>14.3f}s"
        )

    print("\n" + "=" * 85)
    print(f"ABSOLUTE BEST PATH (Found by {global_best_solver})")
    print(f"Distance: {global_best_distance:}")
    print(f"Tour Array: {global_best_tour}")
    print("=" * 85)

    # Plot the final best path
    env.plot(global_best_tour)
