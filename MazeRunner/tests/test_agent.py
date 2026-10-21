"""Correctness suite for Maze Runner agents.

    python3 tests/test_agent.py                      # the submission (maze.py)
    python3 tests/test_agent.py dial_first bitpar    # candidates in approaches/
    python3 tests/test_agent.py maze.py --isolated   # student_agent compiled alone
    python3 tests/test_agent.py maze.py --robust     # also fallback / no-method tests
    python3 tests/test_agent.py mo_bidir --robust --methods-only
    python3 tests/test_agent.py X --quick            # smaller sample, ~seconds

Every check compares the returned path's cost with an independent Dijkstra and
validates it with the official validate_path / path_cost from maze_original.py.
"""

import argparse
import itertools
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mapgen  # noqa: E402
from common import (Maze, check, example_cases, load_agent, load_isolated,  # noqa: E402
                    oracle_cost, resolve)


class Failure(Exception):
    pass


def run_case(agent, grid, costs, start, goal, label, optimal="compute"):
    if optimal == "compute":
        optimal = oracle_cost(grid, costs, start, goal)
    maze = Maze(grid, costs)
    grid_copy = [row[:] for row in maze.grid]
    costs_copy = [row[:] for row in maze.costs]
    try:
        path = agent(maze, start, goal)
    except Exception as e:  # noqa: BLE001
        raise Failure("%s: raised %s: %s" % (label, type(e).__name__, e))
    if maze.grid != grid_copy or maze.costs != costs_copy:
        raise Failure("%s: the agent modified the maze" % label)
    if isinstance(path, list):
        for p in path:
            if not (type(p) is tuple and len(p) == 2 and type(p[0]) is int and type(p[1]) is int):
                raise Failure("%s: bad element %r" % (label, p))
    solved, q, msg = check(maze, start, goal, path, optimal)
    if not solved or (q is not None and q != 1.0):
        raise Failure("%s: %s | start=%s goal=%s size=%dx%d path=%s" % (
            label, msg, start, goal, len(grid), len(grid[0]),
            path if not isinstance(path, list) or len(path) < 30 else str(path[:30]) + "..."))
    return optimal


def t_examples(agent, args):
    n = 0
    for name, maze, start, goal, optimal in example_cases():
        run_case(agent, maze.grid, maze.costs, start, goal, "example '%s'" % name, optimal)
        n += 1
    return n


def t_exhaustive(agent, args):
    shapes = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (1, 4), (4, 1)]
    if not args.quick:
        shapes += [(2, 3), (3, 2), (1, 5), (5, 1)]
    states = (None, 1, 3, 5)   # None = wall
    n = 0
    for R, C in shapes:
        cells = [(r, c) for r in range(R) for c in range(C)]
        for combo in itertools.product(states, repeat=R * C):
            grid = [[1 if combo[r * C + c] is None else 0 for c in range(C)] for r in range(R)]
            costs = [[combo[r * C + c] or 0 for c in range(C)] for r in range(R)]
            free = [p for p in cells if grid[p[0]][p[1]] == 0]
            for s in free:
                for g in free:
                    run_case(agent, grid, costs, s, g, "exhaustive %dx%d %s" % (R, C, combo))
                    n += 1
    return n


def t_random(agent, args):
    rng = random.Random(args.seed)
    count = 300 if args.quick else args.n
    for i in range(count):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=60)
        run_case(agent, grid, costs, s, g, "random #%d (seed %d)" % (i, args.seed))
    return count


def t_suites(agent, args):
    n = 0
    suites = [mapgen.likely_suite(1), mapgen.family_suite(2, per=2 if args.quick else 6)]
    for suite in suites:
        for name, grid, costs, s, g in suite:
            run_case(agent, grid, costs, s, g, "suite %s" % name)
            n += 1
    return n


def t_edges(agent, args):
    cases = []
    # start == goal on every kind of cell and position
    cases.append(([[0]], [[1]], (0, 0), (0, 0)))
    cases.append(([[0, 0], [0, 0]], [[5, 5], [5, 5]], (1, 1), (1, 1)))
    # adjacent in each direction
    for s, g in (((1, 1), (0, 1)), ((1, 1), (2, 1)), ((1, 1), (1, 0)), ((1, 1), (1, 2))):
        cases.append(([[0] * 3 for _ in range(3)], [[3] * 3 for _ in range(3)], s, g))
    # corners of a rectangle, both orders
    grid = [[0] * 7 for _ in range(4)]
    costs = [[(r * 7 + c) % 3 * 2 + 1 for c in range(7)] for r in range(4)]
    for s, g in (((0, 0), (3, 6)), ((3, 6), (0, 0)), ((0, 6), (3, 0)), ((3, 0), (0, 6))):
        cases.append((grid, costs, s, g))
    # isolated start, isolated goal, everything else walls
    cases.append(([[0, 1, 0]], [[1, 0, 1]], (0, 0), (0, 2)))
    cases.append(([[0, 1], [1, 0]], [[1, 0], [0, 1]], (0, 0), (1, 1)))
    # cheaper detour much longer than the direct route
    grid = [[0] * 9 for _ in range(5)]
    costs = [[1] * 9 for _ in range(5)]
    for c in range(1, 8):
        costs[2][c] = 5
    cases.append((grid, costs, (2, 0), (2, 8)))
    # long strips
    cases.append(([[0] * 200], [[(c % 3) * 2 + 1 for c in range(200)]], (0, 0), (0, 199)))
    cases.append(([[0] for _ in range(200)], [[(r % 3) * 2 + 1] for r in range(200)], (199, 0), (0, 0)))
    # goal is a dead end reached through its only neighbour; start in a pocket
    cases.append(([[0, 0, 0], [1, 1, 0], [0, 0, 0]], [[1, 1, 1], [0, 0, 5], [1, 1, 1]], (0, 0), (2, 0)))
    n = 0
    for grid, costs, s, g in cases:
        run_case(agent, grid, costs, s, g, "edge %s->%s in %dx%d" % (s, g, len(grid), len(grid[0])))
        n += 1
    # invalid inputs the agent should survive: wall start / goal -> []
    maze = Maze([[0, 1], [0, 0]], [[1, 0], [1, 1]])
    for s, g in (((0, 1), (1, 1)), ((1, 1), (0, 1))):
        try:
            out = agent(maze, s, g)
        except Exception as e:  # noqa: BLE001
            raise Failure("wall endpoint %s->%s raised %s" % (s, g, e))
        if out != []:
            raise Failure("wall endpoint %s->%s should give [], got %r" % (s, g, out))
        n += 1
    return n


def t_large(agent, args):
    rng = random.Random(args.seed + 7)
    specs = [("open", dict(p=0.2, ends="corners")), ("maze", dict(ends="corners")),
             ("open", dict(p=0.3)), ("braided", dict()), ("open", dict(p=0.2, unreach="goal_pocket"))]
    if args.quick:
        specs = specs[:2]
    n = 0
    for fam, kw in specs:
        _, grid, costs, s, g = mapgen.make_case(rng, fam, 200, 200, **kw)
        run_case(agent, grid, costs, s, g, "large 200x200 %s %s" % (fam, kw))
        n += 1
    return n


class NoAttrMaze:
    """Duck-typed maze exposing only the public methods (no grid/costs)."""

    def __init__(self, maze):
        self._m = maze
        self.rows, self.cols = maze.rows, maze.cols

    def is_free(self, pos):
        return self._m.is_free(pos)

    def neighbors(self, pos):
        return self._m.neighbors(pos)

    def move_cost(self, a, b):
        return self._m.move_cost(a, b)


def NoMethodMaze(grid, costs):
    """A real Maze whose neighbors()/move_cost() raise: the fast path must not need them.
    Overridden on the instance, so the class still has the supplied rules."""
    maze = Maze(grid, costs)

    def boom(*args):
        raise RuntimeError("neighbors()/move_cost() called")
    maze.neighbors = boom
    maze.move_cost = boom
    return maze


class OddCostMaze:
    """Duck-typed maze with the same API but cost values outside 1/3/5 (2, 4, 7, 9):
    every shortcut that relies on 1/3/5 must notice and fall back to an exact search."""

    def __init__(self, grid, costs):
        self.grid = [list(r) for r in grid]
        self.costs = [list(r) for r in costs]
        self.rows, self.cols = len(grid), len(grid[0])

    def is_free(self, pos):
        if not (isinstance(pos, tuple) and len(pos) == 2 and all(type(v) is int for v in pos)):
            return False
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] == 0

    def neighbors(self, pos):
        if not self.is_free(pos):
            return
        r, c = pos
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if self.is_free((r + dr, c + dc)):
                yield (r + dr, c + dc)

    def move_cost(self, a, b):
        if not self.is_free(a) or not self.is_free(b) or abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
            raise ValueError("illegal move")
        return self.costs[b[0]][b[1]]


def t_oddcosts(agent, args):
    rng = random.Random(args.seed + 13)
    n = 0
    for i in range(30 if args.quick else 150):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=25)
        remap = {1: 2, 3: 7, 5: 9}
        odd = [[0 if grid[r][c] else (remap[costs[r][c]] if rng.random() < 0.7 else 4)
                for c in range(len(grid[0]))] for r in range(len(grid))]
        maze = OddCostMaze(grid, odd)
        optimal = oracle_cost(grid, odd, s, g)
        try:
            path = agent(maze, s, g)
        except Exception as e:  # noqa: BLE001
            raise Failure("odd costs #%d: raised %s: %s" % (i, type(e).__name__, e))
        solved, q, msg = check(maze, s, g, path, optimal)
        if not solved or (q is not None and q != 1.0):
            raise Failure("odd costs #%d: %s" % (i, msg))
        n += 1
    return n


class ElevMaze(Maze):
    """The supplied Maze plus a height map with changed move costs (neighbors() untouched),
    the way the teacher might add 'elevation'. The agent must notice and stay exact."""

    def __init__(self, grid, costs, elev, mode):
        super().__init__(grid, costs)
        self.elevation = [list(r) for r in elev]
        self.mode = mode

    def _dh(self, a, b):
        return self.elevation[b[0]][b[1]] - self.elevation[a[0]][a[1]]

    def move_cost(self, origin, destination):
        base = super().move_cost(origin, destination)
        dh = self._dh(origin, destination)
        if self.mode == "climb":
            return base + max(0, dh)
        if self.mode == "abs":
            return base + 2 * abs(dh)
        if self.mode == "float":
            return base * (1 + 0.5 * max(0, dh))
        if self.mode == "downhill":
            return max(1, base + dh)
        if self.mode == "signed":
            return base + dh                # may be negative (no negative cycles)
        return base + max(0, dh)


class SteepMaze(ElevMaze):
    """Also changes the legal moves: climbing more than 1 is not allowed (asymmetric)."""

    def neighbors(self, pos):
        for v in super().neighbors(pos):
            if self._dh(pos, v) <= 1:
                yield v


def methods_dijkstra(maze, start, goal):
    """Independent exact search over neighbors()/move_cost(): optimal cost or None."""
    import heapq
    if start == goal:
        return 0
    dist = {start: 0}
    heap = [(0, 0, start)]
    tie = 1
    while heap:
        d, _, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == goal:
            return d
        for v in maze.neighbors(u):
            nd = d + maze.move_cost(u, v)
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, tie, v))
                tie += 1
    return None


def methods_bellman(maze, start, goal):
    """Exact cost with negative moves (no negative cycles): Bellman-Ford over the methods."""
    if start == goal:
        return 0
    dist = {start: 0}
    changed = True
    while changed:
        changed = False
        for u in list(dist):
            for v in maze.neighbors(u):
                nd = dist[u] + maze.move_cost(u, v)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    changed = True
    return dist.get(goal)


def t_elevation(agent, args):
    import math
    rng = random.Random(args.seed + 17)
    n = 0
    for i in range(48 if args.quick else 300):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=40)
        R, C = len(grid), len(grid[0])
        hills = [(rng.randrange(R), rng.randrange(C), rng.randint(1, 6)) for _ in range(rng.randint(1, 6))]
        elev = [[max([h - (abs(r - hr) + abs(c - hc)) // 3 for hr, hc, h in hills] + [0])
                 for c in range(C)] for r in range(R)]
        mode = ("climb", "abs", "float", "downhill", "signed", "steep")[i % 6]
        if mode == "signed":                # rugged terrain: drops of up to 4 -> negative moves
            elev = [[rng.randint(0, 4) for _ in range(C)] for _ in range(R)]
        maze = (SteepMaze if mode == "steep" else ElevMaze)(grid, costs, elev, mode)
        best = methods_bellman(maze, s, g) if mode == "signed" else methods_dijkstra(maze, s, g)
        label = "elevation #%d (%s, %dx%d)" % (i, mode, R, C)
        try:
            path = agent(maze, s, g)
        except Exception as e:  # noqa: BLE001
            raise Failure("%s: raised %s: %s" % (label, type(e).__name__, e))
        if best is None:
            if path != []:
                raise Failure("%s: unreachable under the new rules, got %r" % (label, path[:5]))
        else:
            if not isinstance(path, list) or not path or path[0] != s or path[-1] != g:
                raise Failure("%s: bad endpoints %r" % (label, path[:3] if isinstance(path, list) else path))
            for a, b in zip(path, path[1:]):
                if b not in list(maze.neighbors(a)):
                    raise Failure("%s: illegal move %s -> %s" % (label, a, b))
            got = sum(maze.move_cost(a, b) for a, b in zip(path, path[1:]))
            if not math.isclose(got, best, rel_tol=1e-9, abs_tol=1e-9):
                raise Failure("%s: cost %s, optimum %s" % (label, got, best))
        n += 1
    return n


def t_negative(agent, args):
    """Signed elevation on rugged terrain: some moves cost < 0 (no negative cycles)."""
    rng = random.Random(args.seed + 19)
    n = 0
    for i in range(60 if args.quick else 400):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=30)
        R, C = len(grid), len(grid[0])
        elev = [[rng.randint(0, 4) for _ in range(C)] for _ in range(R)]
        maze = ElevMaze(grid, costs, elev, "signed")
        best = methods_bellman(maze, s, g)
        label = "negative moves #%d (%dx%d)" % (i, R, C)
        try:
            path = agent(maze, s, g)
        except Exception as e:  # noqa: BLE001
            raise Failure("%s: raised %s: %s" % (label, type(e).__name__, e))
        if best is None:
            if path != []:
                raise Failure("%s: unreachable, got %r" % (label, path[:5]))
            n += 1
            continue
        if not path or path[0] != s or path[-1] != g or any(
                b not in list(maze.neighbors(a)) for a, b in zip(path, path[1:])):
            raise Failure("%s: invalid path" % label)
        got = sum(maze.move_cost(a, b) for a, b in zip(path, path[1:]))
        if got != best:
            raise Failure("%s: cost %s, optimum %s" % (label, got, best))
        n += 1
    return n


class WideCostMaze(Maze):
    """Same methods as the supplied Maze (the rules check passes) but the constructor allows
    other whole-number terrain costs: a way elevation could be baked into the terrain."""

    def __init__(self, grid, costs):
        self.rows, self.cols = len(grid), len(grid[0])
        self.grid = [list(r) for r in grid]
        self.costs = [list(r) for r in costs]


def t_widecosts(agent, args):
    rng = random.Random(args.seed + 23)
    n = 0
    for i in range(60 if args.quick else 300):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=50)
        top = rng.choice((2, 4, 9, 9, 20, 255))
        wide = [[0 if grid[r][c] else rng.randint(1, top) for c in range(len(grid[0]))]
                for r in range(len(grid))]
        maze = WideCostMaze(grid, wide)
        optimal = oracle_cost(grid, wide, s, g)
        try:
            path = agent(maze, s, g)
        except Exception as e:  # noqa: BLE001
            raise Failure("wide costs #%d: raised %s: %s" % (i, type(e).__name__, e))
        solved, q, msg = check(maze, s, g, path, optimal)
        if not solved or (q is not None and q != 1.0):
            raise Failure("wide costs #%d (1..%d): %s" % (i, top, msg))
        n += 1
    return n


def t_robust(agent, args):
    rng = random.Random(args.seed + 11)
    n = 0
    for i in range(40 if args.quick else 200):
        _, grid, costs, s, g = mapgen.random_case(rng, max_side=30)
        optimal = oracle_cost(grid, costs, s, g)
        base = Maze(grid, costs)
        wrappers = [(NoAttrMaze(base), "no grid/costs attributes")]
        if not args.methods_only:
            wrappers.append((NoMethodMaze(grid, costs), "methods raising"))
        for wrapped, label in wrappers:
            try:
                path = agent(wrapped, s, g)
            except Exception as e:  # noqa: BLE001
                raise Failure("robust #%d (%s): raised %s: %s" % (i, label, type(e).__name__, e))
            solved, q, msg = check(base, s, g, path, optimal)
            if not solved or (q is not None and q != 1.0):
                raise Failure("robust #%d (%s): %s" % (i, label, msg))
            n += 1
    return n


TESTS = [("examples", t_examples), ("edges", t_edges), ("exhaustive tiny grids", t_exhaustive),
         ("random differential", t_random), ("benchmark suites", t_suites), ("large 200x200", t_large)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="*", default=["maze.py"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--isolated", action="store_true", help="compile student_agent alone")
    ap.add_argument("--robust", action="store_true", help="add fallback / no-method tests")
    ap.add_argument("--same-rules", action="store_true",
                    help="with --robust: skip the changed-rules tests (agent assumes the supplied rules)")
    ap.add_argument("--methods-only", action="store_true",
                    help="with --robust: the agent uses the methods by design (skip 'methods raising')")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("-n", type=int, default=3000, help="random differential cases")
    args = ap.parse_args()

    all_ok = True
    for spec in args.agents:
        agent = load_isolated(spec) if args.isolated else load_agent(spec)
        robust = [("robustness", t_robust), ("odd cost values", t_oddcosts),
                  ("changed rules (elevation)", t_elevation), ("negative move costs", t_negative),
                  ("other terrain costs", t_widecosts)]
        if args.same_rules:
            robust = [t for t in robust if t[0] not in ("changed rules (elevation)", "negative move costs")]
        tests = TESTS + (robust if args.robust else [])
        print("== %s%s (Python %s)" % (os.path.relpath(resolve(spec)),
                                      " [isolated]" if args.isolated else "", sys.version.split()[0]))
        for name, fn in tests:
            t0 = time.perf_counter()
            try:
                n = fn(agent, args)
                print("  PASS  %-24s %7d cases  %6.1fs" % (name, n, time.perf_counter() - t0))
            except Failure as e:
                all_ok = False
                print("  FAIL  %-24s %s" % (name, e))
        sys.stdout.flush()
    print("ALL PASSED" if all_ok else "SOME TESTS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
