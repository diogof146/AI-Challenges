"""Week 6 - Maze Runner: find a valid path with minimum total terrain cost.
Rules
-----
* The complete, static maze is known to the agent.
* grid[row][col]: 0 = free cell, 1 = wall.
* costs[row][col]: 1, 3 or 5 for free cells; 0 for walls.
* Moves are up, down, left or right: no diagonals, jumps or waiting.
* A move costs the terrain cost of the DESTINATION cell. Initial cost is zero.
* Return a list of (row, col) tuples, including both start and goal.
* Return [] if no path exists; return [start] if start == goal.
* Implement only student_agent; do not change the maze or the other functions.
* Use the Python standard library only and implement the search yourself.
Run locally: python maze.py
The five small examples are public checks, not the official tournament maps.
The local runner reports elapsed time but does not enforce a timeout.
"""
from time import perf_counter
def _is_position(pos):
    return (
        isinstance(pos, tuple)
        and len(pos) == 2
        and all(type(value) is int for value in pos)
    )
class Maze:
    """A rectangular maze with a separate terrain-cost matrix.
    Public data: grid, costs, rows, cols.
    Public methods: is_free(pos), neighbors(pos), move_cost(origin, destination).
    If costs is omitted, every free cell has cost 1 (walls have cost 0).
    Treat all maze data as read-only.
    """
    def __init__(self, grid, costs=None):
        if not grid or not grid[0]:
            raise ValueError("The grid must be non-empty.")
        self.rows = len(grid)
        self.cols = len(grid[0])
        if any(len(row) != self.cols for row in grid):
            raise ValueError("The grid must be rectangular.")
        if any(type(cell) is not int or cell not in (0, 1)
               for row in grid for cell in row):
            raise ValueError("Grid values must be 0 (free) or 1 (wall).")
        self.grid = [list(row) for row in grid]
        if costs is None:
            costs = [[1 if cell == 0 else 0 for cell in row] for row in grid]
        if len(costs) != self.rows or any(len(row) != self.cols for row in costs):
            raise ValueError("The costs matrix must have the same shape as the grid.")
        for r in range(self.rows):
            for c in range(self.cols):
                allowed = (1, 3, 5) if self.grid[r][c] == 0 else (0,)
                if type(costs[r][c]) is not int or costs[r][c] not in allowed:
                    raise ValueError("Costs must be 1, 3 or 5 on free cells, 0 on walls.")
        self.costs = [list(row) for row in costs]
    def is_free(self, pos):
        """Return whether a (row, col) tuple is inside the maze and not a wall."""
        if not _is_position(pos):
            return False
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] == 0
    def neighbors(self, pos):
        """Yield the free cells one horizontal or vertical move from pos."""
        if not self.is_free(pos):
            return
        r, c = pos
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = (r + dr, c + dc)
            if self.is_free(neighbor):
                yield neighbor
    def move_cost(self, origin, destination):
        """Return the cost of entering destination; reject an illegal move."""
        if not self.is_free(origin) or not self.is_free(destination):
            raise ValueError("Both cells must be free and inside the maze.")
        if abs(origin[0] - destination[0]) + abs(origin[1] - destination[1]) != 1:
            raise ValueError("Moves must be one cell horizontally or vertically.")
        r, c = destination
        return self.costs[r][c]
# ============================================================
# STUDENT AGENT TO IMPLEMENT - EDIT ONLY THIS FUNCTION
# ============================================================
def student_agent(maze, start, goal):
    """Find a minimum-cost path from start to goal.
    Arguments:
        maze: Maze object; the complete grid and costs are available.
        start, goal: valid free positions, expressed as (row, col) tuples.
    Return:
        [(r0, c0), (r1, c1), ..., goal], starting at start.
        [] if there is no path; [start] if start == goal.

    Approach (the path is always exactly optimal; choices only affect speed):
    * maze.costs (public, read-only) is copied once into a flat list with a
      border of zeros: cell (r, c) -> (r + 1) * W + c with W = cols + 1. Cost 0
      means wall or outside, so the neighbours i +- 1, i +- W need no bounds
      checks.
    * A full row or column of walls strictly between start and goal proves
      the goal unreachable: [] is returned without searching.
    * About 8 sampled rows pick the search. With few walls and mostly
      cheapest-cost terrain, A* with h = cheapest cost * Manhattan distance
      (admissible and consistent: each move changes the distance by exactly 1
      and costs at least the cheapest cost) heads almost straight for the
      goal. Otherwise a bidirectional Dijkstra, searching from both ends,
      explores about half the area of a one-sided search.
    * On near-uniform terrain the A* branch first tries a "staircase" path
      that only moves toward the goal through cheapest-cost cells. Its cost,
      cheapest cost * Manhattan distance, is a lower bound for every path, so
      when such a path exists it is optimal and no search is needed.
    * Costs are only 1, 3 or 5, so both searches use bucket queues (Dial's
      algorithm): a small ring of plain lists indexed by cost, not a heap.
      The bidirectional search walks each bucket with a plain for-loop (a
      step adds 1, 3 or 5, so the bucket in use never grows) and only adds
      up a meeting cost once the other side has actually reached the cell.
    * The path is rebuilt from the distance labels alone: from a cell u, any
      neighbour v with dist[v] + cost(u) == dist[u] lies on a cheapest path.
    """
    if not maze.is_free(start) or not maze.is_free(goal):
        return []
    if start == goal:
        return [start]
    costs = maze.costs
    rows = maze.rows
    cols = maze.cols
    sr, sc = start
    gr, gc = goal

    # A full wall row/column strictly between start and goal separates them.
    lo, hi = (sr, gr) if sr < gr else (gr, sr)
    for k in range(lo + 1, hi):
        if not any(costs[k]):
            return []
    lo, hi = (sc, gc) if sc < gc else (gc, sc)
    if hi - lo > 1:
        first = costs[0]
        for k in range(lo + 1, hi):
            if not first[k]:
                for row in costs:
                    if row[k]:
                        break
                else:
                    return []

    W = cols + 1
    flat = [0] * W
    for row in costs:
        flat += row
        flat.append(0)
    flat += [0] * W
    n = len(flat)
    s = (sr + 1) * W + sc
    t = (gr + 1) * W + gc
    INF = 1 << 28

    # Sample ~8 rows (odd step, so alternating maze rows are both seen).
    # A* when walls <= 25% and >= 60% of free cells cost the minimum m.
    m = 1 if 1 in flat else (3 if 3 in flat else 5)
    sample = costs[::(rows // 8) | 1]
    walls = at_min = 0
    for row in sample:
        walls += row.count(0)
        at_min += row.count(m)
    seen = len(sample) * cols
    if 4 * walls <= seen and 5 * at_min >= 3 * (seen - walls):
        # ------------------------------------------------------------ A*
        # Staircase shortcut: on near-uniform terrain, look for a path that
        # only moves toward the goal through minimum-cost cells (DFS with
        # dead-end marks and a small step budget). Its cost m * Manhattan is
        # a lower bound on every path, so if it exists it is optimal.
        if 10 * at_min >= 9 * (seen - walls):
            rr = gr - sr
            cc = gc - sc
            vs = W if rr > 0 else -W
            hs = 1 if cc > 0 else -1
            if rr < 0:
                rr = -rr
            if cc < 0:
                cc = -cc
            budget = rr + cc + 64
            dead = bytearray(n)
            stack = [s]
            R = [rr]
            C = [cc]
            K = [0]
            while stack:
                r_ = R[-1]
                c_ = C[-1]
                if not r_ and not c_:
                    return [(u // W - 1, u % W) for u in stack]
                k = K[-1]
                if k == 2:
                    dead[stack.pop()] = 1
                    R.pop()
                    C.pop()
                    K.pop()
                    continue
                K[-1] = k + 1
                u = stack[-1]
                if (k == 0) == (r_ >= c_):
                    if not r_:
                        continue
                    v = u + vs
                    r_ -= 1
                else:
                    if not c_:
                        continue
                    v = u + hs
                    c_ -= 1
                if flat[v] != m or dead[v]:
                    continue
                budget -= 1
                if budget < 0:
                    break
                stack.append(v)
                R.append(r_)
                C.append(c_)
                K.append(0)

        # Goal-pocket probe: flood up to 64 cells from the goal. If the flood
        # runs dry without meeting the start, the goal is sealed off.
        mark = bytearray(n)
        mark[t] = 1
        stack = [t]
        count = 1
        while stack and count < 64:
            u = stack.pop()
            v = u + 1
            if flat[v] and not mark[v]:
                mark[v] = 1
                count += 1
                stack.append(v)
            v = u - 1
            if flat[v] and not mark[v]:
                mark[v] = 1
                count += 1
                stack.append(v)
            v = u + W
            if flat[v] and not mark[v]:
                mark[v] = 1
                count += 1
                stack.append(v)
            v = u - W
            if flat[v] and not mark[v]:
                mark[v] = 1
                count += 1
                stack.append(v)
        if not stack and not mark[s]:
            return []

        # h(v) = HR[v] + HC[v]: row and column parts built by list repetition.
        hrow = [m * (r - gr if r > gr else gr - r) for r in range(rows)]
        hcol = [m * (c - gc if c > gc else gc - c) for c in range(cols)]
        hcol.append(0)
        HC = hcol * (rows + 2)
        HR = [0] * W
        for hr in hrow:
            HR += [hr] * W
        HR += [0] * W

        # Buckets indexed by f = g + h; f grows by 0..10 per move, so 16 slots
        # never wrap onto a live level. LIFO pops favour the deepest cell.
        dist = [INF] * n
        closed = bytearray(n)
        dist[s] = 0
        B = [[] for _ in range(16)]
        f = HR[s] + HC[s]
        B[f & 15].append(s)
        found = False
        while True:
            b = B[f & 15]
            while b:
                u = b.pop()
                if closed[u]:
                    continue
                if u == t:
                    found = True
                    break
                closed[u] = 1
                g = dist[u]
                v = u + 1
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < dist[v]:
                        dist[v] = ng
                        B[(ng + HR[v] + HC[v]) & 15].append(v)
                v = u - 1
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < dist[v]:
                        dist[v] = ng
                        B[(ng + HR[v] + HC[v]) & 15].append(v)
                v = u + W
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < dist[v]:
                        dist[v] = ng
                        B[(ng + HR[v] + HC[v]) & 15].append(v)
                v = u - W
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < dist[v]:
                        dist[v] = ng
                        B[(ng + HR[v] + HC[v]) & 15].append(v)
            if found:
                break
            if not any(B):
                return []
            f += 1
        path = []
        u = t
        while u != s:
            path.append((u // W - 1, u % W))
            du = dist[u] - flat[u]
            if dist[u - 1] == du:
                u -= 1
            elif dist[u + 1] == du:
                u += 1
            elif dist[u - W] == du:
                u -= W
            else:
                u += W
        path.append(start)
        path.reverse()
        return path

    # ------------------------------------------------ bidirectional Dijkstra
    # df[v]: cheapest cost start -> v. db[u]: cheapest cost u -> goal, so
    # scanning v backwards relaxes each free neighbour u with db[v] + cost(v).
    # mu = best df + db over cells reached by both sides. Each round expands
    # one whole cost level of the side with the smaller current bucket and
    # stops once level_f + level_b >= mu (or a side runs dry). Costs <= 5, so
    # 8-slot bucket rings never wrap onto a live level.
    df = [INF] * n
    db = [INF] * n
    df[s] = 0
    db[t] = 0
    Bf = [[s], [], [], [], [], [], [], []]
    Bb = [[t], [], [], [], [], [], [], []]
    gf = gb = 0
    mu = INF
    meet = -1
    while True:
        bf = Bf[gf & 7]
        empty = 0
        while not bf and empty < 8:
            empty += 1
            gf += 1
            bf = Bf[gf & 7]
        bb = Bb[gb & 7]
        empty = 0
        while not bb and empty < 8:
            empty += 1
            gb += 1
            bb = Bb[gb & 7]
        if not bf or not bb or gf + gb >= mu:
            break
        if len(bf) <= len(bb):
            g = gf
            for u in bf:
                if df[u] != g:
                    continue
                v = u + 1
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < df[v]:
                        df[v] = ng
                        Bf[ng & 7].append(v)
                        if db[v] < INF:
                            x = ng + db[v]
                            if x < mu:
                                mu = x
                                meet = v
                v = u - 1
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < df[v]:
                        df[v] = ng
                        Bf[ng & 7].append(v)
                        if db[v] < INF:
                            x = ng + db[v]
                            if x < mu:
                                mu = x
                                meet = v
                v = u + W
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < df[v]:
                        df[v] = ng
                        Bf[ng & 7].append(v)
                        if db[v] < INF:
                            x = ng + db[v]
                            if x < mu:
                                mu = x
                                meet = v
                v = u - W
                cv = flat[v]
                if cv:
                    ng = g + cv
                    if ng < df[v]:
                        df[v] = ng
                        Bf[ng & 7].append(v)
                        if db[v] < INF:
                            x = ng + db[v]
                            if x < mu:
                                mu = x
                                meet = v
            bf.clear()
            gf += 1
        else:
            g = gb
            for v in bb:
                if db[v] != g:
                    continue
                nd = g + flat[v]
                u = v + 1
                if flat[u] and nd < db[u]:
                    db[u] = nd
                    Bb[nd & 7].append(u)
                    if df[u] < INF:
                        x = nd + df[u]
                        if x < mu:
                            mu = x
                            meet = u
                u = v - 1
                if flat[u] and nd < db[u]:
                    db[u] = nd
                    Bb[nd & 7].append(u)
                    if df[u] < INF:
                        x = nd + df[u]
                        if x < mu:
                            mu = x
                            meet = u
                u = v + W
                if flat[u] and nd < db[u]:
                    db[u] = nd
                    Bb[nd & 7].append(u)
                    if df[u] < INF:
                        x = nd + df[u]
                        if x < mu:
                            mu = x
                            meet = u
                u = v - W
                if flat[u] and nd < db[u]:
                    db[u] = nd
                    Bb[nd & 7].append(u)
                    if df[u] < INF:
                        x = nd + df[u]
                        if x < mu:
                            mu = x
                            meet = u
            bb.clear()
            gb += 1
    if mu >= INF:
        return []
    # Start side: walk back from the meeting cell using df.
    head = []
    u = meet
    while u != s:
        head.append(u)
        du = df[u] - flat[u]
        if df[u - 1] == du:
            u -= 1
        elif df[u + 1] == du:
            u += 1
        elif df[u - W] == du:
            u -= W
        else:
            u += W
    head.append(s)
    head.reverse()
    # Goal side: walk forward from the meeting cell using db.
    u = meet
    while u != t:
        x = db[u]
        w = u + 1
        if flat[w] + db[w] != x:
            w = u - 1
            if flat[w] + db[w] != x:
                w = u + W
                if flat[w] + db[w] != x:
                    w = u - W
        u = w
        head.append(u)
    return [(u // W - 1, u % W) for u in head]
# ============================================================
# LOCAL VALIDATION - DO NOT EDIT
# ============================================================
def validate_path(maze, start, goal, path):
    """Return (valid, reason) for a non-empty path.
    An empty list cannot by itself prove that a goal is unreachable.
    The example runner checks [] against its known unreachable example.
    """
    if not maze.is_free(start) or not maze.is_free(goal):
        return False, "Start and goal must be free cells inside the maze."
    if not isinstance(path, list):
        return False, "The path must be a list."
    if not path:
        return False, "No path returned."
    if any(not _is_position(pos) for pos in path):
        return False, "Each position must be a (row, col) tuple of integers."
    if path[0] != start or path[-1] != goal:
        return False, "The path must start at start and end at goal."
    if start == goal and path != [start]:
        return False, "When start equals goal, return [start]."
    for i, pos in enumerate(path):
        if not maze.is_free(pos):
            return False, "The path enters a wall or leaves the maze."
        if i > 0:
            previous = path[i - 1]
            if abs(pos[0] - previous[0]) + abs(pos[1] - previous[1]) != 1:
                return False, "Illegal move: diagonal, jump or repeated position."
    return True, "Valid path."
def path_cost(maze, path):
    """Sum destination-cell costs along a valid, non-empty path.
    The start contributes zero. Re-entering any cell, including the start,
    incurs that cell's cost. A one-position path has cost zero.
    """
    if not isinstance(path, list) or not path:
        raise ValueError("An empty or missing path has no route cost.")
    valid, reason = validate_path(maze, path[0], path[-1], path)
    if not valid:
        raise ValueError(reason)
    return sum(maze.move_cost(a, b) for a, b in zip(path, path[1:]))
def example_cases():
    """Return fresh public examples with known optimal costs.
    Optimal costs are provided for these small examples only.
    The agent must work on other layouts, costs and start/goal positions.
    """
    weighted_grid = [
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0],
    ]
    weighted_costs = [
        [1, 5, 5, 5, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1],
    ]
    detour_grid = [
        [0, 0, 0, 1, 0],
        [1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1],
        [0, 0, 0, 0, 0],
    ]
    return [
        ("A longer but cheaper route", Maze(weighted_grid, weighted_costs),
         (0, 0), (0, 4), 8),
        ("A detour requiring leftward moves", Maze(detour_grid),
         (0, 0), (4, 4), 12),
        ("Rectangular maze, start and goal away from opposite corners",
         Maze([[0, 0, 0, 0], [0, 0, 0, 0]],
              [[1, 3, 1, 1], [1, 1, 1, 5]]), (1, 2), (0, 1), 4),
        ("Unreachable goal", Maze([[0, 1, 0], [0, 1, 0], [0, 1, 0]]),
         (0, 0), (2, 2), None),
        ("Start equals goal", Maze([[0]], [[5]]), (0, 0), (0, 0), 0),
    ]
def run_examples():
    print("Week 6 - Maze Runner: public examples")
    print("The starter agent is deliberately incomplete; failures are expected.")
    correct = 0
    cases = example_cases()
    for name, maze, start, goal, optimal_cost in cases:
        print("\n" + name)
        print("Start:", start, "| Goal:", goal)
        t0 = perf_counter()
        try:
            path = student_agent(maze, start, goal)
        except Exception as error:
            print("FAIL - Agent raised", type(error).__name__ + ":", error)
            continue
        elapsed = perf_counter() - t0
        print("Path:", path)
        print("Agent time: {:.3f} ms".format(elapsed * 1000))
        if optimal_cost is None:
            if isinstance(path, list) and not path:
                print("PASS - Correctly returned [] for an unreachable goal.")
                correct += 1
            else:
                print("FAIL - This goal is unreachable; expected [].")
            continue
        valid, reason = validate_path(maze, start, goal, path)
        if not valid:
            print("FAIL -", reason)
            continue
        cost = path_cost(maze, path)
        print("Moves:", len(path) - 1)
        print("Total cost:", cost, "| Optimal cost:", optimal_cost)
        if cost == optimal_cost:
            print("PASS - Valid minimum-cost path.")
            correct += 1
        else:
            print("VALID BUT SUBOPTIMAL - Try to reduce the total cost.")
    print("\nMinimum-cost / correct no-path results: {}/{}".format(correct, len(cases)))
    print("Passing these examples does not guarantee success on the hidden maps.")
if __name__ == "__main__":
    run_examples()