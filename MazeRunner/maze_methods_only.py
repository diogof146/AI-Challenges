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

    How it works (exact, so the path is always minimum-cost). Only maze.neighbors()
    and maze.move_cost() are used to read the maze:
    * Entering a cell costs the same from every side, so in Dijkstra's algorithm a
      cell's cost is final the first time it is reached: neighbors() is called once
      per expanded cell and move_cost() once per discovered cell. With costs 1, 3, 5 a
      ring of 6 buckets replaces the priority queue (Dial's algorithm).
    * Two searches, from the start and from the goal, meet in the middle; the one with
      less work so far goes next. The backward key counts the cell's own cost, so its
      first discovery is final too. All costs are odd and the grid is bipartite, which
      allows an early (still exact) stopping rule.
    * Every cost read is checked; if a value is not 1, 3 or 5, a plain Dijkstra with a
      heap takes over (the bucket ring and the early stop rely on those values). The
      same happens if the Maze class's move_cost / neighbors / is_free were changed
      (for example elevation added): that Dijkstra assumes nothing about the costs, and
      a negative move cost switches to a label-correcting search, which stays exact.
    """
    if not maze.is_free(start) or not maze.is_free(goal):
        return []
    if start == goal:
        return [start]
    nb = maze.neighbors
    mc = maze.move_cost
    try:                                        # same rules as the supplied Maze class?
        cls = type(maze)
        rules = (cls.move_cost.__code__.co_names == ("is_free", "ValueError", "abs", "costs")
                 and cls.neighbors.__code__.co_names == ("is_free",)
                 and cls.is_free.__code__.co_names == ("_is_position", "rows", "cols", "grid"))
    except Exception:
        rules = False
    gn = next(iter(nb(goal)), None) if rules else None
    if gn is None and rules:
        return []
    cg = mc(gn, goal) if rules else None
    if cg != 1 and cg != 3 and cg != 5:
        cg = None
    dF = {start: 0}
    dB = {goal: cg}
    pF = {start: None}
    pB = {goal: None}
    cost = {}
    BF = [[start], [], [], [], [], []]
    BB = [[], [], [], [], [], []]
    if cg is not None:
        BB[cg % 6].append(goal)
    mu = 1 << 60
    meet = None
    lf = 0
    lb = cg or 0
    ef = eb = 0
    wf = wb = 0
    try:
        if cg is None:
            raise ValueError
        while mu > lf + lb + 1:
            if wf <= wb:
                b = BF[lf % 6]
                if b:
                    ef = 0
                    wf += len(b)
                    for u in b:
                        for v in nb(u):
                            if v not in dF:
                                c = mc(u, v)
                                if c != 1 and c != 3 and c != 5:
                                    raise ValueError
                                cost[v] = c
                                dF[v] = lf + c
                                pF[v] = u
                                BF[(lf + c) % 6].append(v)
                                if v in dB:
                                    x = lf + dB[v]
                                    if x < mu:
                                        mu = x
                                        meet = v
                    b.clear()
                else:
                    ef += 1
                    if ef == 5:
                        break
                lf += 1
            else:
                b = BB[lb % 6]
                if b:
                    eb = 0
                    wb += len(b)
                    for u in b:
                        for v in nb(u):
                            if v not in dB:
                                c = cost.get(v)
                                if c is None:
                                    c = mc(u, v)
                                    if c != 1 and c != 3 and c != 5:
                                        raise ValueError
                                    cost[v] = c
                                dB[v] = lb + c
                                pB[v] = u
                                BB[(lb + c) % 6].append(v)
                                if v in dF:
                                    x = dF[v] + lb
                                    if x < mu:
                                        mu = x
                                        meet = v
                    b.clear()
                else:
                    eb += 1
                    if eb == 5:
                        break
                lb += 1
    except Exception:
        meet = None
        mu = -1
    if mu == -1:
        import heapq                   # unexpected cost values / changed rules: Dijkstra
        dist = {start: 0}
        parent = {start: None}
        heap = [(0, 0, start)]
        tie = 1
        negative = False
        while heap:
            d, _, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if u == goal:
                path = []
                while u is not None:
                    path.append(u)
                    u = parent[u]
                path.reverse()
                return path
            for v in nb(u):
                w = mc(u, v)
                if w < 0:
                    negative = True
                    break
                nd = d + w
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, tie, v))
                    tie += 1
            if negative:
                break
        if not negative:
            return []
        from collections import deque  # negative moves: label-correcting search (exact)
        dist = {start: 0}
        parent = {start: None}
        queue = deque([start])
        queued = {start}
        budget = 1 << 22               # guards against negative cycles
        while queue and budget > 0:
            u = queue.popleft()
            queued.discard(u)
            du = dist[u]
            for v in nb(u):
                budget -= 1
                nd = du + mc(u, v)
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    if v not in queued:
                        queued.add(v)
                        queue.append(v)
        if goal not in dist:
            return []
        path = [goal]
        seen = {goal}
        while path[-1] != start:
            q = parent[path[-1]]
            if q is None or q in seen:
                return []
            seen.add(q)
            path.append(q)
        path.reverse()
        return path
    if meet is None:
        return []
    path = []
    v = meet
    while v is not None:
        path.append(v)
        v = pF[v]
    path.reverse()
    v = pB[meet]
    while v is not None:
        path.append(v)
        v = pB[v]
    return path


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
