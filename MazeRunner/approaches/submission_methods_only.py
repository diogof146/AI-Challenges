"""Methods-only agent (mo_bidir2) with the documentation the submitted function carries."""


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
