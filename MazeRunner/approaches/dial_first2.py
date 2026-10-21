"""B4 - dial_first with cheaper per-level bookkeeping.

* The ring is walked as a fixed list of (bucket, append-table) pairs: no index math,
  no lookups per level.
* No per-level goal check: in our private cost list the goal costs 0, and entry 0 of
  every append table is [].pop, which raises IndexError when the goal is discovered
  (its parent is stored first). One exception per call, caught outside the loops.
"""


def student_agent(maze, start, goal):
    grid, costs = maze.grid, maze.costs
    R, C = len(grid), len(grid[0])
    sr, sc = start
    gr, gc = goal
    if not (0 <= sr < R and 0 <= sc < C and 0 <= gr < R and 0 <= gc < C) \
            or grid[sr][sc] or grid[gr][gc]:
        return []
    if start == goal:
        return [start]
    W = C + 1
    seen = [1] * W
    cost = [0] * W
    for row in grid:
        seen += row
        seen.append(1)
    for row in costs:
        cost += row
        cost.append(0)
    seen += [1] * W
    s = (sr + 1) * W + sc
    g = (gr + 1) * W + gc
    seen[s] = s
    cost[g] = 0
    B = [[s], [], [], [], [], []]
    found = [].pop
    ring = [(B[i], (found, B[(i + 1) % 6].append, None, B[(i + 3) % 6].append,
                    None, B[(i + 5) % 6].append)) for i in range(6)]
    empty = 0
    try:
        while True:
            for b, app in ring:
                if b:
                    for u in b:
                        v = u + 1
                        if not seen[v]:
                            seen[v] = u
                            app[cost[v]](v)
                        v = u - 1
                        if not seen[v]:
                            seen[v] = u
                            app[cost[v]](v)
                        v = u + W
                        if not seen[v]:
                            seen[v] = u
                            app[cost[v]](v)
                        v = u - W
                        if not seen[v]:
                            seen[v] = u
                            app[cost[v]](v)
                    b.clear()
                    empty = 0
                else:
                    empty += 1
                    if empty == 5:
                        return []
    except IndexError:
        pass
    path = []
    v = g
    while v != s:
        r, c = divmod(v, W)
        path.append((r - 1, c))
        v = seen[v]
    path.append(start)
    path.reverse()
    return path
