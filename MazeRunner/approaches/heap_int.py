"""A2 - Dijkstra, heapq with encoded ints (cost << SH | index): int comparisons only,
no tuple allocation. Classic relaxation with lazy deletion and a parent list."""


def student_agent(maze, start, goal):
    from heapq import heappush, heappop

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
    cost = [0] * W
    for row in costs:
        cost += row
        cost.append(0)
    cost += [0] * W
    N = len(cost)
    SH = N.bit_length()
    MASK = (1 << SH) - 1
    s = (sr + 1) * W + sc
    g = (gr + 1) * W + gc
    INF = 1 << 60
    dist = [INF] * N
    parent = [0] * N
    dist[s] = 0
    heap = [s]
    while heap:
        x = heappop(heap)
        d = x >> SH
        u = x & MASK
        if d > dist[u]:
            continue
        if u == g:
            break
        for v in (u + 1, u - 1, u + W, u - W):
            c = cost[v]
            if c:
                nd = d + c
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heappush(heap, nd << SH | v)
    else:
        return []
    path = []
    v = g
    while v != s:
        r, c = divmod(v, W)
        path.append((r - 1, c))
        v = parent[v]
    path.append(start)
    path.reverse()
    return path
