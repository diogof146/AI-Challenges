"""B6 - bidir2 alternating by work instead of radius: the side that has expanded
fewer cells goes next, so a side boxed into a corridor or corner can reach further
while the open side waits. The stopping rule holds for any alternation.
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
    sF = [1] * W
    cost = [0] * W
    for row in grid:
        sF += row
        sF.append(1)
    for row in costs:
        cost += row
        cost.append(0)
    sF += [1] * W
    sB = sF[:]
    s = (sr + 1) * W + sc
    g = (gr + 1) * W + gc
    cg = cost[g]
    sF[s] = 2
    sB[g] = cg + 2
    BF = [[s], [], [], [], [], []]
    BB = [[], [], [], [], [], []]
    BB[cg % 6].append(g)
    appF = [(None, BF[(i + 1) % 6].append, None, BF[(i + 3) % 6].append,
             None, BF[(i + 5) % 6].append) for i in range(6)]
    appB = [(None, BB[(i + 1) % 6].append, None, BB[(i + 3) % 6].append,
             None, BB[(i + 5) % 6].append) for i in range(6)]
    INF = 1 << 60
    mu2 = INF          # best meeting cost + 2
    meet = -1
    lf = 0             # next forward level
    lb = cg            # next backward level
    ef = eb = 0
    wf = wb = 0
    while mu2 > lf + lb + 3:
        if wf <= wb:
            b = BF[lf % 6]
            if b:
                ef = 0
                wf += len(b)
                app = appF[lf % 6]
                dd = lf + 2
                for u in b:
                    v = u + 1
                    if not sF[v]:
                        c = cost[v]
                        sF[v] = dd + c
                        app[c](v)
                        if sB[v]:
                            x = lf + sB[v]
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u - 1
                    if not sF[v]:
                        c = cost[v]
                        sF[v] = dd + c
                        app[c](v)
                        if sB[v]:
                            x = lf + sB[v]
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u + W
                    if not sF[v]:
                        c = cost[v]
                        sF[v] = dd + c
                        app[c](v)
                        if sB[v]:
                            x = lf + sB[v]
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u - W
                    if not sF[v]:
                        c = cost[v]
                        sF[v] = dd + c
                        app[c](v)
                        if sB[v]:
                            x = lf + sB[v]
                            if x < mu2:
                                mu2 = x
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
                app = appB[lb % 6]
                dd = lb + 2
                for u in b:
                    v = u + 1
                    if not sB[v]:
                        c = cost[v]
                        sB[v] = dd + c
                        app[c](v)
                        if sF[v]:
                            x = sF[v] + lb
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u - 1
                    if not sB[v]:
                        c = cost[v]
                        sB[v] = dd + c
                        app[c](v)
                        if sF[v]:
                            x = sF[v] + lb
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u + W
                    if not sB[v]:
                        c = cost[v]
                        sB[v] = dd + c
                        app[c](v)
                        if sF[v]:
                            x = sF[v] + lb
                            if x < mu2:
                                mu2 = x
                                meet = v
                    v = u - W
                    if not sB[v]:
                        c = cost[v]
                        sB[v] = dd + c
                        app[c](v)
                        if sF[v]:
                            x = sF[v] + lb
                            if x < mu2:
                                mu2 = x
                                meet = v
                b.clear()
            else:
                eb += 1
                if eb == 5:
                    break
            lb += 1
    if meet < 0:
        return []
    cells = []
    v = meet
    while v != s:                       # meeting cell -> start
        t = sF[v] - cost[v]
        if sF[v + 1] == t:
            v += 1
        elif sF[v - 1] == t:
            v -= 1
        elif sF[v + W] == t:
            v += W
        else:
            v -= W
        cells.append(v)
    cells.reverse()
    cells.append(meet)
    v = meet
    while v != g:                       # meeting cell -> goal
        t = sB[v] - cost[v]
        if sB[v + 1] == t:
            v += 1
        elif sB[v - 1] == t:
            v -= 1
        elif sB[v + W] == t:
            v += W
        else:
            v -= W
        cells.append(v)
    path = []
    for v in cells:
        r, c = divmod(v, W)
        path.append((r - 1, c))
    path[0] = start
    return path
