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
    same_moves = rules = True
    try:
        if not rules:
            raise LookupError
        grid = maze.grid
        costs = maze.costs
        R = len(grid)
        C = len(grid[0])
        sr, sc = start
        gr, gc = goal
        if len(costs) != R or len(costs[0]) != C:
            raise ValueError
        if (
            not (0 <= sr < R and 0 <= sc < C and 0 <= gr < R and 0 <= gc < C)
            or grid[sr][sc]
            or grid[gr][gc]
        ):
            return []
        if start == goal:
            return [start]
        if not (
            (sr and not grid[sr - 1][sc])
            or (sr + 1 < R and not grid[sr + 1][sc])
            or (sc and not grid[sr][sc - 1])
            or (sc + 1 < C and not grid[sr][sc + 1])
        ) or not (
            (gr and not grid[gr - 1][gc])
            or (gr + 1 < R and not grid[gr + 1][gc])
            or (gc and not grid[gr][gc - 1])
            or (gc + 1 < C and not grid[gr][gc + 1])
        ):
            return []
        W = C + 1
        manh = abs(sr - gr) + abs(sc - gc)
        ps = W + 1 + sr * W + sc
        pg = W + 1 + gr * W + gc
        mazeish = False
        if manh > 10 and R >= 6:
            a = R // 3
            first = sum(grid[a]) + sum(grid[a - 1])
            if first >= 0.92 * C:  # only then look at the second pair
                b = R - 1 - a
                mazeish = first + sum(grid[b]) + sum(grid[b + 1]) >= 1.84 * C
        if manh <= 10 or mazeish:
            walls = 1.0 if mazeish else 0.0
            seen = [1] * (W + 1)
            cost = [0] * (W + 1)
            for row in grid:
                seen += row
                seen.append(1)
            for row in costs:
                cost += row
                cost.append(0)
            seen += [1] * W
            cost += [0] * W
            bidir = False
            pocket = (
                not mazeish and R * C > 900
            )  # on small maps a full search is cheaper
        else:
            pad = bytes(W)
            flat = b"\0".join([pad, *map(bytes, costs), pad])
            L = len(flat)
            walls = (flat.count(0) - (L - R * C)) / (R * C)
            # A wall line between start and goal makes the goal unreachable. A run of
            # W + 1 zero bytes (a full wall row, or one stepped at the row break) cannot
            # be crossed: a move shifts the index by 1 or W.
            lo = ps if ps < pg else pg
            if flat.find(bytes(W + 1), lo + 1, ps + pg - lo) >= 0:
                return []
            lo = sc if sc < gc else gc
            hi = sc + gc - lo
            if hi - lo > 1:  # full wall column: a wall in both end rows
                a = ps - sc
                b = pg - gc
                both = (
                    int.from_bytes(flat[a : a + C], "big")
                    | int.from_bytes(flat[b : b + C], "big")
                ).to_bytes(C, "big")
                k = both.find(0, lo + 1, hi)
                if k >= 0:
                    zr = bytes(R)
                    e = W + 1 + R * W
                    while k >= 0:
                        if flat[W + 1 + k : e : W] == zr:
                            return []
                        k = both.find(0, k + 1, hi)
        wbit = 0.24
        if (
            0.24 <= walls < 0.28 and manh > 10
        ):  # the only band where the version matters
            try:  # older Pythons run interpreted loops relatively
                import sys  # slower: the bit-parallel search pays off on

                if sys.version_info < (3, 11):  # denser maps there
                    wbit = 0.28
            except Exception:
                pass
        if manh > 10 and walls < wbit and R * C <= 12000 and manh * manh <= 9 * R * C:
            # ---------------- bit-parallel time-expanded Dijkstra ----------------
            if ps + ps < L:
                text = flat[::-1]
                bs, bg = ps, pg
                rev = True
            else:
                text = flat
                bs, bg = L - 1 - ps, L - 1 - pg
                rev = False
            mt = bytes.maketrans
            M1 = int(text.translate(mt(b"\0\1\3\5", b"0100")), 2)
            M3 = int(text.translate(mt(b"\0\1\3\5", b"0010")), 2)
            M5 = int(text.translate(mt(b"\0\1\3\5", b"0001")), 2)
            F = M1 | M3 | M5
            V = 1 << bg  # goal pocket check: 3 flood steps
            for _ in range(3):
                V2 = (V | (V << 1) | (V >> 1) | (V << W) | (V >> W)) & F
                if V2 == V:
                    if not (V >> bs) & 1:
                        return []
                    break
                V = V2
            S = 1 << bs
            U = F ^ S
            GN = (1 << (bg + 1)) | (1 << (bg - 1)) | (1 << (bg + W)) | (1 << (bg - W))
            layers = [S]
            k = manh - 1
            if M3 or M5:
                x3a = x3b = x5a = x5b = x5c = x5d = 0
                for _ in range(k):
                    if S:
                        N = (S << 1) | (S >> 1) | (S << W) | (S >> W)
                        S = ((N & M1) | x3b | x5d) & U
                        x3b = x3a
                        x3a = N & M3
                        x5d = x5c
                        x5c = x5b
                        x5b = x5a
                        x5a = N & M5
                    else:
                        if not (x3a or x3b or x5a or x5b or x5c or x5d):
                            return []
                        S = (x3b | x5d) & U
                        x3b = x3a
                        x3a = 0
                        x5d = x5c
                        x5c = x5b
                        x5b = x5a
                        x5a = 0
                    U ^= S
                    layers.append(S)
                while True:
                    if S:
                        if S & GN:
                            break
                        N = (S << 1) | (S >> 1) | (S << W) | (S >> W)
                        S = ((N & M1) | x3b | x5d) & U
                        x3b = x3a
                        x3a = N & M3
                        x5d = x5c
                        x5c = x5b
                        x5b = x5a
                        x5a = N & M5
                    else:
                        if not (x3a or x3b or x5a or x5b or x5c or x5d):
                            return []
                        S = (x3b | x5d) & U
                        x3b = x3a
                        x3a = 0
                        x5d = x5c
                        x5c = x5b
                        x5b = x5a
                        x5a = 0
                    U ^= S
                    layers.append(S)
            else:
                for _ in range(k):
                    S = ((S << 1) | (S >> 1) | (S << W) | (S >> W)) & U
                    if not S:
                        return []
                    U ^= S
                    layers.append(S)
                while not S & GN:
                    S = ((S << 1) | (S >> 1) | (S << W) | (S >> W)) & U
                    if not S:
                        return []
                    U ^= S
                    layers.append(S)
            d = len(layers) - 1 + flat[pg]
            WM = (1 << (2 * W + 1)) - 1
            b = bg
            bits = [bg]
            if rev:
                while b != bs:
                    d -= flat[b]
                    w = (layers[d] >> (b - W)) & WM
                    if w & 1:
                        b -= W
                    elif (w >> (W - 1)) & 1:
                        b -= 1
                    elif (w >> (W + 1)) & 1:
                        b += 1
                    else:
                        b += W
                    bits.append(b)
                off = W + 1
                Wq = W  # alias: before Python 3.12 a comprehension makes
                path = [
                    divmod(b - off, Wq) for b in reversed(bits)
                ]  # the names it reads
                # closure cells; the hot loops keep a plain local W
            else:
                top = L - 1
                while b != bs:
                    d -= flat[top - b]
                    w = (layers[d] >> (b - W)) & WM
                    if w & 1:
                        b -= W
                    elif (w >> (W - 1)) & 1:
                        b -= 1
                    elif (w >> (W + 1)) & 1:
                        b += 1
                    else:
                        b += W
                    bits.append(b)
                top -= W + 1
                Wq = W
                tq = top
                path = [divmod(tq - b, Wq) for b in reversed(bits)]
            path[0] = start
            return path

        if manh > 10 and not mazeish:
            if walls < wbit:  # big or strip-like open maps
                bidir = True
            elif walls < 0.44:
                runs = (flat.count(b"\0\0\0\0") - 2 * ((W + 1) // 4)) / (R * C)
                p2 = walls * walls
                bidir = runs * (1 + walls + p2 + p2 * walls) <= 2.5 * p2 * p2
            else:
                bidir = False
            pocket = False
            # lists for the Dial searches, same layout as the bytes: wall/padding = 1
            cost = list(flat)
            seen = list(flat.translate(b"\1" + bytes(255)))
        s = ps
        g = pg

        if bidir:
            # ---------------- bidirectional Dial ----------------
            sF = seen
            sB = seen[:]
            cg = cost[g]
            sF[s] = 2
            sB[g] = cg + 2
            BF = [[s], [], [], [], [], []]
            BB = [[], [], [], [], [], []]
            BB[cg % 6].append(g)
            BFq = BF
            BBq = BB
            appF = [
                (
                    None,
                    BFq[(i + 1) % 6].append,
                    None,
                    BFq[(i + 3) % 6].append,
                    None,
                    BFq[(i + 5) % 6].append,
                )
                for i in range(6)
            ]
            appB = [
                (
                    None,
                    BBq[(i + 1) % 6].append,
                    None,
                    BBq[(i + 3) % 6].append,
                    None,
                    BBq[(i + 5) % 6].append,
                )
                for i in range(6)
            ]
            mu2 = 1 << 60
            meet = -1
            lf = 0
            lb = cg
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
            while v != s:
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
            while v != g:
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
            off = W + 1
            Wq = W
            path = [divmod(v - off, Wq) for v in cells]
            path[0] = start
            return path

        # ---------------- Dial, first discovery final ----------------
        if pocket:  # goal pocket check (short trips only)
            reg = [g]
            mark = {g}
            for u in reg:
                for v in (u + 1, u - 1, u + W, u - W):
                    if not seen[v] and v not in mark:
                        mark.add(v)
                        reg.append(v)
                if len(reg) > 16:
                    break
            else:
                if s not in mark:
                    return []
        seen[s] = s
        cost[g] = 0
        B = [[s], [], [], [], [], []]
        found = {}.pop
        ring = [
            (
                B[i],
                (
                    found,
                    B[(i + 1) % 6].append,
                    None,
                    B[(i + 3) % 6].append,
                    None,
                    B[(i + 5) % 6].append,
                ),
            )
            for i in range(6)
        ]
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
        except KeyError:
            if seen[g] <= W:  # the signal came from a cost-0 cell, not the goal
                raise ValueError
        cells = []
        v = g
        while v != s:
            cells.append(v)
            v = seen[v]
        off = W + 1
        Wq = W
        path = [divmod(v - off, Wq) for v in reversed(cells)]
        path.insert(0, start)
        return path
    except Exception:
        pass

    # ---------------- supplied rules, but other whole-number terrain costs ----------------
    # Entering a cell still costs the same from every side, so the first discovery is still
    # final: Dial's algorithm with a ring of (largest cost + 1) buckets.
    if rules:
        try:
            grid = maze.grid
            costs = maze.costs
            R = len(grid)
            C = len(grid[0])
            sr, sc = start
            gr, gc = goal
            if (
                not (0 <= sr < R and 0 <= sc < C and 0 <= gr < R and 0 <= gc < C)
                or grid[sr][sc]
                or grid[gr][gc]
            ):
                return []
            if start == goal:
                return [start]
            flat = b"\0".join(map(bytes, costs))  # whole numbers 0..255, or it raises
            walls = b"\1".join(map(bytes, grid))  # (separators count as walls in both)
            if flat.translate(b"\1" + bytes(255)) != walls:
                raise ValueError  # cost 0 exactly on the walls, cell by cell
            W = C + 1
            pad = bytes(W + 1)
            flat = pad + flat + pad
            cost = list(flat)
            seen = list(flat.translate(b"\1" + bytes(255)))
            K = max(cost) + 1
            s = W + 1 + sr * W + sc
            g = W + 1 + gr * W + gc
            seen[s] = s
            if K > 48:  # many possible costs: a heap instead of
                from heapq import heappush, heappop  # a ring of K buckets

                SH = len(cost).bit_length()
                MASK = (1 << SH) - 1
                heap = [s]
                while heap and not seen[g]:
                    x = heappop(heap)
                    d = x >> SH
                    u = x & MASK
                    for v in (u + 1, u - 1, u + W, u - W):
                        if not seen[v]:
                            seen[v] = u
                            heappush(heap, (d + cost[v]) << SH | v)
                if not seen[g]:
                    return []
                cells = []
                v = g
                while v != s:
                    cells.append(v)
                    v = seen[v]
                off = W + 1
                Wq = W
                path = [divmod(v - off, Wq) for v in reversed(cells)]
                path.insert(0, start)
                return path
            cost[g] = 0
            B = [[] for _ in range(K)]
            B[0].append(s)
            found = {}.pop
            ring = []
            for i in range(K):
                app = [found]
                for c in range(1, K):
                    app.append(B[(i + c) % K].append)
                ring.append((B[i], app))
            try:
                while any(B):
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
                return []
            except KeyError:
                if seen[g] <= W:
                    raise ValueError
            cells = []
            v = g
            while v != s:
                cells.append(v)
                v = seen[v]
            off = W + 1
            Wq = W
            path = [divmod(v - off, Wq) for v in reversed(cells)]
            path.insert(0, start)
            return path
        except Exception:
            pass

    # ---------------- fallback: read the maze only through its methods ----------------
    # Bidirectional Dial on dicts (neighbors() once per expanded cell, move_cost() once
    # per discovered cell). It relies on costs 1, 3, 5; anything else -> plain Dijkstra.
    if not maze.is_free(start) or not maze.is_free(goal):
        return []
    if start == goal:
        return [start]
    nb = maze.neighbors
    mc = maze.move_cost
    try:
        if not rules:
            raise ValueError
        gn = next(iter(nb(goal)), None)
        if gn is None:
            return []
        cg = mc(gn, goal)
        if cg != 1 and cg != 3 and cg != 5:
            raise ValueError
        dF = {start: 0}
        dB = {goal: cg}
        pF = {start: None}
        pB = {goal: None}
        known = {}
        BF = [[start], [], [], [], [], []]
        BB = [[], [], [], [], [], []]
        BB[cg % 6].append(goal)
        mu = 1 << 60
        meet = None
        lf = 0
        lb = cg
        ef = eb = 0
        wf = wb = 0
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
                                known[v] = c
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
                                c = known.get(v)
                                if c is None:
                                    c = mc(u, v)
                                    if c != 1 and c != 3 and c != 5:
                                        raise ValueError
                                    known[v] = c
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
    except ValueError:
        pass
    # ---------------- changed rules (e.g. elevation) or unusual costs ----------------
    # Exact, with no assumption on the costs (direction-dependent, fractional...): only
    # move_cost() gives them. If neighbors()/is_free() are the supplied ones, the legal moves
    # are the free 4-neighbours of maze.grid, read directly and symmetric: a search from both
    # ends (bidirectional Dijkstra, stop when top_f + top_b >= mu). Otherwise one-sided via
    # neighbors(). A negative move cost switches to a label-correcting search (SPFA).
    import heapq

    pop = heapq.heappop
    push = heapq.heappush
    INF = float("inf")
    grid = None
    R = C = 0
    if same_moves:
        try:
            grid = maze.grid
            R = len(grid)
            C = len(grid[0])
        except Exception:
            grid = None

    def moves(
        p, grid=grid, R=R, C=C, nb=nb
    ):  # defaults, not a closure: a closure would turn
        # grid / R / C into cell variables and slow down every use of them above (+0.4%)
        if grid is None:
            return list(nb(p))
        r, c = p
        out = []
        if r and not grid[r - 1][c]:
            out.append((r - 1, c))
        if r + 1 < R and not grid[r + 1][c]:
            out.append((r + 1, c))
        if c and not grid[r][c - 1]:
            out.append((r, c - 1))
        if c + 1 < C and not grid[r][c + 1]:
            out.append((r, c + 1))
        return out

    try:
        if grid is not None:  # bidirectional, symmetric moves
            dF = {start: 0}
            dB = {goal: 0}
            pF = {start: None}
            pB = {goal: None}
            doneF = set()
            doneB = set()
            hF = [(0, 0, start)]
            hB = [(0, 0, goal)]
            tie = 1
            mu = INF
            meet = None
            while hF and hB:
                if hF[0][0] + hB[0][0] >= mu:
                    break
                if hF[0][0] <= hB[0][0]:
                    d, _, u = pop(hF)
                    if u in doneF:
                        continue
                    doneF.add(u)
                    for v in moves(u):
                        if v in doneF:
                            continue
                        w = mc(u, v)
                        if w < 0:
                            raise ArithmeticError
                        nd = d + w
                        if nd < dF.get(v, INF):
                            dF[v] = nd
                            pF[v] = u
                            push(hF, (nd, tie, v))
                            tie += 1
                        if v in dB and nd + dB[v] < mu:
                            mu = nd + dB[v]
                            meet = v
                else:
                    d, _, x = pop(hB)
                    if x in doneB:
                        continue
                    doneB.add(x)
                    for y in moves(x):
                        if y in doneB:
                            continue
                        w = mc(y, x)
                        if w < 0:
                            raise ArithmeticError
                        nd = d + w
                        if nd < dB.get(y, INF):
                            dB[y] = nd
                            pB[y] = x
                            push(hB, (nd, tie, y))
                            tie += 1
                        if y in dF and dF[y] + nd < mu:
                            mu = dF[y] + nd
                            meet = y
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
        dist = {start: 0}  # one-sided, moves from neighbors()
        parent = {start: None}
        done = set()
        heap = [(0, 0, start)]
        tie = 1
        while heap:
            d, _, u = pop(heap)
            if u in done:
                continue
            if u == goal:
                path = []
                while u is not None:
                    path.append(u)
                    u = parent[u]
                path.reverse()
                return path
            done.add(u)
            for v in nb(u):  # (only reached when the moves changed)
                if v in done:
                    continue
                w = mc(u, v)
                if w < 0:
                    raise ArithmeticError
                nd = d + w
                if nd < dist.get(v, INF):
                    dist[v] = nd
                    parent[v] = u
                    push(heap, (nd, tie, v))
                    tie += 1
        return []
    except ArithmeticError:
        pass
    from collections import deque  # negative moves: label-correcting search

    dist = {start: 0}
    parent = {start: None}
    queue = deque([start])
    queued = {start}
    budget = 1 << 22  # guards against negative cycles
    while queue and budget > 0:
        u = queue.popleft()
        queued.discard(u)
        du = dist[u]
        for v in moves(u):
            budget -= 1
            nd = du + mc(u, v)
            if nd < dist.get(v, INF):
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
        p = parent[path[-1]]
        if p is None or p in seen:  # broken chain (negative cycle): give up
            return []
        seen.add(p)
        path.append(p)
    path.reverse()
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
