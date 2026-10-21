"""Seeded map generators for testing and benchmarking Maze Runner agents.

Every generator takes a random.Random and returns (grid, costs) or a full case
(family, grid, costs, start, goal). Nothing here is part of the submission.
"""

import random
from collections import deque

COST_DISTS = {
    "uniform": ((1, 3, 5), (1, 1, 1)),
    "cheap": ((1, 3, 5), (6, 3, 1)),
    "dear": ((1, 3, 5), (1, 3, 6)),
    "flat1": ((1,), (1,)),
    "flat3": ((3,), (1,)),
    "two": ((1, 5), (1, 1)),
}


# ------------------------------------------------------------------ costs
def random_costs(grid, rng, dist="uniform"):
    values, weights = COST_DISTS[dist]
    out = []
    for row in grid:
        draw = rng.choices(values, weights, k=len(row))
        out.append([0 if cell else c for cell, c in zip(row, draw)])
    return out


def terrain_costs(grid, rng, n_patches=None):
    """Voronoi patches of terrain: neighbouring cells tend to share a cost."""
    R, C = len(grid), len(grid[0])
    if n_patches is None:
        n_patches = max(3, R * C // 60)
    seeds = [(rng.randrange(R), rng.randrange(C), rng.choice((1, 3, 5)))
             for _ in range(n_patches)]
    out = []
    for r in range(R):
        row = []
        for c in range(C):
            if grid[r][c]:
                row.append(0)
                continue
            best = min(seeds, key=lambda s: abs(s[0] - r) + abs(s[1] - c))
            row.append(best[2])
        out.append(row)
    return out


# ------------------------------------------------------------------ layouts
def open_grid(R, C, rng, p_wall):
    return [[1 if rng.random() < p_wall else 0 for _ in range(C)] for _ in range(R)]


def perfect_maze(R, C, rng):
    """Recursive backtracker; maze cells on even coordinates, 1-cell corridors."""
    grid = [[1] * C for _ in range(R)]
    grid[0][0] = 0
    stack = [(0, 0)]
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc]:
                options.append((nr, nc))
        if options:
            nr, nc = rng.choice(options)
            grid[(r + nr) // 2][(c + nc) // 2] = 0
            grid[nr][nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()
    return grid


def braided_maze(R, C, rng, open_frac=0.15):
    """Perfect maze with a fraction of the inner walls knocked down (loops)."""
    grid = perfect_maze(R, C, rng)
    for r in range(R):
        for c in range(C):
            if not grid[r][c] or (r % 2) == (c % 2):
                continue
            if r % 2:   # wall between (r-1, c) and (r+1, c)
                ok = r + 1 < R and not grid[r - 1][c] and not grid[r + 1][c]
            else:       # wall between (r, c-1) and (r, c+1)
                ok = c + 1 < C and not grid[r][c - 1] and not grid[r][c + 1]
            if ok and rng.random() < open_frac:
                grid[r][c] = 0
    return grid


def wide_maze(R, C, rng, width=2):
    """Perfect maze with corridors `width` cells wide and 1-cell walls."""
    def span(n):           # maze cells that fit in n output cells
        k = 1
        while (k + 1) * width + k <= n:
            k += 1
        return k
    kr, kc = span(R), span(C)
    small = perfect_maze(2 * kr - 1, 2 * kc - 1, rng)

    def mapping(n_small):
        out = []
        for i in range(n_small):
            out += [i] * (width if i % 2 == 0 else 1)
        return out
    rows, cols = mapping(2 * kr - 1), mapping(2 * kc - 1)
    grid = [[small[i][j] for j in cols] for i in rows]
    # pad to R x C with walls
    grid = [row + [1] * (C - len(row)) for row in grid]
    grid += [[1] * C for _ in range(R - len(grid))]
    return grid


def rooms(R, C, rng, room=8, doors=2):
    """Rooms separated by 1-cell walls, each wall segment has a few doors."""
    grid = [[1 if (r % (room + 1) == room or c % (room + 1) == room) else 0
             for c in range(C)] for r in range(R)]
    step = room + 1
    for r in range(room, R, step):          # horizontal walls
        for c0 in range(0, C, step):
            seg = [c for c in range(c0, min(c0 + room, C))]
            for c in rng.sample(seg, min(doors, len(seg))):
                grid[r][c] = 0
    for c in range(room, C, step):          # vertical walls
        for r0 in range(0, R, step):
            seg = [r for r in range(r0, min(r0 + room, R))]
            for r in rng.sample(seg, min(doors, len(seg))):
                grid[r][c] = 0
    return grid


def spiral(R, C):
    """A single long spiral corridor (worst case for path length).

    Maze cells sit on even coordinates; they are visited in spiral order and
    each one is joined to the previous one, so the corridor is one long path.
    """
    kr, kc = (R + 1) // 2, (C + 1) // 2
    order = []
    top, left, bottom, right = 0, 0, kr - 1, kc - 1
    while top <= bottom and left <= right:
        order += [(top, j) for j in range(left, right + 1)]
        order += [(i, right) for i in range(top + 1, bottom + 1)]
        if top < bottom:
            order += [(bottom, j) for j in range(right - 1, left - 1, -1)]
        if left < right:
            order += [(i, left) for i in range(bottom - 1, top, -1)]
        top, left, bottom, right = top + 1, left + 1, bottom - 1, right - 1
    grid = [[1] * C for _ in range(R)]
    prev = None
    for i, j in order:
        r, c = 2 * i, 2 * j
        grid[r][c] = 0
        if prev is not None:
            grid[(r + prev[0]) // 2][(c + prev[1]) // 2] = 0
        prev = (r, c)
    return grid


def prim_maze(R, C, rng):
    """Randomized Prim: grows from a random frontier, many short dead ends."""
    grid = [[1] * C for _ in range(R)]
    grid[0][0] = 0
    frontier = []

    def add(r, c):
        for dr, dc in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc]:
                frontier.append((nr, nc, r, c))
    add(0, 0)
    while frontier:
        i = rng.randrange(len(frontier))
        frontier[i], frontier[-1] = frontier[-1], frontier[i]
        r, c, pr, pc = frontier.pop()
        if grid[r][c]:
            grid[r][c] = 0
            grid[(r + pr) // 2][(c + pc) // 2] = 0
            add(r, c)
    return grid


def kruskal_maze(R, C, rng):
    """Randomized Kruskal: uniform-looking spanning tree of the even cells."""
    grid = [[1] * C for _ in range(R)]
    cells = [(r, c) for r in range(0, R, 2) for c in range(0, C, 2)]
    parent = {x: x for x in cells}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r, c in cells:
        grid[r][c] = 0
    edges = [((r, c), (r + dr, c + dc)) for r, c in cells for dr, dc in ((2, 0), (0, 2))
             if r + dr < R and c + dc < C]
    rng.shuffle(edges)
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            grid[(a[0] + b[0]) // 2][(a[1] + b[1]) // 2] = 0
    return grid


def division_maze(R, C, rng):
    """Recursive division: long straight walls, each with one gap."""
    grid = [[0] * C for _ in range(R)]

    def divide(r0, c0, r1, c1):           # inclusive bounds of an open chamber
        h, w = r1 - r0 + 1, c1 - c0 + 1
        if h < 3 or w < 3:
            return
        horizontal = h > w if h != w else rng.random() < 0.5
        if horizontal:
            rows = [r for r in range(r0 + 1, r1, 2)]
            if not rows:
                return
            wr = rng.choice(rows)
            gaps = [c for c in range(c0, c1 + 1, 2)]
            gap = rng.choice(gaps)
            for c in range(c0, c1 + 1):
                if c != gap:
                    grid[wr][c] = 1
            divide(r0, c0, wr - 1, c1)
            divide(wr + 1, c0, r1, c1)
        else:
            cols = [c for c in range(c0 + 1, c1, 2)]
            if not cols:
                return
            wc = rng.choice(cols)
            gaps = [r for r in range(r0, r1 + 1, 2)]
            gap = rng.choice(gaps)
            for r in range(r0, r1 + 1):
                if r != gap:
                    grid[r][wc] = 1
            divide(r0, c0, r1, wc - 1)
            divide(r0, wc + 1, r1, c1)
    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10000))
    divide(0, 0, R - 1, C - 1)
    sys.setrecursionlimit(old)
    return grid


def cave(R, C, rng, fill=0.45, steps=4):
    """Cellular-automaton cave: organic open areas and winding passages."""
    grid = [[1 if rng.random() < fill else 0 for _ in range(C)] for _ in range(R)]
    for _ in range(steps):
        new = [[0] * C for _ in range(R)]
        for r in range(R):
            for c in range(C):
                n = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr or dc:
                            rr, cc = r + dr, c + dc
                            if not (0 <= rr < R and 0 <= cc < C) or grid[rr][cc]:
                                n += 1
                new[r][c] = 1 if n >= 5 else 0
        grid = new
    return grid


def carved_open(R, C, rng, p_wall=0.35):
    """Random obstacles plus a carved random-walk corridor between two corners
    (a common way to guarantee that a path exists)."""
    grid = open_grid(R, C, rng, p_wall)
    r, c = 0, 0
    grid[0][0] = 0
    while (r, c) != (R - 1, C - 1):
        if rng.random() < 0.5 and r < R - 1:
            r += 1
        elif c < C - 1:
            c += 1
        else:
            r += 1
        grid[r][c] = 0
    return grid


def binary_tree_maze(R, C, rng):
    """Binary-tree maze: every cell opens north or west (long corridors on two sides)."""
    grid = [[1] * C for _ in range(R)]
    for r in range(0, R, 2):
        for c in range(0, C, 2):
            grid[r][c] = 0
            options = []
            if r >= 2:
                options.append((r - 1, c))
            if c >= 2:
                options.append((r, c - 1))
            if options:
                rr, cc = rng.choice(options)
                grid[rr][cc] = 0
    return grid


# ------------------------------------------------------------------ helpers
def free_cells(grid):
    return [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v == 0]


def component(grid, src):
    R, C = len(grid), len(grid[0])
    seen = {src}
    dq = deque([src])
    while dq:
        r, c = dq.popleft()
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and not grid[nr][nc] and (nr, nc) not in seen:
                seen.add((nr, nc))
                dq.append((nr, nc))
    return seen


def pick_endpoints(grid, rng, mode="random"):
    cells = free_cells(grid)
    if not cells:
        return None
    if mode == "same":
        s = rng.choice(cells)
        return s, s
    if len(cells) == 1:
        return cells[0], cells[0]
    if mode == "corners":
        R, C = len(grid), len(grid[0])
        corners = [(0, 0), (R - 1, C - 1), (0, C - 1), (R - 1, 0)]
        k = rng.randrange(2)
        a, b = corners[2 * k], corners[2 * k + 1]
        if rng.random() < 0.5:
            a, b = b, a
        s = min(cells, key=lambda p: abs(p[0] - a[0]) + abs(p[1] - a[1]))
        g = min(cells, key=lambda p: abs(p[0] - b[0]) + abs(p[1] - b[1]))
        if s == g:
            g = rng.choice([p for p in cells if p != s])
        return s, g
    if mode == "near":
        s = rng.choice(cells)
        near = [p for p in cells if 0 < abs(p[0] - s[0]) + abs(p[1] - s[1]) <= 6]
        g = rng.choice(near) if near else rng.choice([p for p in cells if p != s])
        return s, g
    if mode == "far":
        best = None
        for _ in range(40):
            a, b = rng.sample(cells, 2)
            d = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if best is None or d > best[0]:
                best = (d, a, b)
        return best[1], best[2]
    s, g = rng.sample(cells, 2)
    return s, g


def wall_off(grid, cell, radius=1):
    """Surround `cell` with walls at Manhattan distance radius+1 (a closed pocket)."""
    R, C = len(grid), len(grid[0])
    r0, c0 = cell
    k = radius + 1
    for dr in range(-k, k + 1):
        dc = k - abs(dr)
        for cc in {c0 - dc, c0 + dc}:
            rr = r0 + dr
            if 0 <= rr < R and 0 <= cc < C:
                grid[rr][cc] = 1


# ------------------------------------------------------------------ cases
def make_case(rng, family, R=50, C=50, **kw):
    """Return (family, grid, costs, start, goal) for a named family."""
    cost_dist = kw.get("cost", "uniform")
    ends = kw.get("ends", "random")
    if family == "open":
        grid = open_grid(R, C, rng, kw.get("p", 0.2))
    elif family == "maze":
        grid = perfect_maze(R, C, rng)
    elif family == "braided":
        grid = braided_maze(R, C, rng, kw.get("open_frac", 0.15))
    elif family == "wide":
        grid = wide_maze(R, C, rng, kw.get("width", 2))
    elif family == "rooms":
        grid = rooms(R, C, rng, kw.get("room", 8), kw.get("doors", 2))
    elif family == "spiral":
        grid = spiral(R, C)
    elif family == "prim":
        grid = prim_maze(R, C, rng)
    elif family == "kruskal":
        grid = kruskal_maze(R, C, rng)
    elif family == "division":
        grid = division_maze(R, C, rng)
    elif family == "cave":
        grid = cave(R, C, rng, kw.get("fill", 0.45))
    elif family == "carved":
        grid = carved_open(R, C, rng, kw.get("p", 0.35))
    elif family == "bintree":
        grid = binary_tree_maze(R, C, rng)
    else:
        raise ValueError(family)

    if cost_dist == "terrain":
        costs = terrain_costs(grid, rng)
    else:
        costs = random_costs(grid, rng, cost_dist)

    if family == "spiral" and ends == "random":
        s = (0, 0)                      # outer end of the spiral
        g = bfs_farthest(grid, s)       # its inner end
    else:
        picked = pick_endpoints(grid, rng, ends)
        if picked is None:
            raise ValueError("no free cells")
        s, g = picked

    unreach = kw.get("unreach")
    if unreach:
        grid = [row[:] for row in grid]
        if unreach == "goal_pocket":
            wall_off(grid, g, kw.get("radius", 1))
        elif unreach == "start_pocket":
            wall_off(grid, s, kw.get("radius", 1))
        elif unreach == "split":
            if s[1] != g[1]:
                cut = rng.randrange(min(s[1], g[1]) + 1, max(s[1], g[1]) + 1) \
                    if abs(s[1] - g[1]) > 1 else None
                if cut is not None and cut not in (s[1], g[1]):
                    for r in range(R):
                        grid[r][cut] = 1
                else:
                    wall_off(grid, g, 1)
            else:
                wall_off(grid, g, 1)
        grid[s[0]][s[1]] = 0
        grid[g[0]][g[1]] = 0
        costs = [[0 if grid[r][c] else (costs[r][c] or rng.choice((1, 3, 5)))
                  for c in range(C)] for r in range(R)]
    return family, grid, costs, s, g


def bfs_farthest(grid, src):
    R, C = len(grid), len(grid[0])
    dist = {src: 0}
    dq = deque([src])
    last = src
    while dq:
        u = dq.popleft()
        last = u
        r, c = u
        for v in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= v[0] < R and 0 <= v[1] < C and not grid[v[0]][v[1]] and v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    return last


def random_case(rng, max_side=60):
    """A random small case of any shape, for differential testing."""
    R = rng.randint(1, max_side)
    C = rng.randint(1, max_side)
    kind = rng.random()
    if kind < 0.55 or R < 3 or C < 3:
        grid = open_grid(R, C, rng, rng.choice((0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)))
    elif kind < 0.7:
        grid = perfect_maze(R, C, rng)
    elif kind < 0.8:
        grid = braided_maze(R, C, rng, rng.random() * 0.4)
    elif kind < 0.9:
        grid = rooms(R, C, rng, rng.randint(2, 9), rng.randint(1, 3))
    else:
        grid = wide_maze(R, C, rng, rng.randint(1, 3)) if R > 4 and C > 4 else perfect_maze(R, C, rng)
    if not free_cells(grid):
        grid[rng.randrange(R)][rng.randrange(C)] = 0
    dist = rng.choice(("uniform", "uniform", "cheap", "dear", "flat1", "flat3", "two", "terrain"))
    costs = terrain_costs(grid, rng) if dist == "terrain" else random_costs(grid, rng, dist)
    mode = rng.choice(("random", "random", "random", "corners", "near", "far", "same"))
    s, g = pick_endpoints(grid, rng, mode)
    if rng.random() < 0.08 and s != g:
        grid = [row[:] for row in grid]
        wall_off(grid, rng.choice((s, g)), rng.randint(0, 2))
        grid[s[0]][s[1]] = 0
        grid[g[0]][g[1]] = 0
        costs = [[0 if grid[r][c] else (costs[r][c] or 1) for c in range(C)] for r in range(R)]
    return "random", grid, costs, s, g


# ------------------------------------------------------------------ suites
def likely_suite(seed=1):
    """What the tournament probably looks like: mostly ~50x50 random-obstacle
    maps with random costs, some rectangles and mazes, ~10% unreachable."""
    rng = random.Random(seed)
    cases = []
    shapes = [(50, 50)] * 6 + [(40, 60), (60, 40), (30, 70), (45, 55), (64, 48), (50, 30)]
    for i in range(36):
        R, C = rng.choice(shapes)
        p = rng.choice((0.0, 0.1, 0.15, 0.2, 0.2, 0.25, 0.3, 0.3, 0.35))
        ends = rng.choice(("random", "random", "random", "corners", "corners", "far"))
        cost = rng.choice(("uniform", "uniform", "uniform", "terrain", "cheap", "dear"))
        cases.append(make_case(rng, "open", R, C, p=p, ends=ends, cost=cost))
    for fam in ("maze", "maze", "braided", "braided", "wide", "rooms"):
        R, C = rng.choice(shapes)
        cases.append(make_case(rng, fam, R, C, ends=rng.choice(("random", "corners"))))
    for unreach in ("goal_pocket", "start_pocket", "split", "goal_pocket", "split"):
        R, C = rng.choice(shapes)
        cases.append(make_case(rng, "open", R, C, p=0.2, ends="corners", unreach=unreach))
    cases.append(make_case(rng, "open", 50, 50, p=0.2, ends="same"))
    cases.append(make_case(rng, "open", 50, 50, p=0.2, ends="near"))
    return [("likely/" + c[0],) + c[1:] for c in cases]


def family_suite(seed=2, per=6):
    """Several maps per family, for per-family comparisons."""
    rng = random.Random(seed)
    specs = [
        ("open0", "open", dict(p=0.0)),
        ("open10", "open", dict(p=0.1)),
        ("open20", "open", dict(p=0.2)),
        ("open30", "open", dict(p=0.3)),
        ("open35", "open", dict(p=0.35)),
        ("open20-corners", "open", dict(p=0.2, ends="corners")),
        ("open20-near", "open", dict(p=0.2, ends="near")),
        ("open20-terrain", "open", dict(p=0.2, cost="terrain")),
        ("open20-flat1", "open", dict(p=0.2, cost="flat1")),
        ("maze", "maze", dict()),
        ("maze-corners", "maze", dict(ends="corners")),
        ("braided", "braided", dict()),
        ("wide2", "wide", dict(width=2)),
        ("wide3", "wide", dict(width=3)),
        ("rooms", "rooms", dict()),
        ("unreach-goal", "open", dict(p=0.2, ends="corners", unreach="goal_pocket")),
        ("unreach-start", "open", dict(p=0.2, ends="corners", unreach="start_pocket")),
        ("unreach-split", "open", dict(p=0.2, ends="corners", unreach="split")),
    ]
    cases = []
    for name, fam, kw in specs:
        for _ in range(per):
            c = make_case(rng, fam, 50, 50, **kw)
            cases.append((name,) + c[1:])
    for R, C in ((10, 250), (250, 10), (1, 400), (400, 1), (25, 100)):
        for _ in range(2):
            c = make_case(rng, "open", R, C, p=0.2, ends="corners")
            cases.append(("strip", ) + c[1:])
    c = make_case(rng, "spiral", 49, 49)
    cases.append(("spiral",) + c[1:])
    return cases


def stress_suite(seed=3):
    rng = random.Random(seed)
    cases = []
    for side in (100, 200, 300, 500):
        c = make_case(rng, "open", side, side, p=0.2, ends="corners")
        cases.append(("stress-open%d" % side,) + c[1:])
        c = make_case(rng, "maze", side, side, ends="corners")
        cases.append(("stress-maze%d" % side,) + c[1:])
    c = make_case(rng, "open", 300, 300, p=0.2, ends="corners", unreach="goal_pocket")
    cases.append(("stress-unreach300",) + c[1:])
    c = make_case(rng, "spiral", 201, 201)
    cases.append(("stress-spiral201",) + c[1:])
    return cases


def generators_suite(seed=4, per=8):
    """Map styles not used for calibration: other maze algorithms, caves, carved paths."""
    rng = random.Random(seed)
    specs = [
        ("prim", "prim", dict()), ("prim-corners", "prim", dict(ends="corners")),
        ("kruskal", "kruskal", dict()), ("division", "division", dict()),
        ("division-corners", "division", dict(ends="corners")),
        ("bintree", "bintree", dict()), ("cave45", "cave", dict(fill=0.45)),
        ("cave40", "cave", dict(fill=0.40)), ("carved35", "carved", dict(p=0.35, ends="corners")),
        ("carved45", "carved", dict(p=0.45, ends="corners")),
        ("prim-terrain", "prim", dict(cost="terrain")),
    ]
    cases = []
    for name, fam, kw in specs:
        for _ in range(per):
            R, C = rng.choice([(50, 50), (50, 50), (40, 60), (61, 41), (51, 51)])
            c = make_case(rng, fam, R, C, **kw)
            cases.append((name,) + c[1:])
    return cases
