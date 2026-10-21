"""D4 - bitpar2 (search from the start, bit order flipped so the start is in the low
bits) plus:
* padding included in the join (no extra copies),
* a first phase of (manhattan - 1) levels without the goal test (every move costs
  >= 1, so the frontier cannot touch the goal earlier), then the tested loop,
* a plain bit-parallel BFS when every free cell costs 1 (e.g. no costs given).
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
    pad = bytes(W)
    flat = b"\0".join([pad, *map(bytes, costs), pad])
    L = len(flat)
    ps = W + 1 + sr * W + sc
    pg = W + 1 + gr * W + gc
    if ps + ps < L:                  # start in the first half: bit = position
        text = flat[::-1]
        bs, bg = ps, pg
        rev = True
    else:                            # bit = L - 1 - position
        text = flat
        bs, bg = L - 1 - ps, L - 1 - pg
        rev = False
    mt = bytes.maketrans
    M1 = int(text.translate(mt(b"\0\1\3\5", b"0100")), 2)
    M3 = int(text.translate(mt(b"\0\1\3\5", b"0010")), 2)
    M5 = int(text.translate(mt(b"\0\1\3\5", b"0001")), 2)
    S = 1 << bs
    U = (M1 | M3 | M5) ^ S
    GN = (1 << (bg + 1)) | (1 << (bg - 1)) | (1 << (bg + W)) | (1 << (bg - W))
    layers = [S]
    k = abs(sr - gr) + abs(sc - gc) - 1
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
        path = [divmod(b - off, W) for b in reversed(bits)]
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
        path = [divmod(top - b, W) for b in reversed(bits)]
    path[0] = start
    return path
