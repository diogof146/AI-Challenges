"""Student agent for Tic Tac Toe: iterative-deepening alpha-beta search."""
import random
import time

# Hard time limit per move (seconds). The search stops at 90% of it, so a strictly
# enforced timeout is never hit. Small boards are solved exactly well before this.
AGENT_TIME_LIMIT = 1.0

_WIN = 10 ** 15            # score of a won position (minus distance to the win)
_MATE_ZONE = _WIN - 10000  # any |score| above this is a forced win/loss
_EXACT, _LOWER, _UPPER = 0, 1, 2
_TT_MAX_SIZE = 2_000_000

_geometry_cache = {}
_tt = {}
_tt_state = {"key": None, "stones": -1}


class _Timeout(Exception):
    pass


def _geometry(n, k):
    """Precomputes every winning line ("window") of length k on an n x n board."""
    cached = _geometry_cache.get((n, k))
    if cached:
        return cached

    windows = []
    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ei, ej = i + di * (k - 1), j + dj * (k - 1)
                if 0 <= ei < n and 0 <= ej < n:
                    windows.append(tuple((i + di * t) * n + (j + dj * t) for t in range(k)))

    cell_windows = [[] for _ in range(n * n)]
    for w, cells in enumerate(windows):
        for c in cells:
            cell_windows[c].append(w)

    radius = 2
    neighbours = []
    for i in range(n):
        for j in range(n):
            neighbours.append([
                a * n + b
                for a in range(max(0, i - radius), min(n, i + radius + 1))
                for b in range(max(0, j - radius), min(n, j + radius + 1))
                if (a, b) != (i, j)
            ])

    # Cells closest to the centre first: better default ordering
    centre = (n - 1) / 2
    order = sorted(range(n * n), key=lambda c: abs(c // n - centre) + abs(c % n - centre))

    rng = random.Random(n * 1000 + k)
    zobrist = [None, [rng.getrandbits(64) for _ in range(n * n)], [rng.getrandbits(64) for _ in range(n * n)]]
    side_key = rng.getrandbits(64)

    # Value of a window holding c stones of a single player (and no enemy stones)
    weights = [0] + [8 ** (c - 1) for c in range(1, k + 1)]

    geom = (windows, cell_windows, neighbours, order, zobrist, side_key, weights)
    _geometry_cache[(n, k)] = geom
    return geom


class _Engine:
    """Incremental board state + iterative-deepening alpha-beta search.

    Players are encoded as 1 (X) and 2 (O). For every window we keep how many
    stones each player has in it, which gives an O(1)-per-window incremental
    evaluation, instant win detection and the set of each player's
    "winning cells" (cells that would complete k in a row right now).
    """

    def __init__(self, board, n, k):
        self.n, self.k = n, k
        (self.windows, self.cell_windows, self.neighbours, self.order,
         self.zobrist, self.side_key, self.W) = _geometry(n, k)
        nw = len(self.windows)
        self.cells = [0] * (n * n)
        self.cnt = [None, [0] * nw, [0] * nw]
        self.score = [0, 0, 0]
        self.alive = nw                 # windows that can still be completed by someone
        self.threats = [None, {}, {}]   # player -> {winning cell: number of windows}
        self.nb = [0] * (n * n)         # stones within the neighbourhood radius
        self.hash = 0
        self.empties = n * n
        self.full_width = n * n <= 25   # small boards: no pruning, exact solving
        self.beam = 12
        self.nodes = 0
        self.deadline = 0.0

        for i in range(n):
            for j in range(n):
                v = board[i][j]
                if v == "X":
                    self.place(i * n + j, 1)
                elif v == "O":
                    self.place(i * n + j, 2)

    # ------------------------------------------------------------------ state
    def place(self, c, p):
        q = 3 - p
        k = self.k
        cells, windows, W = self.cells, self.windows, self.W
        cp, cq = self.cnt[p], self.cnt[q]
        thp, thq = self.threats[p], self.threats[q]
        sc = self.score
        cells[c] = p
        for w in self.cell_windows[c]:
            a = cp[w]
            b = cq[w]
            cp[w] = a + 1
            if b == 0:
                sc[p] += W[a + 1] - W[a]
                if a + 1 == k:
                    left = thp[c] - 1
                    if left:
                        thp[c] = left
                    else:
                        del thp[c]
                elif a + 1 == k - 1:
                    for e in windows[w]:
                        if cells[e] == 0:
                            thp[e] = thp.get(e, 0) + 1
                            break
            elif a == 0:
                # Window now holds both colours: dead for everyone
                sc[q] -= W[b]
                self.alive -= 1
                if b == k - 1:
                    left = thq[c] - 1
                    if left:
                        thq[c] = left
                    else:
                        del thq[c]
        nb = self.nb
        for x in self.neighbours[c]:
            nb[x] += 1
        self.hash ^= self.zobrist[p][c]
        self.empties -= 1

    def unplace(self, c, p):
        q = 3 - p
        k = self.k
        cells, windows, W = self.cells, self.windows, self.W
        cp, cq = self.cnt[p], self.cnt[q]
        thp, thq = self.threats[p], self.threats[q]
        sc = self.score
        for w in self.cell_windows[c]:
            a = cp[w] - 1
            b = cq[w]
            cp[w] = a
            if b == 0:
                sc[p] -= W[a + 1] - W[a]
                if a + 1 == k:
                    thp[c] = thp.get(c, 0) + 1
                elif a + 1 == k - 1:
                    for e in windows[w]:
                        if cells[e] == 0:
                            left = thp[e] - 1
                            if left:
                                thp[e] = left
                            else:
                                del thp[e]
                            break
            elif a == 0:
                sc[q] += W[b]
                self.alive += 1
                if b == k - 1:
                    thq[c] = thq.get(c, 0) + 1
        cells[c] = 0
        nb = self.nb
        for x in self.neighbours[c]:
            nb[x] -= 1
        self.hash ^= self.zobrist[p][c]
        self.empties += 1

    # ------------------------------------------------------------ heuristics
    def evaluate(self, stm):
        mine = self.score[stm]
        return mine + (mine >> 2) - self.score[3 - stm]  # side to move gets a tempo bonus

    def gen_moves(self, stm, tt_move, use_beam):
        cells, nb, cw, W = self.cells, self.nb, self.cell_windows, self.W
        cp, cq = self.cnt[stm], self.cnt[3 - stm]
        use_nb = not self.full_width and self.empties < len(cells)
        scored = []
        for _ in range(2):
            for c in self.order:
                if cells[c] or (use_nb and not nb[c]):
                    continue
                s = 0
                for w in cw[c]:
                    a = cp[w]
                    b = cq[w]
                    if b == 0:
                        s += W[a + 1] - W[a]       # attacking value
                    if a == 0:
                        s += W[b + 1] - W[b]       # blocking value
                if s:
                    scored.append((s, c))
            if scored or not use_nb:
                break
            use_nb = False
        scored.sort(key=lambda t: -t[0])
        moves = [c for _, c in scored]
        if tt_move is not None and tt_move in moves:
            moves.remove(tt_move)
            moves.insert(0, tt_move)
        if use_beam and not self.full_width and len(moves) > self.beam:
            moves = moves[:self.beam]
        return moves

    # ---------------------------------------------------------------- search
    def negamax(self, depth, alpha, beta, ply, stm):
        self.nodes += 1
        if not (self.nodes & 127) and time.perf_counter() > self.deadline:
            raise _Timeout

        if self.threats[stm]:
            return _WIN - ply                   # we complete a line right now
        if self.alive == 0 or self.empties == 0:
            return 0                            # nobody can ever win: draw
        opp = 3 - stm
        opp_threats = self.threats[opp]
        if len(opp_threats) >= 2:
            return -(_WIN - ply - 1)            # two different winning cells: can't block both

        key = self.hash ^ (self.side_key if stm == 2 else 0)
        entry = _tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_flag, e_score, tt_move = entry
            if e_depth >= depth:
                if e_score > _MATE_ZONE:
                    e_score -= ply
                elif e_score < -_MATE_ZONE:
                    e_score += ply
                if e_flag == _EXACT:
                    return e_score
                if e_flag == _LOWER and e_score >= beta:
                    return e_score
                if e_flag == _UPPER and e_score <= alpha:
                    return e_score

        if opp_threats:
            moves = list(opp_threats)           # forced block: extend, don't spend depth
            child_depth = depth
        else:
            if depth <= 0:
                return self.evaluate(stm)
            moves = self.gen_moves(stm, tt_move, True)
            child_depth = depth - 1

        alpha_orig = alpha
        best_score, best_move = -_WIN * 2, moves[0]
        for m in moves:
            self.place(m, stm)
            s = -self.negamax(child_depth, -beta, -alpha, ply + 1, opp)
            self.unplace(m, stm)
            if s > best_score:
                best_score, best_move = s, m
                if s > alpha:
                    alpha = s
                    if alpha >= beta:
                        break

        if best_score >= beta:
            flag = _LOWER
        elif best_score <= alpha_orig:
            flag = _UPPER
        else:
            flag = _EXACT
        stored = best_score
        if stored > _MATE_ZONE:
            stored += ply
        elif stored < -_MATE_ZONE:
            stored -= ply
        _tt[key] = (depth, flag, stored, best_move)
        return best_score

    def best_move(self, stm, start, time_limit):
        budget = time_limit * 0.9
        self.deadline = start + budget
        opp = 3 - stm

        if self.threats[stm]:
            return next(iter(self.threats[stm]))       # win now
        if self.threats[opp]:
            return next(iter(self.threats[opp]))       # must block
        if self.empties == len(self.cells):
            return self.order[0]                       # empty board: centre

        moves = self.gen_moves(stm, None, False)
        if not moves:                                  # every line is dead: any cell draws
            return next(c for c in self.order if self.cells[c] == 0)
        if len(moves) == 1:
            return moves[0]

        best = moves[0]
        depth = 1
        while True:
            alpha = -_WIN * 2
            iter_best = None
            try:
                for m in moves:
                    self.place(m, stm)
                    s = -self.negamax(depth - 1, -_WIN * 2, -alpha, 1, opp)
                    self.unplace(m, stm)
                    if s > alpha:
                        alpha, iter_best = s, m
            except _Timeout:
                # A move that beat the previous best at the deeper depth is still trustworthy
                if iter_best is not None:
                    best = iter_best
                break

            best = iter_best
            moves.remove(best)
            moves.insert(0, best)

            solved = self.full_width and depth >= self.empties
            if solved or alpha > _MATE_ZONE or depth >= self.empties + 2:
                break
            if time.perf_counter() - start > budget * 0.5:
                break                                  # next depth would not finish in time
            depth += 1
        return best


# ==============================================================
# STUDENT AGENT
# ==============================================================
def student_agent(board, player):
    """
    Receives: board (list of lists), player ('X' or 'O')
    Required symbols to win: board.win_length
    Must return: (row, col) of the chosen move
    Example: (0, 2)
    """
    start = time.perf_counter()
    n = len(board)
    k = getattr(board, "win_length", n)
    valid_moves = [(i, j) for i in range(n) for j in range(n) if board[i][j] == " "]
    if k <= 1 or k > n:
        # Either any move wins, or nobody can ever win
        return valid_moves[0]

    stones = n * n - len(valid_moves)
    if _tt_state["key"] != (n, k) or stones < _tt_state["stones"] or len(_tt) > _TT_MAX_SIZE:
        _tt.clear()  # new game or new board geometry
    _tt_state["key"], _tt_state["stones"] = (n, k), stones

    engine = _Engine(board, n, k)
    move = engine.best_move(1 if player == "X" else 2, start, AGENT_TIME_LIMIT)
    return divmod(move, n)
