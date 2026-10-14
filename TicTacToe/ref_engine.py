"""Original single-k engine (v1-v3). Kept as an independent cross-check for tests."""
import random
import time

from agent import WIN, MATE_T, INF, EXACT, LOWER, UPPER, TT_MAX, _Timeout


class Engine:
    """Search engine for one (rows, cols, k) configuration; reused across moves."""

    def __init__(self, rows, cols, k):
        self.R, self.C, self.k = rows, cols, k
        N = rows * cols
        self.N = N

        wins = []
        for r in range(rows):
            for c in range(cols):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    er, ec = r + dr * (k - 1), c + dc * (k - 1)
                    if 0 <= er < rows and 0 <= ec < cols:
                        wins.append(tuple((r + dr * i) * cols + (c + dc * i) for i in range(k)))
        self.windows = wins
        self.W = len(wins)
        self.cell_w = [[] for _ in range(N)]
        for wi, w in enumerate(wins):
            for cell in w:
                self.cell_w[cell].append(wi)

        # V[i] = value of an open window holding i stones of one player (i < k).
        self.V = [0] + [10 ** i for i in range(k - 1)] + [0]

        big = max(rows, cols)
        self.radius = None if big <= 4 else (2 if big == 5 else 1)
        self.nbrs = [[] for _ in range(N)]
        if self.radius:
            rad = self.radius
            for r in range(rows):
                for c in range(cols):
                    lst = []
                    for dr in range(-rad, rad + 1):
                        for dc in range(-rad, rad + 1):
                            if dr or dc:
                                rr, cc = r + dr, c + dc
                                if 0 <= rr < rows and 0 <= cc < cols:
                                    lst.append(rr * cols + cc)
                    self.nbrs[r * cols + c] = lst

        rnd = random.Random(0xC0FFEE ^ (rows * 131 + cols * 17 + k))
        self.zob = [None, [rnd.getrandbits(64) for _ in range(N)], [rnd.getrandbits(64) for _ in range(N)]]
        self.zob_side = rnd.getrandbits(64)
        self.tt = {}
        self.hist = [None, [0] * N, [0] * N]

        cr, cc = (rows - 1) / 2.0, (cols - 1) / 2.0
        self.central = [-(abs(i // cols - cr) + abs(i % cols - cc)) for i in range(N)]

    # ---- state -------------------------------------------------------------
    def load(self, cells):
        """cells: flat list of 0/1/2. Rebuilds all incremental state from scratch."""
        W, k, V = self.W, self.k, self.V
        self.cells = list(cells)
        self.cnt = [None, [0] * W, [0] * W]
        self.threats = [None, set(), set()]
        self.mixed = 0
        self.score = 0  # X (1) perspective
        self.hash = 0
        self.empties = 0
        self.near = [0] * self.N
        for i, v in enumerate(self.cells):
            if v:
                self.hash ^= self.zob[v][i]
                for nb in self.nbrs[i]:
                    self.near[nb] += 1
            else:
                self.empties += 1
        for wi, w in enumerate(self.windows):
            a = b = 0
            for cell in w:
                v = self.cells[cell]
                if v == 1:
                    a += 1
                elif v == 2:
                    b += 1
            self.cnt[1][wi] = a
            self.cnt[2][wi] = b
            if a and b:
                self.mixed += 1
            elif b == 0 and a:
                self.score += V[a] if a < k else 0
                if a == k - 1:
                    self.threats[1].add(wi)
            elif a == 0 and b:
                self.score -= V[b] if b < k else 0
                if b == k - 1:
                    self.threats[2].add(wi)

    def place(self, cell, p):
        o = 3 - p
        cp, co = self.cnt[p], self.cnt[o]
        V, k = self.V, self.k
        tp, to = self.threats[p], self.threats[o]
        d = 0
        for w in self.cell_w[cell]:
            a = cp[w]
            b = co[w]
            if b == 0:
                d += V[a + 1] - V[a]   # V[k] == 0: a completed line leaves the heuristic
                if a == k - 2:
                    tp.add(w)
                elif a == k - 1:
                    tp.discard(w)
            elif a == 0:
                d += V[b]
                self.mixed += 1
                if b == k - 1:
                    to.discard(w)
            cp[w] = a + 1
        self.score += d if p == 1 else -d
        self.cells[cell] = p
        self.hash ^= self.zob[p][cell]
        self.empties -= 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] += 1

    def undo(self, cell, p, old_score):
        o = 3 - p
        cp, co = self.cnt[p], self.cnt[o]
        k = self.k
        tp, to = self.threats[p], self.threats[o]
        for w in self.cell_w[cell]:
            a = cp[w] - 1
            cp[w] = a
            b = co[w]
            if b == 0:
                if a == k - 2:
                    tp.discard(w)
                elif a == k - 1:
                    tp.add(w)
            elif a == 0:
                self.mixed -= 1
                if b == k - 1:
                    to.add(w)
        self.score = old_score
        self.cells[cell] = 0
        self.hash ^= self.zob[p][cell]
        self.empties += 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] -= 1

    def threat_cells(self, p):
        """Empty cells where p would complete k in a row."""
        cells, wins = self.cells, self.windows
        out = []
        for w in self.threats[p]:
            for c in wins[w]:
                if cells[c] == 0:
                    if c not in out:
                        out.append(c)
                    break
        return out

    # ---- move generation -----------------------------------------------------
    def gen_moves(self, p, first=None):
        cells, near = self.cells, self.near
        if self.radius:
            cand = [i for i in range(self.N) if cells[i] == 0 and near[i]]
            if not cand:
                cand = [i for i in range(self.N) if cells[i] == 0]
        else:
            cand = [i for i in range(self.N) if cells[i] == 0]
        o = 3 - p
        cp, co = self.cnt[p], self.cnt[o]
        V, cw, central, hist = self.V, self.cell_w, self.central, self.hist[p]
        keyed = []
        for c in cand:
            s = 0
            for w in cw[c]:
                a = cp[w]
                b = co[w]
                if b == 0:
                    s += V[a + 1] if a + 1 < len(V) else 0
                if a == 0:
                    s += V[b + 1] if b + 1 < len(V) else 0
            keyed.append((c == first, s, hist[c], central[c], c))
        keyed.sort(reverse=True)
        return [t[4] for t in keyed]

    def evaluate(self, p):
        return self.score if p == 1 else -self.score

    # ---- search -------------------------------------------------------------
    def negamax(self, depth, alpha, beta, p, ply):
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        o = 3 - p
        if self.threats[p]:
            return WIN - (ply + 1)
        if self.empties == 0 or self.mixed == self.W:
            return 0
        forced = None
        if self.threats[o]:
            bl = self.threat_cells(o)
            if len(bl) >= 2:
                return -(WIN - (ply + 2))
            forced = bl
        if depth <= 0 and forced is None:
            return self.evaluate(p)

        key = self.hash ^ (self.zob_side if p == 2 else 0)
        ent = self.tt.get(key)
        tt_move = None
        alpha0 = alpha
        if ent is not None:
            edepth, flag, val, mv = ent
            tt_move = mv
            if edepth >= depth:
                if val >= MATE_T:
                    val -= ply
                elif val <= -MATE_T:
                    val += ply
                if flag == EXACT:
                    return val
                if flag == LOWER and val >= beta:
                    return val
                if flag == UPPER and val <= alpha:
                    return val

        if forced is not None:
            moves = forced
            ndepth = depth            # forced reply: extend
        else:
            moves = self.gen_moves(p, tt_move)
            ndepth = depth - 1

        best = -INF
        best_move = moves[0]
        for mv in moves:
            sc = self.score
            self.place(mv, p)
            v = -self.negamax(ndepth, -beta, -alpha, o, ply + 1)
            self.undo(mv, p, sc)
            if v > best:
                best = v
                best_move = mv
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        self.hist[p][mv] += depth * depth + 1
                        break

        if best <= alpha0:
            flag = UPPER
        elif best >= beta:
            flag = LOWER
        else:
            flag = EXACT
        sv = best
        if sv >= MATE_T:
            sv += ply
        elif sv <= -MATE_T:
            sv -= ply
        if len(self.tt) >= TT_MAX:
            self.tt.clear()
        self.tt[key] = (depth, flag, sv, best_move)
        return best

    def best_move(self, p, time_limit):
        start = time.perf_counter()
        self.deadline = start + time_limit
        self.nodes = 0
        o = 3 - p
        self.info = {"depth": 0, "score": None, "nodes": 0, "reason": ""}

        wins = self.threat_cells(p)
        if wins:
            self.info["reason"] = "win"
            return wins[0]
        blocks = self.threat_cells(o)
        if len(blocks) == 1:
            self.info["reason"] = "block"
            return blocks[0]
        if len(blocks) >= 2:
            self.info["reason"] = "lost-block"
            order = self.gen_moves(p)
            return min(blocks, key=lambda c: order.index(c) if c in order else len(order))

        moves = self.gen_moves(p)
        if len(moves) == 1:
            self.info["reason"] = "only"
            return moves[0]
        if self.empties == self.N:
            self.info["reason"] = "center"
            return (self.R // 2) * self.C + (self.C // 2)

        best = moves[0]
        scores = {}
        for depth in range(1, self.empties + 1):
            self.root_partial = None
            try:
                v, mv, sc = self._root(depth, moves, p)
            except _Timeout:
                if self.root_partial is not None:
                    best = self.root_partial
                break
            best = mv
            scores = sc
            self.info.update(depth=depth, score=v)
            moves.sort(key=lambda m: (m == mv, scores.get(m, -INF)), reverse=True)
            if abs(v) >= MATE_T:
                break
            if time.perf_counter() - start > time_limit * 0.45:
                break
        self.info["nodes"] = self.nodes
        return best

    def root_values(self, p, moves, deadline):
        """Full-window value of every root move (iterative deepening until deadline).

        Returns (values, depth_reached). Values are from p's perspective; moves not
        yet searched at the deepest iteration keep their previous-iteration value.
        """
        self.deadline = deadline
        self.nodes = 0
        o = 3 - p
        wins = set(self.threat_cells(p))
        vals = {}
        for m in moves:
            if m in wins:
                vals[m] = WIN - 1
        rest = [m for m in moves if m not in vals]
        for mv in rest:  # depth-0 placeholder so every move has a value even on early timeout
            s0 = self.score
            self.place(mv, p)
            vals[mv] = -self.evaluate(o)
            self.undo(mv, p, s0)
        depth_done = 0
        for depth in range(1, self.empties + 1):
            new = {}
            try:
                for mv in rest:
                    s0 = self.score
                    self.place(mv, p)
                    v = -self.negamax(depth - 1, -INF, INF, o, 1)
                    self.undo(mv, p, s0)
                    new[mv] = v
            except _Timeout:
                vals.update(new)
                break
            vals.update(new)
            depth_done = depth
            rest.sort(key=lambda m: vals[m], reverse=True)
            if all(abs(vals[m]) >= MATE_T for m in rest):
                break
            if time.perf_counter() > deadline:
                break
        self.info = {"depth": depth_done, "nodes": self.nodes}
        return vals, depth_done

    def _root(self, depth, moves, p):
        o = 3 - p
        alpha, beta = -INF, INF
        best_v, best_m = -INF, moves[0]
        sc = {}
        for mv in moves:
            s0 = self.score
            self.place(mv, p)
            v = -self.negamax(depth - 1, -beta, -alpha, o, 1)
            self.undo(mv, p, s0)
            sc[mv] = v
            if v > best_v:
                best_v, best_m = v, mv
                self.root_partial = mv
                if v > alpha:
                    alpha = v
        return best_v, best_m, sc


