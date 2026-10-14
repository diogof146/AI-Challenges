"""Tic-Tac-Toe tournament agent (m,n,k-game) — engine module.

Pure stdlib. Entry point: student_agent(board, player) -> (row, col).
The runner's board carries the win length as board.win_length; the size is len(board).
The submission file inlines this module above the "Do not Touch" runner.
"""
# No import is required: the tournament runs only student_agent and cannot guarantee imports on
# its Python version, so each module used has a built-in replacement (a failed import must never
# cost the engine).
try:
    from time import perf_counter as _now        # the move clock
    _work = None
except Exception:                                 # no clock at all: count work instead
    _work = [0.0, 0.02]

    def _now():
        """Stand-in clock without the time module: every call (the searches look at the clock once
        per 256 nodes) counts as _work[1] seconds, set per board by choose_move so that a move stays
        well inside the limit even on a slow machine (it simply thinks less)."""
        _work[0] += _work[1]
        return _work[0]
try:
    from math import tanh as _tanh
except Exception:
    def _tanh(x):
        if x > 20.0:
            return 1.0
        if x < -20.0:
            return -1.0
        e = 2.718281828459045 ** (2.0 * x)
        return (e - 1.0) / (e + 1.0)
try:
    from random import Random as _Random
except Exception:
    class _Random:
        """splitmix64 (only getrandbits is used: hash keys)."""

        def __init__(self, seed):
            self.s = seed & 0xFFFFFFFFFFFFFFFF

        def getrandbits(self, k):
            self.s = (self.s + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = self.s
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return (z ^ (z >> 31)) >> (64 - k)
try:
    from threading import Lock as _Lock
except Exception:
    _Lock = None

AGENT_VERSION = "v40"
_AGENT_TAG = "ttt-belief-engine"   # lets student_agent tell this file's engine from a stranger's names

# ---- tunables -------------------------------------------------------------
TIME_LIMIT = 8.0          # seconds per move, counted from the call; the tournament allows 10 s (2 s margin)
PREF_TIME = 2.0           # the move is chosen by a search this long (own table), see BeliefEngine.choose
PREF_FRAC = 0.25          # ... capped at this fraction of the budget (short budgets in tests)
VETO_DELTA = 0.05         # the deeper safety search overrides the choice only below min(best, draw) - this
MIN_K = 3                 # smallest win length considered plausible
THREAT_MIN_SIZE = 9       # boards this large also search double threats (open fours etc.) exactly
VG_MIN = 6                # boards from this side up also use the threat-space win and guard (below THREAT_MIN_SIZE
                          # without the search rules: a split three two cells from every stone is invisible to
                          # the radius-1 search; 0 = off)
VCT_DEPTH = 8             # threat-space search: attacker moves (fours / open threes) per line
VCT_TIME = 0.6            # seconds for our own forced-threat win (threat-space search)
VCT_GUARD = 0.95           # big boards: the threat guard of the chosen move may run until this share of the budget
                           # (it has priority: the safety search only gets the time it leaves)
VCT_RECHECK = 0.12         # ... and this share is kept at the end to re-check a move the safety search switches to
VTT_MAX = 1_000_000       # threat-space search results kept (~150 MB at most)
TT_MAX = 2_000_000        # entries in both transposition tables together (~500 MB max): 2/5 preference, 3/5 safety
TRAP_SPLIT = 0.5          # fraction of the move budget for the main search (rest: trap phase)
TRAP_EPS = 0.25           # assumed opponent error weight when breaking near-ties
TRAP_DELTA = 0.02         # only moves within this many expected points of the best are eligible
TRAP_MAX_DEPTH = 6        # search depth for each opponent reply in the trap phase

WIN = 1_000_000
MATE_T = WIN - 10_000     # |score| >= MATE_T  ->  proven win/loss
INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2


class _Timeout(Exception):
    pass


class _NoTable(dict):
    """Stand-in transposition table that stores nothing (exact depth-limited search)."""

    def get(self, key, default=None):
        return default

    def __setitem__(self, key, value):
        pass


# ---- search engine (one known k; a belief over k only as a fallback) ---------
def _build_windows(R, C, k):
    wins = []
    for r in range(R):
        for c in range(C):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                er, ec = r + dr * (k - 1), c + dc * (k - 1)
                if 0 <= er < R and 0 <= ec < C:
                    wins.append(tuple((r + dr * i) * C + (c + dc * i) for i in range(k)))
    cw = [[] for _ in range(R * C)]
    for wi, w in enumerate(wins):
        for cell in w:
            cw[cell].append(wi)
    return wins, cw


def _build_nbrs(R, C):
    big = max(R, C)
    rad = None if big <= 4 else (2 if big == 5 else 1)
    nb = [[] for _ in range(R * C)]
    if rad:
        for r in range(R):
            for c in range(C):
                nb[r * C + c] = [(r + dr) * C + (c + dc)
                                 for dr in range(-rad, rad + 1) for dc in range(-rad, rad + 1)
                                 if (dr or dc) and 0 <= r + dr < R and 0 <= c + dc < C]
    return rad, nb


class BeliefEngine:
    """Alpha-beta search on expected tournament points, for one or several plausible win lengths.

    Normally ks = [board.win_length]: a plain search with no chance nodes. Several ks are
    used only when the win length is not given (fallback prior, see k_prior).
    ks: ascending plausible win lengths, w: their prior weights (all > 0).
    The search state carries li = index of the smallest k still possible. A move that
    completes a run covering ks[li..j] wins with probability sum(w[li..j]) / sum(w[li..]);
    otherwise play continues with li = j + 1 (that k is now ruled out). Values are the ROOT
    player's expected tournament points (win 3, draw 1, loss 0); the opponent minimizes them.
    A threat is *certain* only if it completes a run of the largest plausible k.
    """

    def __init__(self, R, C, ks, w, tq=None):
        self.R, self.C = R, C
        self.ks = list(ks)
        self.w = list(w)
        self.nK = len(ks)
        self.N = N = R * C
        # All windows of all plausible k in one flat array ("global ids").
        self.V, self.S, self.W = [], [], []
        self.wins = []          # global id -> tuple of cells
        self.wj = []            # global id -> k index j
        self.cwg = []           # cwg[j][cell] -> global ids of k_j-windows through cell
        for j, k in enumerate(ks):
            wins, cw = _build_windows(R, C, k)
            off = len(self.wins)
            self.wins.extend(wins)
            self.wj.extend([j] * len(wins))
            self.cwg.append([[off + wi for wi in lst] for lst in cw])
            self.V.append([0] + [10 ** i for i in range(k - 1)] + [0])
            self.S.append(3.0 * 10 ** (k - 2))
            self.W.append(len(wins))
        self.cwj = [[g for j in range(self.nK) for g in self.cwg[j][c]] for c in range(N)]
        # Window code = (#X) + B*(#O): B = 16 up to k = 15; wider for longer lines (a window of k >= 17
        # can hold 16 stones of one colour, which 4 bits cannot count).
        self.B = B = 16 if max(ks) < 16 else max(ks) + 1
        BB = B * B
        self.joff = [j * BB for j in self.wj]
        # Transition tables indexed by j*B*B + code.
        # D*: change of the X-perspective score; E*: event (1 own threat appears,
        # 2 own window completed, 3 window becomes mixed and an opponent threat dies,
        # 4 window becomes mixed).
        T = BB * self.nK
        self.DX, self.EX, self.DO, self.EO = [0] * T, [0] * T, [0] * T, [0] * T
        for j, k in enumerate(ks):
            V = self.V[j]
            for code in range(BB):
                x, o = code % B, code // B
                if x + o >= k:
                    continue
                i = j * BB + code
                if o == 0:
                    self.DX[i] = V[x + 1] - V[x]
                    self.EX[i] = 1 if x == k - 2 else (2 if x == k - 1 else 0)
                elif x == 0:
                    self.DX[i] = V[o]
                    self.EX[i] = 3 if o == k - 1 else 4
                if x == 0:
                    self.DO[i] = -(V[o + 1] - V[o])
                    self.EO[i] = 1 if o == k - 2 else (2 if o == k - 1 else 0)
                elif o == 0:
                    self.DO[i] = -V[x]
                    self.EO[i] = 3 if x == k - 1 else 4
        # Double-threat search (big boards, single k): track each side's windows that are two stones
        # short of a threat ("pre"). PX/PO: 1 own pre appears, 2 own pre becomes a threat, 3 the
        # opponent's pre dies. Small boards keep the plain place/undo (identical behaviour).
        self.tq = (max(R, C) >= THREAT_MIN_SIZE if tq is None else tq) and self.nK == 1 and ks[0] >= 4
        # vg: the threat-space search (own forced threat win, vct_guard) without the search rules: on
        # boards VG_MIN.. below THREAT_MIN_SIZE the alpha-beta search stays exactly the plain one.
        self.vg = self.tq or (tq is None and 0 < VG_MIN <= max(R, C) and self.nK == 1 and ks[0] >= 4)
        if self.vg:
            k = ks[0]
            rnd_vct = _Random(0x7C7 ^ (R * 977 + C * 131 + k))
            self.PX, self.PO = [0] * BB, [0] * BB
            for code in range(BB):
                x, o = code % B, code // B
                if x + o >= k:
                    continue
                self.PX[code] = (1 if o == 0 and x == k - 3 else 2 if o == 0 and x == k - 2
                                 else 3 if x == 0 and o == k - 2 else 0)
                self.PO[code] = (1 if x == 0 and o == k - 3 else 2 if x == 0 and o == k - 2
                                 else 3 if o == 0 and x == k - 2 else 0)
            # Q*: the same for windows three stones short ("pre2": candidates for open threes).
            self.QX, self.QO = [0] * BB, [0] * BB
            for code in range(BB):
                x, o = code % B, code // B
                if x + o >= k:
                    continue
                self.QX[code] = (1 if o == 0 and x == k - 4 else 2 if o == 0 and x == k - 3
                                 else 3 if x == 0 and o == k - 3 else 0)
                self.QO[code] = (1 if x == 0 and o == k - 4 else 2 if x == 0 and o == k - 3
                                 else 3 if o == 0 and x == k - 3 else 0)
            self.vtt = {}             # threat-space search results: key -> (depth, won, move)
            self.zob_vct = [0, rnd_vct.getrandbits(64), rnd_vct.getrandbits(64)]
            if self.tq:
                self.place, self.undo = self._place_tq, self._undo_tq
        self.cum = [0.0]
        for x in self.w:
            self.cum.append(self.cum[-1] + x)
        self.radius, self.nbrs = _build_nbrs(R, C)
        rnd = _Random(0xBE11EF ^ (R * 131 + C * 17 + sum(ks) * 7))
        self.zob = [None, [rnd.getrandbits(64) for _ in range(N)], [rnd.getrandbits(64) for _ in range(N)]]
        self.zob_side = rnd.getrandbits(64)
        self.zob_li = [rnd.getrandbits(64) for _ in range(self.nK)]
        self.zob_me = rnd.getrandbits(64)
        self.me_key = 0
        # Two tables: the preference search and the deeper safety search must not share one,
        # or the deep search's proven draws would flatten the preference search's values.
        self.tt_pref, self.tt_safe = {}, {}
        self.cap_pref = TT_MAX * 2 // 5
        self.cap_safe = TT_MAX - self.cap_pref
        self.tt, self.tt_cap = self.tt_pref, self.cap_pref
        self.hist = [None, [0] * N, [0] * N]
        self.forbid = set()       # root moves proven to lose (OPENING_TRAPS), never played
        cr, cc = (R - 1) / 2.0, (C - 1) / 2.0
        self.central = [-(abs(i // C - cr) + abs(i % C - cc)) for i in range(N)]

    def q_win(self, li, j):
        """P(k <= ks[j] | k >= ks[li])."""
        return (self.cum[j + 1] - self.cum[li]) / (self.cum[self.nK] - self.cum[li])

    def load(self, cells):
        self.cells = list(cells)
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
        self.st = [0] * len(self.wins)
        self.threats = [[None, set(), set()] for _ in range(self.nK)]
        self.pre = [None, set(), set()]
        self.pre2 = [None, set(), set()]
        self.mixed = [0] * self.nK
        self.score = [0] * self.nK
        for g, win in enumerate(self.wins):
            j = self.wj[g]
            k, V = self.ks[j], self.V[j]
            x = o = 0
            for cell in win:
                v = self.cells[cell]
                if v == 1:
                    x += 1
                elif v == 2:
                    o += 1
            self.st[g] = x + self.B * o
            if self.vg and not (x and o):
                if x + o == k - 2:
                    self.pre[1 if x else 2].add(g)
                elif x + o == k - 3 and (x or o):
                    self.pre2[1 if x else 2].add(g)
            if x and o:
                self.mixed[j] += 1
            elif x:
                self.score[j] += V[x] if x < k else 0
                if x == k - 1:
                    self.threats[j][1].add(g)
            elif o:
                self.score[j] -= V[o] if o < k else 0
                if o == k - 1:
                    self.threats[j][2].add(g)

    def place(self, cell, p):
        """Place p at cell; return the largest j whose ks[j]-window p just completed (-1 if none)."""
        if p == 1:
            D, E, inc = self.DX, self.EX, 1
        else:
            D, E, inc = self.DO, self.EO, self.B
        st, wj, joff, sc = self.st, self.wj, self.joff, self.score
        jfull = -1
        for g in self.cwj[cell]:
            code = st[g]
            i = joff[g] + code
            d = D[i]
            if d:
                sc[wj[g]] += d
            e = E[i]
            if e:
                j = wj[g]
                if e == 1:
                    self.threats[j][p].add(g)
                elif e == 2:
                    self.threats[j][p].discard(g)
                    if j > jfull:
                        jfull = j
                else:
                    self.mixed[j] += 1
                    if e == 3:
                        self.threats[j][3 - p].discard(g)
            st[g] = code + inc
        self.cells[cell] = p
        self.hash ^= self.zob[p][cell]
        self.empties -= 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] += 1
        return jfull

    def undo(self, cell, p):
        if p == 1:
            D, E, inc = self.DX, self.EX, 1
        else:
            D, E, inc = self.DO, self.EO, self.B
        st, wj, joff, sc = self.st, self.wj, self.joff, self.score
        for g in self.cwj[cell]:
            code = st[g] - inc
            st[g] = code
            i = joff[g] + code
            d = D[i]
            if d:
                sc[wj[g]] -= d
            e = E[i]
            if e:
                j = wj[g]
                if e == 1:
                    self.threats[j][p].discard(g)
                elif e == 2:
                    self.threats[j][p].add(g)
                else:
                    self.mixed[j] -= 1
                    if e == 3:
                        self.threats[j][3 - p].add(g)
        self.cells[cell] = 0
        self.hash ^= self.zob[p][cell]
        self.empties += 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] -= 1

    def _place_tq(self, cell, p):
        """place() for the double-threat search (single k): also keeps the pre sets."""
        if p == 1:
            D, E, P, Q, inc = self.DX, self.EX, self.PX, self.QX, 1
        else:
            D, E, P, Q, inc = self.DO, self.EO, self.PO, self.QO, self.B
        st, thr, pre, pre2, q = self.st, self.threats[0], self.pre, self.pre2, 3 - p
        full, sc = -1, 0
        for g in self.cwj[cell]:
            code = st[g]
            d = D[code]
            if d:
                sc += d
            e = E[code]
            if e:
                if e == 1:
                    thr[p].add(g)
                elif e == 2:
                    thr[p].discard(g)
                    full = 0
                else:
                    self.mixed[0] += 1
                    if e == 3:
                        thr[q].discard(g)
            f = P[code]
            if f:
                if f == 1:
                    pre[p].add(g)
                elif f == 2:
                    pre[p].discard(g)
                else:
                    pre[q].discard(g)
            f = Q[code]
            if f:
                if f == 1:
                    pre2[p].add(g)
                elif f == 2:
                    pre2[p].discard(g)
                else:
                    pre2[q].discard(g)
            st[g] = code + inc
        self.score[0] += sc
        self.cells[cell] = p
        self.hash ^= self.zob[p][cell]
        self.empties -= 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] += 1
        return full

    def _undo_tq(self, cell, p):
        if p == 1:
            D, E, P, Q, inc = self.DX, self.EX, self.PX, self.QX, 1
        else:
            D, E, P, Q, inc = self.DO, self.EO, self.PO, self.QO, self.B
        st, thr, pre, pre2, q = self.st, self.threats[0], self.pre, self.pre2, 3 - p
        sc = 0
        for g in self.cwj[cell]:
            code = st[g] - inc
            st[g] = code
            d = D[code]
            if d:
                sc -= d
            e = E[code]
            if e:
                if e == 1:
                    thr[p].discard(g)
                elif e == 2:
                    thr[p].add(g)
                else:
                    self.mixed[0] -= 1
                    if e == 3:
                        thr[q].add(g)
            f = P[code]
            if f:
                if f == 1:
                    pre[p].discard(g)
                elif f == 2:
                    pre[p].add(g)
                else:
                    pre[q].add(g)
            f = Q[code]
            if f:
                if f == 1:
                    pre2[p].discard(g)
                elif f == 2:
                    pre2[p].add(g)
                else:
                    pre2[q].add(g)
        self.score[0] += sc
        self.cells[cell] = 0
        self.hash ^= self.zob[p][cell]
        self.empties += 1
        near = self.near
        for nb in self.nbrs[cell]:
            near[nb] -= 1

    def _vplace(self, cell, p):
        """Light place for the threat-space search: cells, window codes, threats, pre sets and
        hash only (no score, neighbour or dead-window counts: the search never reads them, and
        every _vplace is undone by _vundo, or the position is reloaded after a timeout)."""
        if p == 1:
            E, P, Q, inc = self.EX, self.PX, self.QX, 1
        else:
            E, P, Q, inc = self.EO, self.PO, self.QO, self.B
        st, thr, pre, pre2, q = self.st, self.threats[0], self.pre, self.pre2, 3 - p
        for g in self.cwj[cell]:
            code = st[g]
            e = E[code]
            if e:
                if e == 1:
                    thr[p].add(g)
                elif e == 2:
                    thr[p].discard(g)
                elif e == 3:
                    thr[q].discard(g)
            f = P[code]
            if f:
                if f == 1:
                    pre[p].add(g)
                elif f == 2:
                    pre[p].discard(g)
                else:
                    pre[q].discard(g)
            f = Q[code]
            if f:
                if f == 1:
                    pre2[p].add(g)
                elif f == 2:
                    pre2[p].discard(g)
                else:
                    pre2[q].discard(g)
            st[g] = code + inc
        self.cells[cell] = p
        self.hash ^= self.zob[p][cell]

    def _vundo(self, cell, p):
        if p == 1:
            E, P, Q, inc = self.EX, self.PX, self.QX, 1
        else:
            E, P, Q, inc = self.EO, self.PO, self.QO, self.B
        st, thr, pre, pre2, q = self.st, self.threats[0], self.pre, self.pre2, 3 - p
        for g in self.cwj[cell]:
            code = st[g] - inc
            st[g] = code
            e = E[code]
            if e:
                if e == 1:
                    thr[p].discard(g)
                elif e == 2:
                    thr[p].add(g)
                elif e == 3:
                    thr[q].add(g)
            f = P[code]
            if f:
                if f == 1:
                    pre[p].discard(g)
                elif f == 2:
                    pre[p].add(g)
                else:
                    pre[q].add(g)
            f = Q[code]
            if f:
                if f == 1:
                    pre2[p].discard(g)
                elif f == 2:
                    pre2[p].add(g)
                else:
                    pre2[q].add(g)
        self.cells[cell] = 0
        self.hash ^= self.zob[p][cell]

    def doubles(self, p):
        """Cells where p would make two threats with different completion cells (needs tq). With
        no threat against p, playing one wins: the opponent cannot block both."""
        pre = self.pre[p]
        if len(pre) < 2:
            return []
        cells, wins, comp = self.cells, self.wins, {}
        for g in pre:
            a, b = [c for c in wins[g] if cells[c] == 0]
            comp.setdefault(a, set()).add(b)
            comp.setdefault(b, set()).add(a)
        return [c for c, done in comp.items() if len(done) >= 2]

    def defence(self, o, dd, p):
        """Moves for p against o's double-threat cells dd: every empty cell of o's pre windows
        through them (taking any of them breaks that double), plus p's own threat-making moves
        (they force o to answer first). Any other move lets o play a double and win."""
        cells, wins, dset = self.cells, self.wins, set(dd)
        out = set(dd)
        for g in self.pre[o]:
            e = [c for c in wins[g] if cells[c] == 0]
            if e[0] in dset or e[1] in dset:
                out.update(e)
        for g in self.pre[p]:
            out.update(c for c in wins[g] if cells[c] == 0)
        return out

    def threat_moves(self, p):
        """p's moves that make a four, or an open three (a double next move): fours first.
        Computed from the tracked windows, without playing the moves: every empty cell of a
        pre window makes a four; a cell of a pre2 window makes a double possible iff the pre
        windows it creates, together with the existing ones, give some empty cell two different
        completions (a double made only of existing windows would already have been played)."""
        cells, wins, pre2 = self.cells, self.wins, self.pre2[p]
        comp, fours = {}, []
        for g in self.pre[p]:
            a, b = [c for c in wins[g] if cells[c] == 0]
            for x, y in ((a, b), (b, a)):
                if x not in comp:
                    comp[x] = set()
                    fours.append(x)
                comp[x].add(y)
        threes, seen = [], set(comp)
        cwj = self.cwj
        for g in pre2:
            for m in wins[g]:
                if cells[m] or m in seen:
                    continue
                seen.add(m)
                new = {}
                for h in cwj[m]:
                    if h in pre2:
                        a, b = [c for c in wins[h] if cells[c] == 0 and c != m]
                        new.setdefault(a, set()).add(b)
                        new.setdefault(b, set()).add(a)
                for c, done in new.items():
                    if len(done | comp.get(c, done)) >= 2:
                        threes.append(m)
                        break
        return fours + threes

    def vct_attack(self, p, depth):
        """p to move: True if p can force a win with threats only (fours, open threes) within
        `depth` attacker moves. Exact when True; False means "not found"."""
        self.nodes += 1
        if (self.nodes & 255) == 0 and _now() > self.deadline:
            raise _Timeout
        o = 3 - p
        if self.threats[0][p]:
            self.vct_move = self.threat_cells(0, p)[0]
            return True                          # a five now
        key = self.hash ^ self.zob_vct[p]
        ent = self.vtt.get(key)
        if ent is not None:
            d0, won, mv0 = ent
            if won and depth >= d0:
                self.vct_move = mv0
                return True
            if not won and depth <= d0:
                return False
        fo = self.threat_cells(0, o)
        if len(fo) >= 2:
            return False
        if not fo:
            dd = self.doubles(p)
            if dd:
                self.vct_move = dd[0]
                return True                      # two fours next move: o blocks one at most
        if depth <= 0:
            return False
        for m in (fo if fo else self.threat_moves(p)):
            self._vplace(m, p)
            ok = self.vct_defend(o, depth - 1)
            self._vundo(m, p)
            if ok:
                self.vct_move = m
                self._vstore(key, depth, True, m)
                return True
        self._vstore(key, depth, False, None)
        return False

    def _vstore(self, key, depth, won, mv):
        if len(self.vtt) >= VTT_MAX:
            self.vtt.clear()
        old = self.vtt.get(key)
        if old is None or (won and (not old[1] or depth < old[0])) or (not won and not old[1] and depth > old[0]):
            self.vtt[key] = (depth, won, mv)

    def vct_iter(self, p, max_depth):
        """vct_attack with iterative deepening (short threat wins are found first); the cache
        carries the results between depths, moves and checks."""
        for d in range(2, max_depth + 1, 2):
            if self.vct_attack(p, d):
                return True
        return False

    def vct_defend(self, o, depth):
        """o to move after p's move: True if p still wins against every defence. A p move that
        threatened nothing counts as a failed attack (False)."""
        p = 3 - o
        if self.threats[0][o]:
            return False                         # o completes a five first
        fp = self.threat_cells(0, p)
        if len(fp) >= 2:
            return True
        if fp:
            replies = fp                         # o must block p's four
        else:
            dd = self.doubles(p)
            if not dd:
                return False
            replies = self.defence(p, dd, o)     # every move that can stop the double, plus o's fours
        for r in replies:
            self._vplace(r, o)
            ok = self.vct_attack(p, depth)
            self._vundo(r, o)
            if not ok:
                return False
        return True

    def threat_cells(self, j, p):
        cells, wins = self.cells, self.wins
        out = []
        for g in self.threats[j][p]:
            for c in wins[g]:
                if cells[c] == 0:
                    if c not in out:
                        out.append(c)
                    break
        return out

    def gen_moves(self, p, li, first=None, hot=(), cand=None):
        cells, near = self.cells, self.near
        if cand is not None:
            cand = [c for c in cand if cells[c] == 0]
        elif self.radius:
            cand = [i for i in range(self.N) if cells[i] == 0 and near[i]]
            if not cand:
                cand = [i for i in range(self.N) if cells[i] == 0]
        else:
            cand = [i for i in range(self.N) if cells[i] == 0]
        st, V, cw, B = self.st, self.V[li], self.cwg[li], self.B
        central, hist = self.central, self.hist[p]
        keyed = []
        for c in cand:
            s = 0
            for g in cw[c]:
                code = st[g]
                x, o = code % B, code // B
                if p == 2:
                    x, o = o, x
                if o == 0:
                    s += V[x + 1]
                if x == 0:
                    s += V[o + 1]
            keyed.append((c == first, c in hot, s, hist[c], central[c], c))
        keyed.sort(reverse=True)
        return [t[5] for t in keyed]

    def static(self, li):
        """Heuristic expected points for the root player, mixing the still-possible k."""
        tail = self.cum[self.nK] - self.cum[li]
        h = 0.0
        for j in range(li, self.nK):
            h += self.w[j] * self.score[j] / self.S[j]
        h /= tail
        if self.me == 2:
            h = -h
        # Monotone map into the open interval (0, 3) with neutral = draw value 1.0, so a
        # heuristic position can never look better than a proven win or worse than a loss.
        t = _tanh(h)
        return 1.0 + (1.95 * t if t > 0 else 0.95 * t)

    def child_value(self, mv, p, li, depth, alpha, beta):
        """Value of p playing mv (root-player points), handling the chance of an immediate win."""
        winp = 3.0 if p == self.me else 0.0
        j = self.place(mv, p)
        if j >= li:
            q = self.q_win(li, j)
            if j == self.nK - 1 or q >= 1.0 - 1e-12:
                v = winp
            else:
                lo = (alpha - q * winp) / (1.0 - q)
                hi = (beta - q * winp) / (1.0 - q)
                v = q * winp + (1.0 - q) * self.search(depth, lo, hi, 3 - p, j + 1)
        else:
            v = self.search(depth, alpha, beta, 3 - p, li)
        self.undo(mv, p)
        return v

    def search(self, depth, alpha, beta, p, li):
        self.nodes += 1
        # Clock check every 256 nodes: big-board nodes are slow, keep the overshoot small.
        if (self.nodes & 255) == 0 and _now() > self.deadline:
            raise _Timeout
        o = 3 - p
        last = self.nK - 1
        maxing = p == self.me
        winp, lossp = (3.0, 0.0) if maxing else (0.0, 3.0)
        if self.threats[last][p]:
            return winp
        if self.empties == 0 or self.mixed[li] == self.W[li]:
            return 1.0
        chance = self.threat_cells(li, p)
        certain_o = self.threat_cells(last, o)
        forced = None
        if certain_o:
            if len(certain_o) >= 2:
                if not chance:
                    return lossp
                forced = chance
            else:
                forced = certain_o + [c for c in chance if c != certain_o[0]]
        semi = None
        if forced is None and self.tq:
            if self.doubles(p):
                return winp          # a double threat now: the opponent can block only one
            dd = self.doubles(o)
            if dd and depth > -2:    # the opponent threatens one: only defences can hold (and
                semi = self.defence(o, dd, p)   # the horizon is extended, by at most 2 plies)
        if depth <= 0 and forced is None and semi is None:
            u = self.static(li)
            for c in chance:  # one-ply "capture" quiescence: take a chance at winning now
                j = self.place(c, p)
                self.undo(c, p)
                q = self.q_win(li, j)
                uc = q * winp + (1.0 - q) * u
                if (uc > u) if maxing else (uc < u):
                    u = uc
            return u

        key = self.hash ^ self.zob_li[li] ^ (self.zob_side if p == 2 else 0) ^ self.me_key
        ent = self.tt.get(key)
        tt_move = None
        a0, b0 = alpha, beta
        if ent is not None:
            edepth, flag, val, mv = ent
            tt_move = mv
            if edepth >= depth:
                if flag == EXACT:
                    return val
                if flag == LOWER and val >= beta:
                    return val
                if flag == UPPER and val <= alpha:
                    return val

        if forced is not None:
            moves, nd = forced, depth
        elif semi is not None:
            moves, nd = self.gen_moves(p, li, tt_move, (), semi), depth - 1
        else:
            hot = set(chance) | set(self.threat_cells(li, o))
            moves, nd = self.gen_moves(p, li, tt_move, hot), depth - 1

        best = -INF if maxing else INF
        best_move = moves[0]
        for mv in moves:
            v = self.child_value(mv, p, li, nd, alpha, beta)
            if maxing:
                if v > best:
                    best, best_move = v, mv
                    if v > alpha:
                        alpha = v
            else:
                if v < best:
                    best, best_move = v, mv
                    if v < beta:
                        beta = v
            if alpha >= beta:
                self.hist[p][mv] += depth * depth + 1
                break

        if best <= a0:
            flag = UPPER
        elif best >= b0:
            flag = LOWER
        else:
            flag = EXACT
        if len(self.tt) >= self.tt_cap:
            self.tt.clear()
        self.tt[key] = (depth, flag, best, best_move)
        return best

    def choose(self, me, li, time_limit):
        """Two-stage move choice. A preference search of PREF_TIME (its own table) picks the move,
        as an agent thinking that long would: a much longer search proves most lines drawn, every
        move then looks alike and it stops pressing, so the shorter view scores more against
        fallible opponents. The rest of the budget goes to a deeper safety search (separate
        table) that overrides the choice only if it finds a proven win the choice misses, or
        rates the choice VETO_DELTA below min(best value, draw).
        Boards from VG_MIN up (vg) add threat-space search: a forced win by fours and open threes
        is played at once; the chosen move is then checked not to give the opponent one (vct_guard,
        usually quick, so the safety search gets the time it leaves), and a move the safety search
        switches to is re-checked the same way."""
        start = _now()
        cells = list(self.cells)
        if self.vg:
            self.me, self.nodes, self.deadline = me, 0, start + min(VCT_TIME, time_limit * 0.1)
            try:
                if self.vct_iter(me, VCT_DEPTH):
                    self.info = {"depth": 0, "value": 3.0, "reason": "vct"}
                    return self.vct_move
            except _Timeout:
                pass
            self.load(cells)
        self.tt, self.tt_cap = self.tt_pref, self.cap_pref
        mv = self.best_move(me, li, min(PREF_TIME, time_limit * PREF_FRAC))
        v = self.info.get("value")
        if self.info["reason"] or v is None or v <= 1e-9 or v >= 3.0 - 1e-9:
            return mv            # forced, proven won or proven lost: a deeper look changes nothing
        recheck = 0.0
        if self.vg:
            mv = self.vct_guard(mv, me, li, cells, start + time_limit * VCT_GUARD)
            recheck = time_limit * (VCT_RECHECK if self.tq else 0.03)   # small boards: checks take ms
        self.load(cells)         # a timeout inside best_move or the guard leaves the state dirty
        self.tt, self.tt_cap = self.tt_safe, self.cap_safe
        try:
            res = self.safety(me, li, mv, start + time_limit - recheck)
        finally:
            self.tt, self.tt_cap = self.tt_pref, self.cap_pref
        self.info["nodes"] = self.nodes
        if res is not None:
            bv, best, vm, depth = res
            self.info.update(safety_depth=depth, safety_value=round(vm, 4))
            if (bv >= 3.0 - 1e-9 and vm < 3.0 - 1e-9) or vm < min(bv, 1.0) - VETO_DELTA:
                if self.vg and bv < 3.0 - 1e-9 and self.gives_threat_win(best, me, cells, start + time_limit):
                    self.info.update(veto_refused=1)     # the switch would hand over a threat win
                else:
                    self.info.update(veto=1)
                    mv = best
        return mv

    def gives_threat_win(self, m, me, cells, deadline):
        """vg boards: True if the opponent has a forced threat win after our move m (False if
        none is found in time). Reloads the position first."""
        self.load(cells)
        self.deadline = deadline
        try:
            self._vplace(m, me)
            return self.vct_iter(3 - me, VCT_DEPTH)
        except _Timeout:
            return False

    def vct_guard(self, mv, me, li, cells, deadline):
        """vg boards: keep mv unless the opponent then has a forced threat win. Otherwise try
        the cell where the opponent's own threat win starts (the natural block), then the cells
        that can stop a threat sequence (on the opponent's lines two or three stones short of
        five, or making a four of our own) in the preference search's order, then the rest,
        keeping the first after which it has none. If time runs out, play the best-ranked move
        not shown to lose: never mv once it is shown to lose, unless every move is."""
        o = 3 - me
        self.load(cells)
        self.deadline = deadline
        wins, hot = self.wins, set()
        for g in self.pre[o] | self.pre2[o] | self.pre[me]:
            hot.update(c for c in wins[g] if cells[c] == 0)
        ranked = [x for x in self.root_order if x != mv]
        ranked += [x for x in self.gen_moves(me, li) if x != mv and x not in ranked]
        order = [x for x in ranked if x in hot] + [x for x in ranked if x not in hot]
        shown = set()                     # moves after which the opponent has a threat win
        try:
            self._vplace(mv, me)
            lost = self.vct_iter(o, VCT_DEPTH)
            self._vundo(mv, me)
            if not lost:
                return mv
            shown.add(mv)
            if self.vct_iter(o, VCT_DEPTH) and self.vct_move != mv:
                order = [self.vct_move] + [x for x in order if x != self.vct_move]
            for m in order:
                self._vplace(m, me)
                lost = self.vct_iter(o, VCT_DEPTH)
                self._vundo(m, me)
                if not lost:
                    self.info.update(vct_guard=1)
                    return m
                shown.add(m)
        except _Timeout:
            pass
        rest = [x for x in order if x not in shown]
        if mv in shown and rest:
            self.info.update(vct_guard=2)
            return rest[0]
        return mv

    def safety(self, me, li, mv, deadline):
        """Root search to the deadline with mv searched first (exact value). Returns
        (best value, best move, value of mv, depth) of the deepest finished iteration, or None.
        Leaves the engine state dirty on its final timeout (no search follows)."""
        self.deadline = deadline
        chance = self.threat_cells(li, me)
        certain_o = self.threat_cells(self.nK - 1, 3 - me)
        hot = set(chance) | set(self.threat_cells(li, 3 - me)) | set(certain_o)
        moves = self.gen_moves(me, li, mv, hot)
        if certain_o:
            moves = [m for m in moves if m in set(certain_o) | set(chance)] or moves
        moves = [m for m in moves if m not in self.forbid] or moves
        if mv not in moves:
            moves.insert(0, mv)
        res = None
        for depth in range(1, self.empties + 1):
            try:
                vm = self.child_value(mv, me, li, depth - 1, -INF, INF)
                alpha, best = vm, mv
                for m in moves:
                    if m != mv:
                        v = self.child_value(m, me, li, depth - 1, alpha, INF)
                        if v > alpha:
                            alpha, best = v, m
            except _Timeout:
                break
            res = (alpha, best, vm, depth)
            if alpha >= 3.0 - 1e-9 or vm <= 1e-9:
                break        # a proven win exists, or the choice is proven lost: decided
        return res

    def best_move(self, me, li, time_limit):
        start = _now()
        self.deadline = start + time_limit
        self.me = me
        self.me_key = self.zob_me if me == 2 else 0
        self.nodes = 0
        o = 3 - me
        last = self.nK - 1
        self.info = {"depth": 0, "value": None, "reason": ""}
        self.root_order = []

        sure = self.threat_cells(last, me)
        if sure:
            self.info["reason"] = "win"
            return sure[0]
        chance = self.threat_cells(li, me)
        certain_o = self.threat_cells(last, o)
        if len(certain_o) == 1 and not chance:
            self.info["reason"] = "block"
            return certain_o[0]
        if self.empties == self.N:
            self.info["reason"] = "center"
            r, c = OPENING_MOVE.get((self.R, self.C, self.ks[-1]), (self.R // 2, self.C // 2))
            return r * self.C + c
        hot = set(chance) | set(self.threat_cells(li, o)) | set(certain_o)
        moves = self.gen_moves(me, li, None, hot)
        if certain_o:  # must block or gamble on a chance win
            moves = [m for m in moves if m in set(certain_o) | set(chance)] or moves
        moves = [m for m in moves if m not in self.forbid] or moves
        if len(moves) == 1:
            self.info["reason"] = "only"
            return moves[0]

        best = moves[0]
        vals = {}
        depth_done = 0
        p1_end = start + time_limit * TRAP_SPLIT
        for depth in range(1, self.empties + 1):
            partial = None
            cur = {}
            try:
                alpha = -INF
                for mv in moves:
                    v = self.child_value(mv, me, li, depth - 1, alpha, INF)
                    cur[mv] = v
                    if v > alpha:
                        alpha = v
                        partial = mv
            except _Timeout:
                if partial is not None:
                    best = partial
                break
            best, vals, depth_done = partial, cur, depth
            self.info.update(depth=depth, value=round(vals[best], 4))
            moves.sort(key=lambda m: (m == best, vals[m]), reverse=True)
            # A proven win, or every move proven lost: deeper search cannot change either.
            if vals[best] >= 3.0 - 1e-9 or vals[best] <= 1e-9:
                break
            if _now() > p1_end:
                break

        self.root_order = list(moves)    # best first (by the last finished iteration)
        # Phase 2 (only after a normal end of phase 1, with time left).
        if vals and _now() < start + time_limit * 0.8:
            bv = vals[best]
            cands, verify = [], True
            if bv <= 1e-9:
                # Every move loses against perfect play: keep the moves whose loss takes the
                # deepest search to prove, the least likely to be found by a fallible opponent.
                self.deadline = start + time_limit * 0.8
                cands, complete = self.resist(moves, me, li)
                best, verify = cands[0], False
                self.info.update(resist=len(cands), resist_depth=self.resist_depth)
                if not complete:
                    cands = []   # timed out: the engine state is dirty, no more search
            elif TRAP_EPS > 0 and depth_done >= 2 and bv < 3.0 - 1e-9:
                cands = [best] + [m for m in moves if m != best and vals.get(m, -INF) >= bv - TRAP_DELTA]
            # Among moves (near-)tied with the best, prefer the one that gives a fallible
            # opponent the most chances to go wrong: (1-eps)*min + eps*mean over replies.
            if TRAP_EPS > 0 and len(cands) > 1:
                self.deadline = start + time_limit * 0.92
                d2 = max(0, min(depth_done - 2, TRAP_MAX_DEPTH))
                scored = {}
                floor = bv - TRAP_DELTA
                try:
                    for m in cands:
                        # Root values of non-best moves are only upper bounds: verify each
                        # candidate really holds >= floor at full depth before trusting it.
                        if (verify and m != best
                                and self.child_value(m, me, li, depth_done - 1, floor, INF) < floor):
                            continue
                        vmin, vmean = self.reply_stats(m, me, li, d2)
                        scored[m] = (1.0 - TRAP_EPS) * vmin + TRAP_EPS * vmean
                except _Timeout:
                    pass
                if len(scored) > 1:
                    best = max(scored, key=lambda m: (scored[m], m == best))
                    self.info.update(trap=len(scored), trap_score=round(scored[best], 4))
        self.info["nodes"] = self.nodes
        return best

    def resist(self, moves, me, li):
        """Every move in `moves` loses against perfect play. Returns (survivors, complete): the
        moves whose loss needs the deepest search to prove, in `moves` order. Searched without
        the transposition table (deeper stored results would make losses look shallower), at
        increasing depth until one move is left or every move is proven lost. complete is
        False on a timeout (survivors are those of the last finished depth; the engine state
        is then dirty)."""
        alive, saved = list(moves), self.tt
        self.tt = _NoTable()
        self.resist_depth = 0
        try:
            for d in range(1, self.empties + 1):
                still = [m for m in alive if self.child_value(m, me, li, d - 1, 0.0, 1e-9) > 1e-9]
                if not still:
                    break        # all proven lost at this depth: they resist equally long
                alive = still
                self.resist_depth = d
                if len(alive) == 1:
                    break
        except _Timeout:
            return alive, False
        finally:
            self.tt = saved
        return alive, True

    def reply_stats(self, m, me, li, depth):
        """(min, mean) of our value over every opponent reply to m. Leaves state dirty on timeout."""
        o = 3 - me
        last = self.nK - 1
        j = self.place(m, me)
        q, li2 = 0.0, li
        if j >= li:
            q = self.q_win(li, j)
            if j == last or q >= 1.0 - 1e-12:
                self.undo(m, me)
                return 3.0, 3.0
            li2 = j + 1
        replies = self.gen_moves(o, li2)
        if not replies:
            self.undo(m, me)
            return 1.0, 1.0
        # Second opponent model: a "win/block" bot takes a certain win and blocks a certain
        # threat, otherwise plays anything. The trap score averages both models.
        # (Threat lists must be read here, while m is still on the board.)
        o_win = [r for r in self.threat_cells(last, o) if r in replies]
        my_thr = [r for r in self.threat_cells(last, me) if r in replies]
        rv = {r: self.child_value(r, o, li2, depth, -INF, INF) for r in replies}
        self.undo(m, me)
        vmin = min(rv.values())
        mean_any = sum(rv.values()) / len(rv)
        if o_win:
            mean_wb = rv[o_win[0]]
        elif my_thr:
            mean_wb = sum(rv[r] for r in my_thr) / len(my_thr)
        else:
            mean_wb = mean_any
        vmean = 0.5 * mean_any + 0.5 * mean_wb
        return q * 3.0 + (1 - q) * vmin, q * 3.0 + (1 - q) * vmean


# ---- move selection -------------------------------------------------------------
def _max_run(cells, R, C):
    best = 0
    for r in range(R):
        for c in range(C):
            v = cells[r * C + c]
            if not v:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                pr, pc = r - dr, c - dc
                if 0 <= pr < R and 0 <= pc < C and cells[pr * C + pc] == v:
                    continue  # not the start of a run
                n = 0
                rr, cc = r, c
                while 0 <= rr < R and 0 <= cc < C and cells[rr * C + cc] == v:
                    n += 1
                    rr += dr
                    cc += dc
                if n > best:
                    best = n
    return best


def _as_int(v):
    """v as an int if it is a whole number (4, 4.0, numpy ints), else None (bools, junk)."""
    if isinstance(v, bool):
        return None
    try:
        i = int(v)
        return i if i == v else None
    except Exception:
        return None


_ENGINES = {}
_ENGINE_LOCK = _Lock() if _Lock is not None else None   # the shared engine serves one call at a time
LAST_INFO = {}

# ---- classic 3x3: exact play ------------------------------------------------------
_L3 = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
_MM3, _EV3 = {}, {}


def _won3(b, p):
    return any(b[x] == p and b[y] == p and b[z] == p for x, y, z in _L3)


def _minimax3(b, p):
    """Exact value for X (1 win, 0 draw, -1 loss) with p to move; b is a tuple of 9 (0, 1 X, 2 O)."""
    key = (b, p)
    if key not in _MM3:
        if _won3(b, 1) or _won3(b, 2):
            v = 1 if _won3(b, 1) else -1
        elif 0 not in b:
            v = 0
        else:
            vals = [_minimax3(b[:i] + (p,) + b[i + 1:], 3 - p) for i in range(9) if b[i] == 0]
            v = max(vals) if p == 1 else min(vals)
        _MM3[key] = v
    return _MM3[key]


def _expect3(b, p, me):
    """Expected points for me (3 / 1 / 0) when me plays the safe moves best and the opponent
    follows the model mix of _models3."""
    key = (b, p, me)
    if key not in _EV3:
        if _won3(b, 1) or _won3(b, 2):
            v = 3.0 if _won3(b, me) else 0.0
        elif 0 not in b:
            v = 1.0
        elif p == me:
            v = max(_expect3(b[:i] + (p,) + b[i + 1:], 3 - p, me) for i in _safe3(b, p))
        else:
            v = sum(w * sum(pr * _expect3(b[:i] + (p,) + b[i + 1:], 3 - p, me) for pr, i in dist)
                    for w, dist in _models3(b, p, me))
        _EV3[key] = v
    return _EV3[key]


def _cells_winning3(b, p, empt):
    return [i for i in empt if _won3(b[:i] + (p,) + b[i + 1:], p)]


def _models3(b, p, me):
    """Fallible opponents (p to move) as [(weight, [(prob, cell)])]: uniformly random; "win, else
    block, else random"; and, when we are X, a textbook rule player (win, block, fork, block a
    fork cell, centre, opposite corner, corner, side) that falls for the opposite-corner trap.
    (As O that model never errs, so it would only distort the other two.)"""
    empt = [i for i in range(9) if b[i] == 0]

    def uni(xs):
        return [(1.0 / len(xs), i) for i in xs]

    rand = uni(empt)
    wins, blocks = _cells_winning3(b, p, empt), _cells_winning3(b, 3 - p, empt)
    sharp = wins or blocks
    greedy = [(1.0, sharp[0])] if sharp else rand
    if me == 2:
        return [(0.5, rand), (0.5, greedy)]
    rules = None
    if sharp:
        rules = uni(sharp)
    else:
        for q in (p, 3 - p):
            forks = [i for i in empt
                     if len(_cells_winning3(b[:i] + (q,) + b[i + 1:], q, [j for j in empt if j != i])) >= 2]
            if forks:
                rules = uni(forks)
                break
    if rules is None:
        opposite = [8 - c for c in (0, 2, 6, 8) if b[c] == 3 - p and b[8 - c] == 0]
        for group in ([4] if b[4] == 0 else [], opposite, [c for c in (0, 2, 6, 8) if b[c] == 0],
                      [c for c in (1, 3, 5, 7) if b[c] == 0]):
            if group:
                rules = uni(group)
                break
    return [(1 / 3, rand), (1 / 3, greedy), (1 / 3, rules)]


def _safe3(b, p):
    """Moves that keep the exact minimax value: never give up a draw (or a win)."""
    v0 = _minimax3(b, p)
    return [i for i in range(9) if b[i] == 0 and _minimax3(b[:i] + (p,) + b[i + 1:], 3 - p) == v0]


def _move3(cells, me):
    b = tuple(cells)
    # Round so that symmetric (equal) moves tie exactly; ties go to the lowest cell index.
    return max(_safe3(b, me), key=lambda i: (round(_expect3(b[:i] + (me,) + b[i + 1:], 3 - me, me), 9), -i))


def _belief_engine(R, C, ks, w):
    key = (R, C, tuple(ks), tuple(round(x, 9) for x in w))
    eng = _ENGINES.get(key)
    if eng is None:
        # One engine (and transposition table) at a time, so memory stays within TT_MAX
        # however many board configurations the tournament mixes.
        _ENGINES.clear()
        eng = _ENGINES[key] = BeliefEngine(R, C, ks, w)
    return eng


# ---- opening traps ---------------------------------------------------------------
# Early moves proven to lose by force (offline deep searches, opening_traps.py; O's first two
# moves on all draw configs up to 7x7, X's second move after our 5x5 k4 edge opening, and O's
# second move on 5x5 k4 after a non-centre X opening and our centre reply), which the move-time
# search cannot reliably see: key (board side, k, canonical stones (player, r, c) under the 8
# board symmetries) -> losing cells in canonical coordinates (flat index). Never played.
# First move as X when not the centre. 5x5 k4: the edge cell next to a corner. Against depth-limited
# searchers it wins more (8 s, X only: 324 vs 298 / 336 vs 7 zoo agents; 108 vs 86 / 144 vs minimax at
# depths 2-4 and alpha-beta at depths 2/4/5), with 0 losses in 225 games, incl. our own engine defending
# after each of the 24 O replies (11 wins, 13 draws), and 0 holes in an audit of its early moves. It is
# sharper for X than the centre (after 12 of 24 replies some X 2nd moves lose by force: those positions
# are in OPENING_TRAPS). Strategy stealing: X's first stone never hurts X.
OPENING_MOVE = {(5, 5, 4): (0, 1)}

OPENING_TRAPS = {
    (5, 4, ((1, 0, 0), (1, 2, 2), (2, 1, 1))): (9, 14, 21, 22, 24),
    (5, 4, ((1, 0, 0), (1, 2, 2), (2, 1, 3))): (4, 5, 14, 20, 22, 24),
    (5, 4, ((1, 0, 1),)): (0, 2, 3, 4, 10, 14, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 0, 2), (2, 2, 2))): (5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 0, 3), (2, 2, 2))): (5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 1, 0), (2, 2, 2))): (9, 14, 21, 22, 24),
    (5, 4, ((1, 0, 1), (1, 1, 2), (2, 2, 2))): (0, 2, 4, 5, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 1, 3), (2, 2, 2))): (2, 4, 5, 10, 11, 14, 15, 16, 17, 20, 21, 22),
    (5, 4, ((1, 0, 1), (1, 1, 4), (2, 2, 2))): (0, 2, 5, 10, 15, 20, 22, 23),
    (5, 4, ((1, 0, 1), (1, 2, 1), (2, 2, 2))): (5, 9, 10, 13, 14, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 2), (2, 1, 1))): (0, 2, 3, 4, 5, 8, 9, 10, 14, 15, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 2), (2, 1, 3))): (0, 2, 3, 4, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 2), (2, 3, 1))): (0, 2, 3, 4, 5, 8, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 2), (2, 3, 3))): (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 3), (2, 2, 2))): (0, 2, 4, 5, 10, 11, 14, 15, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 2, 4), (2, 2, 2))): (22,),
    (5, 4, ((1, 0, 1), (1, 3, 1), (2, 2, 2))): (10, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 3, 2), (2, 2, 2))): (0, 2, 10, 14, 15, 21, 22, 23),
    (5, 4, ((1, 0, 1), (1, 3, 3), (2, 2, 2))): (10, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (1, 3, 4), (2, 2, 2))): (0, 2, 5, 10, 14, 15, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 0, 3))): (2, 4),
    (5, 4, ((1, 0, 1), (2, 1, 1))): (0, 4, 5, 9, 10, 11, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 1, 2))): (0, 4, 9, 10, 11, 13, 14, 16, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 1, 3))): (0, 4, 5, 6, 9, 10, 11, 14, 17, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 2, 1))): (0, 4, 14, 15, 20, 23, 24),
    (5, 4, ((1, 0, 1), (2, 2, 2))): (0, 2, 4, 5, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 2, 3))): (4, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 3, 1))): (0, 4, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 3, 2))): (0, 4, 6, 10, 14, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 3, 3))): (0, 4, 7, 10, 11, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 1), (2, 4, 1))): (0, 4),
    (5, 4, ((1, 0, 1), (2, 4, 3))): (0, 4),
    (5, 4, ((1, 0, 2),)): (10, 14, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 2), (1, 1, 2), (2, 2, 2))): (10, 14, 15, 19, 22),
    (5, 4, ((1, 0, 2), (1, 2, 1), (2, 2, 2))): (14, 19, 22),
    (5, 4, ((1, 0, 2), (1, 2, 2), (2, 1, 1))): (5, 8, 9, 10, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 0, 2), (1, 2, 2), (2, 3, 1))): (5, 6, 8, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1),)): (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 1, 2), (2, 2, 2))): (0, 1, 2, 3, 4, 5, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 1, 3), (2, 2, 2))): (0, 1, 2, 3, 4, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 2, 2), (2, 1, 3))): (0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 2, 2), (2, 3, 3))): (0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 2, 3), (2, 2, 2))): (0, 1, 2, 3, 4, 5, 9, 10, 11, 14, 15, 16, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 1), (1, 3, 3), (2, 2, 2))): (0, 1, 2, 3, 4, 5, 8, 9, 10, 14, 15, 16, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 2),)): (0, 1, 2, 3, 4, 5, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 2), (1, 2, 1), (2, 2, 2))): (0, 1, 2, 3, 4, 5, 9, 10, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 2), (1, 2, 2), (2, 1, 1))): (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 2), (1, 2, 2), (2, 3, 1))): (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 1, 2), (1, 3, 2), (2, 2, 2))): (0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24),
    (5, 4, ((1, 2, 2),)): (0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14, 15, 17, 19, 20, 21, 22, 23, 24),
}


def _symmetry(t, n, r, c):
    if t & 4:
        r, c = c, r
    if t & 1:
        r = n - 1 - r
    if t & 2:
        c = n - 1 - c
    return r, c


def _trap_moves(cells, n, k):
    """Cells (flat indices) proven to lose in this early position, or an empty set."""
    stones = [(cells[i], i // n, i % n) for i in range(n * n) if cells[i]]
    if not stones or len(stones) > 3 or not OPENING_TRAPS:
        return set()
    best = None
    for t in range(8):
        key = tuple(sorted((p,) + _symmetry(t, n, r, c) for p, r, c in stones))
        if best is None or key < best[0]:
            best = (key, t)
    lost = OPENING_TRAPS.get((n, k, best[0]))
    if not lost:
        return set()
    t = best[1]
    return {r * n + c for r in range(n) for c in range(n)
            if _symmetry(t, n, r, c)[0] * n + _symmetry(t, n, r, c)[1] in lost}


def choose_move(board, player, time_limit=None, k_override=None):
    """Best move as (row, col). k_override: the given win length (board.win_length); it is
    used only if it is a whole number the board is consistent with (k_lo <= k <= board side),
    otherwise the search falls back to the prior over plausible win lengths."""
    t_call = _now()
    R = len(board)
    C = len(board[0]) if R else 0
    if _work is not None:              # no clock: about 0.4-2 s of real work per move here
        _work[1] = 0.02 * max(1.0, R * C / 49.0)
    me = 1 if player == "X" else 2
    opp = 3 - me
    sym = {" ": 0}
    sym["X" if me == 1 else "O"] = me
    cells = []
    for row in board:
        for v in row:
            cells.append(sym.get(v, opp) if v != " " else 0)

    k_hi = max(R, C)
    k_lo = min(max(MIN_K, _max_run(cells, R, C) + 1), k_hi)
    k = _as_int(k_override)
    if k is not None and not k_lo <= k <= k_hi:
        k = None

    tl = TIME_LIMIT if time_limit is None else time_limit
    if k is not None:
        ks, w, li0 = [k], [1.0], 0
    else:
        # Full prior (one engine + TT for the whole game); li0 skips k values already ruled out.
        full = {kk: x for kk, x in k_prior(max(R, C)).items() if MIN_K <= kk <= k_hi and x > 0}
        ks = sorted(full)
        w = [full[kk] for kk in ks]
        li0 = next((i for i, kk in enumerate(ks) if kk >= k_lo), None)
        if li0 is None:  # board already rules out every k we believed in
            ks, w, li0 = [k_lo], [1.0], 0

    LAST_INFO.clear()
    if R == 3 and C == 3 and ks == [3]:
        # Classic tic-tac-toe is solved exactly: draw-safe moves only, best against fallible play.
        LAST_INFO.update(reason="exact3", k=k, k_lo=k_lo, ks=ks)
        return divmod(_move3(cells, me), 3)
    # The shared engine (its tables persist across moves) serves one call at a time. A concurrent
    # call (a runner playing games in threads, or a timed-out call still finishing) gets a private
    # engine instead of corrupting the shared one.
    shared = _ENGINE_LOCK.acquire(blocking=False) if _ENGINE_LOCK is not None else True
    try:
        eng = _belief_engine(R, C, ks, w) if shared else BeliefEngine(R, C, ks, w)
        eng.load(cells)
        eng.forbid = _trap_moves(cells, R, ks[0]) if R == C and len(ks) == 1 else set()
        # The budget counts from the call: setup time (engine build, board scan) is included.
        cell = eng.choose(me, li0, tl - (_now() - t_call))
    finally:
        if shared and _ENGINE_LOCK is not None:
            _ENGINE_LOCK.release()
    LAST_INFO.update(eng.info, k=k, k_lo=k_lo, ks=ks[li0:])
    return divmod(cell, C)


def k_prior(n):
    """Fallback belief over the win length for an n-sized board, used only when the board
    carries no usable win_length. Tournament variants (assignment PDF): 3x3 with 3 in a row,
    4x4 or larger with 4 or more in a row (mostly 4). k = 3 keeps a small weight on bigger
    boards (the example runner's default is 5x5 with 3). Values the board already rules out
    are skipped at every move.
    """
    if n <= 3:
        return {3: 1.0}
    if n == 4:
        return {3: 0.1, 4: 0.9}
    if n == 5:
        return {3: 0.1, 4: 0.7, 5: 0.2}
    pri = {3: 0.1, 4: 0.6, 5: 0.15}
    pri[n] = pri.get(n, 0) + 0.15
    return pri


def _fallback(board):
    R = len(board)
    C = len(board[0]) if R else 0
    order = sorted(((r, c) for r in range(R) for c in range(C)),
                   key=lambda t: abs(t[0] - (R - 1) / 2) + abs(t[1] - (C - 1) / 2))
    for r, c in order:
        if board[r][c] == " ":
            return (r, c)
    return (0, 0)


def student_agent(board, player):
    """
    Receives: board (list of lists), player ('X' or 'O')
    Required symbols to win: board.win_length (board size: len(board))
    Must return: (row, col) of the chosen move
    Never raises; always returns a legal move as a plain (int, int). A board without a
    usable win_length (e.g. a plain list) is still played, with the fallback prior.
    Self-contained: if this function is ever run without the rest of its file (e.g. a platform
    that copies out just this function), it builds the full engine once from the copy of the
    code above that is embedded in it (added by build_submission.py), instead of playing weaker.
    """
    try:
        g = globals()
        if g.get("_AGENT_TAG") == "ttt-belief-engine" and "choose_move" in g:
            choose = g["choose_move"]                     # normal case: the whole file is loaded
        else:                                             # only this function is present
            try:
                import sys
                store = sys.modules                       # survives a namespace rebuilt per call
            except Exception:
                store = g
            held = store.get("_ttt_embedded_agent")
            if held is None:
                def _embedded_engine():
                    # EMBEDDED ENGINE: build_submission.py replaces this line and the next.
                    raise RuntimeError("the development copy has no embedded engine")
                try:
                    import types
                    held = types.ModuleType("_ttt_embedded_agent")
                except Exception:
                    held = type("_ttt_embedded_agent", (), {})()
                held.choose_move = _embedded_engine()
                store["_ttt_embedded_agent"] = held
            choose = held.choose_move
        r, c = choose(board, player, k_override=getattr(board, "win_length", None))
        r, c = int(r), int(c)
        if 0 <= r < len(board) and 0 <= c < len(board[r]) and board[r][c] == " ":
            return (r, c)
    except Exception:
        pass
    # Last resort, deliberately self-contained: the empty cell nearest the centre.
    try:
        R = len(board)
        empty = [(r, c) for r in range(R) for c in range(len(board[r])) if board[r][c] == " "]
        if empty:
            C = len(board[0])
            return min(empty, key=lambda t: abs(t[0] - (R - 1) / 2.0) + abs(t[1] - (C - 1) / 2.0))
    except Exception:
        pass
    return (0, 0)
