"""Invariant tests: incremental engine state must always equal a fresh rebuild."""
import importlib.util
import math
import os
import random
import sys
import time

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, HERE)
import agent  # noqa: E402
import ref_engine  # noqa: E402

# The official runner (the board it hands to agents is a Board: a list carrying .win_length).
_spec = importlib.util.spec_from_file_location("ttt_original", os.path.join(HERE, "tic_tac_toe_original.py"))
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def snapshot(e):
    return (list(e.cells), list(e.cnt[1]), list(e.cnt[2]), set(e.threats[1]), set(e.threats[2]),
            e.mixed, e.score, e.hash, e.empties, list(e.near))


def check_config(R, C, k, trials=300, seed=1):
    rnd = random.Random(seed)
    e = ref_engine.Engine(R, C, k)
    fresh = ref_engine.Engine(R, C, k)
    for _ in range(trials):
        e.load([0] * (R * C))
        stack = []
        p = 1
        for _ in range(rnd.randint(1, R * C)):
            empt = [i for i in range(R * C) if e.cells[i] == 0]
            if not empt:
                break
            c = rnd.choice(empt)
            stack.append((c, p, e.score))
            e.place(c, p)
            fresh.load(e.cells)
            assert snapshot(e) == snapshot(fresh), ("place mismatch", R, C, k)
            p = 3 - p
        while stack:
            c, p, sc = stack.pop()
            e.undo(c, p, sc)
            fresh.load(e.cells)
            assert snapshot(e) == snapshot(fresh), ("undo mismatch", R, C, k)


def test_threat_cells():
    e = ref_engine.Engine(3, 3, 3)
    e.load([0, 1, 1, 0, 2, 0, 0, 0, 2])   # X threatens row at 0, O threatens diagonal at 0
    assert e.threat_cells(1) == [0]
    assert e.threat_cells(2) == [0]
    e.load([1, 1, 0, 0, 2, 0, 0, 0, 2])   # diagonal blocked by X at 0
    assert e.threat_cells(1) == [2]
    assert e.threat_cells(2) == []


def bsnap(e):
    return (list(e.cells), list(e.st),
            [(set(t[1]), set(t[2])) for t in e.threats], list(e.mixed), list(e.score),
            e.hash, e.empties, list(e.near))


def check_belief(R, C, ks, trials=200, seed=2):
    rnd = random.Random(seed)
    w = [1.0] * len(ks)
    e = agent.BeliefEngine(R, C, ks, w)
    fresh = agent.BeliefEngine(R, C, ks, w)
    for _ in range(trials):
        e.load([0] * (R * C))
        stack = []
        p = 1
        for _ in range(rnd.randint(1, R * C)):
            empt = [i for i in range(R * C) if e.cells[i] == 0]
            if not empt:
                break
            c = rnd.choice(empt)
            # jfull must equal the largest ks[j] <= run length through c
            j = e.place(c, p)
            stack.append((c, p))
            fresh.load(e.cells)
            assert bsnap(e) == bsnap(fresh), ("belief place mismatch", R, C, ks)
            run = run_through(e.cells, R, C, c)
            exp = max([i for i, k in enumerate(ks) if k <= run], default=-1)
            assert j == exp, ("jfull", j, exp, run)
            p = 3 - p
        while stack:
            c, p = stack.pop()
            e.undo(c, p)
            fresh.load(e.cells)
            assert bsnap(e) == bsnap(fresh), ("belief undo mismatch", R, C, ks)


def run_through(cells, R, C, cell):
    r0, c0 = divmod(cell, C)
    v = cells[cell]
    best = 0
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            r, c = r0 + s * dr, c0 + s * dc
            while 0 <= r < R and 0 <= c < C and cells[r * C + c] == v:
                n += 1
                r += s * dr
                c += s * dc
        best = max(best, n)
    return best


def check_tq_incremental(n, k, trials=120, seed=31):
    """Double-threat bookkeeping (pre sets, tq place/undo) equals a fresh load after any sequence."""
    rnd = random.Random(seed)
    e = agent.BeliefEngine(n, n, [k], [1.0], tq=True)
    fresh = agent.BeliefEngine(n, n, [k], [1.0], tq=True)
    snap = lambda x: bsnap(x) + (set(x.pre[1]), set(x.pre[2]))
    for _ in range(trials):
        e.load([0] * (n * n))
        stack, p = [], 1
        for _ in range(rnd.randint(1, n * n)):
            empt = [i for i in range(n * n) if e.cells[i] == 0]
            if not empt:
                break
            c = rnd.choice(empt)
            e.place(c, p)
            stack.append((c, p))
            fresh.load(e.cells)
            assert snap(e) == snap(fresh), ("tq place mismatch", n, k)
            p = 3 - p
        while stack:
            c, p = stack.pop()
            e.undo(c, p)
            fresh.load(e.cells)
            assert snap(e) == snap(fresh), ("tq undo mismatch", n, k)


def test_long_lines():
    """k >= 17: a window can hold 16+ stones of one colour (more than 4 bits count). Fill a row with
    k-1 X stones (O elsewhere): incremental state == fresh load after every place and undo, the
    threat is seen, and choose_move blocks / wins (v39 and earlier raised IndexError here)."""
    for n, k in ((17, 17), (20, 20), (20, 17)):
        e = agent.BeliefEngine(n, n, [k], [1.0])
        fresh = agent.BeliefEngine(n, n, [k], [1.0])
        snap = (lambda x: bsnap(x) + (set(x.pre[1]), set(x.pre[2]))) if e.vg else bsnap
        e.load([0] * (n * n))
        stack = []
        for i in range(k - 1):
            for c, p in ((i, 1), ((n - 1) * n + (i * 3) % n if i % 2 else (n // 2) * n + i, 2)):
                if e.cells[c] == 0:
                    e.place(c, p)
                    stack.append((c, p))
                    fresh.load(e.cells)
                    assert snap(e) == snap(fresh), ("long-line place mismatch", n, k, i)
        assert e.threat_cells(0, 1) == [k - 1], ("threat of k-1 stones not seen", n, k, e.threat_cells(0, 1))
        board = [[" "] * n for _ in range(n)]
        for c in range(n * n):
            if e.cells[c]:
                board[c // n][c % n] = "X" if e.cells[c] == 1 else "O"
        agent._ENGINES.clear()
        assert agent.choose_move(board, "O", time_limit=0.5, k_override=k) == (0, k - 1)   # block
        agent._ENGINES.clear()
        assert agent.choose_move(board, "X", time_limit=0.5, k_override=k) == (0, k - 1)   # win
        while stack:
            c, p = stack.pop()
            e.undo(c, p)
            fresh.load(e.cells)
            assert snap(e) == snap(fresh), ("long-line undo mismatch", n, k)
    agent._ENGINES.clear()


def test_tq_exact(n, k, positions=30, seed=33):
    """With the double-threat rules forced on, full-depth values still equal the exact solver's
    (the rules only prune moves that lose and recognise wins that are real)."""
    rnd = random.Random(seed)
    checked = 0
    while checked < positions:
        cells = [0] * (n * n)
        p, ok = 1, True
        for _ in range(rnd.randint(2, n * n - 4)):
            c = rnd.choice([i for i in range(n * n) if cells[i] == 0])
            cells[c] = p
            if run_through(cells, n, n, c) >= k:
                ok = False
                break
            p = 3 - p
        if not ok:
            continue
        ref = ref_engine.Engine(n, n, k)
        ref.load(cells)
        ref.deadline, ref.nodes = float("inf"), 0
        ev = ref.negamax(n * n, -agent.INF, agent.INF, p, 0)
        expected = 3.0 if ev >= agent.MATE_T else (0.0 if ev <= -agent.MATE_T else 1.0)
        b = agent.BeliefEngine(n, n, [k], [1.0], tq=True)
        b.load(cells)
        b.me, b.me_key, b.deadline, b.nodes = p, (b.zob_me if p == 2 else 0), float("inf"), 0
        assert abs(b.search(n * n, -agent.INF, agent.INF, p, 0) - expected) < 1e-9, ("tq inexact", cells, p)
        checked += 1


def test_vct_sound(n, k, positions=60, seed=41):
    """Threat-space search: whenever it claims a forced win, an exact full-depth search agrees
    that its first move wins. Also checks the engine state is restored afterwards."""
    rnd = random.Random(seed)
    checked = found = 0
    while checked < positions:
        cells = [0] * (n * n)
        p, ok = 1, True
        for _ in range(rnd.randint(n * n // 3, n * n // 2)):
            c = rnd.choice([i for i in range(n * n) if cells[i] == 0])
            cells[c] = p
            if run_through(cells, n, n, c) >= k:
                ok = False
                break
            p = 3 - p
        if not ok:
            continue
        checked += 1
        e = agent.BeliefEngine(n, n, [k], [1.0], tq=True)
        e.load(cells)
        before = bsnap(e) + (set(e.pre[1]), set(e.pre[2]), set(e.pre2[1]), set(e.pre2[2]))
        e.me, e.nodes, e.deadline = p, 0, float("inf")
        if e.vct_iter(p, 6):
            found += 1
            f = agent.BeliefEngine(n, n, [k], [1.0])
            f.load(cells)
            f.me, f.me_key, f.deadline, f.nodes = p, (f.zob_me if p == 2 else 0), float("inf"), 0
            for d in range(1, n * n + 1):       # iterative deepening: a forced win is proven early
                v = f.child_value(e.vct_move, p, 0, d - 1, -agent.INF, agent.INF)
                if v >= 3.0 - 1e-9 or v <= 1e-9 or d > 2 * 6 + 2:
                    break
            assert v == 3.0, ("vct unsound", cells, p, e.vct_move, v)
        assert bsnap(e) + (set(e.pre[1]), set(e.pre[2]), set(e.pre2[1]), set(e.pre2[2])) == before
    assert found >= positions // 10, ("too few threat wins to test", found)


def test_single_k_agreement(n, k, positions=40, seed=3):
    """With one plausible k, belief values must match the exact engine's solved results."""
    rnd = random.Random(seed)
    checked = 0
    while checked < positions:
        cells = [0] * (n * n)
        p = 1
        ok = True
        for _ in range(rnd.randint(1, n * n - 2)):
            empt = [i for i in range(n * n) if cells[i] == 0]
            c = rnd.choice(empt)
            cells[c] = p
            if run_through(cells, n, n, c) >= k:
                ok = False
                break
            p = 3 - p
        if not ok:
            continue
        e = ref_engine.Engine(n, n, k)
        e.load(cells)
        e.deadline = float("inf")
        e.nodes = 0
        ev = e.negamax(n * n, -agent.INF, agent.INF, p, 0)
        b = agent.BeliefEngine(n, n, [k], [1.0])
        b.load(cells)
        b.me, b.me_key, b.deadline, b.nodes = p, 0, float("inf"), 0
        bv = b.search(n * n, -agent.INF, agent.INF, p, 0)
        expected = 3.0 if ev >= agent.MATE_T else (0.0 if ev <= -agent.MATE_T else 1.0)
        assert abs(bv - expected) < 1e-9, ("disagree", n, k, cells, p, ev, bv)
        checked += 1


def ref_value(cells, R, C, ks, w, p, li, me):
    """Brute-force expectimax over k-revelation (no pruning, no shortcuts)."""
    empt = [i for i in range(R * C) if cells[i] == 0]
    if not empt:
        return 1.0
    winp = 3.0 if p == me else 0.0
    tail = sum(w[li:])
    vals = []
    for c in empt:
        cells[c] = p
        run = run_through(cells, R, C, c)
        j = max([i for i, k in enumerate(ks) if k <= run], default=-1)
        if j >= li:
            q = sum(w[li:j + 1]) / tail
            if j == len(ks) - 1:
                v = winp
            else:
                v = q * winp + (1 - q) * ref_value(cells, R, C, ks, w, 3 - p, j + 1, me)
        else:
            v = ref_value(cells, R, C, ks, w, 3 - p, li, me)
        cells[c] = 0
        vals.append(v)
    return max(vals) if p == me else min(vals)


def test_belief_vs_reference(n=4, ks=(3, 4), w=(0.4, 0.6), positions=25, seed=5):
    rnd = random.Random(seed)
    checked = 0
    while checked < positions:
        cells = [0] * (n * n)
        p = 1
        ok = True
        for _ in range(rnd.randint(7, n * n - 2)):
            empt = [i for i in range(n * n) if cells[i] == 0]
            c = rnd.choice(empt)
            cells[c] = p
            if run_through(cells, n, n, c) >= ks[-1]:
                ok = False
                break
            p = 3 - p
        if not ok:
            continue
        mr = max(run_through(cells, n, n, i) for i in range(n * n) if cells[i]) if any(cells) else 0
        li = next((i for i, k in enumerate(ks) if k > mr), None)
        if li is None:
            continue
        for me in (p, 3 - p):  # value from either root perspective
            b = agent.BeliefEngine(n, n, list(ks), list(w))
            b.load(cells)
            b.me, b.me_key, b.deadline, b.nodes = me, (b.zob_me if me == 2 else 0), float("inf"), 0
            bv = b.search(n * n, -agent.INF, agent.INF, p, li)
            rv = ref_value(list(cells), n, n, list(ks), list(w), p, li, me)
            assert abs(bv - rv) < 1e-9, ("belief != reference", cells, p, li, me, bv, rv)
        checked += 1


def test_value_range(seed=11, trials=60):
    """Every belief value is expected points: within [0, 3], heuristics strictly inside."""
    import time as _t
    rnd = random.Random(seed)
    for _ in range(trials):
        n = rnd.choice([4, 5, 6])
        ks = [k for k in (3, 4, 5, 6) if k <= n]
        cells = [0] * (n * n)
        p = 1
        for _ in range(rnd.randint(0, n * n // 2)):
            empt = [i for i in range(n * n) if cells[i] == 0]
            c = rnd.choice(empt)
            cells[c] = p
            if run_through(cells, n, n, c) >= 3:
                cells[c] = 0
                break
            p = 3 - p
        b = agent.BeliefEngine(n, n, ks, [1.0] * len(ks))
        b.load(cells)
        b.me = rnd.choice([1, 2])
        b.me_key, b.nodes, b.deadline = 0, 0, _t.perf_counter() + 5
        s = b.static(0)
        assert 0.0 < s < 3.0, s
        v = b.search(2, -agent.INF, agent.INF, p, 0)
        assert 0.0 <= v <= 3.0, v


def proof_depth(n, k, cells, me, m):
    """Smallest depth at which a full-window search with no transposition table proves that
    `me` playing m loses (value 0), or None."""
    e = agent.BeliefEngine(n, n, [k], [1.0])
    e.load(cells)
    e.me, e.me_key, e.deadline, e.nodes = me, (e.zob_me if me == 2 else 0), float("inf"), 0
    e.tt = agent._NoTable()
    for d in range(1, n * n + 1):
        if e.child_value(m, me, 0, d - 1, -agent.INF, agent.INF) <= 1e-9:
            return d
    return None


# Lost positions (n, k, side to move, board) where the moves' proof depths differ and only one or
# two moves resist longest. Found by random search; v13 picked a faster-losing move in 6 of 8.
RESIST_CASES = [
    (4, 3, 2, "OX..X..........."), (5, 3, 2, "OX...X..................."),
    (5, 4, 1, "X..X....O..O....OX......."), (5, 4, 1, "..X..O.....OO...O...X..XX"),
    (5, 4, 2, "..O.X..X...X.X.O.O......."), (5, 4, 1, "..O......XXO....O.....X.."),
    (5, 4, 2, "O.O...XX..X........X....O"), (4, 4, 2, ".X..O.XOOXXO...X"),
]


def test_resist():
    """In a lost position the agent plays a move whose loss takes the deepest search to prove."""
    for n, k, p, s in RESIST_CASES:
        cells = [".XO".index(ch) for ch in s]
        depth = {m: proof_depth(n, k, cells, p, m) for m in range(n * n) if cells[m] == 0}
        assert None not in depth.values(), ("position not lost", s)
        b = agent.BeliefEngine(n, n, [k], [1.0])
        b.load(cells)
        mv = b.best_move(p, 0, 10.0)
        assert depth[mv] == max(depth.values()), ("resist", s, p, mv, depth, b.info)


def test_choose_reloads_state():
    """The safety stage must start from the real position, even when the preference stage was
    cut off mid-search (a timeout leaves the incremental state dirty)."""
    class Dirty(agent.BeliefEngine):
        def best_move(self, me, li, tl):
            mv = super().best_move(me, li, tl)
            spare = next(c for c in range(self.N) if self.cells[c] == 0 and c != mv)
            self.place(spare, 3 - me)          # what a timeout leaves behind
            return mv

        def safety(self, me, li, mv, deadline):
            fresh = agent.BeliefEngine(self.R, self.C, self.ks, self.w)
            fresh.load(self.real)
            assert bsnap(self) == bsnap(fresh), "safety stage started from a dirty state"
            self.checked = True
            return super().safety(me, li, mv, deadline)

    n, k = 5, 4
    cells = [0] * (n * n)
    for m in "X22 O31 X14 O32".split():          # X to move, unclear position: stage 2 runs
        cells[int(m[1]) * n + int(m[2])] = 1 if m[0] == "X" else 2
    e = Dirty(n, n, [k], [1.0])
    e.load(cells)
    e.real, e.checked = list(cells), False
    mv = e.choose(1, 0, 1.0)
    assert e.checked and cells[mv] == 0, (e.checked, mv, e.info)


def test_safety_veto():
    """If the preference stage proposes a losing move, the safety stage must override it."""
    class Blunder(agent.BeliefEngine):
        def best_move(self, me, li, tl):
            self.me, self.me_key, self.nodes = me, (self.zob_me if me == 2 else 0), 0
            self.info = {"depth": 3, "value": 1.0, "reason": ""}
            return 4                            # (0, 4): ignores X's threat at (2, 3)

    n, k = 5, 4
    cells = [0] * (n * n)
    for m in "X20 O00 X21 O44 X22".split():    # O to move; X wins at (2, 3) unless O blocks
        cells[int(m[1]) * n + int(m[2])] = 1 if m[0] == "X" else 2
    e = Blunder(n, n, [k], [1.0])
    e.load(cells)
    mv = e.choose(2, 0, 1.0)
    assert mv == 2 * n + 3 and e.info.get("veto") == 1, (mv, e.info)


def test_vct_guard():
    """Big-board guard (v31): a move that gives the opponent a forced threat win is replaced by
    one that doesn't, and if time runs out after the move was shown to lose, the guard plays a
    move not shown to lose instead of falling back to it. (9x9 k5 position from a logged game:
    v30's warm engine timed out in the guard and played the losing (2, 5).)"""
    n, k = 9, 5
    cells = [0] * (n * n)
    for m in "X44 O55 X53 O35 X62 O46 X64 O24 X13".split():   # O to move
        cells[int(m[1]) * n + int(m[2])] = 1 if m[0] == "X" else 2
    bad = 2 * n + 5

    def x_wins_after(m):
        f = agent.BeliefEngine(n, n, [k], [1.0])
        f.load(cells)
        f.place(m, 2)
        f.nodes, f.deadline = 0, time.perf_counter() + 120
        return f.vct_iter(1, agent.VCT_DEPTH)

    assert x_wins_after(bad)
    e = agent.BeliefEngine(n, n, [k], [1.0])
    e.load(cells)
    e.info, e.root_order, e.nodes = {}, [], 0
    mv = e.vct_guard(bad, 2, 0, cells, time.perf_counter() + 120)
    assert mv != bad and e.info.get("vct_guard") == 1 and not x_wins_after(mv), (divmod(mv, n), e.info)

    calls = []

    def short(p, depth, _real=e.vct_iter):   # time runs out right after mv was shown to lose
        calls.append(p)
        if len(calls) <= 2:
            return _real(p, depth)
        raise agent._Timeout

    e.vtt.clear()
    e.vct_iter = short
    e.info = {}
    mv = e.vct_guard(bad, 2, 0, cells, time.perf_counter() + 120)
    assert mv != bad and e.info.get("vct_guard") == 2, (divmod(mv, n), e.info)


def test_big_board_choice():
    """Big boards (v34 order): the threat guard checks the preference stage's move first, so a
    move ignoring the opponent's four is replaced by the block before the safety search runs."""
    class Blunder(agent.BeliefEngine):
        def best_move(self, me, li, tl):
            self.me, self.me_key, self.nodes = me, (self.zob_me if me == 2 else 0), 0
            self.info = {"depth": 3, "value": 1.0, "reason": ""}
            self.root_order = []
            return 8                            # (0, 8): ignores X's four on row 4

    n, k = 9, 5
    cells = [0] * (n * n)
    for m in "X41 O40 X42 O00 X43 O88 X44".split():     # O to move; X makes five at (4, 5) unless blocked
        cells[int(m[1]) * n + int(m[2])] = 1 if m[0] == "X" else 2
    e = Blunder(n, n, [k], [1.0])
    assert e.tq
    e.load(cells)
    t = time.perf_counter()
    mv = e.choose(2, 0, 2.0)
    assert mv == 4 * n + 5 and e.info.get("vct_guard") == 1, (divmod(mv, n), e.info)
    assert time.perf_counter() - t < 2.2


def test_small_board_guard():
    """Boards VG_MIN..8: threat-space win and guard on, alpha-beta search unchanged (no tq rules). In
    this 8x8 k5 game (v35 lost it to gomo~1, seed 2013) our O23 at ply 16 lets X win by threats: X16
    is a split three two cells from every stone, a move the radius-1 search never generates. (3,4) is
    the only move without an X threat win."""
    if not agent.VG_MIN or agent.VG_MIN > 8:
        return
    cells = [0] * 64
    for m in "X44 O33 X35 O53 X43 O42 X24 O64 X31 O45 X13 O46 X22 O04 X14".split():
        cells[int(m[1]) * 8 + int(m[2])] = 1 if m[0] == "X" else 2
    e = agent.BeliefEngine(8, 8, [5], [1.0])
    assert e.vg and not e.tq
    e.load(cells)
    e.me, e.nodes, e.root_order, e.info = 2, 0, [], {}
    mv = e.vct_guard(2 * 8 + 3, 2, 0, cells, time.perf_counter() + 30)
    assert mv == 3 * 8 + 4, ("guard kept a losing move", divmod(mv, 8))
    print("small-board threat guard ok")


def test_concurrent_calls(seed=21):
    """Threads calling the agent at the same time (a threaded tournament runner) must not corrupt
    each other: every call returns a legal move for its own board, nothing raises, the lock ends
    up free. Mid-game positions of one size, so every call searches its full budget."""
    import threading
    rnd = random.Random(seed)
    jobs = [live_game(rnd, 7, 5, 18)[0].board for _ in range(6)]
    out, errors = [None] * len(jobs), []

    def work(i):
        try:
            out[i] = agent.choose_move(jobs[i], "X", time_limit=0.6, k_override=5)
        except Exception as e:                  # noqa: BLE001 (the test reports any failure)
            errors.append(repr(e))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert not agent._ENGINE_LOCK.locked()
    for b, mv in zip(jobs, out):
        assert mv is not None and b[mv[0]][mv[1]] == " ", ("concurrent call returned an illegal move", mv)


def test_exact3():
    """Classic 3x3: in every reachable position (either side to move), the agent's move keeps the
    exact game value (independent minimax here), and it is legal. Exhaustive."""
    from functools import lru_cache
    lines = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))

    def won(b):
        return next((b[x] for x, y, z in lines if b[x] != " " and b[x] == b[y] == b[z]), None)

    @lru_cache(None)
    def value(b, p):            # +1 if p (to move) wins with perfect play, 0 draw, -1 loss
        if won(b):
            return -1           # the previous player just won
        if " " not in b:
            return 0
        q = "O" if p == "X" else "X"
        return max(-value(b[:i] + p + b[i + 1:], q) for i in range(9) if b[i] == " ")

    seen, stack, checked = set(), [" " * 9], 0
    while stack:
        b = stack.pop()
        if b in seen or won(b) or " " not in b:
            continue
        seen.add(b)
        for p in ("X", "O"):    # also the "wrong" side to move (forfeited turns)
            board = runner.Board([list(b[0:3]), list(b[3:6]), list(b[6:9])])
            board.win_length = 3
            r, c = agent.student_agent(board, p)
            i = 3 * r + c
            q = "O" if p == "X" else "X"
            assert b[i] == " " and -value(b[:i] + p + b[i + 1:], q) == value(b, p), (b, p, (r, c))
            checked += 1
        turn = "X" if b.count("X") == b.count("O") else "O"
        stack.extend(b[:i] + turn + b[i + 1:] for i in range(9) if b[i] == " ")
    assert checked > 8000, checked


def test_opening_traps():
    """Opening moves proven to lose (OPENING_TRAPS) are never played: for every entry under all 8
    board symmetries the lookup returns exactly the mapped losing cells, and (for two of the
    symmetries) the agent's move avoids them."""
    assert agent.OPENING_TRAPS, "empty opening-trap table"
    agent.TIME_LIMIT = 0.3
    for (n, k, stones), lost in agent.OPENING_TRAPS.items():
        for t in range(8):
            moved = [(p,) + agent._symmetry(t, n, r, c) for p, r, c in stones]
            cells = [0] * (n * n)
            for p, r, c in moved:
                cells[r * n + c] = p
            expected = {agent._symmetry(t, n, i // n, i % n)[0] * n + agent._symmetry(t, n, i // n, i % n)[1]
                        for i in lost}
            assert agent._trap_moves(cells, n, k) == expected, (n, k, stones, t)
            if t in (0, 5):
                board = runner.Board([["XO"[cells[r * n + c] - 1] if cells[r * n + c] else " " for c in range(n)]
                                      for r in range(n)])
                board.win_length = k
                side = "O" if sum(1 for p in cells if p == 1) > sum(1 for p in cells if p == 2) else "X"
                r, c = agent.student_agent(board, side)
                assert board[r][c] == " " and r * n + c not in expected, (n, k, stones, t, (r, c))


def live_game(rnd, n, k, moves):
    """Runner game (size n, win length k) after up to `moves` random moves, none completing k."""
    game = runner.TicTacToe(size=n, win_length=k)
    p = "X"
    for _ in range(moves):
        empt = [(r, c) for r in range(n) for c in range(n) if game.board[r][c] == " "]
        if len(empt) <= 1:
            break
        r, c = rnd.choice(empt)
        game.board[r][c] = p
        if game.check_winner():
            game.board[r][c] = " "
            break
        p = "O" if p == "X" else "X"
    return game, p


def test_agent_contract(seed=9, trials=120):
    """student_agent called like the runner: always a legal (int, int), never mutates the board,
    respects time, and searches with the board's win_length."""
    import time as _t
    rnd = random.Random(seed)
    agent.TIME_LIMIT = 0.2
    for t in range(trials):
        n = rnd.choice([3, 4, 5, 6, 7])
        k = 3 if n == 3 else rnd.choice([3] + list(range(4, n + 1)))
        game, p = live_game(rnd, n, k, rnd.randint(0, n * n - 1))
        b = game.board
        if t % 10 == 0:
            p = "O" if p == "X" else "X"   # wrong side to move (e.g. after a forfeited turn)
        snap = [row[:] for row in b]
        t0 = _t.perf_counter()
        mv = agent.student_agent(b, p)
        dt = _t.perf_counter() - t0
        assert b == snap and b.win_length == k, "board mutated"
        assert type(mv) is tuple and len(mv) == 2 and all(type(v) is int for v in mv), mv
        assert b[mv[0]][mv[1]] == " ", ("illegal move", mv)
        assert dt < 0.2 * 1.5 + 0.2, ("too slow", dt, n)
        assert agent.LAST_INFO.get("k") == k, ("board.win_length not used", k, agent.LAST_INFO)
    # Many board configurations were played: still one engine, so memory stays within TT_MAX.
    assert len(agent._ENGINES) == 1, len(agent._ENGINES)

    # The given win length decides: on 4x4, two X in a row win now if k = 3 ...
    g = runner.TicTacToe(size=4, win_length=3)
    for r, c, p in ((1, 1, "X"), (3, 0, "O"), (1, 2, "X"), (3, 3, "O")):
        g.board[r][c] = p
    assert agent.student_agent(g.board, "X") in ((1, 0), (1, 3)) and agent.LAST_INFO["reason"] == "win"
    # ... and on 5x5 with k = 4, O must block the only end of X's three.
    g = runner.TicTacToe(size=5, win_length=4)
    for r, c, p in ((2, 0, "X"), (0, 0, "O"), (2, 1, "X"), (4, 4, "O"), (2, 2, "X")):
        g.board[r][c] = p
    assert agent.student_agent(g.board, "O") == (2, 3) and agent.LAST_INFO["reason"] == "block"

    # No usable win_length (plain list, junk, or a value the board contradicts): still a legal
    # move, searched with the fallback prior. A whole-number float is accepted.
    base = [[" "] * 5 for _ in range(5)]
    base[2][1] = base[2][2] = base[2][3] = "X"     # a live run of 3 rules out k = 3
    base[0][0] = base[4][4] = "O"
    cases = [([row[:] for row in base], None)]
    for wl in (None, "4", 2, 3, 0, -1, 99, True, 4.5, float("nan"), object(), 4.0):
        b = runner.Board(row[:] for row in base)
        b.win_length = wl
        cases.append((b, 4 if wl == 4.0 else None))
    for b, k in cases:
        mv = agent.student_agent(b, "O")
        assert b[mv[0]][mv[1]] == " " and agent.LAST_INFO.get("k") == k, (getattr(b, "win_length", "-"), mv)

    # odd inputs must still produce a legal move
    weird = [["X", " ", "?"], [" ", "o", " "], ["O", " ", "X"]]
    mv = agent.student_agent(weird, "O")
    assert weird[mv[0]][mv[1]] == " "
    one = [["X", "O", "X"], ["O", "X", "O"], ["O", "X", " "]]
    assert agent.student_agent(one, "O") == (2, 2)


def test_isolated_function():
    """If only student_agent's source were copied into another file, it must still return legal moves."""
    import inspect
    ns = {}
    exec(inspect.getsource(agent.student_agent), ns)
    cases = [([["X", " ", "O"], [" ", "X", " "], ["O", " ", " "]], "O"),
             ([[" "] * 5 for _ in range(5)], "X"),
             (runner.TicTacToe(size=6, win_length=4).board, "O")]
    for b, p in cases:
        mv = ns["student_agent"](b, p)
        assert type(mv) is tuple and len(mv) == 2 and b[mv[0]][mv[1]] == " ", mv


def test_embedded_engine():
    """The built submission's student_agent run alone (exec'd from its source into an empty
    namespace, as a platform copying out just the function would) builds the embedded engine
    and plays exactly like the full agent: exact 3x3 opening (a corner, where the last-resort
    fallback would take the centre), a forced block and an immediate win on 7x7 k5."""
    import build_submission
    text, version = build_submission.build_text()
    path = os.path.join(HERE, "runs", "_embedded_check.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    sys.modules.pop("_ttt_embedded_agent", None)
    try:
        alone = build_submission.isolated_agent(path)
        assert "choose_move" not in alone.__globals__
        b3 = runner.TicTacToe(size=3, win_length=3).board
        assert alone(b3, "X") == agent.student_agent(b3, "X") == (0, 0)
        assert "_ttt_embedded_agent" in sys.modules
        g = runner.TicTacToe(size=7, win_length=5)
        for p, r, c in (("X", 3, 1), ("O", 0, 0), ("X", 3, 2), ("O", 0, 6), ("X", 3, 3), ("O", 6, 6), ("X", 3, 4)):
            g.make_move(r, c, p)                   # X has four in row 3: (3, 0) or (3, 5) must be taken
        assert alone(g.board, "O") in ((3, 0), (3, 5))
        g.make_move(3, 0, "O")
        assert alone(g.board, "X") == (3, 5)       # the other end wins at once
    finally:
        sys.modules.pop("_ttt_embedded_agent", None)
        os.remove(path)



def test_embedded_no_imports():
    """The tournament runs only student_agent and cannot guarantee imports: with math, random,
    threading, sys, types and even time all failing to import, the function alone still builds its
    full engine (built-in replacements; a work-counting clock) and plays like the full agent, caching
    it in its own namespace, and a 10x10 move still takes only a few seconds."""
    import ast
    import builtins
    import build_submission
    text, version = build_submission.build_text()
    fn = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "student_agent")
    src = ast.get_source_segment(text, fn)
    blocked = {"math", "random", "threading", "sys", "types", "time"}
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError("blocked: " + name)
        return real_import(name, *args, **kwargs)
    bi = dict(vars(builtins))
    bi["__import__"] = guarded
    ns = {"__builtins__": bi}
    exec(compile(src, "student_agent_alone", "exec"), ns)
    alone = ns["student_agent"]
    sys.modules.pop("_ttt_embedded_agent", None)
    b3 = runner.TicTacToe(size=3, win_length=3).board
    assert alone(b3, "X") == (0, 0)
    g = runner.TicTacToe(size=7, win_length=5)
    for p, r, c in (("X", 3, 1), ("O", 0, 0), ("X", 3, 2), ("O", 0, 6), ("X", 3, 3), ("O", 6, 6), ("X", 3, 4)):
        g.make_move(r, c, p)
    assert alone(g.board, "O") in ((3, 0), (3, 5))
    g.make_move(3, 0, "O")
    assert alone(g.board, "X") == (3, 5)
    assert "_ttt_embedded_agent" in ns and "_ttt_embedded_agent" not in sys.modules
    g = runner.TicTacToe(size=10, win_length=5)
    for p, r, c in (("X", 5, 5), ("O", 6, 6), ("X", 5, 6), ("O", 6, 5), ("X", 6, 4), ("O", 5, 4)):
        g.make_move(r, c, p)
    t0 = time.perf_counter()
    r, c = alone(g.board, "X")
    assert g.board[r][c] == " " and time.perf_counter() - t0 < 6.0, ("no-clock move too slow", time.perf_counter() - t0)
    # the replacements themselves: tanh agrees with math.tanh, the key generator gives distinct 64-bit keys
    mod = {"__builtins__": bi, "__name__": "agent_no_imports"}
    exec(compile(open(os.path.join(HERE, "agent.py"), encoding="utf-8").read(), "agent.py", "exec"), mod)
    assert mod["_Lock"] is None and mod["_ENGINE_LOCK"] is None and mod["_work"] is not None
    for x in (-30.0, -3.0, -0.5, 0.0, 1e-6, 0.7, 2.5, 30.0):
        assert abs(mod["_tanh"](x) - math.tanh(x)) < 1e-12, x
    keys = [mod["_Random"](7).getrandbits(64) for _ in range(1)] + [mod["_Random"](7 + i).getrandbits(64) for i in range(1, 500)]
    assert len(set(keys)) == 500 and all(0 <= k < 2 ** 64 for k in keys)
    print("student_agent alone without math/random/threading/sys/types/time ok")

if __name__ == "__main__":
    for cfg in [(3, 3, 3), (4, 4, 3), (4, 4, 4), (5, 5, 3), (5, 5, 4), (6, 6, 4), (5, 7, 4)]:
        check_config(*cfg)
        print("ok", cfg)
    test_threat_cells()
    for R, C, ks in [(4, 4, [3, 4]), (5, 5, [3, 4, 5]), (6, 6, [3, 4, 5, 6])]:
        check_belief(R, C, ks)
        print("ok belief", (R, C, ks))
    test_single_k_agreement(3, 3)
    test_single_k_agreement(4, 4, positions=15)
    test_single_k_agreement(4, 3, positions=15)
    print("single-k agreement ok")
    for n, k in ((5, 3), (6, 4), (9, 5)):
        check_tq_incremental(n, k, trials=60 if n < 9 else 15)
    test_long_lines()
    print("long lines (k >= 17) ok")
    test_tq_exact(4, 3)
    test_tq_exact(4, 4, positions=10)
    test_tq_exact(5, 4, positions=3, seed=35)
    print("double-threat rules: incremental state and exact values ok")
    test_vct_sound(5, 4)
    test_vct_sound(6, 4, positions=40, seed=42)
    test_vct_sound(7, 5, positions=40, seed=43)
    print("threat-space search: every claimed win verified exactly ok")
    test_belief_vs_reference()
    test_belief_vs_reference(ks=(3, 4), w=(0.7, 0.3), seed=6)
    print("belief search matches brute-force expectimax")
    test_value_range()
    print("value range ok")
    test_resist()
    print("resist (longest defence when lost) ok")
    test_choose_reloads_state()
    test_safety_veto()
    print("two-stage choice: real position, veto of a losing choice ok")
    test_vct_guard()
    test_big_board_choice()
    test_small_board_guard()
    print("threat guard: replaces a losing move, never falls back to it on timeout ok")
    test_concurrent_calls()
    print("concurrent calls from threads ok")
    test_exact3()
    print("exact 3x3: every reachable position keeps the game value ok")
    test_opening_traps()
    print("opening traps: never played, under all symmetries ok")
    test_agent_contract()
    print("agent contract ok")
    test_isolated_function()
    test_embedded_engine()
    test_embedded_no_imports()
    print("student_agent alone (embedded engine) plays like the full agent ok")
    print("isolated student_agent ok")
    print("all invariants hold")
