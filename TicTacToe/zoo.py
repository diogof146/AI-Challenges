"""Opponent zoo. Each factory returns agent(board, player) -> (row, col).

`k` is the win length the opponent *believes* in; the harness passes the true k
for k-aware opponents, or a wrong guess to simulate groups that hardcode it.
Independent from agent.py on purpose, so bugs don't cancel out.
"""
import os
import random

DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def empties(board):
    return [(r, c) for r in range(len(board)) for c in range(len(board[0])) if board[r][c] == " "]


def lines(n_rows, n_cols, k):
    out = []
    for r in range(n_rows):
        for c in range(n_cols):
            for dr, dc in DIRS:
                er, ec = r + dr * (k - 1), c + dc * (k - 1)
                if 0 <= er < n_rows and 0 <= ec < n_cols:
                    out.append([(r + dr * i, c + dc * i) for i in range(k)])
    return out


def winner(board, k):
    R, C = len(board), len(board[0])
    for ln in lines(R, C, k):
        v = board[ln[0][0]][ln[0][1]]
        if v != " " and all(board[r][c] == v for r, c in ln):
            return v
    return None


def winning_cells(board, p, k):
    out = []
    for r, c in empties(board):
        board[r][c] = p
        if winner(board, k) == p:
            out.append((r, c))
        board[r][c] = " "
    return out


def other(p):
    return "O" if p == "X" else "X"


def make_random(k=None):
    def agent(board, player):
        return random.choice(empties(board))
    return agent


def make_greedy(k):
    """Win if possible, else block, else random."""
    def agent(board, player):
        b = [row[:] for row in board]
        w = winning_cells(b, player, k)
        if w:
            return w[0]
        bl = winning_cells(b, other(player), k)
        if bl:
            return bl[0]
        return random.choice(empties(board))
    return agent


def make_greedy_center(k):
    """Win, block, else the empty cell maximizing a simple line-count score (ties random)."""
    def agent(board, player):
        b = [row[:] for row in board]
        w = winning_cells(b, player, k)
        if w:
            return w[0]
        bl = winning_cells(b, other(player), k)
        if bl:
            return bl[0]
        R, C = len(b), len(b[0])
        lns = lines(R, C, k)
        best, best_s = [], -1
        for r, c in empties(b):
            s = 0
            for ln in lns:
                if (r, c) in ln:
                    vals = [b[a][d] for a, d in ln]
                    if other(player) not in vals:
                        s += 1 + 3 * vals.count(player)
                    if player not in vals:
                        s += 1 + 2 * vals.count(other(player))
            if s > best_s:
                best, best_s = [(r, c)], s
            elif s == best_s:
                best.append((r, c))
        return random.choice(best)
    return agent


def make_minimax(k, depth=None):
    """Typical student solution: depth-limited alpha-beta, open-line eval, no TT."""
    def evaluate(b, me, lns):
        s = 0
        op = other(me)
        for ln in lns:
            vals = [b[r][c] for r, c in ln]
            m, o = vals.count(me), vals.count(op)
            if o == 0 and m:
                s += 10 ** m
            elif m == 0 and o:
                s -= 10 ** o
        return s

    def agent(board, player):
        b = [row[:] for row in board]
        R, C = len(b), len(b[0])
        lns = lines(R, C, k)
        d = depth
        if d is None:
            d = 9 if R * C <= 9 else (3 if R * C <= 16 else 2)

        def mm(dep, alpha, beta, turn):
            w = winner(b, k)
            if w == player:
                return 10 ** 9 + dep
            if w == other(player):
                return -10 ** 9 - dep
            em = empties(b)
            if not em:
                return 0
            if dep == 0:
                return evaluate(b, player, lns)
            if turn == player:
                v = -10 ** 12
                for r, c in em:
                    b[r][c] = turn
                    v = max(v, mm(dep - 1, alpha, beta, other(turn)))
                    b[r][c] = " "
                    alpha = max(alpha, v)
                    if alpha >= beta:
                        break
                return v
            v = 10 ** 12
            for r, c in em:
                b[r][c] = turn
                v = min(v, mm(dep - 1, alpha, beta, other(turn)))
                b[r][c] = " "
                beta = min(beta, v)
                if alpha >= beta:
                    break
            return v

        moves = empties(b)
        random.shuffle(moves)
        best, best_v = moves[0], -10 ** 13
        for r, c in moves:
            b[r][c] = player
            v = mm(d - 1, -10 ** 13, 10 ** 13, other(player))
            b[r][c] = " "
            if v > best_v:
                best, best_v = (r, c), v
        return best
    return agent


# ---- held-out opponents: built differently from our engine, used to check that improvements
# ---- generalise (do not tune against them).
_GEOM = {}


def _geometry(R, C, k):
    """(windows as flat-index tuples, windows through each cell, neighbours of each cell)."""
    key = (R, C, k)
    if key not in _GEOM:
        wins = [tuple((r + dr * i) * C + c + dc * i for i in range(k))
                for r in range(R) for c in range(C) for dr, dc in DIRS
                if 0 <= r + dr * (k - 1) < R and 0 <= c + dc * (k - 1) < C]
        by_cell = [[w for w in wins if i in w] for i in range(R * C)]
        nb = [[j for j in range(R * C) if j != i and abs(j // C - i // C) <= 1 and abs(j % C - i % C) <= 1]
              for i in range(R * C)]
        _GEOM[key] = (wins, by_cell, nb)
    return _GEOM[key]


def _flat(board, player):
    """1 = player's stone, 2 = opponent's, 0 = empty."""
    return [0 if v == " " else (1 if v == player else 2) for row in board for v in row]


def _completes(cells, by_cell, i, p):
    return any(all(cells[j] == p for j in w) for w in by_cell[i])


def _win_cells(cells, by_cell, p, empt):
    out = []
    for i in empt:
        cells[i] = p
        if _completes(cells, by_cell, i, p):
            out.append(i)
        cells[i] = 0
    return out


def make_alphabeta(k, depth=3):
    """A decent student agent: fixed-depth alpha-beta over cells next to stones, random move order,
    polynomial line evaluation with a defensive bias and a bonus for k-1 threats."""
    def agent(board, player):
        R, C = len(board), len(board[0])
        wins, by_cell, nb = _geometry(R, C, k)
        cells = _flat(board, player)
        d = 9 if R * C <= 9 else depth

        def evaluate():
            s = 0
            for w in wins:
                m = o = 0
                for j in w:
                    v = cells[j]
                    if v == 1:
                        m += 1
                    elif v == 2:
                        o += 1
                if m and not o:
                    s += m * m + (100 if m == k - 1 else 0)
                elif o and not m:
                    s -= 1.5 * o * o + (150 if o == k - 1 else 0)
            return s

        def cands():
            out = [i for i in range(R * C) if cells[i] == 0 and any(cells[j] for j in nb[i])]
            out = out or [i for i in range(R * C) if cells[i] == 0]
            random.shuffle(out)
            return out

        def ab(dep, alpha, beta, p):
            ms = cands()
            if not ms:
                return 0
            if dep == 0:
                return evaluate()
            best = -10 ** 9 if p == 1 else 10 ** 9
            for i in ms:
                cells[i] = p
                if _completes(cells, by_cell, i, p):
                    v = (10 ** 6 + dep) if p == 1 else -(10 ** 6 + dep)
                else:
                    v = ab(dep - 1, alpha, beta, 3 - p)
                cells[i] = 0
                if p == 1:
                    best = max(best, v)
                    alpha = max(alpha, v)
                else:
                    best = min(best, v)
                    beta = min(beta, v)
                if alpha >= beta:
                    break
            return best

        if not any(cells):
            return (R // 2, C // 2)
        best, best_v = None, -10 ** 10
        for i in cands():
            cells[i] = 1
            v = 10 ** 7 if _completes(cells, by_cell, i, 1) else ab(d - 1, -10 ** 10, 10 ** 10, 2)
            cells[i] = 0
            if v > best_v:
                best, best_v = i, v
        return divmod(best, C)
    return agent


def make_mcts(k, budget=1.0):
    """A Monte Carlo student agent: take a win, block a loss, else flat UCB1 over the moves with
    random playouts for `budget` seconds; the most-visited move wins."""
    import math
    import time

    def agent(board, player):
        R, C = len(board), len(board[0])
        wins, by_cell, nb = _geometry(R, C, k)
        cells = _flat(board, player)
        empt = [i for i in range(R * C) if cells[i] == 0]
        for p in (1, 2):
            w = _win_cells(cells, by_cell, p, empt)
            if w:
                return divmod(w[0], C)
        stats = {i: [0, 0.0] for i in empt}
        t_end = time.perf_counter() + budget
        n = 0
        while time.perf_counter() < t_end:
            n += 1
            mv = max(empt, key=lambda i: float("inf") if stats[i][0] == 0 else
                     stats[i][1] / stats[i][0] + 1.4 * math.sqrt(math.log(n) / stats[i][0]))
            sim = cells[:]
            sim[mv] = 1
            if _completes(sim, by_cell, mv, 1):
                res = 1.0
            else:
                rest = [i for i in empt if i != mv]
                random.shuffle(rest)
                p, res = 2, 0.5
                for i in rest:
                    sim[i] = p
                    if _completes(sim, by_cell, i, p):
                        res = 1.0 if p == 1 else 0.0
                        break
                    p = 3 - p
            stats[mv][0] += 1
            stats[mv][1] += res
        return divmod(max(empt, key=lambda i: stats[i][0]), C)
    return agent


def make_rules(k):
    """A rule-based student agent: win, block, create a double threat, stop the opponent's double
    threat, else the cell on the most open lines (own and opponent's), random ties."""
    def agent(board, player):
        R, C = len(board), len(board[0])
        wins, by_cell, nb = _geometry(R, C, k)
        cells = _flat(board, player)
        empt = [i for i in range(R * C) if cells[i] == 0]
        for p in (1, 2):
            w = _win_cells(cells, by_cell, p, empt)
            if w:
                return divmod(w[0], C)
        for p in (1, 2):
            forks = []
            for i in empt:
                cells[i] = p
                if len(_win_cells(cells, by_cell, p, [j for j in empt if j != i])) >= 2:
                    forks.append(i)
                cells[i] = 0
            if forks:
                return divmod(random.choice(forks), C)
        score = {}
        for i in empt:
            s = 0
            for w in by_cell[i]:
                own = sum(1 for j in w if cells[j] == 1)
                opp = sum(1 for j in w if cells[j] == 2)
                if not opp:
                    s += 1 + 2 * own
                if not own:
                    s += 1 + opp
            score[i] = s
        top = max(score.values())
        return divmod(random.choice([i for i in empt if score[i] == top]), C)
    return agent



class _GomoTimeout(Exception):
    pass


def make_gomo(k, tl=2.0, top=10):
    """A strong student / AI-assistant style gomoku agent (held-out test opponent, independent of
    agent.py): incremental window counts, pattern move scores (attack + defence), the `top` best
    candidates within distance 2 of the stones, iterative-deepening negamax alpha-beta to `tl`
    seconds, plus a VCF search (wins by continuous fours) for itself and a VCF check of its move."""
    import time
    VAL = [0] + [6 ** (m - 1) for m in range(1, k)] + [10 ** 9]
    WIN = 10 ** 12

    def agent(board, player):
        t0 = time.perf_counter()
        R, C = len(board), len(board[0])
        N = R * C
        key = ("gomo", R, C, k)
        if key not in _GEOM:
            wins = [tuple((r + dr * i) * C + c + dc * i for i in range(k))
                    for r in range(R) for c in range(C) for dr, dc in DIRS
                    if 0 <= r + dr * (k - 1) < R and 0 <= c + dc * (k - 1) < C]
            cw = [[] for _ in range(N)]
            for wi, w in enumerate(wins):
                for j in w:
                    cw[j].append(wi)
            nb2 = [[j for j in range(N) if j != i and abs(j // C - i // C) <= 2 and abs(j % C - i % C) <= 2]
                   for i in range(N)]
            _GEOM[key] = (wins, cw, nb2)
        wins, cw, nb2 = _GEOM[key]
        W = len(wins)
        cells = _flat(board, player)
        cnt = [None, [0] * W, [0] * W]
        for wi, w in enumerate(wins):
            for j in w:
                if cells[j]:
                    cnt[cells[j]][wi] += 1
        S = [0, 0, 0]
        for wi in range(W):
            a, b = cnt[1][wi], cnt[2][wi]
            if b == 0:
                S[1] += VAL[a]
            if a == 0:
                S[2] += VAL[b]
        near = [0] * N
        for i in range(N):
            if cells[i]:
                for j in nb2[i]:
                    near[j] += 1
        empt_n = [cells.count(0)]
        nodes = [0]
        jitter = [random.random() * 0.5 for _ in range(N)]   # seeded tie-breaks: varied games
        deadline = [t0 + tl]

        def place(i, p):
            q = 3 - p
            cp, cq = cnt[p], cnt[q]
            five = False
            for wi in cw[i]:
                a, b = cp[wi], cq[wi]
                if b == 0:
                    S[p] += VAL[a + 1] - VAL[a]
                    if a + 1 == k:
                        five = True
                elif a == 0:
                    S[q] -= VAL[b]
                cp[wi] = a + 1
            cells[i] = p
            for j in nb2[i]:
                near[j] += 1
            empt_n[0] -= 1
            return five

        def undo(i, p):
            q = 3 - p
            cp, cq = cnt[p], cnt[q]
            for wi in cw[i]:
                a = cp[wi] - 1
                b = cq[wi]
                cp[wi] = a
                if b == 0:
                    S[p] -= VAL[a + 1] - VAL[a]
                elif a == 0:
                    S[q] += VAL[b]
            cells[i] = 0
            for j in nb2[i]:
                near[j] -= 1
            empt_n[0] += 1

        def win_cells(p):
            q = 3 - p
            out = set()
            cp, cq = cnt[p], cnt[q]
            for wi in range(W):
                if cp[wi] == k - 1 and cq[wi] == 0:
                    for j in wins[wi]:
                        if cells[j] == 0:
                            out.add(j)
            return out

        def scored(p):
            q = 3 - p
            cp, cq = cnt[p], cnt[q]
            out = []
            for i in range(N):
                if cells[i] or not near[i]:
                    continue
                s = 0
                for wi in cw[i]:
                    a, b = cp[wi], cq[wi]
                    if b == 0:
                        s += 10 ** 12 if a == k - 1 else VAL[a + 1] - VAL[a]
                    if a == 0 and b:
                        s += 10 ** 10 if b == k - 1 else 0.9 * VAL[b]
                out.append((s + jitter[i], i))
            if not out:
                out = [(0, i) for i in range(N) if cells[i] == 0]
            out.sort(reverse=True)
            return out

        def negamax(depth, alpha, beta, p):
            nodes[0] += 1
            if (nodes[0] & 127) == 0 and time.perf_counter() > deadline[0]:
                raise _GomoTimeout
            if empt_n[0] == 0:
                return 0
            if depth == 0:
                return 1.1 * S[p] - S[3 - p]
            sc = scored(p)
            if sc[0][0] >= 10 ** 12:
                return WIN + depth                    # p completes a line now
            if sc[0][0] >= 10 ** 10:                  # must block the opponent's four
                moves = [i for s, i in sc if s >= 10 ** 10]
            else:
                moves = [i for s, i in sc[:top]]
            best = -WIN * 2
            for i in moves:
                place(i, p)
                try:
                    v = -negamax(depth - 1, -beta, -alpha, 3 - p)
                finally:
                    undo(i, p)
                if v > best:
                    best = v
                    if v > alpha:
                        alpha = v
                if alpha >= beta:
                    break
            return best

        def vcf(p, depth):
            """p to move: a first move of a win by continuous fours, or None."""
            q = 3 - p
            w = win_cells(p)
            if w:
                return next(iter(w))
            if win_cells(q) or depth == 0:
                return None
            cp, cq = cnt[p], cnt[q]
            fours = []
            for wi in range(W):
                if cp[wi] == k - 2 and cq[wi] == 0:
                    for j in wins[wi]:
                        if cells[j] == 0 and j not in fours:
                            fours.append(j)
            for c in fours:
                place(c, p)
                comps = win_cells(p)
                ok = False
                if len(comps) >= 2:
                    ok = True
                elif len(comps) == 1:
                    d = next(iter(comps))
                    if not place(d, q):
                        ok = vcf(p, depth - 1) is not None
                    undo(d, q)
                undo(c, p)
                if ok:
                    return c
            return None

        if empt_n[0] == N:
            return (R // 2, C // 2)
        sc = scored(1)
        if sc[0][0] >= 10 ** 10:                      # win now, or block the opponent's four
            return divmod(sc[0][1], C)
        m = vcf(1, 12)
        if m is not None:
            return divmod(m, C)
        moves = [i for s, i in sc[:top]]
        best = moves[0]
        deadline[0] = t0 + tl * 0.75
        try:
            for depth in range(1, 40):
                alpha, cur, vals = -WIN * 4, None, {}
                for i in moves:
                    place(i, 1)
                    try:
                        v = -negamax(depth - 1, -WIN * 4, -alpha, 2)
                    finally:
                        undo(i, 1)
                    vals[i] = v
                    if v > alpha:
                        alpha, cur = v, i
                best = cur
                moves.sort(key=lambda x: vals[x], reverse=True)
                if alpha >= WIN or depth >= empt_n[0]:
                    break
        except _GomoTimeout:
            pass                                      # best = deepest finished iteration
        # VCF guard: avoid a move after which the opponent wins by continuous fours.
        deadline[0] = t0 + tl
        order = [best] + [i for i in moves if i != best]
        for i in order:
            place(i, 1)
            bad = vcf(2, 10) is not None
            undo(i, 1)
            if not bad:
                return divmod(i, C)
            if time.perf_counter() > deadline[0]:
                break
        return divmod(best, C)
    return agent

# ---- external reference engine (not part of the submission) ------------------------------
_RAPFI = {"proc": None, "size": None}
RAPFI_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "rapfi", "build", "pbrain-rapfi")


def make_rapfi(k, turn_ms=1000):
    """Rapfi, a top Gomocup engine (github.com/dhbloo/rapfi), via the Gomocup protocol: five in a
    row only (freestyle: five or more wins), boards 5x5..28x28. One engine process per harness
    worker; the whole position is sent each turn (BOARD), 1 thread, no pondering, 256 MB."""
    import re
    import subprocess
    if k != 5:
        raise ValueError("Rapfi plays five in a row only")

    def send(p, line):
        p.stdin.write(line + "\n")
        p.stdin.flush()

    def read_until(p, pred):
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("rapfi exited")
            line = line.strip()
            if pred(line):
                return line

    def agent(board, player):
        n = len(board)
        st = _RAPFI
        if st["proc"] is None or st["proc"].poll() is not None:
            st["proc"] = subprocess.Popen([RAPFI_BIN], cwd=os.path.dirname(RAPFI_BIN), stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            st["size"] = None
        p = st["proc"]
        if st["size"] != n:
            send(p, f"START {n}")
            if read_until(p, lambda l: l == "OK" or l.startswith("ERROR")) != "OK":
                raise RuntimeError(f"rapfi rejected board size {n}")
            for cmd in ("INFO rule 0", "INFO thread_num 1", "INFO pondering 0", f"INFO max_memory {256 << 20}",
                        "INFO time_left 2147483647"):
                send(p, cmd)
            st["size"] = n
        send(p, f"INFO timeout_turn {turn_ms}")
        xs = [(r, c) for r in range(n) for c in range(n) if board[r][c] == "X"]
        os_ = [(r, c) for r in range(n) for c in range(n) if board[r][c] == "O"]
        order = []
        for i in range(max(len(xs), len(os_))):      # a plausible move order: X, O, X, O, ...
            order += [("X", xs[i])] if i < len(xs) else []
            order += [("O", os_[i])] if i < len(os_) else []
        send(p, "BOARD")
        for who, (r, c) in order:
            send(p, f"{c},{r},{1 if who == player else 2}")
        send(p, "DONE")
        x, y = map(int, read_until(p, lambda l: re.fullmatch(r"\d+,\d+", l) is not None).split(","))
        if not (0 <= y < n and 0 <= x < n and board[y][x] == " "):
            return random.choice(empties(board))
        return (y, x)
    return agent
