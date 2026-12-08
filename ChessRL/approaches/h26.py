from operator import mul as _mul

from chess import (BB_ALL, BB_DIAG_ATTACKS, BB_DIAG_MASKS, BB_FILE_A, BB_FILE_ATTACKS, BB_FILE_H,
                   BB_FILE_MASKS, BB_FILES, BB_KING_ATTACKS, BB_KNIGHT_ATTACKS, BB_RANK_ATTACKS,
                   BB_PAWN_ATTACKS, BB_RANK_1, BB_RANK_8, BB_RANK_MASKS, scan_forward)

_pc = getattr(int, "bit_count", None) or (lambda x: bin(x).count("1"))   # int.bit_count is Python 3.10+


# --- Features -----------------------------------------------------------------
# Every feature is (White's value) - (Black's value), like the starter's, so a
# positive number is good for White. Squares are seen from the owner's side
# (a black piece on e7 counts as a white piece on e2).

I_MAT = 0                  # pawns, knights, bishops, rooks, queens
I_PST = I_MAT + 5          # piece type x square for P, N, B, R, Q
I_KMG = I_PST + 5 * 64     # king square, weighted by how much material is left
I_KEG = I_KMG + 64         # king square, weighted by how little is left
I_MOB = I_KEG + 64         # safe squares for knights, bishops, rooks, queens (/10)
I_KING = I_MOB + 4         # pawn shield (2 rows), open files at the king, attacks on the king zone by N, B, R, Q
I_PAWN = I_KING + 7        # doubled, isolated, defended by a pawn, passed on ranks 2..7, passed x endgame
I_PIECE = I_PAWN + 10      # bishop pair, rook on open / half-open file, rook on 7th, knight outpost
I_THREAT = I_PIECE + 5     # threatened P, minor, R, Q of the side to move, same for the other side, fork
I_TEMPO = I_THREAT + 9     # side to move
I_ADJ = I_TEMPO + 1        # adjudication material x game progress, decided-at-the-cap x progress^2 and ^6
I_PP = I_ADJ + 3           # passed pawns: connected, rook behind, unstoppable in a pawn ending, king race x endgame, free path
I_DECIDED = I_PP + 5       # a mate (or a won adjudication) found further down the line
N_FEATURES = I_DECIDED + 1

_ADJ_FILES = [(BB_FILES[f - 1] if f > 0 else 0) | (BB_FILES[f + 1] if f < 7 else 0) for f in range(8)]
_NEAR_RANKS = [sum(0xFF << (8 * q) for q in (r - 1, r, r + 1) if 0 <= q < 8) for r in range(8)]


def _dist(a, b):
    return max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3)))


def _square_masks():
    passed, outpost, shield1, shield2 = ([[0] * 64, [0] * 64] for _ in range(4))
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        for color, step in ((1, 1), (0, -1)):
            for rr in range(8):
                if (rr - r) * step <= 0:
                    continue
                for ff in (f - 1, f, f + 1):
                    if 0 <= ff < 8:
                        bit = 1 << (rr * 8 + ff)
                        passed[color][sq] |= bit
                        if ff != f:
                            outpost[color][sq] |= bit
                        if rr == r + step and abs(ff - f) <= 1:
                            shield1[color][sq] |= bit
                        if rr == r + 2 * step and abs(ff - f) <= 1:
                            shield2[color][sq] |= bit
    return passed, outpost, shield1, shield2


_PASSED, _OUTPOST, _SHIELD1, _SHIELD2 = _square_masks()
_KFILES = [tuple(BB_FILES[f] for f in (kf - 1, kf, kf + 1) if 0 <= f < 8) for kf in range(8)]
_PAWNS = {}                    # (white pawns, black pawns) -> the terms that depend on the pawns only


def _pawn_terms(wp, bp, wpa, bpa):
    idx, val = [], []
    passed = [0] * 6
    passed_rr = doubled = isolated = defended = connected = 0
    pbb = [0, 0]
    for color in (1, 0):
        sign = 1 if color else -1
        own_p, opp_p = (wp, bp) if color else (bp, wp)
        flip = 0 if color else 56
        for sq in scan_forward(own_p):
            idx.append(I_PST + (sq ^ flip))
            val.append(sign)
            if not (opp_p & _PASSED[color][sq]):
                rr = (sq >> 3) if color else 7 - (sq >> 3)
                passed[rr - 1] += sign
                passed_rr += sign * rr
                pbb[color] |= 1 << sq
                if own_p & _ADJ_FILES[sq & 7] & _NEAR_RANKS[sq >> 3]:
                    connected += sign
        for f in range(8):
            c = _pc(own_p & BB_FILES[f])
            if c:
                if c > 1:
                    doubled += sign * (c - 1)
                if not (own_p & _ADJ_FILES[f]):
                    isolated += sign * c
        defended += sign * _pc(own_p & (wpa if color else bpa))
    if len(_PAWNS) > 50_000:
        _PAWNS.clear()
    t = _PAWNS[(wp, bp)] = (idx, val, passed, passed_rr, doubled, isolated, defended, pbb, connected)
    return t


def _sparse(board):
    """Features of a position as two lists (indices, values); everything absent is 0."""
    w_occ, b_occ = board.occupied_co[1], board.occupied_co[0]
    occ = w_occ | b_occ
    pawns, knights, bishops, rooks, queens, kings = (board.pawns, board.knights, board.bishops,
                                                      board.rooks, board.queens, board.kings)
    idx, val = [], []
    ai, av = idx.append, val.append

    counts = [_pc(bb & w_occ) - _pc(bb & b_occ) for bb in (pawns, knights, bishops, rooks, queens)]
    for i in range(5):
        if counts[i]:
            ai(I_MAT + i)
            av(counts[i])
    phase = _pc(knights | bishops) + 2 * _pc(rooks) + 4 * _pc(queens)
    mg = phase / 24.0 if phase < 24 else 1.0
    eg = 1.0 - mg

    wp, bp = pawns & w_occ, pawns & b_occ
    wpa = (((wp << 7) & ~BB_FILE_H) | ((wp << 9) & ~BB_FILE_A)) & BB_ALL
    bpa = ((bp >> 9) & ~BB_FILE_H) | ((bp >> 7) & ~BB_FILE_A)
    ksq = [(kings & b_occ).bit_length() - 1, (kings & w_occ).bit_length() - 1]
    zone = [BB_KING_ATTACKS[k] | (1 << k) if k >= 0 else 0 for k in ksq]

    pt = _PAWNS.get((wp, bp)) or _pawn_terms(wp, bp, wpa, bpa)
    idx += pt[0]
    val += pt[1]
    passed, doubled, isolated, defended = pt[2], pt[4], pt[5], pt[6]
    passed_eg = pt[3] * eg
    mob = [0, 0, 0, 0]
    kzone = [0, 0, 0, 0]
    shield1 = shield2 = openk = 0.0
    pair = ropen = rhalf = r7 = outposts = 0
    maps = [None, None]                     # per colour: pawn, minor, rook, all attacks

    for color in (1, 0):
        sign = 1 if color else -1
        own = w_occ if color else b_occ
        own_p, opp_p = (wp, bp) if color else (bp, wp)
        own_pa, opp_pa = (wpa, bpa) if color else (bpa, wpa)
        flip = 0 if color else 56
        enemy_zone = zone[1 - color]
        safe = ~own & ~opp_pa
        minor = rook_a = queen_a = 0
        mN = mB = mR = mQ = zN = zB = zR = zQ = 0

        bb = knights & own
        while bb:
            low = bb & -bb
            bb ^= low
            sq = low.bit_length() - 1
            a = BB_KNIGHT_ATTACKS[sq]
            minor |= a
            mN += _pc(a & safe)
            zN += _pc(a & enemy_zone)
            ai(I_PST + 64 + (sq ^ flip))
            av(sign)
            rr = (sq >> 3) if color else 7 - (sq >> 3)
            if 3 <= rr <= 5 and own_pa >> sq & 1 and not (opp_p & _OUTPOST[color][sq]):
                outposts += sign
        nb = 0
        bb = bishops & own
        while bb:
            low = bb & -bb
            bb ^= low
            sq = low.bit_length() - 1
            a = BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occ]
            minor |= a
            mB += _pc(a & safe)
            zB += _pc(a & enemy_zone)
            ai(I_PST + 128 + (sq ^ flip))
            av(sign)
            nb += 1
        if nb >= 2:
            pair += sign
        bb = rooks & own
        while bb:
            low = bb & -bb
            bb ^= low
            sq = low.bit_length() - 1
            a = BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occ] | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occ]
            rook_a |= a
            mR += _pc(a & safe)
            zR += _pc(a & enemy_zone)
            ai(I_PST + 192 + (sq ^ flip))
            av(sign)
            fm = BB_FILES[sq & 7]
            if not (pawns & fm):
                ropen += sign
            elif not (own_p & fm):
                rhalf += sign
            if (sq >> 3) == (6 if color else 1):
                r7 += sign
        bb = queens & own
        while bb:
            low = bb & -bb
            bb ^= low
            sq = low.bit_length() - 1
            a = (BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occ] | BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occ]
                 | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occ])
            queen_a |= a
            mQ += _pc(a & safe)
            zQ += _pc(a & enemy_zone)
            ai(I_PST + 256 + (sq ^ flip))
            av(sign)
        k = ksq[color]
        king_a = 0
        if k >= 0:
            king_a = BB_KING_ATTACKS[k]
            ai(I_KMG + (k ^ flip))
            av(sign * mg)
            ai(I_KEG + (k ^ flip))
            av(sign * eg)
            shield1 += sign * mg * _pc(own_p & _SHIELD1[color][k])
            shield2 += sign * mg * _pc(own_p & _SHIELD2[color][k])
            for fm in _KFILES[k & 7]:
                if not (own_p & fm):
                    openk += sign * mg
        mob[0] += sign * mN
        mob[1] += sign * mB
        mob[2] += sign * mR
        mob[3] += sign * mQ
        kzone[0] += sign * zN
        kzone[1] += sign * zB
        kzone[2] += sign * zR
        kzone[3] += sign * zQ
        maps[color] = (own_pa, minor, rook_a, own_pa | minor | rook_a | queen_a | king_a)

    for i, x in enumerate(mob):
        if x:
            ai(I_MOB + i)
            av(x / 10.0)
    for i, x in enumerate((shield1, shield2, openk, *kzone)):
        if x:
            ai(I_KING + i)
            av(x)
    for i, x in enumerate((doubled, isolated, defended, *passed, passed_eg)):
        if x:
            ai(I_PAWN + i)
            av(x)
    pbb, connected = pt[7], pt[8]
    rbehind = unstop = race = free = 0.0
    if pbb[0] | pbb[1]:
        for color in (1, 0):
            own_pp = pbb[color]
            if not own_pp:
                continue
            sign = 1 if color else -1
            own_r = rooks & (w_occ if color else b_occ)
            opp = b_occ if color else w_occ
            ek, ok = ksq[1 - color], ksq[color]
            pawn_ending = not (opp & ~(pawns | kings))
            enemy_moves = board.turn != bool(color)
            runner = False
            for sq in scan_forward(own_pp):
                f = sq & 7
                rr = (sq >> 3) if color else 7 - (sq >> 3)
                ahead = sq + 8 if color else sq - 8
                if own_r & BB_FILES[f] & (((1 << sq) - 1) if color else ~((2 << sq) - 1)):
                    rbehind += sign
                if not (occ >> ahead) & 1:
                    free += sign * rr / 6.0
                if ek >= 0 and ok >= 0:
                    race += sign * (_dist(ek, ahead) - _dist(ok, ahead)) * eg / 7.0
                if pawn_ending and ek >= 0 and not runner:
                    steps = 7 - rr - (1 if rr == 1 else 0)
                    if steps < _dist(ek, (56 + f) if color else f) - (1 if enemy_moves else 0):
                        runner = True
            if runner:
                unstop += sign
    for i, x in enumerate((connected, rbehind, unstop, race, free)):
        if x:
            ai(I_PP + i)
            av(x)
    for i, x in enumerate((pair, ropen, rhalf, r7, outposts)):
        if x:
            ai(I_PIECE + i)
            av(x)

    # threats: pieces attacked by something cheaper, or attacked and not defended
    stm = 1 if board.turn else 0
    sgn = 1 if stm else -1
    for color in (stm, 1 - stm):
        own = w_occ if color else b_occ
        e_pa, e_minor, e_rook, e_all = maps[1 - color]
        loose = e_all & ~maps[color][3]
        t = (_pc(pawns & own & loose),
             _pc((knights | bishops) & own & (e_pa | loose)),
             _pc(rooks & own & (e_pa | e_minor | loose)),
             _pc(queens & own & (e_pa | e_minor | e_rook | loose)))
        base, s = (I_THREAT, sgn) if color == stm else (I_THREAT + 4, -sgn)
        for i in range(4):
            if t[i]:
                ai(base + i)
                av(s * t[i])
        if color == stm and sum(t) >= 2:
            ai(I_THREAT + 8)
            av(sgn)
    ai(I_TEMPO)
    av(sgn)

    m = counts[0] + 3 * (counts[1] + counts[2]) + 5 * counts[3] + 9 * counts[4]
    if m:
        ply = len(board.move_stack) or 2 * (board.fullmove_number - 1) + (not board.turn)
        p = (ply if ply < MAX_PLIES else MAX_PLIES) / MAX_PLIES
        ai(I_ADJ)
        av((6 if m > 6 else -6 if m < -6 else m) / 3.0 * p)
        if m >= ADJUDICATION_MARGIN or m <= -ADJUDICATION_MARGIN:
            win = 1 if m > 0 else -1
            ai(I_ADJ + 1)
            av(win * p * p)
            ai(I_ADJ + 2)
            av(win * p ** 6)
    return idx, val


def _dot(w, idx, val):
    return sum(map(_mul, map(w.__getitem__, idx), val))


def _dense(idx, val):
    f = [0.0] * N_FEATURES
    for i, v in zip(idx, val):
        f[i] += v
    return f


# --- Quiescence ----------------------------------------------------------------
# The tournament stops two half-moves ahead, often in the middle of a trade. Before
# a position is described, the captures that are pending get played out (each side
# may also stop capturing), and the features of the calm position at the end of
# the best line are what extract_features returns. The search uses the learned
# weights, so tanh(w . features) is the value of that line.

INF = float("inf")
_ORDER = (0, 1, 3, 3, 5, 9, 20)     # piece values used only to sort captures and skip losing ones


class _Budget:
    __slots__ = ("nodes", "limit", "base", "checks", "cache", "path")

    def __init__(self, limit, base, checks=False, cache=None):
        self.nodes, self.limit, self.base, self.checks, self.cache = 0, limit, base, checks, cache
        self.path = None              # QS_REP: positions on the line from the root, shared with the search


_boost = 1.0                   # while playing: scales decided lines to about 5 before tanh (see extract_features)


def _decided(z, dist):
    """A game decided further down the line; faster wins count slightly more."""
    return [I_DECIDED], [z * _boost * (1.0 - dist / 256.0)]


def _captures(board):
    caps = list(board.generate_legal_captures())
    rank = BB_RANK_8 if board.turn else BB_RANK_1     # whole rank (BB_RANK_MASKS leaves out files a and h)
    if board.pawns & board.occupied_co[board.turn] & (rank >> 8 if board.turn else rank << 8):
        caps += [m for m in board.generate_legal_moves(board.pawns, rank & ~board.occupied)
                 if m.promotion == 5]
    order = []
    them = not board.turn
    for m in caps:
        victim = board.piece_type_at(m.to_square) or 1
        if m.promotion:
            order.append((-_ORDER[m.promotion] - 10, m))
            continue
        attacker = board.piece_type_at(m.from_square)
        if _ORDER[attacker] > _ORDER[victim] and board.is_attacked_by(them, m.to_square):
            continue                                     # likely loses material
        order.append((_ORDER[attacker] - 10 * _ORDER[victim], m))
    order.sort(key=lambda x: x[0])
    return [m for _, m in order]


def _any_move(board, in_check):
    """Whether the side to move has a legal move. Out of check, a king step to a square
    that is not attacked is legal (no slider can be lined up through the king)."""
    if not in_check:
        turn = board.turn
        k = board.king(turn)
        if k is not None:
            for sq in scan_forward(BB_KING_ATTACKS[k] & ~board.occupied_co[turn]):
                if not board.is_attacked_by(not turn, sq):
                    return True
    return any(board.generate_legal_moves())


def _result(board, ply, in_check, has_moves=None):
    """Same answer as game_result(board, ply), with less work: a threefold repetition needs
    eight half-moves without a capture or a pawn move, and so does nothing else here.
    has_moves: whether there is a legal move, if that is already known."""
    if not (has_moves if has_moves is not None else _any_move(board, in_check)):
        return (-1.0 if board.turn else 1.0) if in_check else 0.0
    if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
        return 0.0
    hc = board.halfmove_clock
    if hc >= 100 or (hc >= 8 and board.is_repetition(3)):
        return 0.0
    if ply >= MAX_PLIES:
        m = _material(board)
        if abs(m) < ADJUDICATION_MARGIN:
            return 0.0
        return 1.0 if m > 0 else -1.0
    return None


def _quiet_checks(board):
    """Quiet moves (no capture, no promotion) that give check."""
    them = not board.turn
    k = board.king(them)
    if k is None:
        return []
    occ = board.occupied
    own = board.occupied_co[board.turn]
    diag = BB_DIAG_ATTACKS[k][BB_DIAG_MASKS[k] & occ]
    line = BB_RANK_ATTACKS[k][BB_RANK_MASKS[k] & occ] | BB_FILE_ATTACKS[k][BB_FILE_MASKS[k] & occ]
    empty = ~occ & BB_ALL
    found = []
    for pieces, targets in ((board.knights, BB_KNIGHT_ATTACKS[k]), (board.bishops, diag), (board.rooks, line),
                            (board.queens, diag | line), (board.pawns, BB_PAWN_ATTACKS[them][k])):
        if pieces & own and targets & empty:
            found += board.generate_legal_moves(pieces & own, targets & empty)
    direct = len(found)                       # these land on a square that attacks the king: check
    blockers = (diag | line) & own            # moving one of these may uncover a check
    if blockers:
        found += board.generate_legal_moves(blockers, empty)
    if board.has_castling_rights(board.turn):
        found += [m for m in board.generate_castling_moves()]
    out, seen = [], set()
    ep = board.ep_square
    for n, m in enumerate(found):
        if m in seen or m.promotion or (ep is not None and m.to_square == ep and board.is_capture(m)):
            continue
        seen.add(m)
        if n < direct or board.gives_check(m):
            out.append(m)
    return out


def _qsearch(board, alpha, beta, w, depth, budget, in_check=None):
    """(score for the side to move, idx, val) of the best line of captures from here."""
    budget.nodes += 1
    sgn = 1 if board.turn else -1
    ply = len(board.move_stack)
    if ply >= MAX_PLIES:
        z = game_result(board, ply)
        if not z:
            return 0.0, [], []
        idx, val = _decided(z, ply - budget.base)
        return sgn * _dot(w, idx, val), idx, val
    if board.is_check() if in_check is None else in_check:
        path = budget.path
        if path is not None:                      # a run of checks back to a position of this line: perpetual
            k = _pos(board)
            if k in path and ply - budget.base > 2:
                return 0.0, [], []
        moves = list(board.legal_moves)
        if not moves:
            idx, val = _decided(-sgn, ply - budget.base)
            return sgn * _dot(w, idx, val), idx, val
        if depth < 4 and budget.nodes < budget.limit:
            best, bi, bv = -INF, None, None
            if path is not None:
                path[k] = path.get(k, 0) + 1
            try:
                for m in moves:
                    board.push(m)
                    s, i2, v2 = _qsearch(board, -beta, -alpha, w, depth + 1, budget)
                    board.pop()
                    s = -s
                    if s > best:
                        best, bi, bv = s, i2, v2
                        if s > alpha:
                            alpha = s
                            if alpha >= beta:
                                break
            finally:
                if path is not None:
                    if path[k] == 1:
                        del path[k]
                    else:
                        path[k] -= 1
            return best, bi, bv
    cache = budget.cache
    if cache is None:
        idx, val = _sparse(board)
        score = _dot(w, idx, val)
    else:                                         # positions repeat across iterations of a search
        key = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
               board.occupied_co[0], board.turn, board.castling_rights, board.ep_square, ply)
        hit = cache.get(key)
        if hit is None:
            idx, val = _sparse(board)
            score = _dot(w, idx, val)
            cache[key] = (idx, val, score)
        else:
            idx, val, score = hit
    stand = sgn * score
    alpha0 = alpha
    if stand >= beta or budget.nodes >= budget.limit:
        return stand, idx, val
    best, bi, bv = stand, idx, val
    if stand > alpha:
        alpha = stand
    if DELTA:
        floor = alpha - stand - DELTA * w[I_MAT]      # a capture must win at least this much
    for m in _captures(board):
        if DELTA and not m.promotion and w[I_MAT + (board.piece_type_at(m.to_square) or 1) - 1] < floor:
            continue
        board.push(m)
        s, i2, v2 = _qsearch(board, -beta, -alpha, w, depth + 1, budget)
        board.pop()
        s = -s
        if s > best:
            best, bi, bv = s, i2, v2
            if s > alpha:
                alpha = s
                if alpha >= beta:
                    return best, bi, bv
    if depth == 0 and budget.checks and (not QS_CHECK_MARGIN or best >= alpha0 - QS_CHECK_MARGIN * w[I_MAT]):
        for m in _quiet_checks(board):
            board.push(m)
            s, i2, v2 = _qsearch(board, -beta, -alpha, w, depth + 1, budget)
            board.pop()
            s = -s
            if s > best:
                best, bi, bv = s, i2, v2
                if s > alpha:
                    alpha = s
                    if alpha >= beta:
                        break
    return best, bi, bv


# --- Time plan -------------------------------------------------------------------
# A move gets MOVE_BUDGET seconds of wall-clock time for all its leaves (the limit
# is 2 s of CPU, and wall time is never less than CPU time). On the first call of
# a move the leaves are counted, and each leaf gets an even share of what is left,
# turned into a number of quiescence nodes with the measured cost of a node. A
# slower computer just searches fewer nodes per leaf.

MOVE_BUDGET = 0.45
MAX_NODES = 48
FIXED_NODES = None                           # lab only: same node limit for every leaf
QS_CHECKS_LEAF = False                       # quiet checks in the quiescence of each leaf (no root search)
_W = None                                    # weights being trained (None: use WEIGHTS)
_move = {"sig": None, "spent": 0.0, "left": 1, "node_cost": 6e-5, "end": 0.0, "searches": 0,
         "first": None, "last": 0.0, "leaves": 0, "searched": 0.0}
_tail = []                     # recent CPU seconds per position spent outside the search (TAIL_GUARD)


def _same_move(prev, sig, now, last):
    """True if sig looks like another root of the move being played: same length, history
    differing only in its last half-moves, within 2 s (the leaves are then deeper than two)."""
    return (prev is not None and now - last < 2.0 and len(sig) == len(prev) and sig[:-4] == prev[:-4])


def _count_leaves(board):
    root = board.copy()
    root.pop()
    root.pop()
    n = 0
    for m in root.legal_moves:
        root.push(m)
        if game_result(root, len(root.move_stack)) is None:
            n += root.legal_moves.count()
        root.pop()
    return max(n, 1)


def extract_features(board: chess.Board) -> list[float]:
    """Features of the calm position at the end of the pending captures (White's view).

    Same length on every call, all finite, and the board is left exactly as it came.
    An error anywhere inside falls back to the plain features of the position (a crash
    would lose the game).
    """
    depth0 = len(board.move_stack)
    try:
        return _extract(board)
    except Exception:
        while len(board.move_stack) > depth0:
            board.pop()
        try:
            return _dense(*_sparse(board))
        except Exception:
            return [0.0] * N_FEATURES


def _extract(board):
    global _boost
    t0 = time.perf_counter()
    w = _W if _W is not None else WEIGHTS
    # a mate found further down must outrank any material count: while playing, its feature
    # value is scaled so that the learned weight gives it about 5 (tanh 0.9999)
    wd = w[I_DECIDED] if len(w) > I_DECIDED else 0.0
    _boost = 5.0 / wd if _W is None and wd > 0.05 else 1.0
    stack = board.move_stack
    mv = _move
    if len(stack) >= 2:
        sig = tuple(stack[:-2])
    else:                                    # no history: a pause between calls starts a new move
        sig = mv["sig"] if t0 - mv["end"] < 0.05 else ("pause", t0)
    if sig != mv["sig"]:
        if not _same_move(mv["sig"], sig, t0, mv["end"]):
            if TAIL_GUARD:
                _close_move()
                mv["first"], mv["searched"] = _clock(), 0.0
            mv["spent"], mv["searches"] = 0.0, 0
            mv["left"] = _count_leaves(board) if len(stack) >= 2 else 400
            mv["leaves"] = mv["left"]
        mv["sig"] = sig
    if ROOT_SEARCH and len(stack) >= 2 and _W is None:
        try:
            f = _from_root(board, w)
        except Exception:
            f = None
        if f is not None:
            mv["left"] -= 1
            mv["end"] = time.perf_counter()
            if TAIL_GUARD:
                mv["last"] = _clock()
            mv["spent"] += mv["end"] - t0
            return f
    share = (MOVE_BUDGET - mv["spent"]) / max(mv["left"], 1)
    limit = int(share / mv["node_cost"])
    limit = 1 if limit < 1 else MAX_NODES if limit > MAX_NODES else limit
    if FIXED_NODES:
        limit = FIXED_NODES
    depth0 = len(stack)
    budget = _Budget(limit, depth0, QS_CHECKS_LEAF)
    try:
        _, idx, val = _qsearch(board, -INF, INF, w, 0, budget)
    except Exception:
        while len(board.move_stack) > depth0:
            board.pop()
        idx, val = _sparse(board)
    end = time.perf_counter()
    mv["spent"] += end - t0
    mv["left"] -= 1
    mv["node_cost"] = 0.9 * mv["node_cost"] + 0.1 * ((end - t0) / budget.nodes)
    mv["end"] = end
    if TAIL_GUARD:
        mv["last"] = _clock()
    return _dense(idx, val)


def _close_move():
    """At the start of a move: what the previous one spent outside the search, per position."""
    mv = _move
    if mv["first"] is not None and mv["leaves"] > 0 and mv["last"] >= mv["first"]:
        outside = (mv["last"] - mv["first"]) - mv["searched"]
        _tail.append(max(outside, 0.0) / mv["leaves"])
        del _tail[:-8]
    mv["first"] = None


def _search_seconds():
    """The search budget of this move: ROOT_BUDGET, or less if the time outside the search
    (measured on the previous moves, on this machine) would take the move past MOVE_LIMIT."""
    if not TAIL_GUARD:
        return ROOT_BUDGET
    per = max(_tail) if _tail else FIRST_PER
    left = MOVE_LIMIT - TAIL_SAFETY * per * max(_move["leaves"], 1)
    return max(0.05, min(ROOT_BUDGET, left))


# --- Search from the current position ------------------------------------------
# With ROOT_SEARCH on, the first call of a move rebuilds the position on the board
# (the leaf minus the two half-moves the tournament search added) and searches it
# deeper with alpha-beta (iterative deepening, a transposition table, quiescence at
# the horizon) for up to ROOT_BUDGET seconds. Every position two half-moves below
# the root that this search visits gets the features at the end of its line, and
# the others get the line of their first move, so the tournament's minimax over
# these values chooses the move the deeper search chose. Moves that are worse by
# less than TIE are searched exactly, so a worse move never ties the best one.

ROOT_SEARCH = True
CPU_CLOCK = True          # the budget is CPU time (what the tournament limits), not wall time
WALL_CAP = 3.0            # ... and a search never runs past this much wall time (limit: 8 s)
ROOT_BUDGET = 1.8
ROOT_CAP = 1.8            # a move never starts a search that could take it past this
ROOT_NEXT = 0.6           # start another depth only if less than this share of the budget is used
ROOT_MAX_DEPTH = 64
ROOT_SOFT = 1.35          # 0: off. Else the usual time per move; ROOT_BUDGET is then only the hard limit
ROOT_UNSTABLE = 1.33      # with ROOT_SOFT: the soft time is multiplied by this while the best move keeps changing
TAIL_GUARD = True         # measure the time a move spends outside the search and keep the whole move under MOVE_LIMIT
MOVE_LIMIT = 1.9          # ... CPU seconds for the whole move (the tournament allows 2.0)
TAIL_SAFETY = 1.5         # ... the measured outside time is counted this many times
FIRST_PER = 3e-4          # ... before any move is measured, the outside time per position is taken as this
TIE = 1e-3
CHECK_EXT = True          # a side in check gets one more half-move
QS_CHECKS = True          # quiescence also tries quiet checks on its first half-move
QS_CHECK_MARGIN = 0.0     # ... unless the best capture line stays this many pawns below alpha (0: always)
NULL_MOVE = True          # deeper than the replayed half-moves: skip a turn to prove a cut-off
NULL_DEPTH = 3            # null move only with at least this many half-moves left
RFP = 1.0                 # reverse futility: near the horizon, a side this many pawns per half-move above beta stops
RFP_DEPTH = 3             # ... with at most this many half-moves left
RAZOR = 3.0               # razoring: near the horizon, a side this many pawns per half-move below alpha
RAZOR_DEPTH = 2           # ... (with at most this many half-moves left) gets only the capture search
NULL_R = 3                # the null move searches this many half-moves less
FUTILITY = 0.0            # one half-move from the horizon, skip quiet moves this many pawns below alpha
DELTA = 0.0               # quiescence skips captures that stay this many pawns below alpha
LMR = 0                   # from this depth on, late quiet moves are first searched one half-move shallower
EVAL_CACHE = True         # remember evaluations during one search
PARTIAL = True            # use the moves a deeper search finished before the time ran out
REP_PATH = True           # deeper than the replayed half-moves, a position already on the line from the root is a draw
QS_REP = False            # ... also inside the quiescence, at the nodes in check (perpetual checks past the horizon)
KEEP = False             # keep the table, the evaluations and the move order from move to move (no gain, ~4 KB an entry)
KEEP_MAX = 150_000        # entries kept per table
_EXACT, _LOWER, _UPPER = 0, 1, 2
_root = {"sig": None, "depth": 0, "moves": {}, "scores": {}}
_kept = {"w": None, "tt": {}, "cache": {}, "killers": {}, "history": {}}


def _tables(w):
    """Tables for a new search: the ones of the previous moves while the weights stay the same."""
    k = _kept
    if not KEEP or k["w"] is not w:
        k["w"], k["tt"], k["cache"], k["killers"], k["history"] = w, {}, {}, {}, {}
    else:
        for name in ("tt", "cache"):
            if len(k[name]) > KEEP_MAX:
                k[name] = {}
        if len(k["killers"]) > 512:
            k["killers"] = {}
        k["history"] = {m: h >> 2 for m, h in k["history"].items() if h >= 4}
    return k


def _key(b):
    return (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings, b.occupied_co[0], b.occupied_co[1],
            b.turn, b.castling_rights, b.ep_square, len(b.move_stack))


def _pos(b):
    return (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings, b.occupied_co[0], b.occupied_co[1],
            b.turn, b.castling_rights, b.ep_square)


class _Stop(Exception):
    pass


class _Searcher:
    def __init__(self, w, deadline, base):
        self.w, self.deadline, self.base = w, deadline, base
        self.path = {}                         # positions on the current line from the root (REP_PATH)
        self.wall = time.perf_counter() + WALL_CAP
        k = _tables(w)
        self.tt = k["tt"]
        self.killers = k["killers"]
        self.history = k["history"]
        self.nodes = 0
        self.leaves = {}
        self.qbudget = _Budget(MAX_NODES, base, QS_CHECKS, k["cache"] if EVAL_CACHE else None)

    def order(self, board, moves, tt_move, ply):
        killers = self.killers.get(ply, ())
        hist = self.history
        scored = []
        for m in moves:
            if m == tt_move:
                k = -1e9
            elif board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or 1
                k = -1e6 - 10 * _ORDER[victim] + _ORDER[board.piece_type_at(m.from_square)]
            elif m.promotion:
                k = -1e6 - 90
            elif m in killers:
                k = -1e5
            else:
                k = -hist.get((m.from_square, m.to_square), 0)
            scored.append((k, m))
        scored.sort(key=lambda x: x[0])
        return [m for _, m in scored]

    def staged(self, board, noisy, tt_move, ply):
        """The moves in the order of `order`, made in two stages: the quiet moves are
        generated only if no capture or promotion has cut the node off first."""
        if tt_move is not None:
            yield tt_move
        scored = []
        for m in noisy:
            if m == tt_move:
                continue
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or 1
                k = -1e6 - 10 * _ORDER[victim] + _ORDER[board.piece_type_at(m.from_square)]
            else:
                k = -1e6 - 90
            scored.append((k, m))
        scored.sort(key=lambda x: x[0])
        for _, m in scored:
            yield m
        killers = self.killers.get(ply, ())
        hist = self.history
        ep = board.ep_square
        scored = []
        for m in board.generate_legal_moves(BB_ALL, ~board.occupied_co[not board.turn]):
            if m.promotion or m == tt_move or (ep and board.is_capture(m)):
                continue
            scored.append((-1e5 if m in killers else -hist.get((m.from_square, m.to_square), 0), m))
        scored.sort(key=lambda x: x[0])
        for _, m in scored:
            yield m

    def static(self, board):
        """Evaluation of the position for the side to move (shares the quiescence cache)."""
        cache = self.qbudget.cache
        key = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings,
               board.occupied_co[0], board.turn, board.castling_rights, board.ep_square, len(board.move_stack))
        hit = cache.get(key) if cache is not None else None
        if hit is None:
            idx, val = _sparse(board)
            score = _dot(self.w, idx, val)
            if cache is not None:
                cache[key] = (idx, val, score)
        else:
            idx, val, score = hit
        return (score if board.turn else -score), idx, val

    def search(self, board, depth, alpha, beta, rel):
        if not REP_PATH:
            return self._search(board, depth, alpha, beta, rel)
        k = _pos(board)
        if rel > 2 and k in self.path:        # back to a position of this line: the other side can repeat it
            self.nodes += 1
            return 0.0, [], []
        path = self.path
        path[k] = path.get(k, 0) + 1
        try:
            return self._search(board, depth, alpha, beta, rel)
        finally:
            if path[k] == 1:
                del path[k]
            else:
                path[k] -= 1

    def _search(self, board, depth, alpha, beta, rel):
        self.nodes += 1
        if not self.nodes & 7 and (_clock() > self.deadline or time.perf_counter() > self.wall):
            raise _Stop
        ply = len(board.move_stack)
        sgn = 1 if board.turn else -1
        in_check = board.is_check()
        if in_check and CHECK_EXT and rel < 16:
            depth += 1
        noisy = None
        if depth > 0:                          # captures and promotions first, quiet moves only if needed
            noisy = list(board.generate_legal_captures())
            rank = BB_RANK_8 if board.turn else BB_RANK_1     # whole rank (BB_RANK_MASKS leaves out files a and h)
            if board.pawns & board.occupied_co[board.turn] & (rank >> 8 if board.turn else rank << 8):
                noisy += board.generate_legal_moves(board.pawns, rank & ~board.occupied)
        z = _result(board, ply, in_check, True if noisy else None)
        if z is not None:
            if not z:
                return 0.0, [], []
            idx, val = _decided(z, ply - self.base)
            return sgn * _dot(self.w, idx, val), idx, val
        if depth <= 0:
            self.qbudget.nodes = 0
            self.qbudget.path = self.path if QS_REP else None
            s, idx, val = _qsearch(board, alpha, beta, self.w, 0, self.qbudget, in_check)
            if rel == 2:
                self.leaves[_key(board)] = (idx, val)
            return s, idx, val
        key = _key(board)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            edepth, flag, escore, tt_move, ei, ev = entry
            if rel >= 2 and edepth >= depth and (flag == _EXACT or (flag == _LOWER and escore >= beta)
                                                 or (flag == _UPPER and escore <= alpha)):
                if rel == 2:
                    self.leaves[key] = (ei, ev)
                return escore, ei, ev
        if RFP and rel >= 3 and depth <= RFP_DEPTH and not in_check and -3.0 < beta < 3.0:
            s, si, sv = self.static(board)
            if s - RFP * depth * self.w[I_MAT] >= beta:
                return s, si, sv
        if RAZOR and rel >= 3 and depth <= RAZOR_DEPTH and not in_check and -3.0 < alpha < 3.0:
            s, si, sv = self.static(board)
            if s + RAZOR * depth * self.w[I_MAT] <= alpha:
                self.qbudget.nodes = 0
                self.qbudget.path = self.path if QS_REP else None
                q, qi, qv = _qsearch(board, alpha, alpha + 1e-9, self.w, 0, self.qbudget, in_check)
                if q <= alpha:
                    return q, qi, qv
        if (NULL_MOVE and rel >= 3 and depth >= NULL_DEPTH and not in_check and beta < INF
                and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
            board.push(chess.Move.null())
            path, self.path = self.path, {}    # a line with a skipped turn is not a real game: no repetitions across it
            try:
                s, ci, cv = self.search(board, depth - NULL_R, -beta, -beta + 1e-9, rel + 1)
            finally:
                self.path = path
            board.pop()
            if -s >= beta:
                return -s, ci, cv
        alpha0 = alpha
        best, bi, bv, bm = -INF, None, None, None
        futile = False
        if FUTILITY and depth == 1 and rel >= 2 and not in_check and alpha > -INF:
            self.qbudget.nodes = self.qbudget.limit                   # stand pat only
            self.qbudget.path = None
            stand, si, sv = _qsearch(board, alpha, beta, self.w, 1, self.qbudget)
            if stand + FUTILITY * self.w[I_MAT] <= alpha:
                futile = True
                best, bi, bv = stand, si, sv
        late = LMR and depth >= LMR and rel >= 2 and not in_check
        for n, m in enumerate(self.staged(board, noisy, tt_move, ply)):
            quiet = not m.promotion and not board.is_capture(m)
            if futile and quiet and not board.gives_check(m):
                continue
            board.push(m)
            if n == 0:
                s, ci, cv = self.search(board, depth - 1, -beta, -alpha, rel + 1)
                s = -s
            else:
                cut = 1 if late and n >= 3 and quiet and not board.is_check() else 0
                s, ci, cv = self.search(board, depth - 1 - cut, -alpha - 1e-9, -alpha, rel + 1)
                s = -s
                if cut and s > alpha:
                    s, ci, cv = self.search(board, depth - 1, -alpha - 1e-9, -alpha, rel + 1)
                    s = -s
                if alpha < s < beta:
                    s, ci, cv = self.search(board, depth - 1, -beta, -alpha, rel + 1)
                    s = -s
            board.pop()
            if s > best:
                best, bi, bv, bm = s, ci, cv, m
                if s > alpha:
                    alpha = s
                    if alpha >= beta:
                        if not board.is_capture(m):
                            ks = self.killers.setdefault(ply, [])
                            if m not in ks:
                                ks.insert(0, m)
                                del ks[2:]
                            h = (m.from_square, m.to_square)
                            self.history[h] = self.history.get(h, 0) + depth * depth
                        break
        flag = _UPPER if best <= alpha0 else _LOWER if best >= beta else _EXACT
        self.tt[key] = (depth, flag, best, bm, bi, bv)
        if rel == 2:
            self.leaves[key] = (bi, bv)
        return best, bi, bv

    def root(self, board, depth, order, done):
        """One iteration: for every root move, in `done` as soon as it is finished, the leaves
        below it, the features of its line and its value (exact unless worse than the best by TIE)."""
        best = -INF
        self.path = {_pos(board): 1}
        for m in order:
            board.push(m)
            self.leaves = {}
            floor = best - TIE
            s, ci, cv = self.search(board, depth - 1, -INF, -floor if floor > -INF else INF, 1)
            board.pop()
            s = -s
            done[m] = (self.leaves, (ci, cv), s)
            if s > best:
                best = s


def _clock():
    return time.process_time() if CPU_CLOCK else time.perf_counter()


def _search_from_root(root, w, seconds):
    t0 = _clock()
    searcher = _Searcher(w, t0 + seconds, len(root.move_stack))
    order = sorted(root.legal_moves, key=lambda m: not root.is_capture(m))
    depth_done, moves = 0, {}
    for depth in range(1, ROOT_MAX_DEPTH + 1):
        part = {}
        try:
            searcher.root(root, depth, order, part)
        except _Stop:
            while len(root.move_stack) > searcher.base:
                root.pop()
            if PARTIAL and depth_done >= 2 and part:
                # the deeper values count only if the best of them beats every move not yet
                # searched again: those keep their shallower value, so the replay still picks it
                best = max(v[2] for v in part.values())
                rest = max((v[2] for m, v in moves.items() if m not in part), default=-INF)
                if best >= rest + TIE:
                    moves = {**moves, **part}
            break
        prev = order[0] if depth_done else None
        depth_done, moves = depth, part
        order = sorted(order, key=lambda m: -part[m][2])
        target = seconds
        if ROOT_SOFT:
            changed = depth >= 3 and order[0] != prev
            target = min(seconds, ROOT_SOFT * (ROOT_UNSTABLE if changed else 1.0))
        if _clock() - t0 > ROOT_NEXT * target:      # the next depth would not finish
            break
    return depth_done, moves


def _from_root(board, w):
    """Features for a tournament leaf from the search of its root, or None to fall back.

    The root is identified by the game so far (every move but the last two). If
    the leaves of one move do not hang below a single root (a search deeper than
    two half-moves), the move's time caps the searches: after the first, another
    starts only while the move has spent less than ROOT_CAP - ROOT_BUDGET seconds.
    """
    stack = board.move_stack
    sig = tuple(stack[:-2])
    if sig != _root["sig"]:
        now = _clock()
        _root["sig"], _root["depth"] = sig, 0
        if _move["searches"] and _move["spent"] + ROOT_BUDGET > ROOT_CAP:   # a second search this move
            return None
        _move["searches"] += 1
        root = board.copy()
        root.pop()
        root.pop()
        _root["depth"], _root["moves"] = _search_from_root(root, w, _search_seconds())
        _root["scores"] = {m: v[2] for m, v in _root["moves"].items()}
        _move["spent"] += _clock() - now
        _move["searched"] += _clock() - now
    if _root["depth"] < 2:
        return None
    below = _root["moves"].get(stack[-2])
    if below is None:
        return None
    entry = below[0].get(_key(board))
    if entry is None:
        entry = below[1]
    return _dense(*entry)


# --- Training: TD-Leaf(lambda) self-play -------------------------------------------
# Same update as the TODO lines (w += alpha * (next value - value) * trace), but
# the value of a position is the value of the line its search found, and the
# trace collects the features at the end of that line (Baxter, Tridgell and
# Weaver's TD-Leaf). Both sides play with the weights being trained.

def _search_root(board, w, depth, rng, budget):
    """Best move from the root (ties at random) and the features at the end of its line."""
    best, choices = -INF, []
    for m in sorted(board.legal_moves, key=lambda m: not board.is_capture(m)):
        board.push(m)
        s, idx, val = _alphabeta(board, depth - 1, -INF, INF, w, budget)
        board.pop()
        s = -s
        if s > best + 1e-12:
            best, choices = s, [(m, idx, val)]
        elif s >= best - 1e-12:
            choices.append((m, idx, val))
    m, idx, val = rng.choice(choices)
    return m, idx, val


def _alphabeta(board, depth, alpha, beta, w, budget):
    z = game_result(board, len(board.move_stack))
    sgn = 1 if board.turn else -1
    if z is not None:
        if not z:
            return 0.0, [], []
        idx, val = _decided(z, len(board.move_stack) - budget.base)
        return sgn * _dot(w, idx, val), idx, val
    if depth <= 0:
        budget.nodes = 0
        return _qsearch(board, alpha, beta, w, 0, budget)
    best, bi, bv = -INF, None, None
    for m in sorted(board.legal_moves, key=lambda m: not board.is_capture(m)):
        board.push(m)
        s, i2, v2 = _alphabeta(board, depth - 1, -beta, -alpha, w, budget)
        board.pop()
        s = -s
        if s > best:
            best, bi, bv = s, i2, v2
            if s > alpha:
                alpha = s
                if alpha >= beta:
                    break
    return best, bi, bv


def train(minutes: float = 20, alpha: float = 0.002, lam: float = 0.7,
          epsilon: float = 0.05, seed: int = 0, depth: int = 1, random_plies: int = 6,
          bench_every: float = 120.0, opponents=None, on_progress=None, save: bool = True,
          alpha_halflife: float = 0.0, average: float = 0.0, resume=None) -> list[float]:
    """Self-play TD-Leaf(lambda). Learns WEIGHTS from all-zero weights and saves them into this file.

    Each move: search `depth` half-moves plus quiescence with the current weights,
    remember the features at the end of the chosen line and their value. At the
    end of the game, every position's value is pulled toward the next one (the
    last toward the result), weighted by the eligibility trace. With probability
    epsilon a random move is played instead, and the trace is cut there so the
    random move is not blamed on the positions before it. The first moves of each
    game are random (up to random_plies) so games differ.

    alpha_halflife: if set, the step size shrinks as alpha / (1 + games / alpha_halflife),
    so learning is fast at first and settles later.
    average: if set, a moving average of the weights over about that many games is
    kept as well (on_progress gets it as a third argument).
    resume: (weights, info, averaged weights or None) of an earlier session of this
    same run. Training goes on from there: the game count, the time, the curve and
    the results continue, and initial_weights stay the all-zero start.
    opponents: optional list of (share, name, agent), agent(board, rng) -> move.
    That share of the games is played against the agent (our colour at random)
    and only our own positions are learned from. Ctrl+C stops the training and
    keeps what was learned so far.
    """
    import signal

    global _W
    rng = random.Random(seed)
    w = [0.0] * N_FEATURES                 # training MUST start from all-zero weights
    initial_weights = list(w)
    w_avg = list(w)
    games = 0
    before = 0.0                           # minutes trained in earlier sessions
    results = {}                           # opponent -> [wins, draws, losses] from our side
    sessions = []
    if resume:
        rw, rinfo, ravg = resume
        if len(rw) != N_FEATURES or any(x != 0.0 for x in rinfo["initial_weights"]):
            raise ValueError("can only resume a run of this agent that started from all-zero weights")
        w = [float(x) for x in rw]
        initial_weights = list(rinfo["initial_weights"])
        w_avg = [float(x) for x in ravg] if ravg and average else list(w)
        games = rinfo["games"]
        before = rinfo["minutes"]
        results = {k: list(v) for k, v in rinfo.get("results_vs_opponents", {}).items()}
        sessions = list(rinfo.get("sessions", [{"games": 0, "minutes": 0.0, "hyperparameters": rinfo["hyperparameters"]}]))
        rng = random.Random(seed * 1_000_003 + games)
    _W = w
    t0 = time.time()
    failures = {}
    if resume:
        curve = [tuple(c) for c in rinfo["curve"]]
    else:
        b0 = benchmark(list(w), games=20, depth=1, seed=0)
        curve = [(0, b0["vs_random"], b0["vs_material"])]
    next_bench = bench_every
    stopped = False
    mix = [(share, name) for share, name, _ in opponents or []]
    hyper = {"method": "TD-Leaf(lambda)", "alpha": alpha, "alpha_halflife": alpha_halflife,
             "average": average,
             "lam": lam, "epsilon": epsilon,
             "depth": depth, "random_plies": random_plies, "seed": seed,
             "opponents": mix or "self-play"}
    sessions.append({"games": games, "minutes": before, "hyperparameters": hyper})
    print(f"Training for {minutes} min: alpha={alpha} lam={lam} epsilon={epsilon} depth={depth} "
          f"seed={seed} opponents={mix or 'self-play only'}"
          + (f" (resumed at game {games}, {before:.0f} min)" if resume else ""), flush=True)

    def info(final):
        return {
            "games": games,
            "minutes": round(before + (time.time() - t0) / 60, 2),
            "date": datetime.now().isoformat(timespec="seconds"),
            "initial_weights": initial_weights,
            "hyperparameters": hyper,
            "sessions": sessions,
            "curve": curve,
            "final": final,
            "results_vs_opponents": results,
        }

    try:
        while time.time() - t0 < minutes * 60:
            opp = None
            r = rng.random()
            for share, name, agent in opponents or []:
                if r < share:
                    if failures.get(name, 0) < 5:
                        opp = (name, agent)
                    break
                r -= share
            me = rng.random() < 0.5
            board = chess.Board()
            for _ in range(rng.randint(0, random_plies)):
                board.push(rng.choice(list(board.legal_moves)))
                if board.is_game_over():
                    break
            steps = []                      # (idx, val, value, random move after it)
            aborted = False
            while True:
                z = game_result(board, len(board.move_stack))
                if z is not None:
                    break
                if opp is not None and board.turn != me:
                    try:
                        board.push(opp[1](board, rng))
                        failures[opp[0]] = 0
                    except Exception as exc:
                        failures[opp[0]] = failures.get(opp[0], 0) + 1
                        print(f"  {opp[0]} failed ({exc!r}); game skipped", flush=True)
                        aborted = True
                        break
                    continue
                budget = _Budget(MAX_NODES, len(board.move_stack))
                move, idx, val = _search_root(board, w, depth, rng, budget)
                v = math.tanh(_dot(w, idx, val))
                explore = rng.random() < epsilon
                if explore:
                    move = rng.choice(list(board.legal_moves))
                steps.append((idx, val, v, explore))
                board.push(move)
            if aborted:
                continue
            step = alpha / (1.0 + games / alpha_halflife) if alpha_halflife else alpha
            trace = {}
            for t, (idx, val, v, explore) in enumerate(steps):
                if trace:
                    for k in trace:
                        trace[k] *= lam
                g = 1.0 - v * v
                for i, x in zip(idx, val):
                    trace[i] = trace.get(i, 0.0) + g * x
                if explore:
                    trace.clear()
                    continue
                v_next = steps[t + 1][2] if t + 1 < len(steps) else z
                delta = step * (v_next - v)
                if delta:
                    for k, e in trace.items():
                        w[k] += delta * e
            games += 1
            if average:
                beta = max(1.0 / games, 1.0 / average)
                for k in range(N_FEATURES):
                    w_avg[k] += beta * (w[k] - w_avg[k])
            if opp is not None:
                score = z if me else -z
                res = results.setdefault(opp[0], [0, 0, 0])
                res[0 if score > 0 else 1 if score == 0 else 2] += 1
            if time.time() - t0 >= next_bench:
                b = benchmark(list(w), games=20, depth=1, seed=games)
                curve.append((games, b["vs_random"], b["vs_material"]))
                extra = "  ".join(f"{n} {a}/{d}/{l}" for n, (a, d, l) in results.items())
                print(f"  t={before + (time.time() - t0) / 60:6.1f} min  games={games:6d}  "
                      f"vs_random={b['vs_random']:.0f}%  vs_material={b['vs_material']:.0f}%  {extra}", flush=True)
                if on_progress:
                    on_progress(list(w), info(None), list(w_avg) if average else None)
                next_bench += bench_every
    except KeyboardInterrupt:
        stopped = True
        print("Stopped with Ctrl+C: keeping what was learned so far.", flush=True)

    if stopped:
        final = {"vs_random": curve[-1][1], "vs_material": curve[-1][2]}
    else:
        final = benchmark(list(w), games=40, depth=1, seed=12345)
    _W = None
    print(f"Done: {games} games in {(time.time() - t0) / 60:.1f} min. "
          f"Last benchmark (depth 1): vs_random={final['vs_random']:.0f}%  vs_material={final['vs_material']:.0f}%")
    data = info(final)
    try:
        old = signal.signal(signal.SIGINT, signal.SIG_IGN)   # a second Ctrl+C must not cut a file in half
    except ValueError:
        old = None
    try:
        if on_progress:
            on_progress(list(w), data, list(w_avg) if average else None)
        if save:
            save_weights(w, data)
            print("Weights saved into", __file__)
    finally:
        if old is not None:
            signal.signal(signal.SIGINT, old)
    return w
