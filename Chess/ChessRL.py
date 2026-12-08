"""Week 11 Ai CUP

Run from any folder:

    python ChessRL.py train                 # self-play training (default 20 minutes)
    python ChessRL.py train --minutes 5
    python ChessRL.py check                 # self-check before submitting
    python ChessRL.py benchmark --depth 2   # your weights vs random / material agents

Requires Python 3.10+, python-chess and numpy (pip install chess numpy).
Edit only the STUDENT SECTION.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from datetime import datetime

import chess
import numpy as np

# ----------------------------------------------------------------------
# Tournament constants - same rules as the tournament, do not change!!!!!
# ----------------------------------------------------------------------
MAX_PLIES = 80            # a game is stopped after 80 plies (half-moves)
ADJUDICATION_MARGIN = 3   # at the cap, >= 3 material points ahead wins, otherwise draw
TOURNAMENT_DEPTH = 2      # the tournament search looks 2 plies ahead
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
# PIECE_VALUES is used ONLY for adjudication and the material baseline agent.

# ======================================================================
# STUDENT SECTION - change only the code between these two banners
# (the GENERATED WEIGHTS block below is written by save_weights())
# ======================================================================


def extract_features(board: "chess.Board", _engine={}) -> "list[float]":
    """Features of the calm position at the end of the pending captures (White's view).

    Same length on every call, all finite, and the board is left exactly as it came.
    An error anywhere inside falls back to the plain features of the position (a crash
    would lose the game).

    Everything it uses is defined in here and built on the first call (kept in
    _engine), so this one function works wherever it is called from.
    """
    if not _engine:
        try:
            import time

            import chess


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


            def _extract(board):
                nonlocal _boost
                t0 = time.perf_counter()
                w = _W if _W is not None else _weights()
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
            QS_REP = True            # ... also inside the quiescence, at the nodes in check (perpetual checks past the horizon)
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


            # copies of the supplied helpers above (identical), so nothing outside is needed
            MAX_PLIES = 80            # a game is stopped after 80 plies (half-moves)
            ADJUDICATION_MARGIN = 3   # at the cap, >= 3 material points ahead wins, otherwise draw
            PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

            def _material(board):
                """White-minus-Black material with the standard piece values."""
                return sum(
                    v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
                    for p, v in PIECE_VALUES.items()
                )


            def _natural_result(board):
                """Result (White's view) if the game really ended on the board, else None."""
                if board.is_checkmate():
                    return -1.0 if board.turn == chess.WHITE else 1.0
                if (board.is_stalemate() or board.is_insufficient_material()
                        or board.is_fifty_moves() or board.is_repetition(3)):
                    return 0.0
                return None


            def game_result(board, plies):
                """Tournament scoring from White's point of view, or None if the game goes on.

                Checkmate = +1 / -1. Stalemate, insufficient material, fifty-move rule and
                threefold repetition = 0. When `plies >= MAX_PLIES` the game is adjudicated
                by standard material: ADJUDICATION_MARGIN or more points ahead wins, else draw.
                """
                z = _natural_result(board)
                if z is not None:
                    return z
                if plies >= MAX_PLIES:
                    m = _material(board)
                    if abs(m) < ADJUDICATION_MARGIN:
                        return 0.0
                    return 1.0 if m > 0 else -1.0
                return None


            _OWN_WEIGHTS = [0.07988472854843247, 0.35222845389183044, 0.3204064632864536, 0.4540696334930679, 1.0121315394650623, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.004393075976637431, -0.0020898013918586914, -0.033194576119134046, -0.06955282677803214, -0.06446625864801421, 0.022665766603488638, 0.006588405815278291, -0.02483011037557538, -0.012958243219520145, -0.034590899622218854, 0.007397227315029223, -0.04112646392449252, -0.052191596144158116, -0.04911588002569525, 0.07082793598238439, -0.02938288930112622, 0.008939631798564905, -0.023357896601040994, -0.0204504899310727, 0.01635906187462784, -0.014123304051514811, -0.03381165527380164, -0.030847396032413207, -0.053442013062289254, 0.05068851984230871, 0.007625865709068136, 0.016385765776465614, -0.017830576221754466, -0.007030187673380938, -0.006608656059878866, 0.016673348802452068, -0.03675113810763086, 0.11219268831951539, 0.025475818556626853, 0.06371309078373223, 0.018941040342545665, 0.016815798071940453, 0.0653450095164675, 0.042507517487098294, 0.08418670284752247, 0.06609996207601072, 0.013928622821944354, 0.023847940030495545, -0.018100926980223215, -0.048169840633727576, 0.03872356843558926, -0.0041070569226265485, 0.01647919881709949, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.007830607472338685, -0.07522596212716091, -0.006249002783802122, -0.022905320653089506, -0.02727571940882123, -0.004884989144867504, -0.06743110760018835, -0.00026407711916937715, -0.024679265987398242, -0.04155489207917147, -0.0297361122150526, 0.004204327017671579, -0.015539921403696557, 0.00861114958043221, 0.008302637531007136, -0.03463207170857341, -0.07100359563429601, -0.04312958505784535, -0.006380421890777007, 0.024682937171852454, 0.04938236969357218, 0.024553415185014468, 0.038450787237937704, -0.029769312321895145, -0.014270121638482259, 0.02251065854210039, 0.02705601505620106, 0.007082650311832434, 0.06775855656352792, 0.06230240591801228, 0.06344610056014323, 0.021276015015860163, 0.0003784972106716778, 0.04276477942261213, 0.018382103709115742, 0.0836254458505867, 0.05944550540498615, 0.047451401186451796, 0.052724823262328996, 0.04895616735351852, 0.011537780548096017, 0.018264437523554073, 0.038794052775362194, 0.03950613440931377, 0.054872487557251326, -0.00977429922374789, 0.053891210109636774, 0.015450983633233242, -0.011721194055531797, -0.017640332294051098, -0.0010519573639453624, 0.01702850907252952, -0.007148108874708908, -0.0643731898345107, -0.0056633593942812975, 0.03433969166865463, -0.031123039918692513, -0.01211027337074448, 0.007450327765183964, -0.007220140119917384, -0.010418035894073027, -0.013303365955218414, -0.005307062736585793, -0.0026394646738084632, -0.030933312892083956, 0.00187529406295244, -0.039963483821283084, -0.013477719972524862, 0.012883687573084213, -0.051657225520672076, 0.0039651267108366485, 0.014393821270610525, 0.02315847406377608, -0.01804135070299363, -0.00489426954756803, -0.014732631748245989, -0.01802448561762005, 0.009959801412005358, 0.04393895813465055, 0.0033953439281823776, -0.06059461224459016, 0.05106231270059513, 0.05098531713650333, 0.014370787708131745, 0.01443631165749402, 0.02695675537644115, 0.05034826037879866, -0.013024865329020278, 0.0021653935585647026, 0.007390615445881348, 0.0201850987547578, 0.047648228971327124, 0.0404430421902361, 0.03018242812444523, -0.002969774778563175, 0.0060251281157143845, 0.004320788301393214, -0.02681755732491156, 0.020867149783329726, 0.031035644076907735, 0.0592561403966453, -0.011696104530170703, -0.021992647472659103, 0.009460085125384448, -0.013686938254678515, 0.03165397385497917, 0.00465241105270579, -0.008127503324633521, -0.013439848117028773, 0.03971947264495043, 0.009414269186195832, 0.05458743231827582, 0.011034744330702109, -0.02785434936924783, -0.0276228575931868, -0.009189083774299596, -0.039515281610417875, -0.0010679853355836935, 0.011447957760823392, -0.0009701802159967858, 0.03587333716922667, -0.022854223331079948, -0.008120711647346006, -0.021121218626201733, -0.01289693457587481, 0.016258749475107928, -0.00261250437764216, 0.042953782190938296, -0.0033637306591775616, 0.024976409783617218, 0.03017524557398884, 0.01646779180075826, 0.043458235543744714, 0.05563966261462778, 0.0028025353577534793, -0.0008822386559665846, -0.020113281990086926, -0.028728564026792622, 0.008404204371494809, -0.0053635946858615995, 0.01949287804255568, 0.023207037929872183, -0.0027368502231882807, -0.0614312029807004, -0.02679909892557587, -0.014940523315239217, 0.01555288821186137, -0.004450452934210446, 0.007916922932891335, 0.021225072243664506, 0.008309731006698554, -0.021808590284131988, -0.023354835674355562, -0.012373088718587957, 0.010435480803278127, -0.007757541598039335, 0.009004681414392937, 0.014805435656858002, -0.013443998004737176, 0.017957214046571964, 0.014069255923835898, 0.0023836036653574824, 0.031655640812494425, 0.0179893633052716, 0.026036853656627085, 0.014181155553657504, 0.010787301631695776, 0.006196589413449893, 0.018320951842784657, 0.024667982497390165, 0.05621363310904546, 0.03416423350266745, 0.04848184783718918, 0.04667102448237745, 0.040480814871121144, 0.026876938167270475, -0.006501235750873243, -0.0019787065764918363, 0.019314906965440165, 0.010363046518705305, 0.000697678589700932, 0.013756736010150095, 0.014299037555106043, 0.01543915309015992, -0.015734273818480804, -0.0032759715114126873, -0.008865337827242645, -0.022348126816338694, -0.02930627109836404, -0.0013019662557368667, -0.020777723045494217, -0.011172337465974503, -0.02703465476752211, 0.005282534122972066, -0.011936145105762647, 0.024943748657689037, 0.016357284325348408, 0.003310692218950503, 0.011652567197886174, -2.7785888361480192e-05, 0.014016502540592954, 0.005587783270079254, 0.009293155492176523, 0.003167473826483201, 0.024874105831107527, 0.04429135704480533, 0.033078098400290766, 0.007143602660382206, -0.01568912311663454, 0.031313760585616, 0.011661216360792682, 0.014973338805978934, 0.012319523220715233, 0.019362365020692947, 0.039040631812954064, 0.008007831006178301, 0.01136451364332424, -0.008368756692281525, 0.02185876693831654, 0.008424776768482429, 0.03116274206817737, 0.03877298215441836, 0.007132981771279012, 0.04209778653956479, 0.009540707448802501, 0.007068222217792885, -0.017081125371639732, -0.021532590666521596, 0.01609550890459906, 0.008427857731562308, 0.04047598762020627, 0.03208267730648722, 0.024636644735759234, 0.04708692603762899, 0.024286785102731648, 0.02407035209704557, 0.027295462887402238, 0.04316507983393469, 0.09112673641756835, 0.014855483943312842, 0.024446934769704276, 0.009204292389876592, 0.01620060058602023, 0.04499776736467067, 0.005777244888030374, 0.07906765426422406, 0.03452717131916986, 0.07545446805931527, -0.030014451097950135, -0.004142250310056902, -0.04745780392425587, -0.01088742477061844, -0.018574229111961386, 0.008959750457543785, -0.0018754222085540524, 0.017410863828527745, -0.02546693622137621, 0.08505785793225185, 0.07916240546145946, -0.09444031661303162, 0.047746714732156983, -0.03115774182235489, 0.10986504435884553, 0.04673062822799294, 0.035294304751872965, 0.011295287468787678, 0.002522950567615324, -0.02504989181346402, -0.0637333565700981, 0.01554567447198044, 0.1027722000716642, 0.08767451569147704, -0.009009579923817282, -0.0010730707805073323, -0.028130443011146478, -0.0653566648632915, -0.04929984652792079, -0.027637917553740215, 0.014395802136250035, 0.006914368501703115, -0.011630966698720413, -0.0019087834597789157, -0.008734355886030868, -0.03240301637916453, -0.02227086235540897, -0.03833958849722913, -0.024811482184384684, -0.028063973490718905, -0.010211818102869395, -0.00409866770684557, -0.006574790660154273, -0.0062023706196654834, -0.00029390909216473545, -0.004286432308202974, -0.012264274219072242, -0.008088886062477214, -0.0029514891491925865, -0.0002532304763423225, -0.0026759997872488703, -0.000701550307573535, 0.0005671290454719325, 0.0072683410781610985, 0.0021462733882282436, -0.0035097440992922445, 0.0016793611799963246, -0.0029494211592029124, -0.0018597113668421903, -0.00021651858201322436, 0.0006161647613773171, -0.0001312169185639921, -9.716116219346954e-05, 5.751275262874163e-05, -0.001481130796492256, -0.0003295047789651936, 2.563715798025305e-06, -2.0168475744133027e-05, -0.0004750673908174619, -4.948247335297064e-05, 0.00023341112936686256, 0.000692828922380525, -0.024325590280438868, -0.00047100057180152557, -0.0040348430222531895, -0.06398698484997901, -0.05484821312981913, -0.029561661992506077, -0.006668484591835085, -0.10753714839722228, 0.03794487306397895, 0.003444817242132639, 0.018784343374265565, 0.0258080427783518, 0.011394184404070107, 0.040071865353808515, 0.04498123341124185, 0.01699319287423371, -0.00333049431544756, 0.01568108506255079, 0.012514871059517749, -0.004620730534197706, 0.02013701023315754, 0.023093062301390223, 0.054133892318558745, 0.06038056233460862, -0.014397825858493224, 0.015621406598409349, 0.012200957895977914, -0.022936855020407494, -0.016877078856701665, -0.01913735216949499, -0.004209470602786006, -0.024133817389233314, -0.009823406228854713, -0.0014005624191149662, 0.006073881067453107, -0.0037805545848654137, 0.0024607047881229295, -0.010622656979972554, -0.01586157621140523, -0.009194703310288418, -0.00030571778231392263, 0.008742047837215354, 0.004939485789969497, -0.004610221424977899, 0.0037096302878963155, 0.019614468543820502, 0.006315978902271928, 0.002214234558473458, -0.00017530908771146676, -0.002429274654078207, -0.003327230043328088, -0.0014472056964328866, 0.001442177929608708, 0.0015901403331327775, -0.0007383842991236152, 7.553683978779337e-05, -0.0031036066921688553, -0.0020370721115662974, -0.0006504963621004491, 0.00023215881415554942, -0.0011481686453542923, -0.00012370383680125006, -0.0002638835104090413, 0.0015254394653230325, 0.0877393663145107, 0.07700553411969947, 0.07942161684301673, 0.05930890512243693, 0.020260465205451078, -0.0028432316751073527, -0.04496536617105696, 0.014460367391723251, 0.020999996114082934, 0.004278268407389277, 0.04111611343617453, 0.035423966829754565, -0.0067992494781148865, 0.021724215172045935, -0.02698216346061953, -0.04813800459849734, -0.05559429414136066, -0.048576835575127805, -0.014538378810484403, 0.08870146764456156, 0.024516263450006445, 0.04455170431220444, 0.06448655033040868, 0.033297521174478435, 0.06539061640189661, 0.04178451608544421, -0.023085740111370465, -0.07619025667289216, -0.06380907151754306, -0.056604466818594296, -0.02058609458531688, -0.10537989710380838, -0.133511811596887, -0.14438970303797488, -0.027585731979072218, 0.0521501292909822, 0.4033108246109318, 0.08219809815251221, -0.051817303618514596, -0.005999683353734603, 0.007564986958803674, 0.08249554239987553, 0.06920498158849853, 0.12307630868705867, 1.7178039780957897]   # copy of WEIGHTS, used only if WEIGHTS is not there

            def _weights():
                try:
                    w = WEIGHTS
                except NameError:
                    w = None
                return w if w is not None and len(w) == N_FEATURES else _OWN_WEIGHTS

            def _set_training_weights(w):
                nonlocal _W
                _W = w

            def _play(board):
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

            names = dict(locals())
            del names["board"], names["_engine"]
            _engine.update(names)
        except Exception:          # never expected: still a legal answer of the right length
            _engine["_play"] = lambda b: [0.0] * 498
    if board is None:              # train() only wants the engine built
        return None
    return _engine["_play"](board)


def _engine_names():
    """The names defined inside extract_features (training uses its search)."""
    extract_features(None)
    return extract_features.__defaults__[0]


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

    E = _engine_names()
    N_FEATURES, MAX_NODES, _Budget, _search_root, _dot = (
        E["N_FEATURES"], E["MAX_NODES"], E["_Budget"], E["_search_root"], E["_dot"])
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
    E["_set_training_weights"](w)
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
    E["_set_training_weights"](None)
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

# ======================================================================
# SUPPLIED HELPERS - do not change (the tournament uses its own identical copy)
# ======================================================================


def _material(board: chess.Board) -> int:
    """White-minus-Black material with the standard piece values."""
    return sum(
        v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
        for p, v in PIECE_VALUES.items()
    )


def _natural_result(board: chess.Board) -> float | None:
    """Result (White's view) if the game really ended on the board, else None."""
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_fifty_moves() or board.is_repetition(3)):
        return 0.0
    return None


def game_result(board: chess.Board, plies: int) -> float | None:
    """Tournament scoring from White's point of view, or None if the game goes on.

    Checkmate = +1 / -1. Stalemate, insufficient material, fifty-move rule and
    threefold repetition = 0. When `plies >= MAX_PLIES` the game is adjudicated
    by standard material: ADJUDICATION_MARGIN or more points ahead wins, else draw.
    """
    z = _natural_result(board)
    if z is not None:
        return z
    if plies >= MAX_PLIES:
        m = _material(board)
        if abs(m) < ADJUDICATION_MARGIN:
            return 0.0
        return 1.0 if m > 0 else -1.0
    return None


class ChessEnv:
    """Gymnasium-style chess environment (no gymnasium dependency).

    reset(seed=None) -> (board, info)
    step(move) -> (board, reward, terminated, truncated, info)
    The reward is 0 until the game ends, then game_result (White's view).
    terminated = real game end; truncated = ply cap reached (reward = adjudication).
    """

    def __init__(self) -> None:
        self.board = chess.Board()
        self.plies = 0

    def reset(self, seed: int | None = None):
        self.board = chess.Board()
        self.plies = 0
        return self.board, {"plies": 0}

    def step(self, move: chess.Move):
        self.board.push(move)
        self.plies += 1
        z = game_result(self.board, self.plies)
        terminated = _natural_result(self.board) is not None
        truncated = (not terminated) and z is not None
        reward = 0.0 if z is None else z
        return self.board, reward, terminated, truncated, {"plies": self.plies}


def value(board: chess.Board, weights) -> float:
    """V(s) = tanh(w . features(s)) for White; +1 / -1 if the side to move is mated."""
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    return math.tanh(float(np.dot(weights, extract_features(board))))


def _search(board: chess.Board, evaluate, depth: int, rng: random.Random, plies: int | None):
    """Negamax alpha-beta over `evaluate(board)` (White's view in [-1, 1])."""
    if plies is None:
        plies = len(board.move_stack)

    def negamax(depth, alpha, beta, color, ply):
        z = game_result(board, ply)
        if z is not None:
            return color * z * 1000.0  # mate / adjudicated win = +-1000, draw = 0
        if depth == 0:
            return color * evaluate(board)
        best = -1e9
        for m in sorted(board.legal_moves, key=lambda m: not board.is_capture(m)):  # captures first
            board.push(m)
            v = -negamax(depth - 1, -beta, -alpha, -color, ply + 1)
            board.pop()
            if v > best:
                best = v
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        return best

    color = 1 if board.turn == chess.WHITE else -1
    best_moves, best_v = [], -1e9
    for m in list(board.legal_moves):
        board.push(m)
        v = -negamax(depth - 1, -1e9, 1e9, -color, plies + 1)
        board.pop()
        if v > best_v + 1e-9:
            best_moves, best_v = [m], v
        elif abs(v - best_v) <= 1e-9:
            best_moves.append(m)
    return rng.choice(best_moves)


def search_move(board: chess.Board, weights, depth: int, rng: random.Random,
                plies: int | None = None) -> chess.Move:
    """The tournament search: negamax alpha-beta of the given depth over value().

    Captures are searched first; mate scores are +-1000; terminal detection uses
    game_result with the current ply count (default: len(board.move_stack)), so
    adjudication at MAX_PLIES is consistent. Ties are broken randomly with `rng`.
    """
    return _search(board, lambda b: value(b, weights), depth, rng, plies)


def choose_move(board: chess.Board, weights, epsilon: float, rng: random.Random,
                depth: int = 1) -> chess.Move:
    """Epsilon-greedy move for training: random with probability epsilon, else search."""
    if epsilon and rng.random() < epsilon:
        return rng.choice(list(board.legal_moves))
    return search_move(board, weights, depth, rng)


def material_eval(board: chess.Board) -> float:
    """Baseline evaluation in [-1, 1]: tanh(0.3 * material), independent of extract_features."""
    return math.tanh(0.3 * _material(board))


def material_agent(board: chess.Board, rng: random.Random, depth: int = 1) -> chess.Move:
    """Baseline opponent: the same search with the plain material evaluation."""
    return _search(board, material_eval, depth, rng, None)


def random_agent(board: chess.Board, rng: random.Random, depth: int = 1) -> chess.Move:
    return rng.choice(list(board.legal_moves))


def play_game(white, black, rng: random.Random, depth: int = 1) -> float:
    """Play one game; white/black are agents `agent(board, rng, depth) -> move`.

    Returns the tournament result from White's point of view (+1, 0, -1).
    """
    env = ChessEnv()
    board, _ = env.reset()
    while True:
        agent = white if board.turn == chess.WHITE else black
        board, z, terminated, truncated, _ = env.step(agent(board, rng, depth))
        if terminated or truncated:
            return z


def _weights_agent(weights):
    return lambda board, rng, depth: search_move(board, weights, depth, rng)


def benchmark(weights, games: int = 40, depth: int = 1, seed: int = 0) -> dict:
    """Score % of `weights` against random and material agents, both colours.

    score = (wins + draws / 2) / games * 100. `games` is per opponent.
    """
    rng = random.Random(seed)
    me = _weights_agent(weights)
    out = {}
    for name, opp in (("vs_random", random_agent), ("vs_material", material_agent)):
        pts = 0.0
        for g in range(games):
            if g % 2 == 0:
                z = play_game(me, opp, rng, depth)       # I am White
            else:
                z = -play_game(opp, me, rng, depth)      # I am Black
            pts += (z + 1) / 2
        out[name] = round(100.0 * pts / games, 1)
    return out


#Here lies the black magic. Do not touch, next-level code 😎
def save_weights(weights, info: dict) -> None:
    import pprint

    bad = [i for i, x in enumerate(weights) if not math.isfinite(float(x))]
    if bad:
        raise ValueError(
            f"save_weights: refusing to save non-finite weights (NaN/inf at index {bad[:5]}). "
            "Training diverged: lower alpha or rescale the features. The file was NOT modified.")
    with open(__file__, "rb") as fh:
        text = fh.read().decode("utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    start = next(i for i, l in enumerate(lines) if l.startswith(GEN_START))
    end = next(i for i, l in enumerate(lines) if l.startswith(GEN_END))
    block = ["WEIGHTS = [" + ", ".join(repr(float(x)) for x in weights) + "]",
             "TRAINING_INFO = " + pprint.pformat(info, width=100, sort_dicts=False)]
    new = lines[:start + 1] + nl.join(block).split(nl) + lines[end:]
    with open(__file__, "wb") as fh:
        fh.write(nl.join(new).encode("utf-8"))


GEN_START = "# >>> GENERATED WEIGHTS"
GEN_END = "# <<< GENERATED WEIGHTS"

# Forbidden in your file (the tournament checks the very same list; see README_ALUNOS.md).
FORBIDDEN_ROOTS = {"subprocess", "socket", "multiprocessing", "ctypes", "requests", "urllib", "http",
                   "ftplib", "smtplib", "telnetlib", "pty", "stockfish", "importlib", "asyncio.subprocess",
                   "gc", "builtins", "inspect"}
FORBIDDEN_PREFIXES = ("chess.engine", "chess.syzygy", "chess.polyglot")
FORBIDDEN_OS = {"system", "popen", "fork", "forkpty", "kill", "startfile", "execv", "execve", "execl",
                "execlp", "execvp", "spawnl", "spawnv", "spawnlp", "spawnvp", "posix_spawn"}
FORBIDDEN_SYS = {"modules", "_getframe", "settrace", "setprofile"}   # sys.<name>
FORBIDDEN_NAMES = {"__import__", "__builtins__"}


def _forbidden_uses(tree) -> list[str]:
    """Forbidden imports / calls found in a parsed file (an ast tree), sorted."""
    import ast

    bad = set()
    aliases = {}                       # "import sys as s" -> s means sys
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]

    def check_name(name):
        if name and (any(name == r or name.startswith(r + ".") for r in FORBIDDEN_ROOTS)
                     or name.startswith(FORBIDDEN_PREFIXES)):
            bad.add(name)

    def os_bad(name):
        return name in FORBIDDEN_OS or name.startswith(("exec", "spawn"))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                check_name(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            check_name(mod)
            for a in node.names:
                check_name(f"{mod}.{a.name}" if mod else a.name)
                if mod == "os" and os_bad(a.name):
                    bad.add(f"os.{a.name}")
                if mod == "sys" and a.name in FORBIDDEN_SYS:
                    bad.add(f"sys.{a.name}")
                if mod == "chess" and a.name == "engine":
                    bad.add("chess.engine")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = aliases.get(node.value.id, node.value.id)
            if owner == "os" and os_bad(node.attr):
                bad.add(f"os.{node.attr}")
            if owner == "sys" and node.attr in FORBIDDEN_SYS:
                bad.add(f"sys.{node.attr}")
            if owner == "chess" and node.attr == "engine":
                bad.add("chess.engine")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            bad.add(node.id)
    return sorted(bad)


def self_check() -> bool:
    """Pre-submission checks. Prints a PASS/FAIL report and returns True if all pass."""
    import ast

    ok = True

    def report(name, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}".rstrip())

    n = len(extract_features(chess.Board()))
    report("WEIGHTS length matches features", len(WEIGHTS) == n,
           f"(weights={len(WEIGHTS)}, features={n})")
    rng = random.Random(1)
    good, positions = True, []
    for _ in range(50):
        b = chess.Board()
        for _ in range(rng.randint(0, 60)):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        before = b.fen()
        f = extract_features(b)
        if (len(f) != n or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in f)
                or b.fen() != before):
            good = False
        if not b.is_game_over() and len(b.move_stack) >= 10:
            positions.append(b)
    report("features finite, same length, board untouched (50 positions)", good)
    if not np.any(WEIGHTS):
        print("[WARN] WEIGHTS are all zero: run `python ChessRL.py train` first")

    sample = positions[:5]
    if sample:
        # The tournament limit is on the CPU time spent in extract_features per move
        # (2.0 s, or 8 s wall): measure exactly that over a depth-2 search.
        def feature_cpu(b):
            spent = 0.0

            def timed_value(bd):
                nonlocal spent
                if bd.is_checkmate():
                    return -1.0 if bd.turn == chess.WHITE else 1.0
                t0 = time.process_time()
                f = extract_features(bd)
                spent += time.process_time() - t0
                return math.tanh(float(np.dot(WEIGHTS, f)))

            _search(b.copy(), timed_value, TOURNAMENT_DEPTH, random.Random(2), None)
            return spent

        costs = [feature_cpu(b) for b in sample]
        avg, worst = sum(costs) / len(costs), max(costs)
        report("feature CPU per depth-2 move < 1.0 s (tournament limit 2.0 s)", worst < 1.0,
               f"(avg {avg:.3f} s, worst {worst:.3f} s)")
        if worst > 0.5:
            print("[WARN] above 0.5 s per move: simplify extract_features; more than 2.0 s CPU "
                  "(or 8 s wall) in one move loses the game")

    if np.any(WEIGHTS):
        # Training must start from all-zero weights; TRAINING_INFO is inspected by the teacher.
        try:
            info = TRAINING_INFO
            init, curve = info.get("initial_weights"), info.get("curve")
            from_zero = (isinstance(init, list) and len(init) == len(WEIGHTS) and not any(init)
                         and bool(info.get("games")) and bool(curve) and curve[0][0] == 0)
        except Exception:
            from_zero = False
        report("TRAINING_INFO shows training from all-zero weights (initial_weights, curve from games 0)",
               from_zero, "" if from_zero else "(hand-set or warm-started weights are disqualified)")

    with open(__file__, encoding="utf-8") as fh:
        bad = _forbidden_uses(ast.parse(fh.read()))
    report("no forbidden imports", not bad, f"({sorted(set(bad))})" if bad else "")
    print("OVERALL:", "PASS" if ok else "FAIL")
    return ok


# ======================================================================
# GENERATED WEIGHTS - written by save_weights(); the tournament imports
# only extract_features and WEIGHTS from this file.
# ======================================================================
# >>> GENERATED WEIGHTS — written by save_weights(), do not edit by hand
WEIGHTS = [0.07988472854843247, 0.35222845389183044, 0.3204064632864536, 0.4540696334930679, 1.0121315394650623, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.004393075976637431, -0.0020898013918586914, -0.033194576119134046, -0.06955282677803214, -0.06446625864801421, 0.022665766603488638, 0.006588405815278291, -0.02483011037557538, -0.012958243219520145, -0.034590899622218854, 0.007397227315029223, -0.04112646392449252, -0.052191596144158116, -0.04911588002569525, 0.07082793598238439, -0.02938288930112622, 0.008939631798564905, -0.023357896601040994, -0.0204504899310727, 0.01635906187462784, -0.014123304051514811, -0.03381165527380164, -0.030847396032413207, -0.053442013062289254, 0.05068851984230871, 0.007625865709068136, 0.016385765776465614, -0.017830576221754466, -0.007030187673380938, -0.006608656059878866, 0.016673348802452068, -0.03675113810763086, 0.11219268831951539, 0.025475818556626853, 0.06371309078373223, 0.018941040342545665, 0.016815798071940453, 0.0653450095164675, 0.042507517487098294, 0.08418670284752247, 0.06609996207601072, 0.013928622821944354, 0.023847940030495545, -0.018100926980223215, -0.048169840633727576, 0.03872356843558926, -0.0041070569226265485, 0.01647919881709949, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.007830607472338685, -0.07522596212716091, -0.006249002783802122, -0.022905320653089506, -0.02727571940882123, -0.004884989144867504, -0.06743110760018835, -0.00026407711916937715, -0.024679265987398242, -0.04155489207917147, -0.0297361122150526, 0.004204327017671579, -0.015539921403696557, 0.00861114958043221, 0.008302637531007136, -0.03463207170857341, -0.07100359563429601, -0.04312958505784535, -0.006380421890777007, 0.024682937171852454, 0.04938236969357218, 0.024553415185014468, 0.038450787237937704, -0.029769312321895145, -0.014270121638482259, 0.02251065854210039, 0.02705601505620106, 0.007082650311832434, 0.06775855656352792, 0.06230240591801228, 0.06344610056014323, 0.021276015015860163, 0.0003784972106716778, 0.04276477942261213, 0.018382103709115742, 0.0836254458505867, 0.05944550540498615, 0.047451401186451796, 0.052724823262328996, 0.04895616735351852, 0.011537780548096017, 0.018264437523554073, 0.038794052775362194, 0.03950613440931377, 0.054872487557251326, -0.00977429922374789, 0.053891210109636774, 0.015450983633233242, -0.011721194055531797, -0.017640332294051098, -0.0010519573639453624, 0.01702850907252952, -0.007148108874708908, -0.0643731898345107, -0.0056633593942812975, 0.03433969166865463, -0.031123039918692513, -0.01211027337074448, 0.007450327765183964, -0.007220140119917384, -0.010418035894073027, -0.013303365955218414, -0.005307062736585793, -0.0026394646738084632, -0.030933312892083956, 0.00187529406295244, -0.039963483821283084, -0.013477719972524862, 0.012883687573084213, -0.051657225520672076, 0.0039651267108366485, 0.014393821270610525, 0.02315847406377608, -0.01804135070299363, -0.00489426954756803, -0.014732631748245989, -0.01802448561762005, 0.009959801412005358, 0.04393895813465055, 0.0033953439281823776, -0.06059461224459016, 0.05106231270059513, 0.05098531713650333, 0.014370787708131745, 0.01443631165749402, 0.02695675537644115, 0.05034826037879866, -0.013024865329020278, 0.0021653935585647026, 0.007390615445881348, 0.0201850987547578, 0.047648228971327124, 0.0404430421902361, 0.03018242812444523, -0.002969774778563175, 0.0060251281157143845, 0.004320788301393214, -0.02681755732491156, 0.020867149783329726, 0.031035644076907735, 0.0592561403966453, -0.011696104530170703, -0.021992647472659103, 0.009460085125384448, -0.013686938254678515, 0.03165397385497917, 0.00465241105270579, -0.008127503324633521, -0.013439848117028773, 0.03971947264495043, 0.009414269186195832, 0.05458743231827582, 0.011034744330702109, -0.02785434936924783, -0.0276228575931868, -0.009189083774299596, -0.039515281610417875, -0.0010679853355836935, 0.011447957760823392, -0.0009701802159967858, 0.03587333716922667, -0.022854223331079948, -0.008120711647346006, -0.021121218626201733, -0.01289693457587481, 0.016258749475107928, -0.00261250437764216, 0.042953782190938296, -0.0033637306591775616, 0.024976409783617218, 0.03017524557398884, 0.01646779180075826, 0.043458235543744714, 0.05563966261462778, 0.0028025353577534793, -0.0008822386559665846, -0.020113281990086926, -0.028728564026792622, 0.008404204371494809, -0.0053635946858615995, 0.01949287804255568, 0.023207037929872183, -0.0027368502231882807, -0.0614312029807004, -0.02679909892557587, -0.014940523315239217, 0.01555288821186137, -0.004450452934210446, 0.007916922932891335, 0.021225072243664506, 0.008309731006698554, -0.021808590284131988, -0.023354835674355562, -0.012373088718587957, 0.010435480803278127, -0.007757541598039335, 0.009004681414392937, 0.014805435656858002, -0.013443998004737176, 0.017957214046571964, 0.014069255923835898, 0.0023836036653574824, 0.031655640812494425, 0.0179893633052716, 0.026036853656627085, 0.014181155553657504, 0.010787301631695776, 0.006196589413449893, 0.018320951842784657, 0.024667982497390165, 0.05621363310904546, 0.03416423350266745, 0.04848184783718918, 0.04667102448237745, 0.040480814871121144, 0.026876938167270475, -0.006501235750873243, -0.0019787065764918363, 0.019314906965440165, 0.010363046518705305, 0.000697678589700932, 0.013756736010150095, 0.014299037555106043, 0.01543915309015992, -0.015734273818480804, -0.0032759715114126873, -0.008865337827242645, -0.022348126816338694, -0.02930627109836404, -0.0013019662557368667, -0.020777723045494217, -0.011172337465974503, -0.02703465476752211, 0.005282534122972066, -0.011936145105762647, 0.024943748657689037, 0.016357284325348408, 0.003310692218950503, 0.011652567197886174, -2.7785888361480192e-05, 0.014016502540592954, 0.005587783270079254, 0.009293155492176523, 0.003167473826483201, 0.024874105831107527, 0.04429135704480533, 0.033078098400290766, 0.007143602660382206, -0.01568912311663454, 0.031313760585616, 0.011661216360792682, 0.014973338805978934, 0.012319523220715233, 0.019362365020692947, 0.039040631812954064, 0.008007831006178301, 0.01136451364332424, -0.008368756692281525, 0.02185876693831654, 0.008424776768482429, 0.03116274206817737, 0.03877298215441836, 0.007132981771279012, 0.04209778653956479, 0.009540707448802501, 0.007068222217792885, -0.017081125371639732, -0.021532590666521596, 0.01609550890459906, 0.008427857731562308, 0.04047598762020627, 0.03208267730648722, 0.024636644735759234, 0.04708692603762899, 0.024286785102731648, 0.02407035209704557, 0.027295462887402238, 0.04316507983393469, 0.09112673641756835, 0.014855483943312842, 0.024446934769704276, 0.009204292389876592, 0.01620060058602023, 0.04499776736467067, 0.005777244888030374, 0.07906765426422406, 0.03452717131916986, 0.07545446805931527, -0.030014451097950135, -0.004142250310056902, -0.04745780392425587, -0.01088742477061844, -0.018574229111961386, 0.008959750457543785, -0.0018754222085540524, 0.017410863828527745, -0.02546693622137621, 0.08505785793225185, 0.07916240546145946, -0.09444031661303162, 0.047746714732156983, -0.03115774182235489, 0.10986504435884553, 0.04673062822799294, 0.035294304751872965, 0.011295287468787678, 0.002522950567615324, -0.02504989181346402, -0.0637333565700981, 0.01554567447198044, 0.1027722000716642, 0.08767451569147704, -0.009009579923817282, -0.0010730707805073323, -0.028130443011146478, -0.0653566648632915, -0.04929984652792079, -0.027637917553740215, 0.014395802136250035, 0.006914368501703115, -0.011630966698720413, -0.0019087834597789157, -0.008734355886030868, -0.03240301637916453, -0.02227086235540897, -0.03833958849722913, -0.024811482184384684, -0.028063973490718905, -0.010211818102869395, -0.00409866770684557, -0.006574790660154273, -0.0062023706196654834, -0.00029390909216473545, -0.004286432308202974, -0.012264274219072242, -0.008088886062477214, -0.0029514891491925865, -0.0002532304763423225, -0.0026759997872488703, -0.000701550307573535, 0.0005671290454719325, 0.0072683410781610985, 0.0021462733882282436, -0.0035097440992922445, 0.0016793611799963246, -0.0029494211592029124, -0.0018597113668421903, -0.00021651858201322436, 0.0006161647613773171, -0.0001312169185639921, -9.716116219346954e-05, 5.751275262874163e-05, -0.001481130796492256, -0.0003295047789651936, 2.563715798025305e-06, -2.0168475744133027e-05, -0.0004750673908174619, -4.948247335297064e-05, 0.00023341112936686256, 0.000692828922380525, -0.024325590280438868, -0.00047100057180152557, -0.0040348430222531895, -0.06398698484997901, -0.05484821312981913, -0.029561661992506077, -0.006668484591835085, -0.10753714839722228, 0.03794487306397895, 0.003444817242132639, 0.018784343374265565, 0.0258080427783518, 0.011394184404070107, 0.040071865353808515, 0.04498123341124185, 0.01699319287423371, -0.00333049431544756, 0.01568108506255079, 0.012514871059517749, -0.004620730534197706, 0.02013701023315754, 0.023093062301390223, 0.054133892318558745, 0.06038056233460862, -0.014397825858493224, 0.015621406598409349, 0.012200957895977914, -0.022936855020407494, -0.016877078856701665, -0.01913735216949499, -0.004209470602786006, -0.024133817389233314, -0.009823406228854713, -0.0014005624191149662, 0.006073881067453107, -0.0037805545848654137, 0.0024607047881229295, -0.010622656979972554, -0.01586157621140523, -0.009194703310288418, -0.00030571778231392263, 0.008742047837215354, 0.004939485789969497, -0.004610221424977899, 0.0037096302878963155, 0.019614468543820502, 0.006315978902271928, 0.002214234558473458, -0.00017530908771146676, -0.002429274654078207, -0.003327230043328088, -0.0014472056964328866, 0.001442177929608708, 0.0015901403331327775, -0.0007383842991236152, 7.553683978779337e-05, -0.0031036066921688553, -0.0020370721115662974, -0.0006504963621004491, 0.00023215881415554942, -0.0011481686453542923, -0.00012370383680125006, -0.0002638835104090413, 0.0015254394653230325, 0.0877393663145107, 0.07700553411969947, 0.07942161684301673, 0.05930890512243693, 0.020260465205451078, -0.0028432316751073527, -0.04496536617105696, 0.014460367391723251, 0.020999996114082934, 0.004278268407389277, 0.04111611343617453, 0.035423966829754565, -0.0067992494781148865, 0.021724215172045935, -0.02698216346061953, -0.04813800459849734, -0.05559429414136066, -0.048576835575127805, -0.014538378810484403, 0.08870146764456156, 0.024516263450006445, 0.04455170431220444, 0.06448655033040868, 0.033297521174478435, 0.06539061640189661, 0.04178451608544421, -0.023085740111370465, -0.07619025667289216, -0.06380907151754306, -0.056604466818594296, -0.02058609458531688, -0.10537989710380838, -0.133511811596887, -0.14438970303797488, -0.027585731979072218, 0.0521501292909822, 0.4033108246109318, 0.08219809815251221, -0.051817303618514596, -0.005999683353734603, 0.007564986958803674, 0.08249554239987553, 0.06920498158849853, 0.12307630868705867, 1.7178039780957897]
TRAINING_INFO = {'games': 49994,
 'minutes': 420.29,
 'date': '2026-12-08T20:37:02',
 'initial_weights': [0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0,
                     0.0],
 'hyperparameters': {'method': 'TD-Leaf(lambda)',
                     'alpha': 0.005,
                     'alpha_halflife': 3000.0,
                     'average': 2000.0,
                     'lam': 0.7,
                     'epsilon': 0.05,
                     'depth': 1,
                     'random_plies': 6,
                     'seed': 12,
                     'opponents': 'self-play'},
 'sessions': [{'games': 0,
               'minutes': 0.0,
               'hyperparameters': {'method': 'TD-Leaf(lambda)',
                                   'alpha': 0.005,
                                   'alpha_halflife': 3000.0,
                                   'average': 2000.0,
                                   'lam': 0.7,
                                   'epsilon': 0.05,
                                   'depth': 1,
                                   'random_plies': 6,
                                   'seed': 12,
                                   'opponents': 'self-play'}}],
 'curve': [(0, 75.0, 0.0),
           (1074, 97.5, 97.5),
           (2707, 100.0, 97.5),
           (3987, 97.5, 95.0),
           (5187, 100.0, 100.0),
           (6461, 100.0, 100.0),
           (7838, 100.0, 100.0),
           (9071, 100.0, 97.5),
           (10343, 100.0, 100.0),
           (11618, 100.0, 100.0),
           (12887, 100.0, 100.0),
           (14181, 100.0, 100.0),
           (15539, 100.0, 100.0),
           (16920, 100.0, 100.0),
           (18237, 100.0, 100.0),
           (19523, 100.0, 100.0),
           (20834, 100.0, 100.0),
           (22117, 100.0, 100.0),
           (23439, 100.0, 100.0),
           (24455, 100.0, 100.0),
           (25417, 100.0, 100.0),
           (26065, 100.0, 97.5),
           (26865, 100.0, 100.0),
           (27707, 100.0, 100.0),
           (28535, 100.0, 100.0),
           (29415, 100.0, 100.0),
           (30330, 100.0, 100.0),
           (31257, 100.0, 100.0),
           (32203, 100.0, 100.0),
           (32945, 100.0, 100.0),
           (33787, 100.0, 100.0),
           (35029, 100.0, 100.0),
           (36311, 100.0, 100.0),
           (37740, 100.0, 100.0),
           (39008, 100.0, 100.0),
           (40438, 100.0, 100.0),
           (41759, 100.0, 97.5),
           (43074, 100.0, 100.0),
           (44433, 100.0, 100.0),
           (45801, 100.0, 100.0),
           (47139, 100.0, 100.0),
           (48414, 100.0, 100.0),
           (49994, 100.0, 100.0)],
 'final': {'vs_random': 100.0, 'vs_material': 100.0},
 'results_vs_opponents': {}}
# <<< GENERATED WEIGHTS


def main() -> None:
    ap = argparse.ArgumentParser(description="PL11 ChessRL")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--minutes", type=float, default=20)
    sub.add_parser("check")
    p = sub.add_parser("benchmark")
    p.add_argument("--depth", type=int, default=TOURNAMENT_DEPTH)
    args = ap.parse_args()
    if args.cmd == "train":
        train(minutes=args.minutes)
    elif args.cmd == "check":
        raise SystemExit(0 if self_check() else 1)
    else:
        t0 = time.time()
        res = benchmark(WEIGHTS, games=10, depth=args.depth, seed=1)
        dt = time.time() - t0
        print(f"depth {args.depth}: {res}  ({dt / 20:.1f} s per game, 20 games)")


if __name__ == "__main__":
    main()
