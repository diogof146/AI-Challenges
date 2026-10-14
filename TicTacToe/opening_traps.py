"""Find opening moves that lose by force (offline), for the agent's OPENING_TRAPS table.

For each config and each early position (symmetry-reduced) where we may have to move:
  ply 2: O to move after any first move by X;
  ply 4 (--ply4, 5x5 k4 only by default): O to move after X centre, O diagonal neighbour, any X move;
every legal move is searched (iterative deepening, null window around "lost") for up to --per-move seconds.
A move is listed when its loss is proven and at least one other move is not proven lost.
Proofs are sound: a value of 0 can only come from forced wins of the opponent inside the search.

    python3 opening_traps.py --configs 4:4,5:4,5:5,6:5,6:6,7:5 --per-move 15 --out runs/opening_traps.json
"""
import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def load_agent():
    spec = importlib.util.spec_from_file_location("trap_agent", os.path.join(HERE, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def syms(n):
    out = []
    for t in range(8):
        def f(r, c, t=t):
            if t & 4:
                r, c = c, r
            if t & 1:
                r = n - 1 - r
            if t & 2:
                c = n - 1 - c
            return r, c
        out.append(f)
    return out


def canonical(n, stones):
    """Smallest symmetric image of a set of (player, r, c) stones, as a sorted tuple."""
    return min(tuple(sorted((p,) + f(r, c) for p, r, c in stones)) for f in syms(n))


def positions_after_x(n, opening):
    """X to move at ply 3 after X opened at `opening` and O replied anywhere (our own opening)."""
    out, seen = [], set()
    for r in range(n):
        for c in range(n):
            if (r, c) == opening:
                continue
            key = canonical(n, [(1,) + tuple(opening), (2, r, c)])
            if key not in seen:
                seen.add(key)
                out.append((key, 1))
    return out


def our_reply(task):
    """Our O reply (fresh engine, real time limit) to X's first move `opening`."""
    n, k, opening, tl = task
    ag = load_agent()
    b = [[" "] * n for _ in range(n)]
    b[opening[0]][opening[1]] = "X"
    return opening, ag.choose_move(b, "O", time_limit=tl, k_override=k)


def positions_o_ply4(n, k, openings, procs, tl=8.0, trials=2):
    """O to move at ply 4: X opened at each of `openings`, we replied as the agent does (each
    distinct reply over `trials` fresh runs), X played anywhere."""
    with Pool(procs) as pool:
        replies = pool.map(our_reply, [(n, k, o, tl) for o in openings for _ in range(trials)])
    out, seen = [], set()
    for opening, rep in sorted(set(replies)):
        print(f"X {opening}: our reply {rep}", flush=True)
        for r in range(n):
            for c in range(n):
                if (r, c) in (tuple(opening), tuple(rep)):
                    continue
                key = canonical(n, [(1,) + tuple(opening), (2,) + tuple(rep), (1, r, c)])
                if key not in seen:
                    seen.add(key)
                    out.append((key, 2))
    return out


def positions(n, k, ply4):
    out, seen = [], set()
    for r in range(n):
        for c in range(n):
            key = canonical(n, [(1, r, c)])
            if key not in seen:
                seen.add(key)
                out.append((key, 2))
    if ply4:
        z = n // 2
        for r in range(n):
            for c in range(n):
                if (r, c) in ((z, z), (z + 1, z + 1)):
                    continue
                key = canonical(n, [(1, z, z), (2, z + 1, z + 1), (1, r, c)])
                if key not in seen:
                    seen.add(key)
                    out.append((key, 2))
    return out


def check_move(task):
    n, k, stones, me, mv, per_move = task
    ag = load_agent()
    cells = [0] * (n * n)
    for p, r, c in stones:
        cells[r * n + c] = p
    e = ag.BeliefEngine(n, n, [k], [1.0])
    e.load(cells)
    e.tt, e.tt_cap = {}, 10 ** 8
    e.me, e.me_key, e.nodes = me, (e.zob_me if me == 2 else 0), 0
    e.deadline = time.perf_counter() + per_move
    lost_at = None
    try:
        for d in range(1, n * n):
            if e.child_value(mv, me, 0, d - 1, 0.0, 1e-9) <= 1e-9:
                lost_at = d
                break
    except ag._Timeout:
        pass
    return n, k, stones, mv, lost_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="4:4,5:4,5:5,6:5,6:6,7:5")
    ap.add_argument("--ply4", default="5:4", help="configs that also get the ply-4 positions")
    ap.add_argument("--per-move", type=float, default=15.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "opening_traps.json"))
    ap.add_argument("--x-after", default=None, help="r,c: instead, X's second move after our X opening r,c")
    ap.add_argument("--o-ply4", default=None,
                    help="r,c;r,c;...: instead, our 2nd move as O after these X openings, our reply, any X move")
    a = ap.parse_args()
    ply4 = set(a.ply4.split(",")) if a.ply4 else set()
    tasks = []
    for part in a.configs.split(","):
        n, k = map(int, part.split(":"))
        if a.o_ply4:
            pos = positions_o_ply4(n, k, [tuple(map(int, x.split(","))) for x in a.o_ply4.split(";")], a.procs)
        elif a.x_after:
            pos = positions_after_x(n, tuple(map(int, a.x_after.split(","))))
        else:
            pos = positions(n, k, part in ply4)
        for stones, me in pos:
            occupied = {r * n + c for _, r, c in stones}
            for mv in range(n * n):
                if mv not in occupied:
                    tasks.append((n, k, stones, me, mv, a.per_move))
    print(f"{len(tasks)} (position, move) checks", flush=True)
    results = {}
    with Pool(a.procs) as pool:
        for i, (n, k, stones, mv, lost_at) in enumerate(pool.imap_unordered(check_move, tasks), 1):
            results.setdefault((n, k, stones), {})[mv] = lost_at
            if i % 100 == 0:
                print(f"[{i}/{len(tasks)}]", flush=True)
    table = []
    for (n, k, stones), moves in sorted(results.items()):
        lost = sorted(m for m, d in moves.items() if d is not None)
        if lost and len(lost) < len(moves):
            table.append({"n": n, "k": k, "stones": [list(s) for s in stones], "lost": lost,
                          "depths": {str(m): moves[m] for m in lost}})
            print(f"{n}:{k} {stones}: {len(lost)}/{len(moves)} moves proven lost "
                  f"(depths {sorted(set(moves[m] for m in lost))})", flush=True)
    json.dump(table, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(table)} positions with proven-losing moves")


if __name__ == "__main__":
    main()
