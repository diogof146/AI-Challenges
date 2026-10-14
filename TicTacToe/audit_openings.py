"""Opening audit: are the agent's first moves safe against a much deeper search?

For each config, every symmetry-distinct position where we are to move early in the game:
  ply 2  O to move after any first move by X;
  ply 3  X to move after our centre opening and any reply by O.
The agent picks its move at its real time limit (fresh engine), then a long search (fresh engine,
big table) values that move and the best one. HOLE = our move is proven lost while another move
is not; SUSPECT = our move is more than 0.1 expected points below the best.

    python3 audit_openings.py --ver v16 --configs 4:4,5:4,5:5,6:5,6:6,7:5 --tl 8 --verify 40
"""
import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))


def load_agent(ver):
    path = os.path.join(HERE, "agent.py") if ver in (None, "cur") else os.path.join(HERE, "versions", f"agent_{ver}.py")
    spec = importlib.util.spec_from_file_location(f"audit_{ver}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def symmetries(n, fix=None):
    """The 8 board symmetries as functions on (r, c); with fix, only those that keep that cell."""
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
        if fix is None or f(*fix) == fix:
            out.append(f)
    return out


def positions(n):
    """[(stones, side to move)] with stones = ((player, r, c), ...), symmetry-reduced."""
    out, seen = [], set()
    for r in range(n):
        for c in range(n):
            key = min(f(r, c) for f in symmetries(n))
            if key not in seen:
                seen.add(key)
                out.append(((("X",) + key,), "O"))
    z = (n // 2, n // 2)
    seen = set()
    for r in range(n):
        for c in range(n):
            if (r, c) == z:
                continue
            key = min(f(r, c) for f in symmetries(n, fix=z))
            if key not in seen:
                seen.add(key)
                out.append(((("X",) + z, ("O",) + key), "X"))
    return out


def audit_one(task):
    ver, n, k, stones, side, tl, verify = task
    ag = load_agent(ver)
    board = ag_board = [[" "] * n for _ in range(n)]
    for p, r, c in stones:
        board[r][c] = p
    ag._ENGINES.clear()
    t0 = time.perf_counter()
    mv = ag.choose_move(ag_board, side, time_limit=tl, k_override=k)
    t_move = time.perf_counter() - t0
    info = dict(ag.LAST_INFO)
    me = 1 if side == "X" else 2
    cells = [0 if v == " " else (1 if v == "X" else 2) for row in board for v in row]
    eng = ag.BeliefEngine(n, n, [k], [1.0])
    eng.load(cells)
    eng.me, eng.me_key, eng.nodes = me, (eng.zob_me if me == 2 else 0), 0
    eng.tt, eng.tt_cap = {}, 10 ** 8
    res = eng.safety(me, 0, mv[0] * n + mv[1], time.perf_counter() + verify)
    bv, best, vm, depth = res
    status = "HOLE" if vm <= 1e-9 < bv else ("SUSPECT" if vm < bv - 0.1 else "ok")
    return {"n": n, "k": k, "stones": stones, "side": side, "move": list(mv), "t_move": round(t_move, 2),
            "value": round(vm, 4), "best": list(divmod(best, n)), "best_value": round(bv, 4),
            "verify_depth": depth, "status": status, "trap": info.get("trap"), "veto": info.get("veto")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", default="cur")
    ap.add_argument("--configs", default="4:4,5:4,5:5,6:5,6:6,7:5")
    ap.add_argument("--tl", type=float, default=8.0)
    ap.add_argument("--verify", type=float, default=40.0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "audit_openings.jsonl"))
    a = ap.parse_args()
    tasks = []
    for part in a.configs.split(","):
        n, k = map(int, part.split(":"))
        for stones, side in positions(n):
            tasks.append((a.ver, n, k, stones, side, a.tl, a.verify))
    print(f"{len(tasks)} positions", flush=True)
    bad = 0
    with Pool(a.procs) as pool, open(a.out, "w") as f:
        for r in pool.imap_unordered(audit_one, tasks):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if r["status"] != "ok":
                bad += 1
            print(f"{r['n']}:{r['k']} {r['side']} after {' '.join(p + str(rr) + str(cc) for p, rr, cc in r['stones'])}: "
                  f"move {tuple(r['move'])} value {r['value']} | best {tuple(r['best'])} {r['best_value']} "
                  f"(depth {r['verify_depth']}) {r['status']}", flush=True)
    print(f"done: {len(tasks)} positions, {bad} not ok")


if __name__ == "__main__":
    main()
