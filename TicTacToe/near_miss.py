"""Near-miss audit: did our agent ever walk into a forced loss, even where the opponent let it go?

Replays logged games, collects every move our agent made in the first --max-ply plies of drawable
configs (symmetry-deduplicated), and searches each one deeply: "after this move, can the opponent
force a win?" A hit is then re-checked: if some other move was not proven lost, it is a HOLE (the
agent could have held). Positions where every move loses mean the hole was earlier.

    python3 near_miss.py runs/real8_v16.jsonl runs/iter_v16_real8.jsonl --ours ours:v16 --per-move 10
"""
import argparse
import importlib.util
import json
import os
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
X_WINS = {(n, 4) for n in range(6, 101)} | {(n, 3) for n in range(4, 101)}   # first-player wins: k=4 on >= 6x6, k=3 on >= 4x4


def load_agent():
    spec = importlib.util.spec_from_file_location("nm_agent", os.path.join(HERE, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sym(t, n, r, c):
    if t & 4:
        r, c = c, r
    if t & 1:
        r = n - 1 - r
    if t & 2:
        c = n - 1 - c
    return r, c


def canon(n, stones, mv):
    """Canonical (stones, move) under the 8 board symmetries."""
    return min((tuple(sorted((p,) + sym(t, n, r, c) for p, r, c in stones)), sym(t, n, *mv)) for t in range(8))


def lost_at(ag, n, k, cells, me, mv, seconds):
    """Smallest depth proving that me playing mv loses (None if not proven within the time)."""
    e = ag.BeliefEngine(n, n, [k], [1.0])
    e.load(cells)
    e.tt, e.tt_cap = {}, 10 ** 8
    e.me, e.me_key, e.nodes = me, (e.zob_me if me == 2 else 0), 0
    e.deadline = time.perf_counter() + seconds
    try:
        for d in range(1, n * n):
            if e.child_value(mv, me, 0, d - 1, 0.0, 1e-9) <= 1e-9:
                return d
    except ag._Timeout:
        pass
    return None


def check(task):
    n, k, stones, mv, seconds, alt_seconds = task
    ag = load_agent()
    cells = [0] * (n * n)
    for p, r, c in stones:
        cells[r * n + c] = p
    me = 1 if sum(1 for p, _, _ in stones if p == 1) == sum(1 for p, _, _ in stones if p == 2) else 2
    d = lost_at(ag, n, k, cells, me, mv[0] * n + mv[1], seconds)
    out = {"n": n, "k": k, "stones": stones, "move": mv, "me": me, "lost_at": d, "holder": None}
    if d is not None:            # is there a move that is not proven lost? then this was a hole
        for alt in range(n * n):
            if cells[alt] == 0 and alt != mv[0] * n + mv[1]:
                if lost_at(ag, n, k, cells, me, alt, alt_seconds) is None:
                    out["holder"] = divmod(alt, n)
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--ours", required=True, help="our spec in the logs, e.g. ours:v16")
    ap.add_argument("--max-ply", type=int, default=14)
    ap.add_argument("--per-move", type=float, default=10.0)
    ap.add_argument("--alt", type=float, default=5.0, help="seconds per alternative move in the re-check")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "near_miss.jsonl"))
    a = ap.parse_args()
    seen = set()
    tasks = []
    for path in a.logs:
        for line in open(path):
            g = json.loads(line)
            n, k = g["size"], g["k"]
            if n == 3 or (n, k) in X_WINS:
                continue
            stones = []
            for i, (p, r, c) in enumerate(g["moves"]):
                if i >= a.max_ply:
                    break
                if g[p] == a.ours:
                    key = (n, k) + canon(n, stones, (r, c))
                    if key not in seen:
                        seen.add(key)
                        tasks.append((n, k, key[2], key[3], a.per_move, a.alt))
                stones.append((1 if p == "X" else 2, r, c))
    print(f"{len(tasks)} distinct (position, our move) pairs", flush=True)
    holes = lost_before = 0
    with Pool(a.procs) as pool, open(a.out, "w") as f:
        for i, res in enumerate(pool.imap_unordered(check, tasks), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if res["lost_at"] is not None:
                kind = "HOLE" if res["holder"] else "already lost"
                holes += kind == "HOLE"
                lost_before += kind != "HOLE"
                print(f"{kind}: {res['n']}:{res['k']} stones {res['stones']} our move {tuple(res['move'])} "
                      f"lost at depth {res['lost_at']}" + (f", {tuple(res['holder'])} held" if res["holder"] else ""),
                      flush=True)
            if i % 200 == 0:
                print(f"[{i}/{len(tasks)}] holes {holes}, already lost {lost_before}", flush=True)
    print(f"done: {len(tasks)} pairs, {holes} holes, {lost_before} already-lost positions")


if __name__ == "__main__":
    main()
