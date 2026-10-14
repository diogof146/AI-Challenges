"""Tournament harness.

Agent specs (VER loads versions/agent_VER.py; none = agent.py):
  ours[:VER]        our student_agent called exactly like the tournament runner: (game.board, player),
                    the board carrying .win_length. v10+ reads it; v1-v9 ignore it (blind, probe OFF)
  ours_blind[:VER]  our student_agent given a plain-list copy of the board (no .win_length):
                    exercises the fallback prior
  ours_probe[:VER]  v1-v9 only: blind agent with the caller-frame probe ON
  oracle[:VER]      our engine told the true k via choose_move(k_override=k)
  random | greedy | greedyc | minimax   zoo opponents, k-aware by default
  NAME@3 / NAME@size                    zoo opponent that hardcodes a (possibly wrong) k
  SPEC~T                                that agent searches T s per move (others use --tl), e.g. oracle:v7~8

Example:
  python3 harness.py --ours ours:v10 --opps random,greedy,greedyc,minimax,oracle:v7 \
      --configs 3:3,4:4,5:4,5:5,6:4,6:5,6:6,7:4,7:5 --seeds 8 --tl 0.5 --tag k_suite_v10
"""
import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import zoo  # noqa: E402

_spec = importlib.util.spec_from_file_location("ttt_original", os.path.join(HERE, "tic_tac_toe_original.py"))
_orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_orig)
TicTacToe = _orig.TicTacToe

_MODS = {}


def load_agent_module(ver):
    if ver in _MODS:
        return _MODS[ver]
    path = os.path.join(HERE, "agent.py") if ver in (None, "", "cur") else os.path.join(HERE, "versions", f"agent_{ver}.py")
    spec = importlib.util.spec_from_file_location(f"agent_mod_{ver or 'cur'}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODS[ver] = mod
    return mod


def build_agent(spec, k_true, size, tl):
    spec, _, first = spec.partition("^")     # SPEC^r.c: this agent's first move is (r, c) when that cell is free
    if first:
        inner = build_agent(spec, k_true, size, tl)
        r0, c0 = map(int, first.split("."))
        fresh = [True]

        def opener(board, player, _f=inner):
            if fresh[0]:
                fresh[0] = False
                if board[r0][c0] == " ":
                    return (r0, c0)
            return _f(board, player)
        if hasattr(inner, "mod"):
            opener.mod = inner.mod
        return opener
    spec, _, own_tl = spec.partition("~")    # SPEC~T: this agent searches T seconds per move
    if own_tl:
        tl = float(own_tl)
    base, _, kmode = spec.partition("@")
    name, _, ver = base.partition(":")
    if name == "file":       # another student's file: load the whole module and call its student_agent
        path = os.path.join(HERE, ver)
        fspec = importlib.util.spec_from_file_location("ext_" + os.path.basename(ver).replace(".", "_"), path)
        fmod = importlib.util.module_from_spec(fspec)
        fspec.loader.exec_module(fmod)
        return fmod.student_agent
    if name == "isolated":   # the BUILT submission's student_agent exec'd alone (its embedded engine, 8 s)
        import build_submission
        return build_submission.isolated_agent(os.path.join(HERE, ver or "tic_tac_toe.py"))
    if name in ("ours", "ours_blind", "ours_probe", "oracle"):
        mod = load_agent_module(ver)
        mod.TIME_LIMIT = tl
        if name == "ours":
            mod.USE_FRAME_PROBE = False   # only exists in v1-v9

            def ours(board, player, _f=mod.student_agent):
                return _f(board, player)
            ours.mod = mod                # lets run_game count which decision paths fired
            return ours
        if name == "ours_blind":
            mod.USE_FRAME_PROBE = False

            def blind(board, player, _f=mod.student_agent):
                return _f([list(row) for row in board], player)
            blind.mod = mod
            return blind
        if name == "ours_probe":
            mod.USE_FRAME_PROBE = True
            return mod.student_agent

        def oracle(board, player, _m=mod):
            try:
                return _m.choose_move(board, player, time_limit=tl, k_override=k_true)
            except Exception:
                return _m._fallback(board)
        return oracle
    k = k_true if kmode in ("", "true") else (size if kmode == "size" else int(kmode))
    if name == "rapfi":
        return zoo.make_rapfi(k, int(tl * 1000))
    if name == "gomo":
        return zoo.make_gomo(k, tl)
    fixed = re.fullmatch(r"(minimax|abd)(\d+)", name)   # minimaxN / abdN: that search depth
    if fixed:
        maker = zoo.make_minimax if fixed.group(1) == "minimax" else zoo.make_alphabeta
        return maker(k, int(fixed.group(2)))
    return {"random": zoo.make_random, "greedy": zoo.make_greedy, "greedyc": zoo.make_greedy_center,
            "minimax": zoo.make_minimax, "abd3": zoo.make_alphabeta, "mcts": zoo.make_mcts,
            "rules": zoo.make_rules}[name](k)


def run_game(task):
    size, k, xs, os_, seed, tl = task
    random.seed(seed)
    agents = {"X": build_agent(xs, k, size, tl), "O": build_agent(os_, k, size, tl)}
    game = TicTacToe(size=size, win_length=k)
    cur = "X"
    moves, events = [], []
    tmax = {"X": 0.0, "O": 0.0}
    ttot = {"X": 0.0, "O": 0.0}
    paths = {"X": {}, "O": {}}   # our agent: how many moves took each decision path
    invalid_streak = 0
    result = None
    while result is None:
        before = [row[:] for row in game.board]
        t0 = time.perf_counter()
        try:
            mv = agents[cur](game.board, cur)
        except Exception as e:  # a crash in the real runner kills the match; score as a loss
            events.append(f"CRASH {cur}: {type(e).__name__}: {e}")
            result = "O" if cur == "X" else "X"
            break
        dt = time.perf_counter() - t0
        tmax[cur] = max(tmax[cur], dt)
        ttot[cur] += dt
        info = getattr(getattr(agents[cur], "mod", None), "LAST_INFO", None)
        if info:
            for key in ("early", "trap", "resist", "veto", "upgrade", "vct_guard", "veto_refused", "quiet"):
                if key in info:
                    tag = key
                    if key in ("early", "vct_guard", "quiet") and info[key] != 1:
                        tag = "early_timeout" if key == "early" else key + "_2"
                    paths[cur][tag] = paths[cur].get(tag, 0) + 1
            if info.get("reason"):
                paths[cur][info["reason"]] = paths[cur].get(info["reason"], 0) + 1
            paths[cur]["moves"] = paths[cur].get("moves", 0) + 1
        if game.board != before:
            events.append(f"MUTATED {cur}")
            game.board[:] = [row[:] for row in before]
        ok = (isinstance(mv, tuple) and len(mv) == 2 and all(isinstance(v, int) for v in mv)
              and 0 <= mv[0] < size and 0 <= mv[1] < size and game.board[mv[0]][mv[1]] == " ")
        if not ok:
            events.append(f"INVALID {cur}: {mv!r}")
            invalid_streak += 1
            if invalid_streak >= 3:
                result = "O" if cur == "X" else "X"
                break
        else:
            invalid_streak = 0
            game.make_move(*mv, cur)
            moves.append([cur, mv[0], mv[1]])
            result = game.check_winner()
        cur = "O" if cur == "X" else "X"
    return {"size": size, "k": k, "X": xs, "O": os_, "seed": seed, "result": result, "moves": moves,
            "events": events, "tmax": tmax, "ttot": ttot, "paths": paths}


def parse_configs(s):
    out = []
    for part in s.split(","):
        n, _, k = part.partition(":")
        out.append((int(n), int(k)))
    return out


def summarize(games, ours):
    """W/D/L for `ours` vs each opponent, per config and color, plus points."""
    tab = defaultdict(lambda: {"W": 0, "D": 0, "L": 0})
    pts = defaultdict(int)
    tmax = 0.0
    for g in games:
        for color, opp_color in (("X", "O"), ("O", "X")):
            if g[color] != ours:
                continue
            opp = g[opp_color]
            r = g["result"]
            key = (opp, f"{g['size']}:{g['k']}", color)
            if r == "Draw":
                tab[key]["D"] += 1
                pts[opp] += 1
            elif r == color:
                tab[key]["W"] += 1
                pts[opp] += 3
            else:
                tab[key]["L"] += 1
            tmax = max(tmax, g["tmax"][color])
    return tab, pts, tmax


def print_summary(games, ours):
    tab, pts, tmax = summarize(games, ours)
    opps = sorted({k[0] for k in tab})
    cfgs = sorted({k[1] for k in tab}, key=lambda s: tuple(map(int, s.split(":"))))
    print(f"\n=== {ours}: W-D-L per opponent (as X | as O) ===")
    head = f"{'opponent':<16}" + "".join(f"{c:>18}" for c in cfgs) + f"{'pts/max':>12}"
    print(head)
    for o in opps:
        row = f"{o:<16}"
        games_n = 0
        for c in cfgs:
            x = tab.get((o, c, "X"))
            y = tab.get((o, c, "O"))
            fx = f"{x['W']}-{x['D']}-{x['L']}" if x else "-"
            fy = f"{y['W']}-{y['D']}-{y['L']}" if y else "-"
            for t in (x, y):
                if t:
                    games_n += t["W"] + t["D"] + t["L"]
            row += f"{fx + ' | ' + fy:>18}"
        row += f"{str(pts[o]) + '/' + str(3 * games_n):>12}"
        print(row)
    losses = sum(t["L"] for t in tab.values())
    print(f"total losses: {losses}   max move time: {tmax:.2f}s")
    bad = [g for g in games if g["events"]]
    for g in bad[:20]:
        print("EVENT", g["size"], g["k"], g["X"], "vs", g["O"], g["events"][:3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="ours")
    ap.add_argument("--opps", default="random,greedy,greedyc,minimax")
    ap.add_argument("--configs", default="3:3,4:4,5:4,5:5,6:4,6:5,6:6,7:4,7:5")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=0, help="first seed index (fresh games: start past earlier runs)")
    ap.add_argument("--tl", type=float, default=0.5)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--colors", default="XO", help="which colours our agent plays: X, O or XO")
    a = ap.parse_args()

    tasks = []
    deterministic = {"oracle", "ours", "ours_blind", "ours_probe", "rapfi"}
    for size, k in parse_configs(a.configs):
        for opp in a.opps.split(","):
            n_seeds = 1 if opp.split(":")[0].split("@")[0] in deterministic else a.seeds
            for s in range(a.seed0, a.seed0 + n_seeds):
                if "X" in a.colors:
                    tasks.append((size, k, a.ours, opp, 1000 * s + 7, a.tl))
                if "O" in a.colors:
                    tasks.append((size, k, opp, a.ours, 1000 * s + 13, a.tl))

    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    out_path = os.path.join(HERE, "runs", f"{a.tag}.jsonl")
    t0 = time.time()
    games = []
    with Pool(a.procs) as pool, open(out_path, "w") as f:
        for i, g in enumerate(pool.imap_unordered(run_game, tasks), 1):
            games.append(g)
            f.write(json.dumps(g) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)
    print_summary(games, a.ours)
    print(f"log: {out_path}")


if __name__ == "__main__":
    main()
