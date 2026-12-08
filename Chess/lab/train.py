"""Train an agent from zero, unattended.

    .venv/bin/python lab/train.py                  # self-play until you press Ctrl+C
    .venv/bin/python lab/train.py --vs stockfish   # half of the games against Stockfish
    .venv/bin/python lab/train.py --vs pool        # half against the agents in agents/
    .venv/bin/python lab/train.py --vs mix         # self-play, Stockfish and the pool
    .venv/bin/python lab/train.py --hours 8        # stop by itself after 8 hours
    .venv/bin/python lab/train.py --resume lab/runs/<folder>   # go on with a stopped run

Ctrl+C stops it safely: it keeps what was learned and writes the agent before
exiting (pressing Ctrl+C again while it writes does nothing). From another
terminal, kill <pid> does the same. The weights are
also saved every 10 minutes, so a crash loses at most 10 minutes. The Mac is kept
awake while it runs (keep it plugged in, lid open).

Everything goes to lab/runs/<date>_<opponents>/: ChessRL.py (the trained agent,
a complete submission file), train.log and progress.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pprint
import signal
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import chess  # noqa: E402
import numpy as np  # noqa: E402

import ChessRL_original as T  # noqa: E402
from arena import load_agent  # noqa: E402
from build import build, feature_count, set_weights  # noqa: E402

SHARES = {"self": [], "stockfish": [("stockfish", 0.5)], "pool": [("pool", 0.5)],
          "mix": [("stockfish", 0.25), ("pool", 0.25)]}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def stockfish_agent(elo: int, seconds: float):
    import chess.engine
    engine = chess.engine.SimpleEngine.popen_uci("stockfish", setpgrp=True)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo, "Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(time=seconds)

    def agent(board, rng):
        return engine.play(board, limit).move
    return agent, engine


def pool_agents():
    """Every agent file in agents/, playing with the tournament's own depth-2 search."""
    out = []
    for name in sorted(os.listdir(os.path.join(HERE, "agents"))):
        if not name.endswith(".py"):
            continue
        features, weights = load_agent(os.path.join(HERE, "agents", name))

        def agent(board, rng, features=features, weights=weights):
            def value(b):
                if b.is_checkmate():
                    return -1.0 if b.turn == chess.WHITE else 1.0
                return math.tanh(float(np.dot(weights, features(b))))
            return T._search(board, value, T.TOURNAMENT_DEPTH, rng, len(board.move_stack))
        out.append((name[:-3], agent))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vs", choices=sorted(SHARES), default="self", help="who it plays besides itself")
    ap.add_argument("--hours", type=float, help="stop after this many hours (default: run until Ctrl+C)")
    ap.add_argument("--stockfish-elo", type=int, default=1320, help="Stockfish strength (1320 is its weakest)")
    ap.add_argument("--stockfish-time", type=float, default=0.05, help="Stockfish seconds per move")
    ap.add_argument("--alpha", type=float, default=0.002, help="learning rate (step size)")
    ap.add_argument("--alpha-halflife", type=float, default=0.0,
                    help="games after which the step size is halved (0: constant)")
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--average", type=float, default=0.0,
                    help="also keep a moving average of the weights over about this many games (weights_avg.json)")
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--treestrap", type=float, default=0.0,
                    help="TreeStrap share of the step size (only approaches that have it)")
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--approach", default=os.path.join(HERE, "approaches", "h3.py"))
    ap.add_argument("--name", default="", help="extra word for the run folder")
    ap.add_argument("--resume", help="run folder to go on with (same settings unless given again)")
    args = ap.parse_args()

    # Ctrl+C (and kill <pid>) stop the training and save, however the process was started
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    resume = None
    if args.resume:
        run = os.path.abspath(args.resume)
        agent_file = os.path.join(run, "ChessRL.py")
        spec = importlib.util.spec_from_file_location("previous_agent", agent_file)
        prev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prev)
        info = prev.TRAINING_INFO
        if not info.get("games"):
            sys.exit(f"{agent_file} has no training to resume")
        avg_file = os.path.join(run, "weights_avg.json")
        averaged = None
        if os.path.exists(avg_file):
            with open(avg_file) as fh:
                averaged = json.load(fh)
        resume = (list(prev.WEIGHTS), info, averaged)
        given = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
        info_text = pprint.pformat(info, width=100, sort_dicts=False)
        with open(agent_file, encoding="utf-8") as fh:
            old_text = fh.read()
        if "--approach" not in given:
            args.approach = run_approach(run, old_text, resume[0], info_text)
        hp = info["hyperparameters"]
        for key, flag in (("alpha", "--alpha"), ("alpha_halflife", "--alpha-halflife"), ("lam", "--lam"),
                          ("average", "--average"), ("epsilon", "--epsilon"), ("depth", "--depth"),
                          ("seed", "--seed"), ("treestrap", "--treestrap")):
            if flag not in given and key in hp:
                setattr(args, key, hp[key])
        tmp = os.path.join(run, "_resume_build.py")
        build(args.approach, tmp)
        with open(tmp, encoding="utf-8") as fh:
            text = set_weights(fh.read(), resume[0], info_text)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        n = feature_count(tmp)
        if n != len(resume[0]):
            os.remove(tmp)
            sys.exit(f"{args.approach} has {n} features but the run has {len(resume[0])} weights; nothing changed")
        backup = os.path.join(run, f"ChessRL_before_resume_{info['games']}.py")
        k = 1
        while os.path.exists(backup):
            k += 1
            backup = os.path.join(run, f"ChessRL_before_resume_{info['games']}_{k}.py")
        with open(backup, "w", encoding="utf-8") as fh:
            fh.write(old_text)
        os.replace(tmp, agent_file)
        save_approach(run, args.approach)
    else:
        run, agent_file = new_run(args)
        build(args.approach, agent_file)
        save_approach(run, args.approach)
    log = open(os.path.join(run, "train.log"), "a", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log)
    sys.stderr = Tee(sys.__stderr__, log)
    print(f"Run folder: {run}")
    if resume:
        print(f"Resuming at game {resume[1]['games']} ({resume[1]['minutes']:.0f} min); old file kept as {backup}")
    _main(args, run, agent_file, resume)


def save_approach(run, approach):
    with open(os.path.join(run, "approach.txt"), "w", encoding="utf-8") as fh:
        fh.write(os.path.relpath(os.path.abspath(approach), HERE) + "\n")


def run_approach(run, old_text, weights, info_text):
    """The approach a run was built from: approach.txt, or the one that rebuilds its file exactly."""
    saved = os.path.join(run, "approach.txt")
    if os.path.exists(saved):
        with open(saved, encoding="utf-8") as fh:
            return os.path.join(HERE, fh.read().strip())
    tmp = os.path.join(run, "_resume_build.py")
    try:
        for name in sorted(os.listdir(os.path.join(HERE, "approaches"))):
            if not name.endswith(".py"):
                continue
            path = os.path.join(HERE, "approaches", name)
            build(path, tmp)
            with open(tmp, encoding="utf-8") as fh:
                if set_weights(fh.read(), weights, info_text) == old_text:
                    return path
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    sys.exit(f"no approach in approaches/ rebuilds {run}/ChessRL.py; give it with --approach")


def new_run(args):
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    base = os.path.join(HERE, "lab", "runs", "_".join(x for x in (stamp, args.vs, args.name) if x))
    run, n = base, 1
    while True:
        try:
            os.makedirs(run)
            break
        except FileExistsError:
            n += 1
            run = f"{base}_{n}"
    return run, os.path.join(run, "ChessRL.py")


def _main(args, run, agent_file, resume):

    # keep the Mac awake until this process ends (its own session, so Ctrl+C does not stop it early)
    try:
        subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        print("caffeinate not found: make sure the computer does not go to sleep")

    spec = importlib.util.spec_from_file_location("trained_agent", agent_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    opponents, engines = [], []
    for kind, share in SHARES[args.vs]:
        if kind == "stockfish":
            try:
                agent, engine = stockfish_agent(args.stockfish_elo, args.stockfish_time)
            except Exception as exc:
                sys.exit(f"Could not start Stockfish ({exc!r}). Install it with: brew install stockfish")
            engines.append(engine)
            opponents.append((share, f"stockfish{args.stockfish_elo}", agent))
        else:
            pool = pool_agents()
            opponents += [(share / len(pool), name, agent) for name, agent in pool]

    def save(weights, info, averaged=None):
        """Write the weights into the agent file without ever leaving a half-written file."""
        if averaged is not None:
            tmp = os.path.join(run, "weights_avg.json.tmp")
            with open(tmp, "w") as fh:
                json.dump(averaged, fh)
            os.replace(tmp, os.path.join(run, "weights_avg.json"))
        with open(agent_file, encoding="utf-8") as fh:
            text = fh.read()
        text = set_weights(text, weights, pprint.pformat(info, width=100, sort_dicts=False))
        tmp = agent_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, agent_file)
        with open(os.path.join(run, "progress.json"), "w") as fh:
            json.dump({k: info[k] for k in ("games", "minutes", "date", "hyperparameters", "curve", "final",
                                            "results_vs_opponents")}, fh, indent=1)

    minutes = args.hours * 60 if args.hours else 10 ** 9
    try:
        mod.train(minutes=minutes, alpha=args.alpha, lam=args.lam, epsilon=args.epsilon, seed=args.seed,
                  depth=args.depth, bench_every=600.0, opponents=opponents or None, on_progress=save, save=False,
                  alpha_halflife=args.alpha_halflife, average=args.average, resume=resume,
                  **({"treestrap": args.treestrap} if args.treestrap else {}))
    finally:
        for engine in engines:
            try:
                engine.quit()
            except Exception:
                pass
    print(f"\nTrained agent: {agent_file}")
    print(f"Play it:   .venv/bin/python play.py {os.path.relpath(agent_file, HERE)}")
    print(f"Check it:  .venv/bin/python {os.path.relpath(agent_file, HERE)} check")


if __name__ == "__main__":
    main()
