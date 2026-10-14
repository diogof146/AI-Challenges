"""Timing/memory check of the BUILT submission (tic_tac_toe.py) at its real TIME_LIMIT.

One process plays capped self-play games on several configs in a row, through the submission's own
TicTacToe/Board and student_agent (exactly the tournament call), and reports the slowest move and
peak memory. Every move must stay well under the 10 s tournament limit.

    python3 timing_check.py                      # default configs, ~10 min at TIME_LIMIT 8
    python3 timing_check.py 7:5:12 15:5:8        # N:K:MOVES ...
    python3 timing_check.py --load 24            # same, with 24 busy-loop processes (crowded machine)
"""
import importlib.util
import os
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = ["7:5:12", "6:4:12", "10:5:10", "15:5:8", "5:4:12", "7:4:12"]


def main(argv):
    load = 0
    if argv[:1] == ["--load"]:
        load, argv = int(argv[1]), argv[2:]
    spec = importlib.util.spec_from_file_location("submission", os.path.join(HERE, "tic_tac_toe.py"))
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(load)]
    worst, searched = 0.0, []
    try:
        for cfg in argv or DEFAULT:
            n, k, cap = map(int, cfg.split(":"))
            g = sub.TicTacToe(size=n, win_length=k)
            p, tmax, i = "X", 0.0, 0
            for i in range(cap):
                t0 = time.perf_counter()
                mv = sub.student_agent(g.board, p)
                dt = time.perf_counter() - t0
                tmax = max(tmax, dt)
                if dt > 1:
                    searched.append(dt)
                g.make_move(*mv, p)
                if g.check_winner():
                    break
                p = "O" if p == "X" else "X"
            worst = max(worst, tmax)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)
            print(f"{n}x{n} k{k}: {i + 1} moves, slowest {tmax:.3f}s, result {g.check_winner()}, "
                  f"peak RSS {rss:.0f} MB", flush=True)
    finally:
        for b in burners:
            b.kill()
    mean = sum(searched) / len(searched) if searched else 0.0
    version = getattr(sub, "AGENT_VERSION", None)
    if version is None:      # function-only file: the version is in the generated header
        with open(os.path.join(HERE, "tic_tac_toe.py"), encoding="utf-8") as f:
            version = next((ln.split("(")[1].split(")")[0] for ln in f if ln.startswith("# Generated from agent.py (")), "?")
    print(f"{version} TIME_LIMIT {getattr(sub, 'TIME_LIMIT', 8.0)}, load {load}: slowest move {worst:.3f}s; "
          f"{len(searched)} searched moves, mean {mean:.2f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
