"""Which trained agent is stronger? Games in tournament conditions.

    .venv/bin/python lab/compare.py              # the 4 newest runs in lab/runs, plus two reference agents
    .venv/bin/python lab/compare.py --runs 6     # the 6 newest
    .venv/bin/python lab/compare.py A.py B.py    # these agent files

Every agent plays with the same fixed amount of quiescence per leaf and no
search of its own, so the only difference is what the training learned. Each
pairing plays 2 games per opening (colours swapped) over --pairs openings.
The table shows wins/draws/losses and the score of the left agent.
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", nargs="*")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    files = args.agents
    if not files:
        runs = sorted(glob.glob(os.path.join(HERE, "lab", "runs", "*", "ChessRL.py")), key=os.path.getmtime)
        files = runs[-args.runs:] + [os.path.join(HERE, "agents", "material.py"),
                                     os.path.join(HERE, "agents", "starter_2h.py")]
    specs = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            ours = "FIXED_NODES" in fh.read()
        specs.append(f + "+ROOT_SEARCH=False+FIXED_NODES=48" if ours else f)
    out = os.path.join(HERE, "results", "compare_latest.json")
    sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "arena.py"), *specs, "--pairs", str(args.pairs),
                              "--workers", str(args.workers), "--out", out], cwd=HERE))


if __name__ == "__main__":
    main()
