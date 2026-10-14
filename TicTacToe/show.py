"""Print games from a run log.  python3 show.py runs/X.jsonl --size 5 --k 4 --loser ours --opp minimax [--limit 2]"""
import argparse
import json


def render(size, moves, upto):
    b = [["." for _ in range(size)] for _ in range(size)]
    for i, (p, r, c) in enumerate(moves[:upto]):
        b[r][c] = p
    return "\n".join(" ".join(row) for row in b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--size", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--loser", default=None, help="spec that lost")
    ap.add_argument("--opp", default=None)
    ap.add_argument("--limit", type=int, default=1)
    ap.add_argument("--steps", action="store_true", help="print board after every move")
    a = ap.parse_args()
    shown = 0
    for line in open(a.log):
        g = json.loads(line)
        if a.size and g["size"] != a.size or a.k and g["k"] != a.k:
            continue
        if a.loser:
            col = "X" if g["X"] == a.loser else ("O" if g["O"] == a.loser else None)
            if col is None or g["result"] in (col, "Draw"):
                continue
            other = g["O"] if col == "X" else g["X"]
            if a.opp and other != a.opp:
                continue
        print(f"--- {g['X']} (X) vs {g['O']} (O)  size={g['size']} k={g['k']}  result={g['result']}")
        print("moves:", " ".join(f"{p}{r}{c}" for p, r, c in g["moves"]))
        if a.steps:
            for i in range(1, len(g["moves"]) + 1):
                p, r, c = g["moves"][i - 1]
                print(f"#{i} {p}->({r},{c})")
                print(render(g["size"], g["moves"], i))
        else:
            print(render(g["size"], g["moves"], len(g["moves"])))
        shown += 1
        if shown >= a.limit:
            break


if __name__ == "__main__":
    main()
