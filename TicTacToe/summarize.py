"""Re-print the W-D-L table of a logged run, plus a points / loss classification summary.

    python3 summarize.py runs/weak_v9.jsonl            # auto-detects our agent's spec
    python3 summarize.py runs/base_blind.jsonl --ours ours
    python3 summarize.py runs/a.jsonl runs/b.jsonl --brief   # one summary block per log
    python3 summarize.py runs/real8_v14.jsonl --paths  # + which decision paths our moves took

Losses are split into avoidable (any loss in a drawable config, or as X) and theory-forced (as O where
X has a forced win: k = 3 on boards >= 4x4, k = 4 on boards >= 6x6).
"""
import argparse
import json
from collections import Counter, defaultdict

from harness import print_summary


def x_wins(n, k):
    return (k == 3 and n >= 4) or (k == 4 and n >= 6)


def detect_ours(games):
    cnt = Counter()
    for g in games:
        cnt.update({g["X"], g["O"]})
    return max(cnt, key=lambda s: (cnt[s], s.startswith(("ours", "isolated"))))   # our agent wins ties


def brief(games, ours, path):
    pts, mx = defaultdict(int), defaultdict(int)
    avoid, forced = Counter(), Counter()
    for g in games:
        for col, oc in (("X", "O"), ("O", "X")):
            if g[col] != ours:
                continue
            opp, r, cfg = g[oc], g["result"], f"{g['size']}:{g['k']}"
            mx[opp] += 3
            if r == "Draw":
                pts[opp] += 1
            elif r == col:
                pts[opp] += 3
            else:
                (forced if col == "O" and x_wins(g["size"], g["k"]) else avoid)[(cfg, col, opp)] += 1
    print(f"== {ours} ({path}): {sum(pts.values())}/{sum(mx.values())}  "
          f"games with events: {sum(1 for g in games if g['events'])}")
    print("   " + "  ".join(f"{o} {pts[o]}/{mx[o]}" for o in sorted(mx)))
    print(f"   avoidable losses {sum(avoid.values())}: {dict(sorted(avoid.items()))}")
    print(f"   forced losses (as O where X wins by force) {sum(forced.values())}: {dict(sorted(forced.items()))}")


def paths(games):
    agg = defaultdict(Counter)
    for g in games:
        for col in ("X", "O"):
            p = g.get("paths", {}).get(col)
            if p:
                agg[f"{g['size']}:{g['k']}"].update(p)
    if not agg:
        print("   (no decision-path data in this log)")
    for cfg in sorted(agg, key=lambda s: tuple(map(int, s.split(":")))):
        c = agg[cfg]
        n = c["moves"] or 1
        print(f"   {cfg}: {c['moves']} moves | trap {c['trap'] / n:.0%}  resist {c['resist'] / n:.0%}  "
              f"block {c['block'] / n:.0%}  win {c['win'] / n:.0%}  veto {c['veto']}  upgrade {c['upgrade']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--ours", default=None, help="spec of our agent (default: the spec present in every game)")
    ap.add_argument("--brief", action="store_true", help="only the points / loss summary")
    ap.add_argument("--paths", action="store_true", help="also show decision-path frequencies")
    a = ap.parse_args()
    for path in a.logs:
        games = [json.loads(line) for line in open(path)]
        ours = a.ours or detect_ours(games)
        if not a.brief:
            print_summary(games, ours)
        brief(games, ours, path)
        if a.paths:
            paths(games)


if __name__ == "__main__":
    main()
