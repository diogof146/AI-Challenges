"""Stockfish (diagnostics only) on every game the first agent did not win: our moves that lost the most.

    python lab/blunders.py RESULTS.json [...] [--time 0.2] [--min 150]

Prints game index, ply, our move, Stockfish's best move, eval before and after (centipawns, our side).
"""
import argparse, json, shutil
import chess, chess.engine

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="+")
ap.add_argument("--time", type=float, default=0.2)
ap.add_argument("--min", type=int, default=150)
ap.add_argument("--part", default="0/1")
a = ap.parse_args()
PK, PN = map(int, a.part.split("/"))
eng = chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish"))


def cp(info, colour):
    s = info["score"].pov(colour)
    return s.score(mate_score=10000)


for path in a.results:
    d = json.load(open(path))
    me = d["args"]["agents"][0]
    for gi, g in enumerate(d["games"]):
        if gi % PN != PK:
            continue
        mine = chess.WHITE if g["white"] == me else chess.BLACK
        z = g["z"] if mine == chess.WHITE else -g["z"]
        if z > 0:
            continue
        seq = g["opening"] + g["moves"] if len(g["opening"]) + len(g["moves"]) == g["plies"] else g["moves"]
        b = chess.Board()
        rows = []
        prev = None
        for i, m in enumerate(seq):
            info = eng.analyse(b, chess.engine.Limit(time=a.time))
            v = cp(info, mine)
            if prev is not None and prev[2]:
                drop = prev[0] - v
                if drop >= a.min:
                    rows.append((prev[1], prev[3], prev[4], prev[0], v))
            mv = chess.Move.from_uci(m)
            ours = b.turn == mine
            prev = (v, i, ours, b.san(mv), b.san(info["pv"][0]) if info.get("pv") else "?")
            b.push(mv)
        tag = f"{path.split('/')[-1]} #{gi} {'W' if mine else 'B'} {g['reason']} z={z:+.0f}"
        print(tag, " | ".join(f"ply {p} {mv} (SF {best}) {x:+d}->{y:+d}" for p, mv, best, x, y in rows) or "no drop")
eng.quit()
