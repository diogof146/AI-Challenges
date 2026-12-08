"""Root scores of an agent at one ply of a saved game: rootscores.py AGENT[+K=v..] RESULTS GAME PLY [SECONDS]"""
import json, sys, importlib.util, math
import chess
spec_s, path, gi, ply = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
secs = float(sys.argv[5]) if len(sys.argv) > 5 else 1.8
f, *over = spec_s.split("+")
spec = importlib.util.spec_from_file_location("agent", f); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for o in over:
    k, v = o.split("="); setattr(mod, k, eval(v))
mod.ROOT_SOFT = 0; mod.WALL_CAP = 1e9
w = mod.WEIGHTS
mod._boost = 5.0 / w[mod.I_DECIDED]
g = json.load(open(path))["games"][gi]
seq = g["opening"] + g["moves"] if len(g["opening"]) + len(g["moves"]) == g["plies"] else g["moves"]
b = chess.Board()
for m in seq[:ply]: b.push_uci(m)
d, moves = mod._search_from_root(b, w, secs)
print("depth", d)
for m, v in sorted(moves.items(), key=lambda x: -x[1][2])[:6]:
    print(f"  {b.san(m):8s} {v[2]:+.4f}  tanh {math.tanh(v[2]):+.3f}")
