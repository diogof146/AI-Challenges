"""Non-wins of the first agent that end with it 2+ points ahead, or by repetition: candidates for bugs.
    python lab/suspicious.py RESULTS.json [...]"""
import json, sys, collections, chess
V = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
for f in sys.argv[1:]:
    d = json.load(open(f)); me = d['args']['agents'][0]; c = collections.Counter(); hits = []
    for gi, g in enumerate(d['games']):
        mine = g['white'] == me; z = g['z'] if mine else -g['z']
        if z > 0: continue
        seq = g['opening'] + g['moves'] if len(g['opening']) + len(g['moves']) == g['plies'] else g['moves']
        b = chess.Board()
        for m in seq: b.push_uci(m)
        col = chess.WHITE if mine else chess.BLACK
        mat = sum(V[p.piece_type] * (1 if p.color == col else -1) for p in b.piece_map().values())
        c[(g['reason'], int(z))] += 1
        if mat >= 2 or g['reason'] not in ('cap', 'mate'):
            hits.append((gi, 'W' if mine else 'B', g['reason'], int(z), g['plies'], mat))
    print(f.split('/')[-1], dict(c), 'suspicious:', hits)
