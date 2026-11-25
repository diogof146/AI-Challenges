"""Compare approaches on simulated tables, where the true segments are known (not part of the submission).

    python bench.py mixture gmm kmeans starter                  # 200 tables, legacy codes as in the public data
    python bench.py mixture mixture+legacy=no --codes random    # codes that mean nothing
    python bench.py mixture --codes all --n 100                 # every behaviour of the legacy column
    python bench.py mixture gmm --variants --n 50               # every change of the generator
    python bench.py mixture gmm kmeans --public 33              # random parts of the public data

An approach is a file in approaches/ (by name) or any .py path; "+key=value" sets an option. Every
approach gets the same tables, so the differences are paired. The clock of the agent is switched off
(on a busy computer it would cut the search short), tests/test_agent.py measures the time instead.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

import common
import sim


def _answers(specs, df, y, row):
    warnings.filterwarnings("ignore")
    for spec in specs:
        mod = common.load(spec, clock=0)
        t = time.perf_counter()
        labels = common.run(mod, df)
        info = getattr(mod, "_SEG_INFO", {})
        row[spec] = {"ari": float(common.ari(y, labels)), "k": int(info.get("k", len(np.unique(labels)))),
                     "legacy": info.get("legacy", ""), "time": time.perf_counter() - t}
    return row


def _simulated(job):
    specs, seed, variant, codes = job
    df, y, info = sim.dataset(seed, variant, codes)
    return _answers(specs, df, y, info)


def _public(job):
    specs, seed, segments, codes = job
    df, y = common.official.load_public()
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(np.isin(y, segments))
    rows = rng.permutation(pool)[:int(min(600, 0.8 * len(pool)))]
    df = df.iloc[rows].reset_index(drop=True)
    if codes == "shuffled":
        df["legacy_segment"] = rng.permutation(df["legacy_segment"].to_numpy())
    return _answers(specs, df, y[rows], {"k": len(segments), "n": len(rows)})


def table(title, specs, rows, out):
    """Print one block and keep it for the json."""
    head = "%s (%d tables)" % (title, len(rows))
    if "ceiling" in rows[0]:
        head += "   best possible: %.4f, with the codes %.4f" % tuple(np.mean([r[c] for r in rows]) for c in ("ceiling", "ceiling_codes"))
    print(head)
    block = {"tables": len(rows), "ceiling": float(np.mean([r.get("ceiling", np.nan) for r in rows])),
             "ceiling_codes": float(np.mean([r.get("ceiling_codes", np.nan) for r in rows])), "approaches": {}}
    first = [r[specs[0]]["ari"] for r in rows]
    for s in specs:
        a = [r[s]["ari"] for r in rows]
        used = [r[s]["legacy"] for r in rows]
        res = {"ari": float(np.mean(a)), "k_right": float(np.mean([r[s]["k"] == r["k"] for r in rows])), "k_more": float(np.mean([r[s]["k"] > r["k"] for r in rows])),
               "time": float(np.mean([r[s]["time"] for r in rows])), "time_max": float(np.max([r[s]["time"] for r in rows])),
               "codes": {u: used.count(u) for u in sorted(set(used)) if u}}
        line = "  %-28s ARI %.4f   k right %3.0f%%   %.1f s" % (s, res["ari"], 100 * res["k_right"], res["time"])
        if s != specs[0]:
            res["diff"], res["se"] = common.paired(a, first)
            line += "   %+.4f +- %.4f" % (res["diff"], res["se"])
        print(line + ("   %s" % res["codes"] if res["codes"] else ""), flush=True)
        block["approaches"][s] = res
    out[title] = block


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approaches", nargs="+")
    ap.add_argument("--n", type=int, default=200, help="tables of each kind")
    ap.add_argument("--seed", type=int, default=100000, help="first seed")
    ap.add_argument("--codes", default="80%", help='behaviour of the legacy column, or "all"')
    ap.add_argument("--variants", action="store_true", help="every change of the generator")
    ap.add_argument("--public", type=int, default=0, metavar="N", help="N random parts of the public data instead")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", help="save the results to results/<tag>.json")
    args = ap.parse_args()
    for s in args.approaches:
        common.resolve(s)
    if args.codes == "all":
        kinds = [("base", c) for c in sim.FOLLOWS + sim.NOTHING + sim.RULES]
    else:
        kinds = [(v, args.codes) for v in (sim.VARIANTS if args.variants else ["base"])]
    out, ctx = {}, mp.get_context("fork" if sys.platform != "win32" else "spawn")
    with ctx.Pool(args.jobs) as pool:
        if args.public:
            for codes in ("as given", "shuffled"):
                for segments in ((0, 1, 2, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3), (1, 2), (2, 3)):
                    rows = pool.map(_public, [(args.approaches, s, segments, codes) for s in range(args.public)], chunksize=1)
                    table("public segments %s, codes %s" % (segments, codes), args.approaches, rows, out)
        else:
            for variant, codes in kinds:
                rows = pool.map(_simulated, [(args.approaches, args.seed + i, variant, codes) for i in range(args.n)], chunksize=1)
                table("%s | codes: %s" % (variant, codes), args.approaches, rows, out)
    if args.tag:
        path = os.path.join(common.HERE, "results", args.tag + ".json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"seed": args.seed, "blocks": out}, f, indent=1)
        print("saved", os.path.relpath(path, common.HERE))


if __name__ == "__main__":
    main()
