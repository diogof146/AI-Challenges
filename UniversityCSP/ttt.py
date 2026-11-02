"""Time-to-target: how fast each agent reaches the known optimum (not part of the submission).

    python3 ttt.py hyb1 --suite hard --cap 10 --seeds 3

Runs each agent with time_limit=cap and reads info["t_best"] (time the final best was found).
If the final penalty equals the optimum, that is the time-to-target, otherwise it is a miss.
Reports how many runs hit the optimum within 0.5/1/2/3/cap seconds.
"""
import argparse, json, os, sys
import multiprocessing as mp
import bench, common

HARDEST30 = [100, 160, 60, 34, 23, 148, 465, 31, 37, 165, 163, 342, 110, 356, 346, 33, 286, 76,
             8, 78, 248, 104, 141, 119, 144, 16, 92, 169, 68, 129]


def load_medium():
    # instances the plain branch and bound (bnb3) proves optimal, but only after 0.09 s
    items = []
    rows_all = json.load(open(os.path.join(common.HERE, "results", "bench_bnb3_all_3.0.json")))
    for suite, rows in rows_all.items():
        data = bench.load_suite(suite)
        for r in rows:
            if r["info"] and r["info"].get("proven") and r["time"] > 0.09:
                items.append(data[r["idx"]])
    return items


def load_hard():
    # every instance that some 3 s run did not prove, from the benchmark logs, plus huge and wide
    items = []
    for suite in ["likely", "big", "tight", "loose", "rooms"]:
        path = os.path.join(common.HERE, "results", "bench_bnb3_all_3.0.json")
        rows = json.load(open(path))[suite]
        data = bench.load_suite(suite)
        for r in rows:
            if not (r["info"] and r["info"].get("proven")):
                items.append(data[r["idx"]])
    for suite in ["huge", "wide"]:
        items += bench.load_suite(suite)
    return items

def _run(task):
    idx, problem, cap, seed, kw = task
    out = bench._agent(problem, time_limit=cap, seed=seed, **kw)
    rep = common.validate_schedule(problem, out)
    info = getattr(bench._agent, "info", {}) or {}
    return idx, seed, rep["penalty"] if rep["valid"] else None, info.get("t_best"), (info.get("proven"), info.get("nodes"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agents", nargs="+")
    ap.add_argument("--suite", default="hard")
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--kw", default="", help="extra kwargs as JSON")
    args = ap.parse_args()
    if args.suite == "hard":
        items = load_hard()
    elif args.suite == "medium":
        items = load_medium()
    elif args.suite == "hard+medium":
        items = load_hard() + load_medium()
    elif args.suite == "hardest30":
        # the 30 instances with the slowest worst-case time-to-optimum in the node-budget runs
        hm = load_hard() + load_medium()
        items = [hm[i] for i in HARDEST30]
    else:
        items = sum((bench.load_suite(s) for s in args.suite.split(",")), [])
    if args.limit:
        items = items[:args.limit]
    for spec in args.agents:
        kw = json.loads(args.kw) if args.kw else {}
        tasks = [(i, p, args.cap, seed, kw) for i, (p, o) in enumerate(items) for seed in range(1, args.seeds + 1)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, initializer=bench._init, initargs=(spec, False)) as pool:
            res = pool.map(_run, tasks, chunksize=1)
        ths = sorted(set([0.5, 1, 2, 3, args.cap]))
        hits = {t: 0 for t in ths}
        miss = 0; invalid = 0; excess = 0; tsum = 0.0
        for (idx, seed, pen, tb, pr) in res:
            opt = items[idx][1]
            if pen is None:
                invalid += 1; continue
            if pen == opt:
                if tb is None:
                    tb = args.cap  # agent does not report when it found the best
                for t in ths:
                    if tb <= t: hits[t] += 1
                tsum += tb
            else:
                miss += 1; excess += pen - opt
        n = len(res)
        proven_n = sum(1 for r in res if r[4] and r[4][0])
        node_list = [r[4][1] for r in res if r[4] and r[4][1] is not None]
        mean_nodes = sum(node_list) / len(node_list) if node_list else 0
        tag = os.path.splitext(os.path.basename(spec.replace("const:", "const_")))[0] + (args.kw.replace('"', '').replace(' ', '') if args.kw else '')
        with open(os.path.join(common.HERE, "results", "ttt_runs_%s_%s.json" % (tag, args.cap)), "w") as f:
            json.dump([{"idx": idx, "seed": seed, "pen": pen, "t_best": tb, "opt": items[idx][1], "pr": pr}
                       for (idx, seed, pen, tb, pr) in res], f)
        print("%-10s %s runs %d  " % (spec, args.kw, n) + "  ".join("<=%gs: %d" % (t, hits[t]) for t in ths)
              + "  miss %d (excess %d)  invalid %d  mean t-hit %.3fs  proven %d  mean nodes at return %.0f" % (
                  miss, excess, invalid, tsum / max(1, n - miss - invalid), proven_n, mean_nodes))
        sys.stdout.flush()

if __name__ == "__main__":
    main()
