"""Play approaches the way the evaluator does, many times over (not part of the submission).

    python bench.py investor ratio+model=hgb starter
    python bench.py investor investor+memory=0 --tournaments 400 --tag memory
    python bench.py HouseAI.py --official 5

An approach is a file in approaches/ (by name) or any .py path; "+key=value" sets an option.

Step 1, predictions: 5-fold over the public data. Each fold is trained with train_model and the
held-out rows are predicted with predict_values, so every block gets a prediction from a model that
never saw it. Predictions are cached per approach.
Step 2, tournaments: a private set of 5,895 blocks is drawn from those rows and 20 markets x 3
budgets are played with the teacher's helpers, in a fresh copy of the approach every time.
The table shows the mean ROI per budget and the paired difference to the first approach.

--official N runs the teacher's own local_evaluation for seeds 1..N instead.
"""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from contextlib import redirect_stdout

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import common

official = common.official
DECISION_ONLY = ("memory", "nu", "plain_sigma", "rank", "knapsack", "ss", "sp", "shift", "nq", "nlo", "nhi", "censor")
_SHARED = {}


def _fold(job):
    spec, test = job
    mod = common.load(spec)
    X, y = official.load_training_data()
    train = np.setdiff1d(np.arange(len(y)), test)
    t0 = time.perf_counter()
    model = mod.train_model(X.iloc[train].copy(), y.iloc[train].copy())
    t1 = time.perf_counter()
    pred = np.asarray(mod.predict_values(model, X.iloc[test].copy()), dtype=float)
    return test, pred, t1 - t0, time.perf_counter() - t1


def predictions(spec, folds, seed, cache, jobs):
    path, opts = common.resolve(spec)
    model_opts = {k: v for k, v in opts.items() if k not in DECISION_ONLY}
    key = hashlib.sha1((common.source_of(spec) + json.dumps([model_opts, folds, seed], sort_keys=True)).encode()).hexdigest()[:12]
    file = os.path.join(cache, "%s_%s.npz" % (os.path.basename(path)[:-3], key))
    if os.path.exists(file):
        z = np.load(file)
        return z["pred"], float(z["train"]), float(z["predict"])
    _, y = official.load_training_data()
    order = np.random.default_rng(seed).permutation(len(y))
    with mp.get_context("fork").Pool(min(jobs, folds)) as pool:
        parts = pool.map(_fold, [(spec, np.sort(order[k::folds])) for k in range(folds)])
    pred = np.zeros(len(y))
    for test, p, _, _ in parts:
        pred[test] = p
    train, predict = max(p[2] for p in parts), max(p[3] for p in parts)
    np.savez(file, pred=pred, train=train, predict=predict)
    return pred, train, predict


def _tournament(job):
    spec, t = job
    pred, y, private, seed = _SHARED["pred"][spec], _SHARED["y"], _SHARED["private"], _SHARED["seed"]
    mod = common.load(spec)
    rng = np.random.default_rng(seed + t)
    rows_private = rng.choice(len(y), size=min(private, len(y)), replace=False)
    true, p = y[rows_private], pred[rows_private]
    rois, secs = [], 0.0
    for _ in range(20):
        rows, asking = official.make_market(true, rng)
        for budget in official.BUDGETS:
            t0 = time.perf_counter()
            try:
                chosen = official.check_portfolio(mod.choose_houses(p[rows].copy(), asking.copy(), budget), asking, budget)
            except Exception:
                rois.append(None)
                continue
            finally:
                secs += time.perf_counter() - t0
            rois.append(official.portfolio_result(chosen, asking, true[rows], budget)["roi"])
    return rois, secs


def official_runs(spec, n):
    """The teacher's local_evaluation, unchanged, for seeds 1..n."""
    for seed in range(1, n + 1):
        mod = common.load(spec)
        out = io.StringIO()
        t0 = time.perf_counter()
        with redirect_stdout(out):
            mod.local_evaluation(seed)
        lines = [ln for ln in out.getvalue().splitlines() if ln.startswith(("Training", "Valid", "Mean ROI"))]
        print("seed %d (%.0f s): %s" % (seed, time.perf_counter() - t0, " | ".join(lines)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("approaches", nargs="+")
    ap.add_argument("--tournaments", type=int, default=200)
    ap.add_argument("--private", type=int, default=5895, help="blocks in the private set")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "houseai_cache"))
    ap.add_argument("--tag", help="save the summary to results/<tag>.json")
    ap.add_argument("--official", type=int, default=0, metavar="N")
    args = ap.parse_args()
    if args.official:
        for spec in args.approaches:
            print(spec)
            official_runs(spec, args.official)
        return
    os.makedirs(args.cache, exist_ok=True)
    _, y = official.load_training_data()
    y = y.to_numpy(dtype=float)
    _SHARED.update(y=y, private=args.private, seed=args.seed * 1000, pred={})
    info = {}
    for spec in args.approaches:
        pred, train, predict = predictions(spec, args.folds, args.seed, args.cache, args.jobs)
        _SHARED["pred"][spec] = pred
        info[spec] = {"mae": float(np.abs(pred - y).mean()), "train_s": train, "predict_s": predict}
        print("%-34s validation MAE %7.0f   train %5.1f s   predict %4.1f s" % (spec, info[spec]["mae"], train, predict), flush=True)
    table = {}
    with mp.get_context("fork").Pool(args.jobs) as pool:
        for spec in args.approaches:
            res = pool.map(_tournament, [(spec, t) for t in range(args.tournaments)])
            rois = np.array([[np.nan if r is None else r for r in rr] for rr, _ in res]).reshape(args.tournaments, 20, 3)
            table[spec] = rois
            info[spec]["choose_s"] = float(np.mean([s for _, s in res]))
    print("\n%d tournaments of 20 markets x 3 budgets, private set of %d blocks" % (args.tournaments, args.private))
    print("%-34s %7s %7s %7s %7s %8s   %s" % ("approach", "valid", "1M", "3M", "10M", "mean ROI", "against the first one (paired)"))
    first = None
    for spec, rois in table.items():
        valid = int(np.isfinite(rois).sum())
        per_budget = np.nanmean(rois, axis=(0, 1))
        per_tournament = np.nanmean(rois, axis=(1, 2))
        row = info[spec]
        row.update(valid=valid, runs=int(rois.size), roi_1m=float(per_budget[0]), roi_3m=float(per_budget[1]),
                   roi_10m=float(per_budget[2]), roi=float(np.nanmean(rois)), tournament_sd=float(per_tournament.std(ddof=1)))
        extra = ""
        if first is None:
            first = per_tournament
        else:
            mean, se, t = common.paired(per_tournament, first)
            row.update(diff=mean, diff_se=se)
            extra = "%+.3f +- %.3f (t %+.1f)" % (mean, se, t)
        print("%-34s %7s %7.2f %7.2f %7.2f %8.3f   %s" % (spec, "%d/%d" % (valid, rois.size), per_budget[0], per_budget[1],
                                                          per_budget[2], row["roi"], extra), flush=True)
    print("one tournament varies by about +-%.2f (1 sd); all 60 choose_houses calls take %.2f s" % (
        np.mean([r["tournament_sd"] for r in info.values()]), max(r["choose_s"] for r in info.values())))
    if args.tag:
        out = os.path.join(common.HERE, "results", args.tag + ".json")
        with open(out, "w") as f:
            json.dump({"tournaments": args.tournaments, "private": args.private, "seed": args.seed, "approaches": info}, f, indent=1)
        print("saved", os.path.relpath(out, common.HERE))


if __name__ == "__main__":
    main()
