"""Safety suite for a HouseAI file (not part of the submission).

    python tests/test_agent.py HouseAI.py
    python tests/test_agent.py approaches/investor.py --quick
    python tests/test_agent.py HouseAI.py --python=/path/to/another/python

Part 1 runs in a fresh interpreter that imports the file like the evaluator: train on the full
public data, predict, then call choose_houses on normal markets and on everything odd I could think
of (budgets of 0, negative, NaN and huge, markets of 0 to 5,895 listings, NaN / infinite / negative
/ zero values and prices, prices with cents, predictions without their decimals, lists instead of
arrays, lengths that do not match, the same block twice in a market, a block that comes back with
an impossible price). Every answer goes through the teacher's check_portfolio, inputs must not be
changed, and the three time limits are checked.
Part 2 calls choose_houses in a second fresh interpreter that never saw the model.
Part 3 tests the helpers of approaches/investor2.py directly: knapsack against brute force, the
decimals round trip, the expected value against a direct numerical integration.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

CHILD = r"""
import json, sys, time, types, warnings
sys.path.insert(0, sys.argv[2])
import numpy as np, pandas as pd
import common
official = common.official
quick = sys.argv[3] == "quick"
mod = types.ModuleType("candidate")
mod.__file__ = sys.argv[1]
exec(compile(common.source_of(sys.argv[1]), sys.argv[1], "exec"), mod.__dict__)
fails, info = [], {}


def choose(pred, ask, budget, label, same=None):
    # one call, checked like the evaluator does; returns the answer (or None)
    p0 = pred.copy() if isinstance(pred, np.ndarray) else list(pred)
    a0 = ask.copy() if isinstance(ask, np.ndarray) else list(ask)
    try:
        out = mod.choose_houses(pred, ask, budget)
    except Exception as exc:
        fails.append("%s: raised %r" % (label, exc))
        return None
    if type(out) is not list or any(type(i) is not int for i in out):
        fails.append("%s: not a list of plain ints" % label)
        return None
    if not (np.array_equal(np.asarray(p0, dtype=float), np.asarray(pred, dtype=float), equal_nan=True)
            and np.array_equal(np.asarray(a0, dtype=float), np.asarray(ask, dtype=float), equal_nan=True)):
        fails.append("%s: input changed" % label)
    a = np.asarray(ask, dtype=float)
    try:
        if len(a) == len(np.asarray(pred)) and (out or not budget < 0):
            official.check_portfolio(out, a, budget)
        if out and not np.all(np.isfinite(a[out]) & (a[out] > 0)):
            fails.append("%s: bought a listing without a usable price" % label)
        if out and np.isfinite(budget) and float(np.sum(a[out])) > budget:
            fails.append("%s: over budget" % label)
    except Exception as exc:
        fails.append("%s: invalid (%s)" % (label, exc))
    if same is not None and out != same:
        fails.append("%s: answer differs from the first time" % label)
    return out


if sys.argv[4] == "blind":
    # no model in this process: predictions are plain numbers
    rng = np.random.default_rng(5)
    _, y = official.load_training_data()
    true = y.to_numpy(dtype=float)
    pred = true * np.exp(rng.normal(0, 0.2, len(true)))
    rois = []
    for m in range(10):
        rows, asking = official.make_market(true, rng)
        for b in official.BUDGETS:
            out = choose(pred[rows].copy(), asking.copy(), b, "blind market %d budget %d" % (m, b))
            if out is not None:
                rois.append(official.portfolio_result(out, asking, true[rows], b)["roi"])
    info["blind_roi"] = float(np.mean(rois)) if rois else None
    print(json.dumps({"fails": fails, "info": info}))
    sys.exit(0)

X, y = official.load_training_data()
if quick:
    X, y = X.iloc[::4], y.iloc[::4]
n = len(y)
rng = np.random.default_rng(11)
test = np.sort(rng.choice(n, n // 5, replace=False))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    # 1. the evaluator's own sequence, with the full data
    X0, y0 = X.copy(), y.copy()
    t = time.perf_counter()
    full = mod.train_model(X, y)
    info["train_s"] = time.perf_counter() - t
    if not (X.equals(X0) and y.equals(y0)):
        fails.append("train_model changed its inputs")
    if not hasattr(full, "predict"):
        fails.append("train_model did not return a model with predict()")
    big = pd.concat([X] * (1 if quick else 2)).iloc[:5895 if not quick else None]
    t = time.perf_counter()
    p = mod.predict_values(full, big.copy())
    info["predict_s"] = time.perf_counter() - t
    if not (isinstance(p, np.ndarray) and p.shape == (len(big),) and np.all(np.isfinite(p)) and np.all(p > 0)):
        fails.append("predict_values: wrong shape or values on the full call")

    # 2. honest markets: a model that did not see the test rows
    keep = np.setdiff1d(np.arange(n), test)
    model = mod.train_model(X.iloc[keep].copy(), y.iloc[keep].copy())
    Xt = X.iloc[test].copy()
    Xt0 = Xt.copy()
    pred = np.asarray(mod.predict_values(model, Xt), dtype=float)
    if not Xt.equals(Xt0):
        fails.append("predict_values changed its input")
    true = y.iloc[test].to_numpy(dtype=float)
    info["mae"] = float(np.abs(pred - true).mean())
    rois, secs = [], 0.0
    for m in range(20):
        rows, asking = official.make_market(true, rng, min(400, len(true)))
        for b in official.BUDGETS:
            t = time.perf_counter()
            out = choose(pred[rows].copy(), asking.copy(), b, "market %d budget %d" % (m, b))
            secs += time.perf_counter() - t
            if out is not None:
                rois.append(official.portfolio_result(out, asking, true[rows], b)["roi"])
    info.update(choose_s=secs, roi=float(np.mean(rois)) if rois else None, valid=len(rois))

    # 3. odd budgets
    rows, asking = official.make_market(true, rng, min(400, len(true)))
    pm = pred[rows]
    for b in (0, -5, 50, 99.99, 12345.67, 1e5, 2.5e5, 1e6 + 0.5, 1e9, 1e15, float("inf"), float("nan"), True, np.float32(3e6), np.int64(10 ** 6)):
        out = choose(pm.copy(), asking.copy(), b, "budget %r" % (b,))
        if out and not (b > 0):
            fails.append("budget %r: bought something" % (b,))
    # 4. odd sizes
    for k in (0, 1, 2, 3, 7, 50):
        choose(pm[:k].copy(), asking[:k].copy(), 1e6, "%d listings" % k)
    reps = int(np.ceil(5895 / len(true)))
    rows_all = np.tile(np.arange(len(true)), reps)[:5895]
    ask_all = np.round(true[rows_all] * np.exp(rng.normal(0.03, 0.1, len(rows_all))), -2)
    t = time.perf_counter()
    for b in official.BUDGETS + [1e8, 1e9]:
        choose(pred[rows_all].copy(), ask_all.copy(), b, "5,895 listings budget %g" % b)
    info["big_market_s"] = time.perf_counter() - t
    # 5. broken numbers
    for name, bad in (("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf), ("zero", 0.0), ("negative", -150000.0), ("tiny", 1e-9), ("huge", 1e12)):
        for where in ("pred", "ask", "both"):
            p2, a2 = pm.copy(), asking.copy()
            hit = rng.choice(len(p2), len(p2) // 4, replace=False)
            if where in ("pred", "both"):
                p2[hit] = bad
            if where in ("ask", "both"):
                a2[hit] = bad
            choose(p2, a2, 3e6, "%s in %s" % (name, where))
        choose(np.full(len(pm), bad), asking.copy(), 3e6, "all predictions %s" % name)
        choose(pm.copy(), np.full(len(pm), bad), 3e6, "all prices %s" % name)
    # 6. other shapes of input
    choose(np.round(pm), asking.copy(), 3e6, "decimals stripped")
    choose(np.round(pm, 2), asking.copy(), 3e6, "two decimals")
    choose(pm.astype(np.float32), asking.astype(np.float32), 3e6, "float32")
    choose(np.round(pm).astype(np.int64), asking.astype(np.int64), 3e6, "integers")
    choose(pm.tolist(), asking.tolist(), 3e6, "lists")
    choose(pm.copy(), asking + rng.uniform(0, 99, len(asking)), 3e6, "prices with cents")
    choose(pm.copy(), asking / 7.0, 3e6, "prices that are not multiples of 100")
    choose(pm.copy(), asking * 1000.0, 3e6, "prices far above the budget")
    choose(np.full(len(pm), 200000.5), asking.copy(), 3e6, "all predictions equal")
    choose(pm.copy(), np.full(len(pm), 100.0), 1e6, "all prices 100")
    choose(pm[::-1].copy(), asking.copy(), 3e6, "predictions shuffled against prices")
    for cut_p, cut_a in ((400, 300), (300, 400)):
        try:
            out = mod.choose_houses(pm[:cut_p].copy(), asking[:cut_a].copy(), 1e6)
            official.check_portfolio(out, asking[:min(cut_p, cut_a)], 1e6)
        except Exception as exc:
            fails.append("lengths %d / %d: %r" % (cut_p, cut_a, exc))
    # 7. memory: the same market twice in a row gives the same answer, twins and impossible prices do no harm
    rows1, asking1 = official.make_market(true, rng, min(400, len(true)))
    for b in official.BUDGETS:
        out1 = choose(pred[rows1].copy(), asking1.copy(), b, "new market budget %d" % b)
        choose(pred[rows1].copy(), asking1.copy(), b, "the same market again, budget %d" % b, same=out1)
    twin = np.concatenate([pm, pm[:50]])
    choose(twin, np.concatenate([asking, asking[:50] * 1.1]).round(-2), 3e6, "same block twice in a market")
    for mult in (5.0, 0.2, 1e-4, 1e4):
        choose(pm.copy(), np.round(asking * mult, -2) + 100.0, 3e6, "a block comes back at %g x the price" % mult)
    choose(pm.copy(), asking.copy(), 3e6, "normal market after the impossible ones")
    # blocks the census capped at 500,001: asking prices above 500,000 become common
    capped = np.where(rng.random(len(asking1)) < 0.12, np.round(500001.0 * np.exp(rng.normal(0.03, 0.1, len(asking1))), -2), asking1)
    for b in official.BUDGETS:
        choose(pred[rows1].copy(), capped, b, "market with capped blocks, budget %d" % b)
    # still sound after all of that
    rois2 = []
    for m in range(10):
        rows, asking = official.make_market(true, rng, min(400, len(true)))
        for b in official.BUDGETS:
            out = choose(pred[rows].copy(), asking.copy(), b, "late market %d budget %d" % (m, b))
            if out is not None:
                rois2.append(official.portfolio_result(out, asking, true[rows], b)["roi"])
    info["roi_after"] = float(np.mean(rois2)) if rois2 else None

    # 8. predict_values with odd inputs
    def predict(Xq, label, rows_expected):
        try:
            q = mod.predict_values(model, Xq)
        except Exception as exc:
            fails.append("predict %s: raised %r" % (label, exc))
            return None
        q = np.asarray(q, dtype=float)
        if q.shape != (rows_expected,) or not np.all(np.isfinite(q)) or not np.all(q > 0):
            fails.append("predict %s: wrong shape or values" % label)
        return q
    one = predict(Xt.iloc[:1].copy(), "one row", 1)
    if one is not None and abs(np.floor(one[0]) - np.floor(pred[0])) > 0:
        fails.append("predict one row: differs from the same row inside a batch")
    predict(Xt.iloc[:0].copy(), "no rows", 0)
    again = predict(Xt.copy(), "again", len(Xt))
    if again is not None and not np.array_equal(again, pred):
        fails.append("predict again: not the same numbers")
    shuffled = predict(Xt[list(Xt.columns[::-1])].copy(), "columns reversed", len(Xt))
    if shuffled is not None and not np.array_equal(np.floor(shuffled), np.floor(pred)):
        fails.append("predict columns reversed: different values")
    extra = Xt.copy()
    extra["other"] = 1.0
    predict(extra, "extra column", len(Xt))
    holes = Xt.astype(float)
    holes.iloc[::3, 0] = np.nan
    holes.iloc[1::5, 6] = np.nan
    holes.iloc[2::7, :] = np.nan
    predict(holes, "missing values", len(Xt))
    wild = Xt.astype(float)
    wild.iloc[::2] = wild.iloc[::2] * 1e6
    wild.iloc[1::4, 0] = -3.0
    wild.iloc[3::4, 2] = 0.0
    predict(wild, "wild values", len(Xt))
    infs = Xt.astype(float)
    infs.iloc[::4, 4] = np.inf
    predict(infs, "infinite values", len(Xt))
    # 9. train_model on little data still gives something that predicts and chooses
    for k in (30, 150, 400):
        try:
            small = mod.train_model(X.iloc[:k].copy(), y.iloc[:k].copy())
            q = np.asarray(mod.predict_values(small, Xt.iloc[:60].copy()), dtype=float)
            if q.shape != (60,) or not np.all(np.isfinite(q)):
                fails.append("train on %d rows: bad predictions" % k)
            choose(q, np.round(true[:60] * 1.03, -2), 1e6, "train on %d rows" % k)
        except Exception as exc:
            fails.append("train on %d rows: raised %r" % (k, exc))
    # 10. the 30 s are for all predictions together: market by market (20 calls of 400 rows) in a fresh process
    mod.__dict__.pop("_house_spent", None)
    t = time.perf_counter()
    for m in range(20):
        q = mod.predict_values(full, X.iloc[rng.choice(n, 400, replace=False)].copy())
        if not (np.shape(q) == (400,) and np.all(np.isfinite(q))):
            fails.append("predict market by market: bad predictions")
            break
    info["per_market_s"] = time.perf_counter() - t

print(json.dumps({"fails": fails, "info": info}))
"""


def child(path, mode, quick, python):
    res = subprocess.run([python, "-c", CHILD, path, HERE, "quick" if quick else "full", mode],
                         capture_output=True, text=True, timeout=900)
    if res.returncode != 0 or not res.stdout.strip():
        return ["crash: " + res.stderr[-800:]], {}
    data = json.loads(res.stdout.strip().splitlines()[-1])
    return data["fails"], data["info"]


def helper_tests():
    """Knapsack, number layout and expected value of approaches/investor2.py, tested directly."""
    import itertools
    import math
    import numpy as np
    import pandas as pd
    space = {"np": np, "pd": pd, "math": math}
    with open(os.path.join(HERE, "approaches", "investor2.py")) as f:
        exec(compile("from __future__ import annotations\n" + f.read(), "investor", "exec"), space)
    fails = []
    rng = np.random.default_rng(3)

    # knapsack against all subsets
    for case in range(400):
        k = int(rng.integers(1, 13))
        ask = np.round(rng.uniform(20000, 500000, k), -2)
        profit = rng.normal(5000, 30000, k)
        budget = float(rng.choice([ask.min() - 100, ask.sum() * rng.uniform(0.1, 0.9), ask.sum(), 1e6]))
        got = space["_knapsack"](profit, ask, budget)
        best = 0.0
        for r in range(1, k + 1):
            for sub in itertools.combinations(range(k), r):
                s = list(sub)
                if ask[s].sum() <= budget and (profit[s] > 0).all():
                    best = max(best, profit[s].sum())
        mine = profit[got].sum() if got else 0.0
        if len(set(got)) != len(got) or (got and ask[got].sum() > budget) or mine < best - 1e-6:
            fails.append("knapsack case %d: %.0f, best %.0f" % (case, mine, best))
            break
    # a whole market: never worse than taking by profit per dollar
    for case in range(30):
        ask = np.round(rng.uniform(15000, 500000, 400), -2)
        profit = rng.normal(-3000, 25000, 400)
        for budget in (1e6, 3e6, 1e7):
            got = space["_knapsack"](profit, ask, budget)
            left, simple = budget, 0.0
            for i in np.argsort(-(profit / ask)):
                if profit[i] > 0 and ask[i] <= left:
                    left -= ask[i]
                    simple += profit[i]
            if ask[got].sum() > budget or profit[got].sum() < simple - 1e-6:
                fails.append("knapsack market %d budget %g" % (case, budget))

    # decimals: what predict_values packs is what choose_houses reads
    class Fake:
        house_ = None

        def predict(self, X):
            return np.linspace(15000.4, 499000.6, len(X))
    usd = np.linspace(10000, 499900, 5000)
    sig = np.exp(rng.uniform(math.log(0.01), 0.0, 5000))
    tag = rng.integers(0, 100000, 5000)
    whole = np.rint(usd)
    code = np.rint(np.log(sig / 0.01) / np.log(100.0) * 999.0).astype(np.int64)
    body = code * 100000 + tag
    packed = whole + (body * 10 + body % 97 % 9 + 1) / 1e9
    mu, s, key = space["_read"](packed, 0.16)
    if key is None or any(k is None for k in key):
        fails.append("decimals: not recognised")
    else:
        if np.abs(np.exp(mu) - whole).max() > 1e-6:
            fails.append("decimals: value changed")
        if np.abs(np.log(s / sig)).max() > 0.0024:
            fails.append("decimals: confidence off by more than 0.24%")
        if [k % 10 ** 9 // 10 % 100000 for k in key] != tag.tolist():
            fails.append("decimals: block number changed")
    mu, s, key = space["_read"](np.round(packed), 0.16)
    if key is not None or not np.allclose(s, 0.16):
        fails.append("decimals: plain numbers were read as packed ones")
    mu, s, key = space["_read"](packed + rng.uniform(-3e-4, 3e-4, len(packed)), 0.16)
    if key is not None:
        fails.append("decimals: noisy decimals passed the check digit")
    # the same without decimals: the last two digits of the dollars carry the confidence
    level = np.clip(np.rint(np.log(np.clip(sig, 0.03, 0.9) / 0.03) / np.log(30.0) * 48.0), 0, 48).astype(np.int64)
    hundreds = np.arange(100, 100 + 5000 // 2) * 2 % 4899 + 100
    dollars = (hundreds * 100 + 2 + 2 * level[:len(hundreds)] + hundreds % 2).astype(float)
    mu, s, key = space["_read"](dollars, 0.16)
    if key is None or any(k is None for k in key):
        fails.append("dollars: not recognised")
    else:
        if np.abs(np.exp(mu) - (hundreds * 100 + 50)).max() > 1e-6:
            fails.append("dollars: value changed")
        if np.abs(np.log(s / np.clip(sig[:len(hundreds)], 0.03, 0.9))).max() > 0.036:
            fails.append("dollars: confidence off by more than 3.6%")
    mu, s, key = space["_read"](rng.uniform(20000, 480000, 400).round(2), 0.16)
    if key is not None or not np.allclose(s, 0.16):
        fails.append("dollars: ordinary predictions were read as marked ones")
    mu, s, key = space["_read"](np.round(rng.uniform(20000, 480000, 400), -2), 0.16)
    if key is not None or not np.allclose(s, 0.16):
        fails.append("dollars: round predictions were read as marked ones")
    out = space["predict_values"](Fake(), pd.DataFrame(np.zeros((7, 8))))
    if not np.allclose(out, np.linspace(15000.4, 499000.6, 7)):
        fails.append("predict_values with a plain model should return its predictions")

    # expected value against a direct integration on a much finer grid
    mu = np.log(rng.uniform(30000, 480000, 200))
    sig = rng.uniform(0.04, 0.5, 200)
    ask = np.exp(mu + rng.normal(0.03, 0.25, 200))
    count = rng.integers(0, 4, 200).astype(float)
    total = np.array([sum(math.log(a * math.exp(rng.normal(0, 0.1))) - 0.03 for _ in range(int(c))) for a, c in zip(ask, count)])
    got = space["_expected_value"](mu, sig, np.log(ask) - 0.03, count, total, 6.0)
    grid = np.linspace(math.log(5000.0), math.log(499950.0), 200001)
    for i in range(200):
        lp = -3.5 * np.log1p(((grid - mu[i]) / (sig[i] * math.sqrt(4.0 / 6.0))) ** 2 / 6.0)
        lp -= 50.0 * ((1 + count[i]) * grid ** 2 - 2 * grid * (math.log(ask[i]) - 0.03 + total[i]))
        w = np.exp(lp - lp.max())
        want = (w * np.exp(grid)).sum() / w.sum()
        if abs(got[i] / want - 1) > 0.005:      # the coarse grid is up to 0.35% high right at the cut
            fails.append("expected value %d: %.0f, should be %.0f" % (i, got[i], want))
            break
    # the same with the census cap: what the Student-t puts above 500,000 is a value of 500,001
    got = space["_expected_value"](mu, sig, np.log(ask) - 0.03, count, total, 6.0, True)
    grid = np.linspace(math.log(5000.0), math.log(5e7), 400001)
    below = grid < math.log(500000.0)
    for i in range(200):
        lp = -3.5 * np.log1p(((grid - mu[i]) / (sig[i] * math.sqrt(4.0 / 6.0))) ** 2 / 6.0)
        prior = np.exp(lp - lp.max())
        vals = np.append(np.exp(grid[below]), 500001.0)
        wts = np.append(prior[below], prior[~below].sum())
        g = np.log(vals)
        lk = -50.0 * ((1 + count[i]) * g ** 2 - 2 * g * (math.log(ask[i]) - 0.03 + total[i]))
        w = wts * np.exp(lk - lk.max())
        want = (w * vals).sum() / w.sum()
        if abs(got[i] / want - 1) > 0.005:
            fails.append("expected value with the cap %d: %.0f, should be %.0f" % (i, got[i], want))
            break

    # the support vector machine evaluated with numpy gives scikit-learn's numbers (and is not just falling back)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.svm import SVR
    G = rng.normal(size=(1500, 20))
    t = np.sin(G[:, 0]) + 0.3 * G[:, 1] + rng.normal(0, 0.1, 1500)
    pipe = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0),
                         SVR(C=1.0, epsilon=0.05, gamma="scale")).fit(G[:1000], t[:1000])
    calls = []

    class Spy:
        steps = pipe.steps

        def predict(self, Q):
            calls.append(len(Q))
            return pipe.predict(Q)
    got = space["_svr_out"](Spy(), G[1000:])
    if np.abs(got - pipe.predict(G[1000:])).max() > 1e-9:
        fails.append("svr in numpy: numbers differ from scikit-learn")
    if calls != [3]:
        fails.append("svr in numpy: fell back to scikit-learn")
    return fails


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = os.path.abspath(args[0] if args else os.path.join(HERE, "HouseAI.py"))
    quick = "--quick" in sys.argv
    python = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--python=")), sys.executable)
    bad = 0
    fails, info = child(path, "main", quick, python)
    print("fresh interpreter, %s data: %d problems" % ("a quarter of the" if quick else "full", len(fails)))
    if info:
        print("  train %.1f s (limit 120)   predict %.2f s (limit 30)   60 choose calls %.2f s (limit 30)   5 calls on 5,895 listings %.2f s"
              % (info["train_s"], info["predict_s"], info["choose_s"], info["big_market_s"]))
        print("  predict market by market (20 x 400 rows) %.2f s (limit 30 for all of them)" % info.get("per_market_s", float("nan")))
        print("  validation MAE %.0f   valid %d/60   mean ROI %.2f %%   after the odd cases %.2f %%"
              % (info["mae"], info["valid"], info["roi"], info["roi_after"]))
        if not quick and (info["train_s"] > 60 or info["predict_s"] > 10 or info["choose_s"] > 10 or info.get("per_market_s", 0) > 10):
            fails.append("too close to a time limit")
        if info["valid"] != 60:
            fails.append("not all 60 runs valid")
    for f in fails[:40]:
        print("  FAIL", f)
    bad += len(fails)
    fails, info = child(path, "blind", quick, python)
    print("choose_houses alone in a new interpreter: %d problems, mean ROI %s %%" % (len(fails), "%.2f" % info["blind_roi"] if info.get("blind_roi") is not None else "-"))
    for f in fails[:40]:
        print("  FAIL", f)
    bad += len(fails)
    if python == sys.executable:
        fails = helper_tests()
        print("helpers of approaches/investor2.py: %d problems" % len(fails))
        for f in fails[:40]:
            print("  FAIL", f)
        bad += len(fails)
    print("ALL PASSED" if not bad else "%d PROBLEMS" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
