"""Safety suite for a Segments file (not part of the submission).

    python tests/test_agent.py Segments.py
    python tests/test_agent.py Segments.py --quick
    python tests/test_agent.py Segments.py --python=/path/to/another/python

Part 1 runs in a fresh interpreter that loads the file like the evaluator: the public data, then every
odd table I could think of (missing, extra and reordered columns, text in number columns, missing,
infinite and negative values, shares of 0 and 1, constant columns, repeated customers, 0 to 5,000 rows,
legacy codes that are text, missing, constant or all different) and odd matrices for the second
function. Every answer goes through the teacher's check_output, inputs must not be changed, and the
same table must always get the same answer.
Part 2 makes the clock of the agent run faster, as if the computer were slower, and checks that it
stops in time with a sensible answer, and times it while every core is busy. Part 3 takes scikit-learn
away. Part 4 checks the quality on
simulated tables. Part 5 damages simulated tables at random (other units, coarse values, missing
values, shuffled or constant columns, repeated customers, noise) and checks that the agent still
answers with its real method and not with the emergency one (this part uses approaches/mixture.py).
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

START = r"""
import json, os, sys, time, types, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[2])
import numpy as np, pandas as pd
import common
official = common.official
path, quick = os.path.join(sys.argv[2], sys.argv[1]), sys.argv[3] == "quick"
text = open(path, encoding="utf-8").read()
mod = types.ModuleType("candidate")
mod.__file__ = path
exec(compile(text, path, "exec"), mod.__dict__)
fails, info = [], {}
def finish():
    print("RESULT " + json.dumps({"fails": fails, "info": info}))
def answer(df, label, again=True):
    before = df.copy(deep=True)
    try:
        t = time.perf_counter()
        X = mod.prepare_features(df)
        X0 = np.array(X, copy=True)
        out = official.check_output(X, mod.cluster_customers(np.asarray(X)), len(df))
        secs = time.perf_counter() - t
    except Exception as exc:
        fails.append("%s: %r" % (label, exc)); return None
    if not (list(df.columns) == list(before.columns) and df.index.equals(before.index) and df.astype(str).equals(before.astype(str))):
        fails.append("%s: the table was changed" % label)
    if not np.array_equal(np.asarray(X), X0):
        fails.append("%s: the matrix was changed" % label)
    if secs > 12:
        fails.append("%s: %.1f s" % (label, secs))
    if again:
        X = mod.prepare_features(before)
        if not np.array_equal(out, mod.cluster_customers(np.asarray(X))):
            fails.append("%s: another answer the second time" % label)
    return out
df, y = official.load_public()
"""

ODD = START + r"""
t = time.perf_counter()
first = answer(df.copy(), "public data")
info["public_two_calls_s"] = round(time.perf_counter() - t, 2)
info["public_ari"] = round(float(common.ari(y, first)), 4) if first is not None else None
if first is None or info["public_ari"] < 0.90:
    fails.append("public data: ARI %s" % info["public_ari"])
rng = np.random.default_rng(3)
def same_groups(out, label, low=0.999):
    if out is not None and common.ari(first, out) < low:
        fails.append("%s: different groups (%.3f)" % (label, common.ari(first, out)))
same_groups(answer(df[df.columns[::-1]].copy(), "columns reversed", False), "columns reversed")
d = df.copy(); d["extra"] = rng.normal(size=len(d)); d["name"] = "x"
same_groups(answer(d, "extra columns", False), "extra columns")
d = df.copy(); d.index = rng.permutation(len(d)) + 5000
same_groups(answer(d, "odd index", False), "odd index")
d = df.copy(); d["visits_per_month"] = d["visits_per_month"].astype(float); d["days_since_last_visit"] = d["days_since_last_visit"].astype(float)
same_groups(answer(d, "float counts", False), "float counts")
d = df.copy()
for c in ("annual_spend", "visits_per_month", "online_share"): d[c] = d[c].astype(str)
same_groups(answer(d, "numbers as text", False), "numbers as text")
d = df.copy(); d["legacy_segment"] = d["legacy_segment"].map({0: "gold", 1: "silver", 2: "new", 3: "old"})
same_groups(answer(d, "codes as text", False), "codes as text", 0.99)
d = df.copy(); d["legacy_segment"] = d["legacy_segment"].astype("category")
same_groups(answer(d, "codes as categories", False), "codes as categories")
d = df.copy().astype({"visits_per_month": "Int64", "legacy_segment": "Int64"})
same_groups(answer(d, "nullable integers", False), "nullable integers")
for c in list(df.columns):
    answer(df.drop(columns=[c]), "without %s" % c, False)
answer(df[["customer_id"]].copy(), "only ids", False)
answer(df[[]].copy(), "no columns", False)
d = df.copy().astype({c: float for c in df.columns})
for c in df.columns[1:]: d.loc[rng.random(len(d)) < .05, c] = np.nan
out = answer(d, "5% missing")
if out is not None and common.ari(y, out) < 0.70: fails.append("5%% missing: ARI %.3f" % common.ari(y, out))
d = df.copy().astype(float); d.loc[rng.random(len(d)) < .03, "annual_spend"] = np.inf; d.loc[rng.random(len(d)) < .03, "avg_basket"] = -np.inf
answer(d, "infinite values", False)
d = df.copy().astype(float); d.loc[::9, "annual_spend"] = -50; d.loc[::11, "avg_basket"] = 0; d.loc[::13, "days_since_last_visit"] = -3; d.loc[::7, "visits_per_month"] = -1
answer(d, "negative and zero values", False)
d = df.copy(); d.loc[::10, "online_share"] = 0.0; d.loc[::15, "online_share"] = 1.0
answer(d, "shares of 0 and 1", False)
d = df.copy(); d["online_share"] *= 100
answer(d, "shares in percent", False)
d = df.copy(); d["days_since_last_visit"] = 0
answer(d, "days all zero", False)
for c in ("annual_spend", "visits_per_month", "avg_basket", "days_since_last_visit", "online_share"):
    d = df.copy(); d[c] = d[c].iloc[0]; answer(d, "constant %s" % c, False)
d = df.copy()
for c in df.columns: d[c] = d[c].iloc[0]
answer(d, "all customers equal", False)
answer(pd.concat([df.iloc[:60]] * 10, ignore_index=True), "every customer ten times", False)
for n in (0, 1, 2, 3, 5, 8, 15, 16, 17, 24, 30, 60, 120, 250):
    answer(df.iloc[:n].copy(), "%d rows" % n, False)
answer(df.iloc[rng.permutation(len(df))].copy(), "rows shuffled", False)
for label, col in {"codes constant": np.zeros(len(df), int), "codes all different": np.arange(len(df)), "codes in 30 values": rng.integers(0, 30, len(df)),
                   "codes negative": -df["legacy_segment"].values, "codes big": df["legacy_segment"].values * 10 ** 6 + 7, "codes decimal": df["legacy_segment"].values / 3,
                   "codes half missing": np.where(rng.random(len(df)) < .5, np.nan, df["legacy_segment"].values), "codes mixed": [v if i % 2 else "c%d" % v for i, v in enumerate(df["legacy_segment"])],
                   "codes none": [None] * len(df), "codes are the truth": y, "codes two values": (y > 1).astype(int)}.items():
    d = df.copy(); d["legacy_segment"] = col
    out = answer(d, label, False)
    if out is not None and common.ari(y, out) < 0.80: fails.append("%s: ARI %.3f" % (label, common.ari(y, out)))
import sim
big, truth, i5 = sim.dataset(77, "base", "80%", 6, 5000)
t = time.perf_counter(); out = answer(big, "5000 rows", False); info["rows_5000_s"] = round(time.perf_counter() - t, 2)
if out is not None and common.ari(truth, out) < i5["ceiling_codes"] - .02: fails.append("5000 rows: ARI %.3f, best possible %.3f" % (common.ari(truth, out), i5["ceiling_codes"]))
if not quick:
    huge, truth, i5 = sim.dataset(78, "base", "80%", 5, 12000)
    t = time.perf_counter(); out = answer(huge, "12000 rows", False); info["rows_12000_s"] = round(time.perf_counter() - t, 2)
    if out is not None and common.ari(truth, out) < i5["ceiling"] - .03: fails.append("12000 rows: ARI %.3f, best possible %.3f" % (common.ari(truth, out), i5["ceiling"]))
# odd matrices for the second function alone
X = mod.prepare_features(df.copy())
for label, M in {"2 columns": X[:, :2], "5 columns": X[:, :5], "9 columns": np.hstack([X, X[:, :3]]), "one column": X[:, :1], "with nan": np.where(rng.random(X.shape) < .02, np.nan, X),
                 "with inf": np.where(rng.random(X.shape) < .02, np.inf, X), "integers": np.round(X).astype(int), "float32": X.astype(np.float32), "fortran": np.asfortranarray(X),
                 "huge numbers": X * 1e8, "a list": X.tolist(), "zeros": np.zeros((50, 6)), "one row": X[:1], "no rows": X[:0], "random": rng.normal(size=(300, 6))}.items():
    try:
        out = np.asarray(mod.cluster_customers(M))
        assert out.shape == (len(M),) and np.issubdtype(out.dtype, np.integer), (out.shape, out.dtype)
        if label in ("float32", "fortran", "a list") and common.ari(first, out) < .99: fails.append("matrix %s: different groups" % label)
    except Exception as exc:
        fails.append("matrix %s: %r" % (label, exc))
finish()
"""

SLOW = START + r"""
# the clock runs faster than the computer: the agent sees a slower one
real, speed = time.perf_counter, float(sys.argv[4])
time.perf_counter = lambda: real() * speed
t = real()
X = mod.prepare_features(df.copy())
out = official.check_output(X, mod.cluster_customers(np.asarray(X)), len(df))
secs = (real() - t) * speed
info["seconds"], info["ari"] = round(secs, 1), round(float(common.ari(y, out)), 4)
if secs > 18: fails.append("%gx slower: %.1f s" % (speed, secs))
if info["ari"] < (0.80 if speed < 25 else 0.60): fails.append("%gx slower: ARI %.3f" % (speed, info["ari"]))
finish()
"""

BUSY = START + r"""
# every core busy with something else, and numpy free to use as many threads as it wants
import subprocess
hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range((os.cpu_count() or 4) + 2)]
try:
    time.sleep(1)
    t = time.perf_counter()
    answer(df.copy(), "busy computer", False)
    info["seconds"], info["processes"] = round(time.perf_counter() - t, 2), len(hogs)
finally:
    for h in hogs: h.kill()
if info["seconds"] > 10: fails.append("busy computer: %.1f s" % info["seconds"])
finish()
"""

BARE = START + r"""
# without the forest, and without scikit-learn at all
X = mod.prepare_features(df.copy())
import builtins
real = builtins.__import__
for what in ("sklearn.ensemble", "sklearn"):
    def fake(name, *a, **k):
        if name.startswith(what): raise ImportError(name)
        return real(name, *a, **k)
    builtins.__import__ = fake
    try:
        out = np.asarray(mod.cluster_customers(np.asarray(X)))
    except Exception as exc:
        fails.append("without %s: %r" % (what, exc)); continue
    finally:
        builtins.__import__ = real
    out = official.check_output(X, out, len(df))
    info["without " + what] = round(float(common.ari(y, out)), 4)
    if info["without " + what] < .80: fails.append("without %s: ARI %.3f" % (what, info["without " + what]))
finish()
"""

QUALITY = START + r"""
import sim
gaps, worst = [], 0.0
for seed in range(6 if quick else 24):
    codes = ("80%", "random", "spend bands", "four codes")[seed % 4]
    d, t, i = sim.dataset(900 + seed, "base", codes)
    s = time.perf_counter(); out = answer(d, "simulated %d" % seed, False); worst = max(worst, time.perf_counter() - s)
    if out is not None: gaps.append((i["ceiling_codes"] if codes in ("80%", "four codes") else i["ceiling"]) - common.ari(t, out))
info["mean_gap"], info["slowest_s"] = round(float(np.mean(gaps)), 4), round(worst, 2)
if np.mean(gaps) > .02: fails.append("simulated tables: %.4f below the best possible" % np.mean(gaps))
finish()
"""


FUZZ = START + r"""
import sim
def damage(d, rng, seed):
    for _ in range(rng.integers(0, 3)):
        c, kind = rng.choice(sim.BEHAVIOUR + ["legacy_segment"]), rng.integers(0, 9)
        x = d[c].astype(float)
        if kind == 0: d[c] = x * float(rng.choice([.001, .01, 100, 1000]))
        elif kind == 1: d[c] = np.round(x / max(x.abs().max(), 1e-9) * rng.integers(1, 6))
        elif kind == 2: d[c] = x.where(rng.random(len(d)) > .1)
        elif kind == 3: d[c] = rng.permutation(d[c].values)
        elif kind == 4: d[c] = d[c].iloc[0]
        elif kind == 5: d[c] = -x
        elif kind == 6: d = pd.concat([d, d.sample(frac=.5, random_state=seed)], ignore_index=True)
        elif kind == 7: d[c] = x + rng.normal(0, x.std() + 1e-9, len(d))
        else: d[c] = rng.integers(0, 40, len(d))
    return d
tables = 0
for seed in range(60 if quick else 250):
    rng = np.random.default_rng(seed)
    variant, codes, n = rng.choice(list(sim.VARIANTS)), rng.choice(sim.FOLLOWS + sim.NOTHING + sim.RULES), int(rng.choice([40, 80, 150, 300, 600, 900, 1500]))
    try:
        d = sim.dataset(seed, variant, codes, n=n)[0]
    except IndexError:      # too few customers for that many segments
        continue
    agent = common.load("mixture", clock=0)
    try:
        common.run(agent, damage(d.copy(), rng, seed))
    except Exception as exc:
        fails.append("fuzz %d: %r" % (seed, exc))
    if "error" in agent._SEG_INFO: fails.append("fuzz %d: %s" % (seed, agent._SEG_INFO["error"][-200:]))
    tables += 1
info["tables"] = tables
finish()
"""


def child(code, python, target, quick, *extra):
    cmd = [python, "-W", "ignore", "-c", code, target, HERE, "quick" if quick else "full"] + [str(e) for e in extra]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    if not lines:
        return {"fails": ["no result: " + p.stderr.strip()[-600:]], "info": {}}
    r = json.loads(lines[-1][7:])
    return r


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = args[0] if args else "Segments.py"
    quick = "--quick" in sys.argv
    python = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--python=")), sys.executable)
    version = subprocess.run([python, "-c", "import sys, numpy, pandas, sklearn; print(sys.version.split()[0], 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'scikit-learn', sklearn.__version__)"],
                             capture_output=True, text=True).stdout.strip()
    print(target, "|", version)
    bad = 0
    parts = [("odd tables", ODD, ())] + [("clock %gx" % s, SLOW, (s,)) for s in ((3, 12) if quick else (2, 4, 8, 15, 30, 60))]
    parts += [("busy computer", BUSY, ()), ("without scikit-learn", BARE, ()), ("quality", QUALITY, ()), ("damaged tables", FUZZ, ())]
    for name, code, extra in parts:
        r = child(code, python, target, quick, *extra)
        bad += len(r["fails"])
        print("%-22s %s  %s" % (name, "ok  " if not r["fails"] else "FAIL", r["info"]), flush=True)
        for f in r["fails"]:
            print("    -", f)
    print("ALL PASSED" if not bad else "%d FAILED" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
