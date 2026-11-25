"""The comparison asked for in the statement: preprocessing choices and ways of choosing the number of
segments (not part of the submission).

    python compare.py                 # both tables, saved to results/compare.json
    python compare.py --n 60          # fewer simulated tables

Table 1: five ways of preparing the same columns, with KMeans and a Gaussian mixture at the true number
of segments, so that only the preprocessing changes. Table 2: ways of choosing the number of segments,
each with the clustering it belongs to. Both on the public data and on simulated tables (sim.py).
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

import common
import sim

KS = range(2, 10)
SKEWED = ["annual_spend", "avg_basket", "days_since_last_visit"]


def preprocessings(df):
    from sklearn.preprocessing import PowerTransformer, StandardScaler
    raw = df[sim.BEHAVIOUR].astype(float)
    logs = raw.copy()
    logs[SKEWED] = np.log(logs[SKEWED])
    codes = np.eye(df.legacy_segment.nunique())[np.unique(df.legacy_segment, return_inverse=True)[1].ravel()]
    z = lambda x: StandardScaler().fit_transform(x)
    return {"all 8 columns, standardised": z(df.select_dtypes("number")),
            "5 behaviour columns, standardised": z(raw),
            "log of the skewed ones, standardised": z(logs),
            "Yeo-Johnson, standardised": PowerTransformer().fit_transform(raw),
            "log, standardised, legacy as 0/1 columns": np.hstack([z(logs), codes]),
            "units of the spread inside a segment": common.load("mixture").prepare_features(df.copy())[:, :5]}


def kmeans(X, k):
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=10, random_state=0).fit(X)


def gmm(X, k, kind="diag"):
    from sklearn.mixture import GaussianMixture
    return GaussianMixture(k, covariance_type=kind, n_init=5, reg_covar=1e-3, random_state=0).fit(X)


def gap_statistic(X, fits, rng, B=8):
    """Tibshirani's gap: smallest k whose gap is not clearly beaten by k + 1."""
    gap, se = {}, {}
    for k in [1] + list(KS):
        ref = [np.log(kmeans(rng.uniform(X.min(0), X.max(0), X.shape), k).inertia_) for _ in range(B)]
        inertia = fits[k].inertia_ if k > 1 else ((X - X.mean(0)) ** 2).sum()
        gap[k], se[k] = np.mean(ref) - np.log(inertia), np.std(ref) * np.sqrt(1 + 1 / B)
    for k in list(KS)[:-1]:
        if gap[k] >= gap[k + 1] - se[k + 1]:
            return k
    return max(KS)


def elbow(fits):
    """The point of the inertia curve farthest from the line between its ends."""
    k = np.array(list(KS), dtype=float)
    y = np.array([fits[int(i)].inertia_ for i in k])
    a, b = (k - k[0]) / (k[-1] - k[0]), (y - y[-1]) / (y[0] - y[-1])
    return int(k[np.argmax(1 - a - b)])


def one(job):
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
    warnings.filterwarnings("ignore")
    df, y, public = job[:3] if job[0] is not None else (None, None, False)
    if df is None:
        df, y, _ = sim.dataset(job[3], "base", "80%")
    k_true, out = len(set(y)), {"k": len(set(y)), "prep": {}, "choose": {}}
    sets = preprocessings(df)
    for name, X in sets.items():
        out["prep"][name] = {"kmeans": common.ari(y, kmeans(X, k_true).labels_), "gmm": common.ari(y, gmm(X, k_true).predict(X))}
    rng = np.random.default_rng(0)
    for short, name in (("log", "log of the skewed ones, standardised"), ("spread", "units of the spread inside a segment")):
        X = sets[name]
        fits = {k: kmeans(X, k) for k in KS}
        score = lambda f: {k: f(X, fits[k].labels_) for k in KS}
        sil, ch, db = score(silhouette_score), score(calinski_harabasz_score), score(davies_bouldin_score)
        chosen = {"KMeans, elbow": elbow(fits), "KMeans, silhouette": max(sil, key=sil.get), "KMeans, Calinski-Harabasz": max(ch, key=ch.get),
                  "KMeans, Davies-Bouldin": min(db, key=db.get), "KMeans, gap statistic": gap_statistic(X, fits, rng)}
        for method, k in chosen.items():
            out["choose"]["%s (%s)" % (method, short)] = (int(k), common.ari(y, fits[k].labels_))
        for kind in ("diag", "full"):
            models = {k: gmm(X, k, kind) for k in [1] + list(KS)}
            for crit in ("bic", "aic"):
                k = min(models, key=lambda q: getattr(models[q], crit)(X))
                out["choose"]["Gaussian mixture %s, %s (%s)" % (kind, crit.upper(), short)] = (int(k), common.ari(y, models[k].predict(X)))
    for label, opts in (("our mixture, evidence, without the codes", "mixture+legacy=no"), ("our mixture, evidence", "mixture")):
        mod = common.load(opts, clock=0)
        labels = common.run(mod, df)
        out["choose"][label] = (int(mod._SEG_INFO["k"]), common.ari(y, labels))
    if public:
        out["kmeans_by_k"] = {name: {k: common.ari(y, kmeans(X, k).labels_) for k in KS} for name, X in sets.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=150, help="simulated tables")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    df, y = common.official.load_public()
    jobs = [(df, y, True)] + [(None, None, None, 300000 + s) for s in range(args.n)]
    with mp.get_context("fork" if sys.platform != "win32" else "spawn").Pool(args.jobs) as pool:
        rows = pool.map(one, jobs, chunksize=1)
    pub, rest = rows[0], rows[1:]
    print("Table 1. ARI with the true number of segments")
    print("| Preprocessing | KMeans, public | KMeans, simulated | Gaussian mixture, public | Gaussian mixture, simulated |\n|---|---|---|---|---|")
    for name in pub["prep"]:
        print("| %s | %.3f | %.3f | %.3f | %.3f |" % (name, pub["prep"][name]["kmeans"], np.mean([r["prep"][name]["kmeans"] for r in rest]),
                                                      pub["prep"][name]["gmm"], np.mean([r["prep"][name]["gmm"] for r in rest])))
    print("\nTable 2. Choosing the number of segments (true: %d on the public data)" % pub["k"])
    print("| Method | k, public | ARI, public | right k, simulated | ARI, simulated |\n|---|---|---|---|---|")
    for m in pub["choose"]:
        print("| %s | %d | %.3f | %.0f%% | %.3f |" % (m, pub["choose"][m][0], pub["choose"][m][1], 100 * np.mean([r["choose"][m][0] == r["k"] for r in rest]),
                                                       np.mean([r["choose"][m][1] for r in rest])))
    print("\nKMeans on the public data, by number of segments")
    for name, by_k in pub["kmeans_by_k"].items():
        print("  %-42s %s" % (name, "  ".join("%d: %.3f" % kv for kv in by_k.items())))
    out = {"public": pub, "simulated": {"tables": len(rest),
           "prep": {n: {a: float(np.mean([r["prep"][n][a] for r in rest])) for a in ("kmeans", "gmm")} for n in pub["prep"]},
           "choose": {m: {"right_k": float(np.mean([r["choose"][m][0] == r["k"] for r in rest])), "ari": float(np.mean([r["choose"][m][1] for r in rest]))} for m in pub["choose"]}}}
    path = os.path.join(common.HERE, "results", "compare.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", os.path.relpath(path, common.HERE))


if __name__ == "__main__":
    main()
