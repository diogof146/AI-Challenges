"""Simulated customer tables, to measure approaches on more than one dataset (not part of the submission).

    python sim.py                # difficulty of the simulated data: best possible ARI by number of segments

The public table shows how the data behaves inside one true segment: the five behaviour columns are
independent, spend and basket are log-normal, visits are Poisson with a bit of extra spread, days are
1 + a gamma with shape 2 rounded down, online share is a beta with precision about 18. dataset()
draws new segments of that kind (2 to 8 of them, of unequal sizes) and a legacy column that can
follow the segments (as in the public data), mean nothing, or come from a rule on the columns.

VARIANTS change one assumption at a time, to see what breaks when the private data is not like this.
Because the generator is known, so is the best possible answer: the ceiling is the ARI of assigning
every customer to its most likely segment with the true parameters.
"""

import sys

import numpy as np
import pandas as pd
from scipy import special, stats
from sklearn.metrics import adjusted_rand_score as ari

BEHAVIOUR = ["annual_spend", "visits_per_month", "avg_basket", "days_since_last_visit", "online_share"]
PUBLIC = dict(mu=[8.690, 5.9915, 6.641, 7.188], sd=[.2796, .2722, .3815, .3574], lam=[3.446, 7.607, 5.454, 8.934],
              bm=[4.4375, 3.776, 3.4834, 3.5814], bs=[.2607, .27, .2202, .3036], th=[5.76, 4.61, 25.75, 4.0], om=[.764, .4846, .5387, .3289])
GH, GW = np.polynomial.hermite_e.hermegauss(40)
GW = GW / GW.sum()

# kind, value, how much it changes from segment to segment
VARIANTS = {
    "base": {},
    "days: log-normal": dict(days=("lnfloor", .65, 0.)), "days: log-normal, uneven": dict(days=("lnfloor", .68, .2)),
    "days: rounded log-normal": dict(days=("lnround", .7, .05)), "days: exponential": dict(days=("gamma", 1., 0.)),
    "days: gamma 4": dict(days=("gamma", 4., 0.)), "days: gamma, uneven": dict(days=("gamma", 2., .35)),
    "share: logit-normal": dict(on=("logit", .5, 0.)), "share: logit-normal, uneven": dict(on=("logit", .5, .3)),
    "share: beta, uneven": dict(on=("beta", 18., .4)), "share: beta 10": dict(on=("beta", 10., 0.)),
    "share: beta 40": dict(on=("beta", 40., 0.)), "share: clipped normal": dict(on=("norm", .11, .1)),
    "visits: poisson": dict(vis=("pln", 1e-6, 0.)), "visits: neg. binomial 8": dict(vis=("nb", 8., 0.)),
    "visits: rounded normal": dict(vis=("rnorm", 1.05, .1)), "visits: uneven spread": dict(vis=("pln", .2, .6)),
    "spreads: mixed": dict(sd=(.15, .60), bs=(.12, .45)), "spreads: large": dict(sd=(.35, .55), bs=(.28, .45)),
    "spreads: small": dict(sd=(.15, .25), bs=(.10, .20)),
    "all from a latent normal": dict(days=("lnfloor", .66, .1), on=("logit", .5, .1), vis=("pln", .16, .3)),
    "latent normal, hard": dict(days=("lnfloor", .8, .15), on=("logit", .65, .15), vis=("pln", .25, .3), sd=(.3, .5), bs=(.25, .42)),
    "3% outliers": dict(out=.03), "related columns": dict(corr=.35),
}

# how the legacy column behaves
FOLLOWS = ["95%", "80%", "65%", "50%", "40%", "30%", "four codes", "three codes", "two codes per segment", "uneven", "one wrong code",
           "half known", "missing"]
NOTHING = ["random", "random, uneven", "constant"]
RULES = ["spend bands", "spend bands, 20% noise", "spend bands, 50% noise", "days bands", "spend and days", "fixed spend bands",
         "score bands", "kmeans on raw data", "old centres"]


def draw_params(rng, k, regime):
    P = dict(mu=np.zeros(k), sd=rng.uniform(.25, .40, k), lam=np.zeros(k), bm=np.zeros(k), bs=rng.uniform(.20, .32, k), th=np.zeros(k), om=np.zeros(k))
    if regime == "wide":
        P["mu"], P["lam"], P["bm"] = rng.uniform(5.7, 8.9, k), np.exp(rng.uniform(np.log(2.5), np.log(12), k)), rng.uniform(3.3, 4.6, k)
        P["th"], P["om"] = np.exp(rng.uniform(np.log(3.5), np.log(30), k)), rng.uniform(.2, .8, k)
    elif regime == "centred":
        P["mu"], P["lam"] = np.clip(rng.normal(7.1, 1.0, k), 5.2, 9.3), np.exp(np.clip(rng.normal(1.8, .42, k), .4, 2.8))
        P["bm"], P["th"] = np.clip(rng.normal(3.8, .4, k), 2.8, 5), np.exp(np.clip(rng.normal(2.0, .8, k), .9, 3.9))
        P["om"] = np.clip(rng.normal(.5, .17, k), .1, .9)
    else:   # some of the public segments, a bit moved, plus new ones
        P = draw_params(rng, k, "wide")
        for j, t in enumerate(rng.permutation(4)[:min(k, 4)]):
            if rng.random() < .8:
                P["mu"][j], P["bm"][j] = PUBLIC["mu"][t] + rng.normal(0, .1), PUBLIC["bm"][t] + rng.normal(0, .06)
                P["lam"][j], P["th"][j] = PUBLIC["lam"][t] * np.exp(rng.normal(0, .08)), PUBLIC["th"][t] * np.exp(rng.normal(0, .1))
                P["om"][j] = np.clip(PUBLIC["om"][t] + rng.normal(0, .03), .05, .95)
                P["sd"][j], P["bs"][j] = PUBLIC["sd"][t], PUBLIC["bs"][t]
    return P


def draw_sizes(rng, k, mode):
    for _ in range(1000):
        if mode == "dirichlet":
            w = rng.dirichlet(np.full(k, rng.choice([2., 4., 8.])))
        elif mode == "geometric":
            w = .65 ** np.arange(k) * np.exp(rng.normal(0, .15, k))
            w /= w.sum()
            rng.shuffle(w)
        else:
            w = np.full(k, 1 / k)
        if w.min() >= min(.05, .35 / k):
            return w
    return np.full(k, 1 / k)


def distance(P, i, j):
    """Bhattacharyya distance between two segments (the closest pair of the public data is at 1.46)."""
    d = 0.0
    for m, s in (("mu", "sd"), ("bm", "bs")):
        v = P[s][i] ** 2 + P[s][j] ** 2
        d += .25 * (P[m][i] - P[m][j]) ** 2 / v + .5 * np.log(v / (2 * P[s][i] * P[s][j]))
    d += .4 * (np.sqrt(P["lam"][i]) - np.sqrt(P["lam"][j])) ** 2
    d += 2 * np.log((P["th"][i] + P["th"][j]) / (2 * np.sqrt(P["th"][i] * P["th"][j])))
    a1, b1, a2, b2 = 18 * P["om"][i], 18 * (1 - P["om"][i]), 18 * P["om"][j], 18 * (1 - P["om"][j])
    return d - special.betaln((a1 + a2) / 2, (b1 + b2) / 2) + .5 * (special.betaln(a1, b1) + special.betaln(a2, b2))


def shapes(rng, k, variant):
    v = VARIANTS[variant]

    def per_segment(spec):
        kind, m, s = spec
        return kind, m * np.exp(rng.normal(0, s, k)) if s > 0 else np.full(k, m)

    return dict(days=per_segment(v.get("days", ("gamma", 2., 0.))), on=per_segment(v.get("on", ("beta", 18., 0.))),
                vis=per_segment(v.get("vis", ("pln", .158, 0.))), sd=v.get("sd"), bs=v.get("bs"), out=v.get("out", 0), corr=v.get("corr", 0))


def draw_customers(rng, P, w, n, S):
    k = len(w)
    for _ in range(100):
        y = rng.choice(k, n, p=w)
        if np.bincount(y, minlength=k).min() >= 12:
            break
    e = rng.standard_normal((n, 5))
    if S["corr"]:
        for j in range(k):
            A = rng.uniform(-S["corr"], S["corr"], (5, 5))
            ev, V = np.linalg.eigh(np.eye(5) + np.triu(A, 1) + np.triu(A, 1).T)
            C = (V * np.maximum(ev, .15)) @ V.T
            d = np.sqrt(np.diag(C))
            e[y == j] = e[y == j] @ np.linalg.cholesky(C / d / d[:, None]).T
    U = stats.norm.cdf(e)
    spend, basket = np.exp(P["mu"][y] + P["sd"][y] * e[:, 0]), np.exp(P["bm"][y] + P["bs"][y] * e[:, 1])
    kind, par = S["vis"][0], S["vis"][1][y]
    lam = P["lam"][y]
    if kind == "pln":
        visits = rng.poisson(lam * np.exp(-par ** 2 / 2 + par * e[:, 2]))
    elif kind == "nb":
        visits = rng.poisson(lam * stats.gamma.ppf(U[:, 2], par) / par)
    else:
        visits = np.maximum(0, np.round(lam + par * np.sqrt(lam) * e[:, 2])).astype(int)
    kind, par = S["days"][0], S["days"][1][y]
    th = P["th"][y]
    if kind == "gamma":
        days = 1 + np.floor(stats.gamma.ppf(U[:, 3], par) * th * 2 / par).astype(int)
    else:
        x = np.exp(np.log(th * 1.68) + .35 + par * e[:, 3])
        days = np.maximum(1, np.floor(x) if kind == "lnfloor" else np.round(x)).astype(int)
    kind, par = S["on"][0], S["on"][1][y]
    om = P["om"][y]
    if kind == "beta":
        share = stats.beta.ppf(U[:, 4], par * om, par * (1 - om))
    elif kind == "logit":
        share = special.expit(special.logit(om) + par * e[:, 4])
    else:
        share = np.clip(om + par * e[:, 4], .01, .99)
    if S["out"]:
        m = rng.random(n) < S["out"]
        q = m.sum()
        spend[m], basket[m], visits[m] = np.exp(rng.uniform(5, 9.2, q)), np.exp(rng.uniform(2.8, 5, q)), rng.integers(0, 18, q)
        days[m], share[m] = 1 + np.floor(np.exp(rng.uniform(0, 5, q))).astype(int), rng.uniform(.05, .95, q)
    return y, np.round(spend, 2), visits, np.round(basket, 2), days, np.round(share, 3)


def true_logp(df, P, w, S):
    """Log probability of every customer in every true segment."""
    sp, b = np.log(df.annual_spend.values), np.log(df.avg_basket.values)
    v, d, o = df.visits_per_month.values, df.days_since_last_visit.values.astype(float), df.online_share.values.clip(.0005, .9995)
    out = []
    for j in range(len(w)):
        lp = np.log(w[j]) + stats.norm.logpdf(sp, P["mu"][j], P["sd"][j]) + stats.norm.logpdf(b, P["bm"][j], P["bs"][j])
        kind, s, lam = S["vis"][0], S["vis"][1][j], P["lam"][j]
        if kind == "pln":
            lp += np.log((stats.poisson.pmf(v[:, None], lam * np.exp(-s * s / 2 + s * GH)[None, :]) * GW).sum(1) + 1e-300)
        elif kind == "nb":
            lp += stats.nbinom.logpmf(v, s, 1 / (1 + lam / s))
        else:
            z = s * np.sqrt(lam)
            lp += np.log(stats.norm.cdf((v + .5 - lam) / z) - np.where(v <= 0, 0, stats.norm.cdf((v - .5 - lam) / z)) + 1e-300)
        kind, s, th = S["days"][0], S["days"][1][j], P["th"][j]
        if kind == "gamma":
            lp += np.log(stats.gamma.cdf(d, s, scale=th * 2 / s) - stats.gamma.cdf(d - 1, s, scale=th * 2 / s) + 1e-300)
        else:
            m, low, high = np.log(th * 1.68) + .35, (d if kind == "lnfloor" else d - .5), (d + 1 if kind == "lnfloor" else d + .5)
            F = lambda x: np.where(x <= 0, 0, stats.norm.cdf((np.log(np.maximum(x, 1e-9)) - m) / s))
            lp += np.log(F(high) - np.where(d <= 1, 0, F(low)) + 1e-300)
        kind, s, om = S["on"][0], S["on"][1][j], P["om"][j]
        if kind == "beta":
            lp += stats.beta.logpdf(o, s * om, s * (1 - om))
        elif kind == "logit":
            lp += stats.norm.logpdf(special.logit(o), special.logit(om), s) - np.log(o * (1 - o))
        else:
            lp += stats.norm.logpdf(o, om, s)
        out.append(lp)
    return np.array(out).T


def legacy_codes(rng, df, y, codes):
    n, k = len(y), len(set(y))
    perm = rng.permutation(k)
    spend, days = df.annual_spend, df.days_since_last_visit
    bands = lambda x, q: np.digitize(x, np.quantile(x, q))
    parts = np.linspace(0, 1, k + 1)[1:-1]

    def noisy(base, right, count):
        return np.where(rng.random(n) < right, base, (base + rng.integers(1, max(count, 2), n)) % count)

    if codes.endswith("%"):
        return noisy(perm[y], int(codes[:-1]) / 100, k)
    if codes == "four codes":
        return noisy(perm[y] % 4, .8, 4)
    if codes == "three codes":
        return noisy(perm[y] % 3, .8, 3)
    if codes == "two codes per segment":
        return noisy(perm[y] * 2 + rng.integers(0, 2, n), .8, 2 * k)
    if codes == "uneven":       # some segments have good codes, others do not
        return np.where(rng.random(n) < rng.uniform(.4, .95, k)[y], perm[y], (perm[y] + rng.integers(1, max(k, 2), n)) % k)
    if codes == "one wrong code":
        return np.where(rng.random(n) < .8, perm[y], ((perm + 1) % k)[y])
    if codes == "half known":
        return np.where(rng.random(n) < .5, noisy(perm[y], .95, k), rng.integers(0, k, n))
    if codes == "missing":
        return np.where(rng.random(n) < .3, -1, noisy(perm[y], .8, k))
    if codes == "random":
        return rng.integers(0, k, n)
    if codes == "random, uneven":
        return rng.choice(k, n, p=rng.dirichlet(np.ones(k) * 2))
    if codes == "constant":
        return np.zeros(n, int)
    if codes == "spend bands":
        return bands(spend, parts)
    if codes == "spend bands, 20% noise":
        return np.where(rng.random(n) < .2, rng.integers(0, k, n), bands(spend, parts))
    if codes == "spend bands, 50% noise":
        return np.where(rng.random(n) < .5, rng.integers(0, k, n), bands(spend, parts))
    if codes == "days bands":
        return bands(days, [.3, .6, .85])
    if codes == "spend and days":
        return (spend > spend.median()).astype(int).values * 2 + (days > days.median()).astype(int).values
    if codes == "fixed spend bands":
        return np.digitize(spend, [500, 1000, 3000])
    X = df[BEHAVIOUR].astype(float).values
    if codes == "score bands":
        z = (np.column_stack([np.log(X[:, 0]), X[:, 1], -np.log(X[:, 3])]))
        return bands(((z - z.mean(0)) / z.std(0)) @ [1, .7, .7], parts)
    if codes == "kmeans on raw data":
        from sklearn.cluster import KMeans
        return noisy(KMeans(4, n_init=3, random_state=0).fit_predict((X - X.mean(0)) / X.std(0)), .8, 4)
    if codes == "old centres":  # nearest segment of the public data
        C = np.array([[8.69, 3.45, 4.44, 2.3, .76], [5.99, 7.6, 3.78, 2.0, .48], [6.64, 5.45, 3.48, 3.7, .54], [7.19, 8.9, 3.58, 1.9, .33]])
        Z = np.column_stack([np.log(X[:, 0]), X[:, 1], np.log(X[:, 2]), np.log(X[:, 3]), X[:, 4]])
        return noisy((((Z[:, None] - C) / [.32, 2.4, .26, .72, .115]) ** 2).sum(2).argmin(1), .8, 4)
    raise ValueError(codes)


def dataset(seed, variant="base", codes="80%", k=None, n=None):
    """One table. Returns (customers, true segments, info with the ceilings)."""
    rng = np.random.default_rng(seed)
    if k is None:
        k = int(rng.choice([2, 3, 4, 5, 6, 7, 8], p=[.05, .2, .15, .22, .2, .12, .06]))
    if n is None:
        n = int(rng.choice([700, 800, 900, 900, 900, 1000, 1200]))
    regime, mode = rng.choice(["wide", "centred", "public"], p=[.4, .3, .3]), rng.choice(["dirichlet", "geometric", "equal"], p=[.55, .3, .15])
    apart, S, best = rng.choice([.6, .9, 1.2, 1.6]), shapes(rng, k, variant), None
    for _ in range(400):        # segments must not be on top of each other
        P = draw_params(rng, k, regime)
        if S["sd"]:
            P["sd"] = rng.uniform(*S["sd"], k)
        if S["bs"]:
            P["bs"] = rng.uniform(*S["bs"], k)
        closest = min([distance(P, i, j) for i in range(k) for j in range(i)] + [99.])
        if best is None or closest > best[0]:
            best = (closest, P)
        if closest >= apart:
            break
    P, w = best[1], draw_sizes(rng, k, mode)
    y, spend, visits, basket, days, share = draw_customers(rng, P, w, n, S)
    df = pd.DataFrame({"customer_id": rng.choice(np.arange(10000, 100000), n, replace=False), "annual_spend": spend, "visits_per_month": visits,
                       "avg_basket": basket, "days_since_last_visit": days, "online_share": share, "signup_weekday": rng.integers(0, 7, n)})
    df["legacy_segment"] = legacy_codes(rng, df, y, codes)
    lp = true_logp(df, P, w, S)
    # with codes that follow the segments, the ceiling may use how often each code appears in each segment
    L = np.unique(df.legacy_segment, return_inverse=True)[1].ravel()
    M = np.zeros((k, L.max() + 1))
    np.add.at(M, (y, L), 1)
    M = (M + 1e-3) / (M + 1e-3).sum(1, keepdims=True)
    info = {"seed": seed, "k": k, "n": n, "ceiling": ari(y, lp.argmax(1)), "ceiling_codes": ari(y, (lp + np.log(M[:, L].T)).argmax(1))}
    return df, y, info


if __name__ == "__main__":
    rows = [dataset(s)[2] for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300)]
    t = pd.DataFrame(rows)
    print(t.groupby("k")[["ceiling", "ceiling_codes"]].agg(["count", "mean", "min"]).round(3).to_string())
    print("all: ceiling %.4f, with codes %.4f" % (t.ceiling.mean(), t.ceiling_codes.mean()))
