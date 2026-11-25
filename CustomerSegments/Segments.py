"""Week 10 - Customer Segments: find the groups hidden in unlabelled customer data.

Run from this folder (keep the `data` folder next to this file):

    python Segments.py
    python Segments.py --plot        # 2D scatter of your clusters (needs matplotlib)

Requires Python 3.10+, numpy, pandas and scikit-learn.
Edit only the STUDENT SECTION. See README_ALUNOS.md for the full rules.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ======================================================================
# STUDENT SECTION - change only the code between these two banners
# ======================================================================


def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """Five behaviour columns in units of the usual spread inside a segment, plus the legacy code.

    customer_id and signup_weekday say nothing about the segments and are left out. Spend, basket and
    days are right-skewed (logarithm), visits are a count (square root), online share is a fraction
    (logit). The scaling is fixed, so cluster_customers can go back to the original numbers. The
    legacy code goes last, scaled almost to zero: cluster_customers decides if it can be trusted.
    """
    n = len(df)

    def column(name, usual, low, high):
        if name in df.columns:
            x = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float, copy=True)
        else:
            x = np.full(n, np.nan)
        ok = np.isfinite(x)
        return np.clip(np.where(ok, x, np.median(x[ok]) if ok.any() else usual), low, high)

    share = column("online_share", 0.5, 0.0015, 0.9985)
    code = np.zeros(n)
    if "legacy_segment" in df.columns and n:
        values = pd.factorize(df["legacy_segment"].astype(str), sort=True)[0].astype(float)
        if values.max() < 25:
            code = values
    return np.column_stack([
        (np.log(column("annual_spend", 800.0, 0.01, 1e9)) - 7.0) / 0.32,
        (2 * np.sqrt(column("visits_per_month", 6.0, 0.0, 1e4) + 0.375) - 5.0) / 1.08,
        (np.log(column("avg_basket", 40.0, 0.01, 1e7)) - 3.8) / 0.26,
        (np.log(column("days_since_last_visit", 12.0, 0.5, 1e5) + 0.1) - 2.3) / 0.72,
        np.log(share / (1 - share)) / 0.5,
        code * 1e-4,
    ])


def cluster_customers(X: np.ndarray) -> np.ndarray:
    """Group the customers. Return one integer label per row of X.

    A mixture model with the right distribution for every column, fitted by EM for every number of
    segments. The Bayesian evidence says how likely each number of segments is, and the answer is the
    grouping with the highest expected ARI. The legacy codes are used only if they follow the segments.
    """
    import math
    import time

    start = time.perf_counter()
    X = np.asarray(X, dtype=float)
    n = len(X)
    cfg = {"legacy": "auto", "expected_ari": True, "average": True, "clock": True,
           "kmax": 12, "starts": 8, "keep": 3, "short": 12, "long": 80}

    def spent():
        """seconds since the start"""
        return time.perf_counter() - start if cfg["clock"] else 0.0

    def one_thread():
        """The matrices are small: with several threads numpy is slower, and on a busy computer far slower."""
        try:
            from threadpoolctl import threadpool_limits
            return threadpool_limits(limits=1)
        except Exception:
            return np.errstate()

    def solve():
        # ---- back to the original numbers -------------------------------------------------------
        log_spend = X[:, 0] * 0.32 + 7.0
        visits = np.round(np.maximum(((X[:, 1] * 1.08 + 5.0) / 2) ** 2 - 0.375, 0), 6)
        log_basket = X[:, 2] * 0.26 + 3.8
        days = np.round(np.exp(X[:, 3] * 0.72 + 2.3) - 0.1, 6)
        logit = X[:, 4] * 0.5
        share, log_on, log_off = 1 / (1 + np.exp(-logit)), -np.log1p(np.exp(-logit)), -np.log1p(np.exp(logit))
        codes = np.unique(np.round(X[:, 5] * 1e4).astype(int), return_inverse=True)[1].ravel()
        n_codes = int(codes.max()) + 1
        onehot = np.eye(n_codes)[codes]
        day_mid, day_next = np.maximum(days - 0.5, 0.25), np.log(days + 0.5)
        log_day = np.log(day_mid)

        def psi(x):
            """digamma and trigamma"""
            y = np.array(x, dtype=float)
            d, t = np.zeros_like(y), np.zeros_like(y)
            for _ in range(6):
                low = y < 6
                if not low.any():
                    break
                q = np.where(low, 1 / y, 0.0)
                d -= q
                t += q * q
                y = y + low
            i = 1 / y
            f = i * i
            return (d + np.log(y) - 0.5 * i - f * (1 / 12 - f * (1 / 120 - f * (1 / 252 - f / 240))),
                    t + i + 0.5 * f + f * i * (1 / 6 - f * (1 / 30 - f * (1 / 42 - f / 30))))

        def lgam(x):
            """logarithm of the gamma function"""
            y = np.array(x, dtype=float)
            r = np.zeros_like(y)
            for _ in range(8):
                low = y < 8
                if not low.any():
                    break
                r -= np.where(low, np.log(y), 0.0)
                y = y + low
            i = 1 / y
            f = i * i
            return r + (y - 0.5) * np.log(y) - y + LOG_2PI / 2 + i * (1 / 12 - f * (1 / 360 - f * (1 / 1260 - f / 1680)))

        # ---- the distributions ------------------------------------------------------------------
        # A family is two letters: days (g gamma, l log-normal) and online share (b beta, n logit-normal,
        # r normal). Spend and basket are always log-normal, visits negative binomial, and inside a
        # segment the columns are independent. Family "F" is one normal with full covariance instead.
        LOG_2PI = math.log(2 * math.pi)
        # normal columns: mean and spread of the segment means, usual spread inside a segment, how
        # strongly a segment is held to it, how far the whole dataset may be from it
        NORMAL = {"s": (7.0, 1.2, 0.32, 12.0, 0.35), "b": (3.8, 0.5, 0.26, 12.0, 0.35),
                  "d": (2.3, 1.0, 0.66, 24.0, 0.35), "o": (0.0, 0.9, 0.5, 24.0, 0.35), "p": (0.5, 0.2, 0.11, 24.0, 0.35)}
        # (usual value, freedom of the dataset, freedom of one segment), on the log scale
        A0, A_ALL, A_ONE = math.log(2.0), 0.45, 0.15     # shape of the days (gamma)
        C0, C_ALL, C_ONE = math.log(18.0), 0.5, 0.2      # precision of the online share (beta)
        R0, R_ALL, R_ONE = math.log(39.0), 0.8, 0.6      # dispersion of the visits
        V_A, V_B, D_A, D_B, M_P = 3.0, 3.0 / 6.5, 1.5, 12.0, 1.5   # priors of mean visits, mean days, mean share
        DELTA, KAPPA = 2.5, 20.0                         # prior of the segment sizes, of the codes of a segment
        GRID = np.array([4.0, 6.5, 10, 16, 25, 39, 62, 100, 250, 1000])
        LOG_GRID = np.log(GRID)
        Z5 = np.column_stack([log_spend, 2 * np.sqrt(visits + 0.375), log_basket, np.log(days + 0.1), logit])
        Z_MEAN, Z_SD = np.array([7.0, 5.0, 3.8, 2.3, 0.0]), np.array([1.2, 1.2, 0.5, 1.0, 0.9])
        Z_USUAL, NU = np.array([0.32, 1.08, 0.26, 0.72, 0.5]) ** 2, 18.0
        pairs = [(i, j) for i in range(5) for j in range(i, 5)]
        FAMILY_PRIOR = {"gb": -0.9, "lb": -1.6, "gn": -2.0, "ln": -2.0, "gr": -2.8, "lr": -3.2, "F": 60.0}
        # the evidence is a bit too kind to extra segments (measured on simulated data, in nats)
        PENALTY = {False: 2.0, True: 5.0}
        K_PRIOR = {1: 1e-6, 2: 0.08, 3: 0.18, 4: 0.13, 5: 0.18, 6: 0.16, 7: 0.11, 8: 0.08, 9: 0.04, 10: 0.02}

        # every family is exponential: log density = statistics x coefficients + constant
        STATS = {"": [log_spend, log_spend ** 2, visits, log_basket, log_basket ** 2] + [lgam(visits + r) - math.lgamma(r) for r in GRID],
                 "g": [day_mid, log_day], "l": [day_next, day_next ** 2],
                 "b": [log_on, log_off], "n": [logit, logit ** 2], "r": [share, share ** 2],
                 "F": list(Z5.T) + [Z5[:, i] * Z5[:, j] for i, j in pairs]}
        jac = -(log_on + log_off).sum()
        CONST = {"": -log_spend.sum() - log_basket.sum() - n * LOG_2PI - float(lgam(visits + 1).sum()),
                 "g": -log_day.sum(), "l": -day_next.sum() - n * LOG_2PI / 2, "b": jac, "n": jac - n * LOG_2PI / 2, "r": -n * LOG_2PI / 2,
                 "F": -log_spend.sum() - log_basket.sum() - 0.5 * np.log(visits + 0.375).sum() - np.log(days + 0.1).sum() + jac - 2.5 * n * LOG_2PI}
        tables = {}

        def table(fam, coded):
            if (fam, coded) not in tables:
                cols = STATS["F"] if fam == "F" else STATS[""] + STATS[fam[0]] + STATS[fam[1]]
                T = np.ascontiguousarray(np.column_stack(cols + (list(onehot.T) if coded else [])))
                tables[fam, coded] = T, np.ascontiguousarray(T.T)
            return tables[fam, coded]

        def normals(fam):
            """(name, position of its statistics, data) of the normal columns"""
            return [("s", 0, log_spend), ("b", 3, log_basket)] + ([("d", 15, day_next)] if fam[0] == "l" else []) + (
                [("o", 17, logit)] if fam[1] == "n" else [("p", 17, share)] if fam[1] == "r" else [])

        def visits_fit(S, nk, rate, ro):
            """log-likelihood of the visits (and prior) for every dispersion of the grid"""
            return (S[..., 5:15] + S[..., 2:3] * np.log(rate / (rate + GRID)) + nk[..., None] * GRID * np.log(GRID / (GRID + rate))
                    - 0.5 * ((LOG_GRID - ro) / R_ONE) ** 2)

        def normal_step(S, i, nk, spec, u):
            m0, s0, usual, nu, wide = spec
            u0 = 2 * math.log(usual)
            e = nu * np.exp(u)[..., None]
            m = S[..., i] / np.maximum(nk, 1e-9)
            ss = np.maximum(S[..., i + 1] - nk * m * m, 0)
            va = (e + ss) / (nu + nk)
            mu = (m0 / s0 ** 2 + S[..., i] / va) / (1 / s0 ** 2 + nk / va)
            va = (e + ss + nk * (m - mu) ** 2) / (nu + nk)
            q = e / (2 * va)
            g, h = (nu / 2 - q).sum(-1) - (u - u0) / (4 * wide ** 2), -q.sum(-1) - 1 / (4 * wide ** 2)
            return mu, va, u - np.clip(g / h, -0.5, 0.5)

        def m_step(fam, coded, S, nk, P):
            """Parameters from the statistics of every segment. Arrays are (solution, segment)."""
            Q, B, K = {}, nk.shape[:-1], nk.shape[-1]
            rounds, P = (1, P) if P else (3, {})
            if fam == "F":
                m = S[..., :5] / np.maximum(nk, 1e-9)[..., None]
                C = np.zeros(B + (K, 5, 5))
                for j, (u, v) in enumerate(pairs):
                    C[..., u, v] = C[..., v, u] = S[..., 5 + j] - nk * m[..., u] * m[..., v]
                C += np.diag(NU * Z_USUAL)
                L = np.linalg.inv(C / (nk + NU)[..., None, None])
                mu = np.linalg.solve(L * nk[..., None, None] + np.diag(1 / Z_SD ** 2), L @ S[..., :5, None] + (Z_MEAN / Z_SD ** 2)[:, None])[..., 0]
                e = (m - mu) * np.sqrt(nk)[..., None]
                Q["mu"], Q["V"] = mu, (C + e[..., None] * e[..., None, :]) / (nk + NU)[..., None, None]
                Q["L"] = np.linalg.inv(Q["V"])
            else:
                for c, i, _ in normals(fam):
                    u = P["u" + c] if P else np.full(B, 2 * math.log(NORMAL[c][2]))
                    Q["mu" + c], Q["va" + c], Q["u" + c] = normal_step(S, i, nk, NORMAL[c], u)
                # visits: best dispersion of the grid, then the mean
                rate = (np.maximum(S[..., 2], 0.5) / np.maximum(nk, 1))[..., None]
                ro = P["ro"] if P else np.full(B, R0)
                Q["ri"] = visits_fit(S, nk, rate, ro[..., None, None]).argmax(-1)
                r = Q["r"] = GRID[Q["ri"]]
                Q["ro"] = (LOG_GRID[Q["ri"]].sum(-1) / R_ONE ** 2 + R0 / R_ALL ** 2) / (K / R_ONE ** 2 + 1 / R_ALL ** 2)
                a = V_A - V_B * r - nk * r
                Q["lam"] = 2 * (S[..., 2] + V_A) * r / (np.sqrt(a * a + 4 * V_B * (S[..., 2] + V_A) * r) - a)
            if fam[0] == "g":   # Newton on the logarithm of the shape
                al = P["al"] if P else np.full(B, A0)
                a = P["a"] if P else np.exp(al)[..., None] * np.ones(nk.shape)
                for _ in range(rounds):
                    th = (D_B + S[..., 15]) / (D_A + a * nk)
                    d1, d2 = psi(a)
                    g = a * (S[..., 16] - nk * np.log(th) - nk * d1) - (np.log(a) - al[..., None]) / A_ONE ** 2
                    a = np.clip(a * np.exp(np.clip(g / (a * a * nk * d2 + 1 / A_ONE ** 2), -0.4, 0.4)), 0.3, 15)
                Q["a"], Q["th"] = a, (D_B + S[..., 15]) / (D_A + a * nk)
                Q["al"] = (np.log(a).sum(-1) / A_ONE ** 2 + A0 / A_ALL ** 2) / (K / A_ONE ** 2 + 1 / A_ALL ** 2)
            if fam[-1] == "b":  # Newton on the logit of the mean and the logarithm of the precision
                ga = P["ga"] if P else np.full(B, C0)
                c = P["c"] if P else np.exp(ga)[..., None] * np.ones(nk.shape)
                m = P["om"] if P else 1 / (1 + np.exp(-(S[..., 17] - S[..., 18]) / (nk + 1.0)))
                for _ in range(rounds):
                    (a1, a2), (b1, b2), (c1, c2) = psi(m * c), psi((1 - m) * c), psi(c)
                    t = m * (1 - m) * c
                    g1, h1 = t * (nk * (b1 - a1) + S[..., 17] - S[..., 18]) + M_P * (1 - 2 * m), t * t * nk * (a2 + b2) + 2 * M_P * m * (1 - m)
                    g2 = c * (nk * (c1 - m * a1 - (1 - m) * b1) + m * S[..., 17] + (1 - m) * S[..., 18]) - (np.log(c) - ga[..., None]) / C_ONE ** 2
                    h2 = np.maximum(c * c * nk * (m * m * a2 + (1 - m) ** 2 * b2 - c2), 0) + 1 / C_ONE ** 2
                    m = np.clip(1 / (1 + np.exp(-(np.log(m / (1 - m)) + np.clip(g1 / h1, -0.7, 0.7)))), 0.003, 0.997)
                    c = np.clip(c * np.exp(np.clip(g2 / h2, -0.4, 0.4)), 1.5, 200)
                Q["om"], Q["c"] = m, c
                Q["ga"] = (np.log(c).sum(-1) / C_ONE ** 2 + C0 / C_ALL ** 2) / (K / C_ONE ** 2 + 1 / C_ALL ** 2)
            w = nk + DELTA - 1
            Q["w"] = w / w.sum(-1, keepdims=True)
            if coded:           # every segment has one main code, and the share of right codes is common to all
                N = S[..., 20 if fam == "F" else 19:]
                right = np.clip((N.max(-1).sum(-1) + 3) / (n + 5), 1 / n_codes + 1e-4, 0.995)
                Q["q"] = np.where(np.arange(n_codes) == N.argmax(-1)[..., None], right[..., None, None], ((1 - right) / max(n_codes - 1, 1))[..., None, None])
                Q["phi"] = N + KAPPA * Q["q"]
                Q["phi"] = Q["phi"] / Q["phi"].sum(-1, keepdims=True)
            return Q

        def e_step(fam, coded, P):
            """Probability of every customer in every segment, and the log-likelihood of every solution."""
            k = np.log(P["w"])
            if fam == "F":
                h = (P["L"] @ P["mu"][..., None])[..., 0]
                H = np.concatenate([h, np.stack([-0.5 * P["L"][..., i, i] if i == j else -P["L"][..., i, j] for i, j in pairs], -1)], -1)
                k = k - 0.5 * (h * P["mu"]).sum(-1) + 0.5 * np.linalg.slogdet(P["L"])[1]
            else:
                r = P["r"]
                k = k + r * np.log(r / (r + P["lam"]))
                for c, _, _ in normals(fam):
                    k = k - 0.5 * P["mu" + c] ** 2 / P["va" + c] - 0.5 * np.log(P["va" + c])
                H = [P["mus"] / P["vas"], -0.5 / P["vas"], np.log(P["lam"] / (P["lam"] + r)), P["mub"] / P["vab"], -0.5 / P["vab"]]
                H += list(np.moveaxis(np.eye(len(GRID))[P["ri"]], -1, 0))
                if fam[0] == "g":
                    H += [-1 / P["th"], P["a"]]
                    k = k - P["a"] * np.log(P["th"]) - lgam(P["a"])
                else:
                    H += [P["mud"] / P["vad"], -0.5 / P["vad"]]
                if fam[1] == "b":
                    al, be = P["om"] * P["c"], (1 - P["om"]) * P["c"]
                    H += [al, be]
                    k = k + lgam(P["c"]) - lgam(al) - lgam(be)
                else:
                    c = normals(fam)[-1][0]
                    H += [P["mu" + c] / P["va" + c], -0.5 / P["va" + c]]
                H = np.stack(H, -1)
            if coded:
                H = np.concatenate([H, np.log(P["phi"])], -1)
            L = H @ table(fam, coded)[1]
            L += k[..., None]
            top = L.max(1, keepdims=True)
            L -= top
            np.exp(L, out=L)
            total = L.sum(1, keepdims=True)
            L /= total
            return L, (top + np.log(total)).sum((1, 2))

        def em(fam, coded, R, rounds, tol=0.0, P=None):
            T, last = table(fam, coded)[0], None
            for i in range(rounds):
                P = m_step(fam, coded, R @ T, R.sum(-1), P)
                R, ll = e_step(fam, coded, P)
                if tol and i > 5 and i % 3 == 0:
                    if last is not None and np.max(np.abs(ll - last)) < tol * n:
                        break
                    last = ll
            return P, R, ll

        # ---- how good is a solution? --------------------------------------------------------------
        def bell(x, mean, sd):
            return -0.5 * ((x - mean) / sd) ** 2 - math.log(sd) - LOG_2PI / 2

        def log_prior(fam, coded, P):
            K, top = P["w"].shape[-1], 0.0
            if fam == "F":
                out = (-0.5 * ((P["mu"] - Z_MEAN) / Z_SD) ** 2 - np.log(Z_SD) - LOG_2PI / 2).sum(-1)
                out = out + 6.0 * np.log(NU * Z_USUAL).sum() - 30.0 * math.log(2) - 5 * math.log(math.pi) - sum(math.lgamma(6.0 - 0.5 * i) for i in range(5))
                out = out - 9.0 * np.linalg.slogdet(P["V"])[1] - 0.5 * NU * np.einsum("...ii->...i", P["L"]) @ Z_USUAL
            else:
                out = V_A * math.log(V_B) - math.lgamma(V_A) + V_A * np.log(P["lam"]) - V_B * P["lam"]
                off = P["ro"][..., None]
                out = out - 0.5 * ((LOG_GRID[P["ri"]] - off) / R_ONE) ** 2 - np.log(np.exp(-0.5 * ((LOG_GRID - off) / R_ONE) ** 2).sum(-1))[..., None]
                top = top + bell(P["ro"], R0, R_ALL)
                for c, _, _ in normals(fam):
                    m0, s0, usual, nu, wide = NORMAL[c]
                    e = math.log(nu / 2) + P["u" + c][..., None]
                    out = out + bell(P["mu" + c], m0, s0) + nu / 2 * e - math.lgamma(nu / 2) - nu / 2 * np.log(P["va" + c]) - np.exp(e) / P["va" + c] + math.log(2)
                    top = top + bell(P["u" + c] / 2, math.log(usual), wide)
            if fam[0] == "g":
                out = out + D_A * math.log(D_B) - math.lgamma(D_A) - D_A * np.log(P["th"]) - D_B / P["th"] + bell(np.log(P["a"]), P["al"][..., None], A_ONE)
                top = top + bell(P["al"], A0, A_ALL)
            if fam[-1] == "b":
                out = out + math.lgamma(2 * M_P) - 2 * math.lgamma(M_P) + M_P * np.log(P["om"] * (1 - P["om"])) + bell(np.log(P["c"]), P["ga"][..., None], C_ONE)
                top = top + bell(P["ga"], C0, C_ALL)
            out = out.sum(-1) + top + math.lgamma(K * DELTA) - K * math.lgamma(DELTA) + DELTA * np.log(P["w"]).sum(-1)
            if coded:
                q = P["q"] * KAPPA
                out = out + K * (math.lgamma(KAPPA) - math.log(n_codes)) + (q * np.log(P["phi"]) - lgam(q)).sum((-1, -2))
            return out

        def evidence(fam, coded, P, R, ll):
            """Log evidence (Laplace): how well the model explains the data, with all its parameters averaged out."""
            K = len(P["w"])
            value = ll + float(log_prior(fam, coded, {k: v[None] for k, v in P.items()})[0]) + math.lgamma(K + 1)
            if fam == "F":
                nk = np.maximum(R.sum(1), 1.0)
                logdet = (20 * np.log(nk) - 5 * math.log(2) - 7 * np.linalg.slogdet(P["V"])[1]).sum() + np.log(n * P["w"]).sum() - math.log(n)
                size = 21 * K - 1
                if coded:
                    logdet += sum(float(np.log((nk[k] + KAPPA) * P["phi"][k]).sum() - math.log(nk[k] + KAPPA)) for k in range(K))
                    size += K * (n_codes - 1)
                value += CONST["F"]
            else:
                # information matrix: sum over customers of the outer product of their score vectors
                cols, prec, where = [], [], {}

                def add(name, k, col, p=0.0):
                    where[name, k] = len(cols)
                    cols.append(col)
                    prec.append(p)

                for k in range(K):
                    r = R[k]
                    for c, _, x in normals(fam):
                        e = x - P["mu" + c][k]
                        add("mu" + c, k, r * e / P["va" + c][k], 1 / NORMAL[c][1] ** 2)
                        add("va" + c, k, r * (e * e / P["va" + c][k] - 1))
                    add("lam", k, r * P["r"][k] * (visits - P["lam"][k]) / (P["lam"][k] + P["r"][k]), V_A)
                    if fam[0] == "g":
                        a, t = P["a"][k], P["th"][k]
                        add("th", k, r * (day_mid / t - a), D_A)
                        add("a", k, r * a * (log_day - math.log(t) - float(psi(a)[0])))
                    if fam[1] == "b":
                        m, c = P["om"][k], P["c"][k]
                        u, v, w = float(psi(m * c)[0]), float(psi((1 - m) * c)[0]), float(psi(c)[0])
                        add("om", k, r * m * (1 - m) * c * (logit - u + v), 2 * M_P * m * (1 - m))
                        add("c", k, r * c * (w - m * u - (1 - m) * v + m * log_on + (1 - m) * log_off))
                blocks = [(len(cols), K * DELTA * (np.diag(P["w"]) - np.outer(P["w"], P["w"]))[:-1, :-1])]
                for k in range(K - 1):
                    add("w", k, R[k] - P["w"][k])
                if coded:
                    for k in range(K):
                        f = P["phi"][k]
                        blocks.append((len(cols), KAPPA * (np.diag(f) - np.outer(f, f))[:-1, :-1]))
                        for j in range(n_codes - 1):
                            add("phi", (k, j), R[k] * (onehot[:, j] - f[j]))
                # the values shared by all the segments of the dataset
                common = [("va" + c, "u" + c, NORMAL[c][3], NORMAL[c][4]) for c, _, _ in normals(fam)]
                common += ([("a", "al", A_ONE, A_ALL)] if fam[0] == "g" else []) + ([("c", "ga", C_ONE, C_ALL)] if fam[1] == "b" else [])
                d, U = len(cols), np.array(cols)
                size = d + len(common)
                M = np.zeros((size, size))
                M[:d, :d] = U @ U.T + np.diag(prec)
                for i, b in blocks:
                    M[i:i + len(b), i:i + len(b)] += b
                for j, (name, top, hold, wide) in enumerate(common, d):
                    M[j, j] += 1 / wide ** 2
                    for k in range(K):
                        i, p = where[name, k], (2 * hold * math.exp(P[top]) / P[name][k]) if name[:2] == "va" else 1 / hold ** 2
                        M[i, i] += p
                        M[j, j] += p
                        M[i, j] -= p
                        M[j, i] -= p
                logdet = np.linalg.slogdet(M)[1]
                # the dispersion of the visits is on a grid: sum over it instead of taking the best value
                fit = visits_fit(R @ table(fam, coded)[0], R.sum(1), P["lam"][:, None], P["ro"])
                value += np.log(np.exp(fit - fit.max(1, keepdims=True)).sum(1)).sum() - 0.5 * math.log(K / R_ONE ** 2 + 1 / R_ALL ** 2) + LOG_2PI / 2
                value += CONST[""] + CONST[fam[0]] + CONST[fam[1]]
            value = float(value + 0.5 * size * LOG_2PI - 0.5 * logdet)
            return value if math.isfinite(value) else -1e18

        # ---- searching for good solutions -------------------------------------------------------
        Z_ALL = np.column_stack([X[:, :5], onehot])

        def seeds(K, count, rng, coded):
            """k-means++ with a few Lloyd steps"""
            Z = Z_ALL if coded else Z_ALL[:, :5]
            out = []
            for _ in range(count):
                C = Z[rng.integers(n)][None]
                dist = ((Z - C[0]) ** 2).sum(1)
                while len(C) < K:
                    total = dist.sum()
                    pick = rng.choice(n, 2 + int(math.log(K)), p=dist / total if total > 0 else None)
                    new = np.minimum(dist, ((Z[pick][:, None] - Z) ** 2).sum(2))
                    j = int(new.sum(1).argmin())
                    C, dist = np.vstack([C, Z[pick[j]]]), new[j]
                for _ in range(4):
                    R = np.zeros((K, n))
                    R[(-2 * Z @ C.T + (C ** 2).sum(1)).argmin(1), np.arange(n)] = 1
                    size = R.sum(1)
                    C = np.where(size[:, None] > 0, R @ Z / np.maximum(size, 1)[:, None], C)
                out.append(R)
            return out

        def splits(R, coded):
            """every segment cut in two, along its two longest directions"""
            Z, out = Z_ALL if coded else Z_ALL[:, :5], []
            for k in range(len(R)):
                size = R[k].sum()
                if size >= 16:
                    D = Z - R[k] @ Z / size
                    V = np.linalg.eigh((R[k][:, None] * D).T @ D)[1]
                    for j in (1, 2):
                        side = D @ V[:, -j] > 0
                        out.append(np.vstack([R[:k], (R[k] * side)[None], R[k + 1:], (R[k] * ~side)[None]]))
            return out

        def merges(R):
            """every pair of segments joined"""
            out = []
            for i in range(len(R)):
                for j in range(i):
                    Q = np.delete(R, i, 0)
                    Q[j] += R[i]
                    out.append(Q)
            return out

        def best_of(fam, coded, starts, keep=None):
            """Short EM from every start, long EM from the best ones: [(objective, parameters, probabilities, ll)], best first."""
            P, R, ll = em(fam, coded, np.array(starts), cfg["short"])
            obj, chosen = ll + log_prior(fam, coded, P), []
            for i in np.argsort(-obj):
                if all(abs(obj[i] - obj[j]) > 0.02 for j in chosen):
                    chosen.append(i)
                if len(chosen) >= (keep or cfg["keep"]):
                    break
            P, R, ll = em(fam, coded, R[chosen], cfg["long"], 1e-6, {k: v[chosen] for k, v in P.items()})
            obj = ll + log_prior(fam, coded, P)
            return [(float(obj[i]), {k: v[i] for k, v in P.items()}, R[i].copy(), float(ll[i])) for i in np.argsort(-obj)]

        def explore(fam, coded, rng, limit, first=1, last=None, warm=None):
            """Best solutions and evidence for a growing number of segments, then a pass back down with merges.

            Stopped by the time limit it returns None: an unfinished search would say too few segments.
            """
            sols, ev, bad = {}, {}, 0
            for K in range(first, (last or cfg["kmax"]) + 1):
                if K > 1 and K * 8 > n:
                    break
                if spent() > limit:
                    return (sols, ev) if limit > 13 else None
                begin = [np.ones((1, n))] if K == 1 else []
                if warm and K in warm:
                    begin += [q[2] for q in warm[K][:2]]
                if K > 1:
                    begin += seeds(K, cfg["starts"] if not warm else cfg["starts"] // 2, rng, coded)
                    if K - 1 in sols:
                        begin += splits(sols[K - 1][0][2], coded)
                sols[K] = best_of(fam, coded, begin)
                ev[K] = evidence(fam, coded, *sols[K][0][1:])
                bad = bad + 1 if ev[K] < max(ev.values()) - 15 else 0
                if bad >= 2 and K >= 4:
                    break
            for K in sorted(sols, reverse=True)[1:]:
                if K > 1 and spent() < limit and ev[K] > max(ev.values()) - 60:
                    new = best_of(fam, coded, merges(sols[K + 1][0][2]), 2)
                    if new[0][0] > sols[K][0][0] + 0.01:
                        sols[K] = new + sols[K]
                        ev[K] = evidence(fam, coded, *sols[K][0][1:])
            return sols, ev

        # a model is (score, number of segments, probabilities, family)
        def model(fam, coded, K, solution, ev=None):
            ev = evidence(fam, coded, *solution[1:]) if ev is None else ev
            return ev + FAMILY_PRIOR[fam] - PENALTY[coded] * K, K, solution[2], fam

        def listed(fam, coded, sols, ev):
            return [model(fam, coded, K, sols[K][0], ev[K]) for K in sols]

        def attempt(fam, coded, sols, ev, limit):
            """The same segments with other distributions, for the numbers of segments that matter."""
            best, out = max(ev, key=ev.get), []
            for K in sorted(sols):
                if best - 3 <= K <= best + 1 and (K >= best - 1 or ev[K] > ev[best] - 100):
                    if spent() > limit:
                        return []
                    out.append(model(fam, coded, K, best_of(fam, coded, [q[2] for q in sols[K][:2]], 1)[0]))
            return out

        def weights(models):
            s = np.array([m[0] + math.log(K_PRIOR.get(m[1], 0.01)) for m in models])
            w = np.exp(s - s.max())
            return w / w.sum()

        def top(models, fam=None):
            return max([m for m in models if fam in (None, m[3])], key=lambda m: m[0], default=(-math.inf,))

        def related(R):
            """Are the columns related inside the segments?"""
            z = 0.0
            for r in R:
                nk = r.sum()
                e = Z5 - r @ Z5 / nk
                e = (e * r[:, None]).T @ e / nk
                d = np.sqrt(np.diag(e))
                z += nk * ((e / d / d[:, None])[np.triu_indices(5, 1)] ** 2).sum()
            return (z - 10 * len(R)) / math.sqrt(20 * len(R)) > 2.7

        def behaviour_only(rng):
            """Every number of segments with the usual distributions, then the other distributions."""
            sols, ev = explore("gb", False, rng, 14.0)
            models, cost = listed("gb", False, sols, ev), spent()
            models += attempt("lb", False, sols, ev, 7.0)
            day = "l" if top(models, "lb")[0] > top(models, "gb")[0] else "g"
            for other in "nr":
                models += attempt(day + other, False, sols, ev, 7.0)
            best = top(models)[3]
            if best != "gb" and spent() + 1.5 * cost < 8.0:
                again = explore(best, False, rng, 10.0, warm=sols)
                if again:
                    sols = again[0]
                    models = [m for m in models if m[3] != best] + listed(best, False, *again)
            if related(top(models)[2]) and spent() + 2 * cost < 9.0:
                again = explore("F", False, rng, 11.0, warm=sols)
                if again:
                    sols = again[0]
                    models += listed("F", False, *again)
            return models, sols

        # ---- the legacy codes ---------------------------------------------------------------------
        def groupings(models, sols, K):
            """the best groupings into K segments found so far"""
            return [q[2] for q in sols.get(K, [])[:2]] or [m[2] for m in sorted(models, key=lambda m: -m[0]) if m[1] == K][:1]

        def verdict(models, sols):
            """Do the codes follow the segments ("use", or "doubt"), nothing ("no"), or the columns directly ("rule")?

            The segments were found without the codes. First question: do they predict the codes of other
            customers better than plain frequencies (ten folds)? Second question: once the segment is known,
            do the columns still help to guess the code? Then the codes come from a rule on the columns.
            """
            k0 = models[int(weights(models).argmax())][1]
            rows, fold = np.arange(n), np.random.default_rng(0).permutation(n) % 10
            alone, by_segment, best = np.zeros(n), None, 0.0
            for f in range(10):
                a, b = fold != f, fold == f
                alone[b] = ((onehot[a].sum(0) + 0.5) / (a.sum() + 0.5 * n_codes))[codes[b]]
            for K in range(k0 - 1, k0 + 4):
                for R in groupings(models, sols, K)[:1]:
                    R, p = R.T, np.zeros((n, n_codes))
                    for f in range(10):
                        a, b = fold != f, fold == f
                        phi = R[a].T @ onehot[a] + 0.5
                        phi /= phi.sum(1, keepdims=True)
                        for _ in range(20):
                            q = R[a] * (onehot[a] @ phi.T)
                            q /= q.sum(1, keepdims=True)
                            phi = q.T @ onehot[a] + 0.5
                            phi /= phi.sum(1, keepdims=True)
                        p[b] = R[b] @ phi
                    value = np.log(p[rows, codes]).sum()
                    if by_segment is None or value > best + 2 * (K > k0):
                        by_segment, best = p, value
            gain = best - np.log(alone).sum()
            if gain < 4:
                return "no"
            # logistic regression on ten steps per column, starting from what the segments say (five folds)
            Z = np.hstack([(x[:, None] > np.unique(np.quantile(x, np.arange(1, 10) / 10))).astype(float) for x in X[:, :5].T])
            fold, known, direct = np.random.default_rng(1).permutation(n) % 5, np.log(by_segment), np.zeros(n)
            for f in range(5):
                a, b = fold != f, fold == f
                mid = Z[a].mean(0)
                A, v = Z[a] - mid, np.ones(Z.shape[1])
                for _ in range(12):
                    v = A.T @ (A @ v)
                    v /= np.linalg.norm(v) + 1e-12
                steep = 0.5 * np.linalg.norm(A @ v) ** 2 + 15
                W = V = np.zeros((Z.shape[1], n_codes))
                t = 1.0
                for _ in range(60):     # accelerated gradient descent
                    E = known[a] + A @ V
                    E = np.exp(E - E.max(1, keepdims=True))
                    E /= E.sum(1, keepdims=True)
                    new = V - (A.T @ (E - onehot[a]) + 15 * V) / steep
                    t, before = (1 + math.sqrt(1 + 4 * t * t)) / 2, t
                    V, W = new + (before - 1) / t * (new - W), new
                E = known[b] + (Z[b] - mid) @ W
                E = np.exp(E - E.max(1, keepdims=True))
                direct[b] = (E / E.sum(1, keepdims=True))[np.arange(b.sum()), codes[b]]
            one = by_segment[rows, codes]
            extra = max(np.log((1 - h) * one + h * direct).sum() for h in np.linspace(0, 1, 21)) - best
            return "rule" if extra > 7 + 0.01 * gain else "doubt" if extra > 1.5 + 0.003 * gain else "use"

        def add_codes(models, sols, rng, cost, use):
            """The same search with the codes as one more column, starting from the segments already found."""
            fam, k0 = top(models)[3], models[int(weights(models).argmax())][1]
            new = []
            for K in (k0, k0 + 1, k0 - 1, k0 + 2):
                begin = groupings(models, sols, K)
                if begin and not (new and spent() > 13):
                    new.append(model(fam, True, K, best_of(fam, True, begin, 1)[0]))
            if spent() > 13:
                use = "doubt"
            if spent() + 2 * cost < 10.0:
                found = explore(fam, True, rng, 12.5, max(2, k0 - 2), min(cfg["kmax"], k0 + 4), sols)
                if found:
                    new = listed(fam, True, *found)
                    for other in sorted({m[3] for m in models} - {fam, "F"}):
                        if top(models, other)[0] > top(models)[0] - 6:
                            new += attempt(other, True, *found, 12.0)
            if use == "doubt" or new[int(weights(new).argmax())][1] > k0 + 1:
                # the codes may move customers, but the number of segments stays as the behaviour says
                w = weights(models)
                share_of = {K: max(sum(q for m, q in zip(models, w) if m[1] == K), 1e-12) for K in {m[1] for m in new}}
                best = {K: max(m[0] for m in new if m[1] == K) for K in share_of}
                new = [(math.log(share_of[m[1]]) - math.log(K_PRIOR.get(m[1], 0.01)) + m[0] - best[m[1]],) + m[1:] for m in new]
            return new

        # ---- the grouping with the highest expected ARI --------------------------------------------
        def best_grouping(models):
            w = weights(models)
            order = np.argsort(-w)
            if not cfg["average"]:
                w = (np.arange(len(w)) == order[0]).astype(float)
            pool = []
            for i in order:
                lab = np.unique(models[i][2].argmax(0), return_inverse=True)[1].ravel()
                if (not pool or w[i] > 0.02) and len(pool) < 4 and not any(np.array_equal(lab, q) for q in pool):
                    pool.append(lab)
            if not cfg["expected_ari"] or n > 6000 or n < 3 or spent() > 14:
                return pool[0]
            # P[i, j]: probability that customers i and j are in the same segment
            P = np.zeros((n, n))
            for m, q in zip(models, w):
                if q > 1e-3:
                    P += q * (m[2].T @ m[2])
            np.fill_diagonal(P, 1.0)
            pairs_in, total, best = (P.sum() - n) / 2, n * (n - 1) / 2, None

            def score(same, hit):
                chance = same * pairs_in / total
                return (hit - chance) / ((same + pairs_in) / 2 - chance)

            for lab in pool:
                one = np.eye(lab.max() + 2)[lab]
                S, size = P @ one, one.sum(0)
                same, hit = (size * (size - 1)).sum() / 2, (S[np.arange(n), lab].sum() - n) / 2
                now = score(same, hit)
                for _ in range(8):
                    moved = False
                    for i in range(n):      # move one customer at a time while the expected ARI grows
                        a = lab[i]
                        s, m = S[i].copy(), size.copy()
                        s[a] -= 1.0
                        m[a] -= 1
                        v = score(same - m[a] + m, hit - s[a] + s)
                        b = int(v.argmax())
                        if b != a and v[b] > now + 1e-12:
                            same, hit, now = same - m[a] + m[b], hit - s[a] + s[b], v[b]
                            size[a] -= 1
                            size[b] += 1
                            S[:, a] -= P[:, i]
                            S[:, b] += P[:, i]
                            lab[i] = b
                            moved = True
                    if not moved or spent() > 14:
                        break
                if best is None or now > best[0]:
                    best = now, lab
            return best[1]

        # ---- putting it together ----------------------------------------------------------------
        rng = np.random.default_rng(0)
        models, sols = behaviour_only(rng)
        cost, use = spent(), cfg["legacy"]
        if use == "auto":
            use = verdict(models, sols) if n_codes > 1 and cost < 11 else "no"
        if use in ("use", "doubt"):
            models = add_codes(models, sols, rng, cost, use)
        return best_grouping(models)

    try:
        with one_thread(), np.errstate(all="ignore"):
            labels = np.unique(solve(), return_inverse=True)[1].ravel().astype(int)
        if labels.shape == (n,):
            return labels
    except Exception:
        labels = None
    try:    # something unexpected: a plain mixture on whatever came in
        from sklearn.mixture import GaussianMixture
        Z = np.nan_to_num(X.reshape(n, -1))
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 1e-9, Z.std(0), 1.0)
        fits = [GaussianMixture(k, covariance_type="diag", n_init=3, reg_covar=1e-3, random_state=0).fit(Z) for k in range(1, 9) if 8 * k <= n]
        return min(fits, key=lambda g: g.bic(Z)).predict(Z).astype(int)
    except Exception:
        return np.zeros(n, dtype=int)


# ======================================================================
# SUPPLIED HELPERS - do not change (the evaluator uses its own copy)
# ======================================================================

DATA_DIR = Path(__file__).resolve().parent / "data"
PUBLIC_CSV = DATA_DIR / "customers_public.csv"
LABELS_CSV = DATA_DIR / "customers_public_labels.csv"


def load_public() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(PUBLIC_CSV)
    lab = pd.read_csv(LABELS_CSV)
    if not np.array_equal(df["customer_id"].to_numpy(), lab["customer_id"].to_numpy()):
        raise ValueError("the labels file does not match the customers file")
    return df, lab["segment"].to_numpy()


def check_output(X, labels, n_rows: int) -> np.ndarray:
    """Validate what the two functions returned. Raises ValueError when invalid."""
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[0] != n_rows:
        raise ValueError(f"prepare_features must return a 2D array with {n_rows} rows, got shape {X.shape}")
    if not np.issubdtype(X.dtype, np.number) or not np.all(np.isfinite(X.astype(float))):
        raise ValueError("prepare_features returned non-numeric values, NaN or inf")
    labels = np.asarray(labels)
    if labels.shape != (n_rows,):
        raise ValueError(f"cluster_customers must return {n_rows} labels, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.number) or not np.all(np.isfinite(labels.astype(float))):
        raise ValueError("labels must be finite integers")
    if not np.all(labels == np.round(labels)):
        raise ValueError("labels must be integers")
    return labels.astype(int)


def checkpoints(df: pd.DataFrame, y_true: np.ndarray) -> None:
    """Small learning checkpoints (printed only, not graded)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    num = df.select_dtypes("number")
    print("\nCheckpoint 1 - skewness of each column (0 = symmetric, > 1 = long right tail)")
    for col, s in num.skew().items():
        note = "   <- strongly skewed" if abs(s) > 1 else ""
        print(f"  {col:<24}{s:>7.2f}{note}")

    stds = num.std()
    ratio = float(stds.max() / max(stds.min(), 1e-12))
    print("\nCheckpoint 2 - column scales")
    if ratio > 100:
        print(f"  The largest column spread is {ratio:,.0f}x the smallest "
              f"({stds.idxmax()} vs {stds.idxmin()}).")
        print("  Distance-based methods such as KMeans are dominated by the biggest numbers.")
    else:
        print(f"  Column spreads are within {ratio:.0f}x of each other.")

    print("\nCheckpoint 3 - ARI for k = 2..8 with YOUR prepare_features + KMeans")
    try:
        X = np.asarray(prepare_features(df.copy()), dtype=float)
        scores = {k: adjusted_rand_score(y_true, KMeans(k, n_init=10, random_state=0).fit_predict(X))
                  for k in range(2, 9)}
        best = max(scores, key=scores.get)
        for k, s in scores.items():
            print(f"  k={k}  ARI {s:6.3f}{'   <- best on this dataset' if k == best else ''}")
        print("  The public data has one true k; in the private datasets k varies,")
        print("  so decide how your code chooses it instead of fixing it.")
    except Exception as exc:  # noqa: BLE001
        print(f"  skipped ({type(exc).__name__}: {exc})")


def plot_clusters(X: np.ndarray, labels: np.ndarray) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed: skipping the plot (pip install matplotlib).")
        return
    Xc = np.asarray(X, dtype=float)
    Xc = Xc - Xc.mean(axis=0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ vt[:2].T
    plt.figure(figsize=(6, 5))
    plt.scatter(P[:, 0], P[:, 1], c=labels, cmap="tab10", s=12)
    plt.title("Your clusters on the first 2 principal components")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.show()


def local_check(plot: bool = False) -> None:
    from sklearn.metrics import adjusted_rand_score

    df, y_true = load_public()
    X = prepare_features(df.copy())
    labels = check_output(X, cluster_customers(np.asarray(X)), len(df))
    ari = adjusted_rand_score(y_true, labels)
    print(f"Public data: {len(df)} customers, {len(np.unique(labels))} clusters found.")
    print(f"ARI against customers_public_labels.csv: {ari:.3f}")
    print("(Local check only: the private datasets have no labels and have a different number of segments.)")
    checkpoints(df, y_true)
    if plot:
        plot_clusters(X, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Segments local check")
    parser.add_argument("--plot", action="store_true", help="show a 2D PCA scatter of the clusters")
    local_check(parser.parse_args().plot)
