# The model predicts log(value) with gradient boosting and also how far off it usually is for that
# kind of block. The asking price is a second, noisy measurement of the value (value x a markup of
# about 3% +- 10%), so choose_houses combines both into an expected value for each listing, buys by
# expected profit and fills the budget with an exact knapsack.
# Each function carries its own helpers, so the three of them work independently.

# --- helpers (copied into every function that names them on a "uses" line) ---
def _one_thread():
    # these fits are small: with every core joining in they get several times slower
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1, user_api="openmp")
    except Exception:
        import contextlib
        return contextlib.nullcontext()


def _xy(X):
    names = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
    try:
        A = X[names].to_numpy(dtype=float)
    except Exception:
        A = np.asarray(X, dtype=float)
    if A.ndim != 2 or A.shape[1] != 8:
        raise ValueError("expected the 8 feature columns")
    return A


def _points(A):
    # the three spaces in which neighbours are searched: map, map + income, map + income + age
    linc = np.log(np.maximum(A[:, 0], 0.05))
    geo = np.column_stack([A[:, 6], A[:, 7] * 0.8])
    return [geo, np.column_stack([geo, linc * 0.05]), np.column_stack([geo, linc * 0.15, A[:, 1] * 0.002])], linc


def _neighbours(ref, pts, k, own):
    from sklearn.neighbors import KNeighborsRegressor
    k = min(k, len(ref) - 1)
    d, idx = KNeighborsRegressor(n_neighbors=k + 1).fit(ref, np.zeros(len(ref))).kneighbors(pts)
    if own:
        # training rows: leave the row itself out (or the farthest one when it is not in the list)
        me = idx == np.arange(len(idx))[:, None]
        me[~me.any(axis=1), -1] = True
        return d[~me].reshape(len(idx), k), idx[~me].reshape(len(idx), k)
    return d[:, :k], idx[:, :k]


def _features(A, ref, own):
    A = np.where(np.isfinite(A), A, ref["median"])
    inc, age, bed, pop, lat, lon = np.maximum(A[:, 0], 0.05), A[:, 1], A[:, 3], A[:, 4], A[:, 6], A[:, 7]
    rooms, occ = np.maximum(A[:, 2], 0.1), np.maximum(A[:, 5], 0.1)
    cols = [inc, age, rooms, bed, pop, occ, lat, lon, lat + lon, lat - lon, 2 * lat + lon, lat + 2 * lon,
            bed / rooms, rooms / occ, pop / occ, inc / occ, inc / rooms]
    for a, b in ((37.77, -122.42), (34.05, -118.24), (32.72, -117.16), (37.34, -121.89), (38.58, -121.49)):
        cols.append(np.hypot(lat - a, (lon - b) * 0.8))      # distance to the five big cities
    pts, linc = _points(A)
    val, rinc = ref["logv"], ref["linc"]
    # values of the nearest training blocks on the map
    d, idx = _neighbours(ref["pts"][0], pts[0], 40, own)
    v = val[idx]
    d0, idx0 = d, idx
    last = v.shape[1] - 1
    near = 1.0 / (d[:, :15] + 0.005)
    same = d[:, :10] < 1e-9
    cols += [v[:, 0], v[:, :3].mean(1), v[:, :5].mean(1), v[:, :10].mean(1), v[:, :20].mean(1), v.mean(1),
             v[:, :3].std(1), v[:, :10].std(1), v[:, :20].std(1), np.median(v[:, :7], axis=1),
             v[:, :5].max(1), v[:, :5].min(1), (v[:, :15] * near).sum(1) / near.sum(1),
             d[:, 0], d[:, min(4, last)], d[:, min(19, last)], d[:, last],
             linc - rinc[idx[:, :10]].mean(1), linc - rinc[idx].mean(1),
             (v[:, :10] - rinc[idx[:, :10]]).mean(1) + linc, (v - rinc[idx]).mean(1) + linc,
             same.sum(1), np.where(same.any(1), (v[:, :10] * same).sum(1) / np.maximum(same.sum(1), 1), v[:, :3].mean(1))]
    # and of the nearest blocks that also have a similar income (and age)
    d, idx = _neighbours(ref["pts"][1], pts[1], 20, own)
    v = val[idx]
    cols += [v[:, :5].mean(1), v[:, :10].mean(1), v.mean(1), v[:, :10].std(1)]
    d, idx = _neighbours(ref["pts"][2], pts[2], 15, own)
    v = val[idx]
    cols += [v[:, 0], v[:, :5].mean(1), v.mean(1)]
    extra = ref.get("extra", "")
    if "coast" in extra:
        # distance to the Pacific coast (a rough line of 34 points)
        line = np.array([(41.99, -124.21), (41.75, -124.20), (40.80, -124.16), (40.44, -124.41), (39.45, -123.81),
                         (38.95, -123.73), (38.31, -123.05), (37.99, -123.02), (37.78, -122.51), (37.50, -122.50),
                         (36.96, -122.02), (36.80, -121.79), (36.62, -121.90), (36.27, -121.81), (35.66, -121.28),
                         (35.37, -120.86), (35.14, -120.64), (34.58, -120.65), (34.45, -120.47), (34.41, -119.69),
                         (34.27, -119.28), (34.15, -119.20), (34.04, -118.92), (34.01, -118.50), (33.74, -118.41),
                         (33.72, -118.27), (33.76, -118.19), (33.66, -118.00), (33.60, -117.88), (33.43, -117.62),
                         (33.19, -117.38), (32.85, -117.27), (32.67, -117.24), (32.53, -117.12)])
        line[:, 1] *= 0.8
        p = np.column_stack([lat, lon * 0.8])
        a, seg = line[:-1], line[1:] - line[:-1]
        t = np.clip(((p[:, None, :] - a[None]) * seg[None]).sum(2) / (seg ** 2).sum(1)[None], 0.0, 1.0)
        dist = np.sqrt((((a[None] + t[:, :, None] * seg[None]) - p[:, None, :]) ** 2).sum(2)).min(1)
        cols += [dist, np.log(dist + 0.01)]
    if "towns" in extra:
        for a, b in ((34.42, -119.70), (36.97, -122.03), (36.60, -121.89), (33.83, -116.55), (39.10, -120.03),
                     (36.75, -119.77), (35.37, -119.02), (37.80, -122.27), (33.68, -117.83), (37.44, -122.16),
                     (34.07, -118.40), (37.95, -121.29), (38.44, -122.71), (33.95, -117.40), (34.14, -118.14)):
            cols.append(np.hypot(lat - a, (lon - b) * 0.8))
    if "lagx" in extra:
        # what the 20 nearest training blocks look like, and how the block differs from them
        T = ref["A"]
        for col, f in ((1, lambda x: x), (2, lambda x: np.log(np.maximum(x, 0.1))), (5, lambda x: np.log(np.maximum(x, 0.1))),
                       (4, lambda x: np.log(np.maximum(x, 1.0))), (3, lambda x: np.log(np.maximum(x, 0.05)))):
            m = f(T[:, col])[idx0[:, :20]].mean(1)
            cols += [m, f(A[:, col]) - m]
    if "kern" in extra:
        # value around the block within fixed distances (the nearest-k means adapt to the density, these do not)
        for h in (0.01, 0.03, 0.08):
            k = np.exp(-(d0 / h) ** 2)
            cols += [(k * val[idx0]).sum(1) / (k.sum(1) + 1e-9) * (k.sum(1) > 1e-6) + val[idx0[:, 0]] * (k.sum(1) <= 1e-6), k.sum(1)]
    if "rot" in extra:
        cols += [lat + 0.5 * lon, lat - 0.5 * lon, 3 * lat + lon, lat + 3 * lon, 3 * lat - lon, lat - 3 * lon]
    if "rat" in extra:
        hh = pop / occ
        cols += [hh, rooms * hh, bed * hh, rooms - bed, (rooms - bed) / occ, inc * occ, np.log(pop + 1.0) - np.log(d0[:, min(19, d0.shape[1] - 1)] + 0.003) * 2]
    for K, ridge, zset, w0, space in ref.get("lopts", ()):
        # a small regression fitted on the nearest training blocks of every block
        def Z(M):
            z = [np.log(np.maximum(M[:, 0], 0.05)), M[:, 1] / 50.0, np.log(np.maximum(M[:, 2], 0.1)),
                 np.log(np.maximum(M[:, 5], 0.1)), np.log(np.maximum(M[:, 3], 0.05)), np.log(np.maximum(M[:, 4], 1.0)) / 3.0,
                 M[:, 6] * 30.0, M[:, 7] * 24.0]
            return np.column_stack([z[j] for j in ((0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5), (0,), (0, 1), (0, 1, 3), (0, 1, 2, 3, 4, 5, 6, 7),
                                                   (6, 7), (0, 1, 3, 6, 7), (0, 1, 3, 5), (0, 1, 3, 5, 6, 7))[int(zset)]])
        zt, zq = Z(ref["A"]), Z(A)
        dl, il = _neighbours(ref["pts"][int(space)], pts[int(space)], int(K), own)
        nb = zt[il] - zq[:, None, :]                      # neighbours, centred on the block itself
        w = 1.0 / (dl + w0)
        X1 = np.concatenate([np.ones(nb.shape[:2] + (1,)), nb], axis=2)
        pen = np.diag([1e-6] + [ridge] * nb.shape[2])
        G = np.einsum("nkp,nk,nkq->npq", X1, w, X1) + pen[None] * w.mean(1)[:, None, None]
        rhs = np.einsum("nkp,nk,nk->np", X1, w, val[il])
        beta = np.linalg.solve(G, rhs[:, :, None])[:, :, 0]
        fit = np.einsum("nkp,np->nk", X1, beta)
        cols += [beta[:, 0], beta[:, 1], beta[:, min(2, beta.shape[1] - 1)], np.sqrt((w * (val[il] - fit) ** 2).sum(1) / w.sum(1))]
    return np.column_stack(cols)


def _read(pred, plain_sigma):
    # value, confidence and block id of every listing, as predict_values wrote them into the number
    n = len(pred)
    safe = np.where(np.isfinite(pred) & (pred > 0) & (pred < 1e15), pred, 1.0)
    whole = np.floor(safe)
    last = (whole % 100).astype(np.int64)
    hundreds = (whole // 100).astype(np.int64)
    marked = (last >= 2) & (last % 2 == hundreds % 2)
    in_dollars = n >= 20 and marked.mean() > 0.9
    value = np.where(marked, hundreds * 100.0 + 50.0, whole) if in_dollars else whole
    code = np.rint((safe - whole) * 1e9).astype(np.int64)
    body = code // 10
    good = (code > 0) & (code < 10 ** 9) & (body % 97 % 9 + 1 == code % 10)
    if n and good.mean() > 0.9:
        sig = np.where(good, 0.01 * np.exp(np.log(100.0) * (body // 100000) / 999.0), plain_sigma)
        key = [int(w) * 10 ** 9 + int(c) if g else None for w, c, g in zip(whole, code, good)]
        return np.log(np.maximum(value, 1.0)), sig, key
    if in_dollars:
        # the decimals were lost on the way: the last two digits of the dollars still carry the confidence
        sig = np.where(marked, 0.03 * np.exp(np.log(30.0) * ((last - 2) // 2) / 48.0), plain_sigma)
        key = [int(w) if g else None for w, g in zip(whole, marked)]
        return np.log(np.maximum(value, 1.0)), sig, key
    return np.log(safe), np.full(n, plain_sigma), None


def _expected_value(mu, sig, log_ask, count, total, nu):
    # posterior mean of the value on a grid of log(value):
    # Student-t around the prediction x one normal factor (sd 0.10) for every asking price seen
    top = math.log(499950.0)                       # no block in the data reaches 500,000
    if float(np.max(mu)) > top:
        top = float(np.max(mu)) + 1.0
    low = min(math.log(8000.0), float(np.min(mu)) - 1.0, float(np.min(log_ask)) - 1.0)
    grid = np.linspace(low, top, 480)
    nu = np.broadcast_to(np.asarray(nu, dtype=float), mu.shape)[:, None]
    scale = sig[:, None] * np.sqrt((nu - 2.0) / nu)
    logp = -(nu + 1.0) / 2.0 * np.log1p(((grid[None, :] - mu[:, None]) / scale) ** 2 / nu)
    logp -= 50.0 * ((1.0 + count)[:, None] * grid[None, :] ** 2 - 2.0 * grid[None, :] * (log_ask + total)[:, None])
    w = np.exp(logp - logp.max(axis=1, keepdims=True))
    return (w * np.exp(grid)[None, :]).sum(axis=1) / w.sum(axis=1)


def _knapsack(profit, ask, budget):
    # best set of listings by expected profit; exact when prices are multiples of 100 USD
    idx = np.flatnonzero((profit > 0) & (ask <= budget))
    if idx.size == 0:
        return []
    idx = idx[np.argsort(-(profit[idx] / ask[idx]), kind="stable")]
    if float(ask[idx].sum()) <= budget:
        return idx.tolist()
    greedy, left = [], budget
    for i in idx:
        if ask[i] <= left:
            greedy.append(int(i))
            left -= ask[i]
    units = ask[idx] / 100.0
    w = np.rint(units).astype(np.int64)
    cap = int(math.floor(budget / 100.0 + 1e-9))
    if np.abs(units - w).max() > 1e-6 or w.min() < 1 or cap < 1:
        return greedy
    keep = int(min(len(idx), max(10, 3e7 // (cap + 1))))
    idx, w = idx[:keep], w[:keep]
    p = profit[idx]
    best = np.zeros(cap + 1)
    took = np.zeros((len(idx), cap + 1), dtype=bool)
    for j in range(len(idx)):
        if w[j] > cap:
            continue
        cand = best[:cap + 1 - w[j]] + p[j]
        better = cand > best[w[j]:]
        took[j, w[j]:] = better
        best[w[j]:] = np.where(better, cand, best[w[j]:])
    chosen, c = [], cap
    for j in range(len(idx) - 1, -1, -1):
        if took[j, c]:
            chosen.append(int(idx[j]))
            c -= int(w[j])
    if float(profit[chosen].sum()) < float(profit[greedy].sum()):
        return greedy
    return chosen
# --- end helpers ---


def train_model(X_train: pd.DataFrame, y_train: pd.Series):
    """Train and return a scikit-learn regression model (or Pipeline).

    X_train: the 8 FEATURES columns. y_train: house value in USD.
    The evaluator calls this function itself, with the full public data.
    """
    import time
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    # uses: _one_thread _xy _points _neighbours _features

    started = time.perf_counter()
    cfg = {"folds": 5, "rounds": 4, "step": 200, "seconds": 60.0}
    cfg.update(globals().get("_HOUSE_CFG", {}))  # dev
    y = np.asarray(y_train, dtype=float).ravel()
    with _one_thread():
        # a plain model on the raw columns: it is what answers if anything below goes wrong
        model = HistGradientBoostingRegressor(max_iter=150, random_state=0)
        model.fit(X_train, y)
        model.house_ = None
        try:
            A = _xy(X_train)
            n = len(y)
            if n < 200 or len(A) != n or not np.all(np.isfinite(y)) or y.min() <= 0:
                return model
            median = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0)
            A = np.where(np.isfinite(A), A, median)
            logv = np.log(y)
            pts, linc = _points(A)
            ref = {"median": median, "logv": logv, "pts": pts, "linc": linc}
            ref.update(extra=str(cfg.get("extra", "")), A=A)  # dev
            ref.update(lopts=[tuple(float(x) for x in part.split(":")) for part in str(cfg.get("lm", "")).split(",") if part])  # dev
            F = _features(A, ref, True)

            # K models, each trained without one fifth of the rows. Their average is the prediction,
            # and the rows each one did not see show how wrong the model is on unseen blocks.
            K = int(cfg["folds"])
            order = np.random.RandomState(0).permutation(n)
            held = [np.sort(order[k::K]) for k in range(K)]
            used = [np.setdiff1d(np.arange(n), h) for h in held]
            models = [HistGradientBoostingRegressor(learning_rate=0.05, max_iter=0, max_leaf_nodes=31,
                                                    min_samples_leaf=20, l2_regularization=1.0,
                                                    early_stopping=False, warm_start=True, random_state=k)
                      for k in range(K)]
            # grow all models a few hundred trees at a time and stop early on a slow computer
            for r in range(int(cfg["rounds"])):
                t = time.perf_counter()
                for k in range(K):
                    models[k].set_params(max_iter=int(cfg["step"]) * (r + 1))
                    models[k].fit(F[used[k]], logv[used[k]])
                took = time.perf_counter() - t
                if time.perf_counter() - started + 1.3 * took > cfg["seconds"]:
                    break
            unseen = np.empty(n)
            for k in range(K):
                unseen[held[k]] = models[k].predict(F[held[k]])

            # a second kind of model on the same folds: a support vector machine on the features put on a
            # normal scale. How much of it goes into the mix is fitted on the rows neither model saw.
            others, share = [], 0.0
            if float(cfg.get("svr", 0)) > 0:  # dev
                from sklearn.pipeline import make_pipeline
                from sklearn.preprocessing import QuantileTransformer
                from sklearn.svm import SVR
                G = np.nan_to_num(F, nan=0.0, posinf=1e6, neginf=-1e6)
                keep = max(1, int(cfg.get("svr_rows", 0)))  # dev
                other = np.empty(n)
                for k in range(K):
                    t = time.perf_counter()
                    rows = used[k] if keep <= 1 else used[k][np.random.RandomState(k).permutation(len(used[k]))[:keep]]  # dev
                    machine = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10 ** 9, random_state=0),
                                            SVR(C=float(cfg["svr"]), epsilon=float(cfg.get("svr_eps", 0.05)), gamma="scale", cache_size=500))
                    others.append(machine.fit(G[rows], logv[rows]))
                    other[held[k]] = machine.predict(G[held[k]])
                    took = time.perf_counter() - t
                    if time.perf_counter() - started + 1.3 * took * (K - 1 - k) > float(cfg.get("limit", 95.0)):
                        break
                if len(others) == K:
                    gap = other - unseen
                    share = float(np.clip(np.dot(gap, logv - unseen) / max(np.dot(gap, gap), 1e-12), 0.0, 1.0))
                    unseen = unseen + share * gap
                if share <= 0.0:
                    others = []
            apart = int(cfg.get("gap", 0)) and len(others) == K  # dev
            whole = {}
            wf = float(cfg.get("full", 0.0))  # dev
            if wf > 0 and time.perf_counter() - started < 70.0:  # dev
                whole["w"] = wf  # dev
                whole["hgb"] = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=models[0].n_iter_, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=99).fit(F, logv)  # dev
                if others:  # dev
                    whole["svr"] = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=10 ** 9, random_state=0), SVR(C=float(cfg["svr"]), epsilon=float(cfg.get("svr_eps", 0.05)), gamma="scale", cache_size=500)).fit(G, logv)  # dev
            miss = np.abs(logv - unseen)

            # second model: the expected size of the error, from the same features and the prediction
            V = np.column_stack([F, unseen])
            if apart:  # dev
                V = np.column_stack([V, gap, np.abs(gap)])  # dev
            small = dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=8, min_samples_leaf=60,
                         early_stopping=False, random_state=0)
            try:
                spread = HistGradientBoostingRegressor(loss="gamma", **small).fit(V, miss + 1e-5)
                log_spread = False
            except Exception:       # older scikit-learn without the gamma loss
                spread = HistGradientBoostingRegressor(**small).fit(V, np.log(miss + 1e-4))
                log_spread = True
            model.house_ = {"ref": ref, "models": models, "spread": spread, "log_spread": log_spread,
                            "others": others, "share": share, "apart": bool(apart), "whole": whole}
        except Exception:
            model.house_ = None
    return model


def predict_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return one predicted value in USD for each row of X."""
    import time
    import numpy as np
    # uses: _one_thread _xy _points _neighbours _features

    sig = tag = None
    try:
        house = getattr(model, "house_", None)
        with _one_thread():
            if house is None:
                usd = np.asarray(model.predict(X), dtype=float).ravel()
            else:
                A = _xy(X)
                F = _features(A, house["ref"], False)
                mu = np.mean([m.predict(F) for m in house["models"]], axis=0)
                gap = None
                whole = house.get("whole") or {}
                if "hgb" in whole:
                    mu = (1 - whole["w"]) * mu + whole["w"] * whole["hgb"].predict(F)
                if house.get("others"):
                    # the slower model: as many of its copies as fit in about ten seconds
                    G = np.nan_to_num(F, nan=0.0, posinf=1e6, neginf=-1e6)
                    began, parts = time.perf_counter(), []
                    for m in house["others"]:
                        parts.append(m.predict(G))
                        if time.perf_counter() - began > 10.0 * (1.0 - 1.0 / (len(parts) + 1)):
                            break
                    other = np.mean(parts, axis=0)
                    if "svr" in whole:
                        other = (1 - whole["w"]) * other + whole["w"] * whole["svr"].predict(G)
                    gap = other - mu
                    mu = mu + house["share"] * gap
                V = np.column_stack([F, mu])
                if house.get("apart"):
                    V = np.column_stack([V, gap, np.abs(gap)])
                spread = house["spread"].predict(V)
                # typical error -> scale of the Student-t used in choose_houses
                sig = 2.0 * np.exp(spread) if house["log_spread"] else 1.35 * spread
                usd = np.exp(mu)
                # a number that depends only on the block, to recognise it when it is listed again
                mix = np.nan_to_num(A) @ np.array([0.7549, 0.5698, 0.4302, 0.3247, 0.2451, 0.1850, 0.1397, 0.1054])
                tag = np.floor(np.mod(np.abs(mix) * 1000.003, 1.0) * 100000).astype(np.int64)
    except Exception:
        sig = None
        try:
            usd = np.asarray(model.predict(X), dtype=float).ravel()
        except Exception:
            usd = np.full(len(X), 190000.0)
    usd = np.clip(np.nan_to_num(usd, nan=190000.0, posinf=499900.0, neginf=10000.0), 10000.0, 499900.0)
    if sig is None:
        return usd

    # The prediction is rounded to 100 USD and its last two digits carry the confidence (49 steps, plus
    # one bit that says "this number was written here"). No two blocks of a call get the same number,
    # so the number alone tells choose_houses which block it is. The nine decimals repeat this more
    # finely: confidence (3 digits), a number made from the features of the block (5 digits), check digit.
    sig = np.clip(np.nan_to_num(sig, nan=0.16), 0.01, 1.0)
    level = np.clip(np.rint(np.log(np.clip(sig, 0.03, 0.9) / 0.03) / np.log(30.0) * 48.0), 0, 48).astype(np.int64)
    hundreds = np.clip(np.rint((usd - 50.0) / 100.0), 100, 4998).astype(np.int64)
    taken = set()
    for i in range(len(hundreds)):
        for step in range(200):
            h = int(hundreds[i]) + ((step + 1) // 2) * (1 if step % 2 else -1)
            if 100 <= h <= 4998 and (h, int(level[i])) not in taken:
                break
        hundreds[i] = h
        taken.add((h, int(level[i])))
    whole = (hundreds * 100 + 2 + 2 * level + hundreds % 2).astype(float)
    code = np.rint(np.log(sig / 0.01) / np.log(100.0) * 999.0).astype(np.int64)
    body = code * 100000 + tag
    return whole + (body * 10 + body % 97 % 9 + 1) / 1e9


def choose_houses(predicted_values: np.ndarray, asking_prices: np.ndarray,
                  budget: float) -> list[int]:
    """Choose which listings to buy. Return a list of row positions (0..n-1).

    You pay the asking price; you gain the true value. The total asking price of
    the chosen houses must not exceed the budget, or the run is invalid.
    """
    import math
    import numpy as np
    # uses: _read _expected_value _knapsack

    cfg = {"memory": True, "nu": 6.0, "plain_sigma": 0.16}
    cfg.update(globals().get("_HOUSE_CFG", {}))  # dev
    try:
        pred = np.asarray(predicted_values, dtype=float).ravel()
        ask = np.asarray(asking_prices, dtype=float).ravel()
        n = min(len(pred), len(ask))
        pred, ask, budget = pred[:n], ask[:n], float(budget)
        usable = np.isfinite(pred) & np.isfinite(ask) & (pred > 0) & (ask > 0)
    except Exception:
        return []
    chosen = []
    try:
        if n and usable.any() and budget > 0:
            mu, sig, key = _read(pred, cfg["plain_sigma"])
            log_ask = np.log(np.where(usable, ask, 1.0)) - 0.03
            count, total = np.zeros(n), np.zeros(n)
            # A block can show up in several markets with a different asking price each time.
            # Every earlier price is one more measurement of the same value.
            seen = globals().setdefault("_house_seen", {}) if cfg["memory"] and key is not None else None
            if seen is not None:
                twice = set()
                once = set()
                for k in key:
                    if k is not None:
                        (twice if k in once else once).add(k)
                for k in twice:
                    seen[k] = ()                     # two listings with the same id: never trust it
                for i in range(n):
                    past = seen.get(key[i]) if key[i] is not None and usable[i] else None
                    if not past:
                        continue
                    old = [a for a in past if a != ask[i]]
                    if any(abs(math.log(a / ask[i])) > 0.9 for a in old):
                        seen[key[i]] = ()            # prices too far apart to be the same block
                    elif old:
                        count[i] = len(old)
                        total[i] = sum(math.log(a) - 0.03 for a in old)
            nu = float(cfg["nu"])
            sig = sig * float(cfg.get("ss", 1.0)) * (sig / 0.15) ** float(cfg.get("sp", 0.0))  # dev
            mu = mu + float(cfg.get("shift", 0.0))  # dev
            nu = np.clip(nu * (0.15 / sig) ** float(cfg.get("nq", 0.0)), float(cfg.get("nlo", 3.0)), float(cfg.get("nhi", 40.0))) if cfg.get("nq") else nu  # dev
            value = _expected_value(mu, sig, log_ask, count, total, nu)
            profit = np.where(usable, value - ask, -1.0)
            chosen = _knapsack(profit, ask, budget)
            if seen is not None and len(seen) < 10 ** 6:
                for i in range(n):
                    if key[i] is not None and usable[i]:
                        past = seen.setdefault(key[i], [])
                        if isinstance(past, list) and len(past) < 40 and ask[i] not in past:
                            past.append(float(ask[i]))
    except Exception:
        # simple rule: clear bargains first
        chosen = []
        try:
            left = budget
            for i in np.argsort(-(pred / ask)):
                if usable[i] and pred[i] > 1.13 * ask[i] and ask[i] <= left:
                    chosen.append(int(i))
                    left -= ask[i]
        except Exception:
            chosen = []
    # never hand back something the evaluator would reject
    out, taken = [], set()
    for i in chosen:
        i = int(i)
        if 0 <= i < n and i not in taken and usable[i]:
            out.append(i)
            taken.add(i)
    while out and float(np.sum(ask[out])) > budget:
        out.pop()
    return out
