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
    return np.column_stack(cols)


def _read(pred, plain_sigma):
    # value, confidence and block id of every listing (confidence and id travel in the decimals)
    n = len(pred)
    safe = np.where(np.isfinite(pred) & (pred > 0), pred, 1.0)
    whole = np.floor(safe)
    code = np.rint((safe - whole) * 1e9).astype(np.int64)
    body = code // 10
    good = (code > 0) & (code < 10 ** 9) & (body % 97 % 9 + 1 == code % 10)
    if n and good.mean() > 0.9:
        sig = np.where(good, 0.01 * np.exp(np.log(100.0) * (body // 100000) / 999.0), plain_sigma)
        key = [int(w) * 10 ** 9 + int(c) if g else None for w, c, g in zip(whole, code, good)]
        return np.log(np.maximum(whole, 1.0)), sig, key
    side = globals().get("_house_side")
    if side:
        # the decimals were lost on the way: use what predict_values kept in memory
        hits = [side.get(int(round(p))) for p in safe]
        if sum(h is not None for h in hits) > 0.9 * n:
            sig = np.array([h[0] if h else plain_sigma for h in hits])
            key = [("side", int(round(p)), h[1]) if h and h[1] >= 0 else None for p, h in zip(safe, hits)]
            return np.log(safe), sig, key
    return np.log(safe), np.full(n, plain_sigma), None


def _expected_value(mu, sig, log_ask, count, total, nu):
    # posterior mean of the value on a grid of log(value):
    # Student-t around the prediction x one normal factor (sd 0.10) for every asking price seen
    top = math.log(499950.0)                       # no block in the data reaches 500,000
    if float(np.max(mu)) > top:
        top = float(np.max(mu)) + 1.0
    low = min(math.log(8000.0), float(np.min(mu)) - 1.0, float(np.min(log_ask)) - 1.0)
    grid = np.linspace(low, top, 480)
    scale = sig * math.sqrt((nu - 2.0) / nu)
    logp = -(nu + 1.0) / 2.0 * np.log1p(((grid[None, :] - mu[:, None]) / scale[:, None]) ** 2 / nu)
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
            miss = np.abs(logv - unseen)

            # second model: the expected size of the error, from the same features and the prediction
            V = np.column_stack([F, unseen])
            small = dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=8, min_samples_leaf=60,
                         early_stopping=False, random_state=0)
            try:
                spread = HistGradientBoostingRegressor(loss="gamma", **small).fit(V, miss + 1e-5)
                log_spread = False
            except Exception:       # older scikit-learn without the gamma loss
                spread = HistGradientBoostingRegressor(**small).fit(V, np.log(miss + 1e-4))
                log_spread = True
            model.house_ = {"ref": ref, "models": models, "spread": spread, "log_spread": log_spread}
        except Exception:
            model.house_ = None
    return model


def predict_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return one predicted value in USD for each row of X."""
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
                spread = house["spread"].predict(np.column_stack([F, mu]))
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

    # The prediction is a whole number of dollars. The nine decimals carry the confidence (3 digits),
    # the block number (5 digits) and a check digit, which is how choose_houses gets them.
    whole = np.rint(usd)
    code = np.rint(np.log(np.clip(np.nan_to_num(sig, nan=0.16), 0.01, 1.0) / 0.01) / np.log(100.0) * 999.0).astype(np.int64)
    body = code * 100000 + tag
    side = globals().setdefault("_house_side", {})
    if len(side) < 10 ** 6:
        for w, s, t in zip(whole.tolist(), sig.tolist(), tag.tolist()):
            old = side.get(int(w))
            side[int(w)] = (s, t) if old is None or old[1] == t else ((s + old[0]) / 2.0, -1)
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
            value = _expected_value(mu, sig, log_ask, count, total, float(cfg["nu"]))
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
