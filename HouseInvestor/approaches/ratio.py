# Baselines: one ordinary regressor and a simple ranking rule.
#   model: linear, tree, forest, hgb          rank: ratio (pred / asking), diff (pred - asking)


def train_model(X_train: pd.DataFrame, y_train: pd.Series):
    """Train and return a scikit-learn regression model (or Pipeline)."""
    cfg = {"model": "hgb"}
    cfg.update(globals().get("_HOUSE_CFG", {}))  # dev
    if cfg["model"] == "linear":
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
    elif cfg["model"] == "tree":
        from sklearn.tree import DecisionTreeRegressor
        model = DecisionTreeRegressor(min_samples_leaf=15, random_state=0)
    elif cfg["model"] == "forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0)
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(random_state=0)
    model.fit(X_train, y_train)
    return model


def predict_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return one predicted value in USD for each row of X."""
    return model.predict(X)


def choose_houses(predicted_values: np.ndarray, asking_prices: np.ndarray,
                  budget: float) -> list[int]:
    """Buy the best-looking listings first, while they fit."""
    cfg = {"rank": "ratio"}
    cfg.update(globals().get("_HOUSE_CFG", {}))  # dev
    if cfg["rank"] == "diff":
        score = predicted_values - asking_prices
        good = score > 0
    else:
        score = predicted_values / asking_prices
        good = score > 1
    chosen, left = [], budget
    for i in np.argsort(-score):
        if good[i] and asking_prices[i] <= left:
            chosen.append(int(i))
            left -= asking_prices[i]
    return chosen
