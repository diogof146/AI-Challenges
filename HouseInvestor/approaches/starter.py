def train_model(X_train: pd.DataFrame, y_train: pd.Series):
    """Train and return a scikit-learn regression model (or Pipeline).

    X_train: the 8 FEATURES columns. y_train: house value in USD.
    The evaluator calls this function itself, with the full public data.
    """
    # TODO: choose, preprocess and tune a supervised regression model.
    from sklearn.linear_model import LinearRegression

    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def predict_values(model, X: pd.DataFrame) -> np.ndarray:
    """Return one predicted value in USD for each row of X."""
    return model.predict(X)


def choose_houses(predicted_values: np.ndarray, asking_prices: np.ndarray,
                  budget: float) -> list[int]:
    """Choose which listings to buy. Return a list of row positions (0..n-1).

    You pay the asking price; you gain the true value. The total asking price of
    the chosen houses must not exceed the budget, or the run is invalid.
    """
    # TODO: replace this naive rule (listing order, no ranking).
    chosen, spent = [], 0.0
    for i in range(len(asking_prices)):
        if predicted_values[i] > asking_prices[i] and spent + asking_prices[i] <= budget:
            chosen.append(i)
            spent += asking_prices[i]
    return chosen
