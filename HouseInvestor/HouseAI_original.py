"""Week 9 - HouseAI: predict house values, then invest under a budget.

Run from this folder (keep the `data` folder next to this file):

    python HouseAI.py
    python HouseAI.py --seed 7 --verbose

Requires Python 3.10+, numpy, pandas and scikit-learn.
Edit only the STUDENT SECTION. See README_ALUNOS.md for the full rules.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ======================================================================
# STUDENT SECTION - change only the code between these two banners
# ======================================================================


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


# ======================================================================
# SUPPLIED HELPERS - do not change (the evaluator uses its own copy)
# ======================================================================

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "value_usd"
BUDGETS = [1_000_000, 3_000_000, 10_000_000]
LISTINGS_PER_MARKET = 400
MARKUP_MEAN, MARKUP_SD = 0.03, 0.10   # asking = value * exp(Normal(mean, sd))

DATA_FILE = Path(__file__).resolve().parent / "data" / "houses_train.csv"


def load_training_data(path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    return df[FEATURES], df[TARGET].astype(float)


def make_market(true_values: np.ndarray, rng: np.random.Generator,
                n_listings: int = LISTINGS_PER_MARKET) -> tuple[np.ndarray, np.ndarray]:
    """Sample listings and their asking prices. Returns (row positions, asking prices)."""
    rows = rng.choice(len(true_values), size=n_listings, replace=False)
    markup = np.exp(rng.normal(MARKUP_MEAN, MARKUP_SD, size=n_listings))
    asking = np.round(np.asarray(true_values, dtype=float)[rows] * markup, -2)
    return rows, asking


def check_portfolio(chosen, asking_prices: np.ndarray, budget: float) -> list[int]:
    """Validate a returned portfolio. Raises ValueError when it is invalid."""
    if isinstance(chosen, np.ndarray):
        chosen = chosen.tolist()
    if not isinstance(chosen, (list, tuple)):
        raise ValueError("choose_houses must return a list of row positions")
    n = len(asking_prices)
    clean = []
    for i in chosen:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
            raise ValueError(f"position {i!r} is not an integer")
        if not 0 <= int(i) < n:
            raise ValueError(f"position {i} is outside 0..{n - 1}")
        clean.append(int(i))
    if len(set(clean)) != len(clean):
        raise ValueError("the same listing was chosen twice")
    cost = float(np.sum(asking_prices[clean])) if clean else 0.0
    if cost > budget + 1e-6:
        raise ValueError(f"cost {cost:,.0f} exceeds budget {budget:,.0f}")
    return clean


def portfolio_result(chosen: list[int], asking_prices: np.ndarray,
                     true_values: np.ndarray, budget: float) -> dict:
    cost = float(np.sum(asking_prices[chosen])) if chosen else 0.0
    value = float(np.sum(true_values[chosen])) if chosen else 0.0
    profit = value - cost
    return {"houses": len(chosen), "cost": cost, "profit": profit,
            "roi": 100.0 * profit / budget}


def local_evaluation(seed: int = 42, n_markets: int = 20, verbose: bool = False) -> None:
    """Hold out 20% of the public data and simulate markets on it."""
    from sklearn.model_selection import train_test_split

    X, y = load_training_data()
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=seed)

    t0 = time.perf_counter()
    model = train_model(X_tr.copy(), y_tr.copy())
    t_train = time.perf_counter() - t0
    pred = np.asarray(predict_values(model, X_val.copy()), dtype=float)
    true = y_val.to_numpy(dtype=float)
    mae = float(np.mean(np.abs(pred - true)))
    print(f"Training time: {t_train:.1f} s   validation MAE: {mae:,.0f} USD")

    rng = np.random.default_rng(seed)
    results = {b: [] for b in BUDGETS}
    if verbose:
        print(f"\n{'market':>6} {'budget':>12} {'houses':>6} {'cost':>12} {'profit':>11} {'ROI %':>7}")
    for m in range(n_markets):
        rows, asking = make_market(true, rng)
        for budget in BUDGETS:
            try:
                chosen = check_portfolio(
                    choose_houses(pred[rows].copy(), asking.copy(), budget), asking, budget)
            except Exception as exc:  # the evaluator also invalidates errors
                print(f"market {m}, budget {budget:,}: INVALID ({exc})")
                results[budget].append(None)
                continue
            r = portfolio_result(chosen, asking, true[rows], budget)
            results[budget].append(r)
            if verbose:
                print(f"{m:>6} {budget:>12,} {r['houses']:>6} {r['cost']:>12,.0f} "
                      f"{r['profit']:>11,.0f} {r['roi']:>7.2f}")

    print(f"\n{n_markets} markets x {len(BUDGETS)} budgets (use --verbose for every run)")
    print(f"{'budget':>12} {'valid':>6} {'avg houses':>10} {'avg spent':>12} {'mean ROI %':>10}")
    all_rois, total = [], 0
    for budget, rs in results.items():
        ok = [r for r in rs if r is not None]
        total += len(rs)
        all_rois += [r["roi"] for r in ok]
        if ok:
            print(f"{budget:>12,} {len(ok):>3}/{len(rs):<2} {np.mean([r['houses'] for r in ok]):>10.1f} "
                  f"{np.mean([r['cost'] for r in ok]):>12,.0f} {np.mean([r['roi'] for r in ok]):>10.2f}")
        else:
            print(f"{budget:>12,} {0:>3}/{len(rs):<2}")
    print(f"\nValid runs: {len(all_rois)}/{total}")
    if all_rois:
        print(f"Mean ROI: {np.mean(all_rois):.2f} %  (this is the ranking metric)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HouseAI local evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--markets", type=int, default=20)
    parser.add_argument("--verbose", action="store_true", help="print every run")
    args = parser.parse_args()
    local_evaluation(args.seed, args.markets, args.verbose)
