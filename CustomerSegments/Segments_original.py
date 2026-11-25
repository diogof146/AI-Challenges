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
    """Turn the customer table into the matrix your clustering will use.

    df: one row per customer, all the columns described in the statement.
    Return a 2D float array with one row per customer, in the same order.
    Choose columns, transform them and scale them here.
    """
    # TODO: this starter uses every numeric column, unchanged except for scaling.
    from sklearn.preprocessing import StandardScaler

    numeric = df.select_dtypes("number")
    return StandardScaler().fit_transform(numeric)


def cluster_customers(X: np.ndarray) -> np.ndarray:
    """Group the customers. Return one integer label per row of X.

    The number of segments is NOT given and may differ between datasets.
    """
    # TODO: this starter always asks for 4 clusters.
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)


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
