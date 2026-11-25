def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """The five behaviour columns, logarithm on the skewed ones, standardised."""
    from sklearn.preprocessing import StandardScaler

    x = df[["annual_spend", "visits_per_month", "avg_basket", "days_since_last_visit", "online_share"]].astype(float).copy()
    for c in ("annual_spend", "avg_basket", "days_since_last_visit"):
        x[c] = np.log(x[c])
    return StandardScaler().fit_transform(x)


def cluster_customers(X: np.ndarray) -> np.ndarray:
    """KMeans, with the number of segments of the best silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    fits = [KMeans(k, n_init=10, random_state=0).fit_predict(X) for k in range(2, 9)]
    return max(fits, key=lambda labels: silhouette_score(X, labels))
