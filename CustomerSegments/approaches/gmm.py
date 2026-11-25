def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """The five behaviour columns, logarithm on the skewed ones, standardised."""
    from sklearn.preprocessing import StandardScaler

    x = df[["annual_spend", "visits_per_month", "avg_basket", "days_since_last_visit", "online_share"]].astype(float).copy()
    for c in ("annual_spend", "avg_basket", "days_since_last_visit"):
        x[c] = np.log(x[c])
    return StandardScaler().fit_transform(x)


def cluster_customers(X: np.ndarray) -> np.ndarray:
    """Gaussian mixture with diagonal covariances, with the number of segments of the best BIC."""
    from sklearn.mixture import GaussianMixture

    fits = [GaussianMixture(k, covariance_type="diag", n_init=10, reg_covar=1e-3, random_state=0).fit(X) for k in range(1, 11)]
    return min(fits, key=lambda g: g.bic(X)).predict(X)
