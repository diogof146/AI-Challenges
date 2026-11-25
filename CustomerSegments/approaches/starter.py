def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """The teacher's starter: every numeric column, only scaled."""
    from sklearn.preprocessing import StandardScaler

    return StandardScaler().fit_transform(df.select_dtypes("number"))


def cluster_customers(X: np.ndarray) -> np.ndarray:
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
