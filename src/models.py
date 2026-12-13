"""Factory functions that return either your own implementation or the scikit-learn reference.

Pass use_sklearn=True to run the whole pipeline before your own algorithms are finished,
and later to compare your results with the library ones.
"""
import config


def make_kmeans(n_clusters, use_sklearn=False):
    if use_sklearn:
        from sklearn.cluster import KMeans

        return KMeans(n_clusters=n_clusters, n_init=10, random_state=config.RANDOM_SEED)
    from src.algorithms.kmeans import KMeans

    return KMeans(n_clusters=n_clusters, random_state=config.RANDOM_SEED)


def make_pca(n_components, use_sklearn=False):
    if use_sklearn:
        from sklearn.decomposition import PCA

        return PCA(n_components=n_components)
    from src.algorithms.pca import PCA

    return PCA(n_components=n_components)


def make_knn_classifier(k, use_sklearn=False):
    if use_sklearn:
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=k)
    from src.algorithms.knn import KNNClassifier

    return KNNClassifier(n_neighbors=k)


def make_knn_regressor(k, use_sklearn=False):
    if use_sklearn:
        from sklearn.neighbors import KNeighborsRegressor

        return KNeighborsRegressor(n_neighbors=k)
    from src.algorithms.knn import KNNRegressor

    return KNNRegressor(n_neighbors=k)


def make_naive_bayes(use_sklearn=False):
    if use_sklearn:
        from sklearn.naive_bayes import GaussianNB

        return GaussianNB()
    from src.algorithms.naive_bayes import GaussianNaiveBayes

    return GaussianNaiveBayes()
