"""Check your own algorithms against scikit-learn.  Run:  python -m pytest -v"""
import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans
from sklearn.decomposition import PCA as SkPCA
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from src.algorithms.kmeans import KMeans
from src.algorithms.knn import KNNClassifier, KNNRegressor
from src.algorithms.naive_bayes import GaussianNaiveBayes
from src.algorithms.pca import PCA
from src.algorithms.scaler import StandardScaler


@pytest.fixture
def anomalies():
    rng = np.random.default_rng(0)
    return np.concatenate([rng.normal(c, 0.7, 200) for c in (-4.0, 0.0, 5.0)]).reshape(-1, 1)


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(1)
    means = np.array([[0, 0, 0, 0], [2, 1, 0, -1], [-1, 2, 2, 0]], dtype=float)
    y = rng.integers(0, 3, 600)
    X = means[y] + rng.normal(0, 1.0, (600, 4))
    return X[:450], X[450:], y[:450], y[450:]


@pytest.fixture
def correlated_features():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(500, 3))
    mixing = rng.normal(size=(3, 6))
    return base @ mixing + 0.1 * rng.normal(size=(500, 6))


def _inertia(X, centers):
    distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return distances.min(axis=1).sum()


def test_scaler_matches_sklearn(correlated_features):
    ours = StandardScaler().fit_transform(correlated_features)
    ref = SkStandardScaler().fit_transform(correlated_features)
    assert np.allclose(ours, ref)


def test_kmeans_matches_sklearn(anomalies):
    runs = [KMeans(3, random_state=seed).fit(anomalies) for seed in range(5)]
    best = min(runs, key=lambda km: _inertia(anomalies, km.cluster_centers_))
    ref = SkKMeans(3, n_init=10, random_state=0).fit(anomalies)
    assert np.allclose(np.sort(best.cluster_centers_.ravel()), np.sort(ref.cluster_centers_.ravel()), atol=0.05)
    assert np.array_equal(best.predict(anomalies), best.labels_)


def test_pca_matches_sklearn(correlated_features):
    ours = PCA(3).fit(correlated_features)
    ref = SkPCA(3).fit(correlated_features)
    assert np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-6)
    # Eigenvectors are only defined up to sign, so compare absolute dot products.
    dots = np.abs(np.sum(ours.components_ * ref.components_, axis=1))
    assert np.allclose(dots, 1.0, atol=1e-6)
    assert np.allclose(np.abs(ours.transform(correlated_features)), np.abs(ref.transform(correlated_features)),
                       atol=1e-6)


@pytest.mark.parametrize("k", [1, 5, 11])
def test_knn_classifier_matches_sklearn(classification_data, k):
    X_tr, X_te, y_tr, _ = classification_data
    ours = KNNClassifier(k).fit(X_tr, y_tr).predict(X_te)
    ref = KNeighborsClassifier(k).fit(X_tr, y_tr).predict(X_te)
    assert np.mean(ours == ref) >= 0.99


@pytest.mark.parametrize("k", [1, 5, 11])
def test_knn_regressor_matches_sklearn(classification_data, k):
    X_tr, X_te, _, _ = classification_data
    target = X_tr[:, 0] * 2 - X_tr[:, 1]
    ours = KNNRegressor(k).fit(X_tr, target).predict(X_te)
    ref = KNeighborsRegressor(k).fit(X_tr, target).predict(X_te)
    assert np.allclose(ours, ref)


def test_naive_bayes_matches_sklearn(classification_data):
    X_tr, X_te, y_tr, _ = classification_data
    ours = GaussianNaiveBayes().fit(X_tr, y_tr)
    ref = GaussianNB().fit(X_tr, y_tr)
    assert np.allclose(ours.class_prior_, ref.class_prior_)
    assert np.allclose(ours.theta_, ref.theta_)
    assert np.allclose(ours.var_, ref.var_)
    assert np.mean(ours.predict(X_te) == ref.predict(X_te)) >= 0.99
