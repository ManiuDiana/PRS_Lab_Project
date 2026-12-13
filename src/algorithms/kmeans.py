"""k-means clustering, written from scratch with NumPy.

Used to turn temperature anomalies into thermal zones (cool / neutral / hot).
Attribute names match scikit-learn so both versions are interchangeable.
"""
import numpy as np


class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4, random_state=0):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X):
        """Cluster the rows of X (n_samples, n_features).

        Must set:
            self.cluster_centers_  (n_clusters, n_features)
            self.labels_           (n_samples,)

        TODO:
        1. Pick n_clusters distinct random rows of X as the starting centres
           (rng = np.random.default_rng(self.random_state)).
        2. Assignment step: give every row the index of its nearest centre.
        3. Update step: move each centre to the mean of the rows assigned to it
           (if a cluster is empty, keep its old centre).
        4. Repeat 2-3 until the centres move less than self.tol or max_iter is reached.
        Optional: run several random starts and keep the one with the smallest
        sum of squared distances (scikit-learn does this with n_init=10).
        """
        raise NotImplementedError("Implement KMeans.fit")

    def predict(self, X):
        """TODO: return the index of the nearest centre for each row of X."""
        raise NotImplementedError("Implement KMeans.predict")
