"""k-Nearest Neighbours (classification and regression), written from scratch with NumPy.

The classifier predicts the thermal zone, the regressor the temperature anomaly in degrees C.
"""
import numpy as np


class _KNNBase:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        return self

    def _neighbor_indices(self, X):
        """Return an (n_samples, n_neighbors) array with the indices of the closest training rows.

        TODO:
        1. Euclidean distances from every row of X to every row of self.X_train_.
           Avoid a Python double loop: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
           gives the full (n_test, n_train) matrix with one matrix product.
        2. For each test row, the indices of the n_neighbors smallest distances
           (np.argsort, or np.argpartition which is faster).
        """
        raise NotImplementedError("Implement _KNNBase._neighbor_indices")


class KNNClassifier(_KNNBase):
    def predict(self, X):
        """TODO: majority vote of the neighbours' labels (zones are integers 0..N_ZONES-1,
        so np.bincount on each row of neighbour labels works; np.argmax breaks ties)."""
        raise NotImplementedError("Implement KNNClassifier.predict")


class KNNRegressor(_KNNBase):
    def predict(self, X):
        """TODO: mean of the neighbours' target values."""
        raise NotImplementedError("Implement KNNRegressor.predict")
