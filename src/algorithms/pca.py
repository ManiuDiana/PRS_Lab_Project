"""Principal Component Analysis, written from scratch with NumPy.

Compresses the ~13 correlated patch features into a few uncorrelated components.
Attribute names match scikit-learn so both versions are interchangeable.
"""
import numpy as np


class PCA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X):
        """Learn the principal directions of X (n_samples, n_features). X is already standardized.

        Must set:
            self.mean_                      (n_features,)
            self.components_                (n_components, n_features), one direction per row
            self.explained_variance_        (n_components,)
            self.explained_variance_ratio_  (n_components,)

        TODO:
        1. mean_ = column means of X; centre X by subtracting it.
        2. Covariance matrix C = Xc.T @ Xc / (n_samples - 1), shape (n_features, n_features).
        3. eigenvalues, eigenvectors = np.linalg.eigh(C)
           (eigh returns them in ASCENDING order; eigenvectors are COLUMNS).
        4. Sort by eigenvalue descending, keep the first n_components eigenvectors as rows of components_.
        5. explained_variance_ = kept eigenvalues;
           explained_variance_ratio_ = kept eigenvalues / sum of ALL eigenvalues.
        Return self.
        """
        raise NotImplementedError("Implement PCA.fit")

    def transform(self, X):
        """TODO: project X onto the components: (X - mean_) @ components_.T"""
        raise NotImplementedError("Implement PCA.transform")

    def fit_transform(self, X):
        return self.fit(X).transform(X)
