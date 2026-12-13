"""Gaussian Naive Bayes classifier, written from scratch with NumPy.

Attribute names match scikit-learn's GaussianNB so both versions are interchangeable.
"""
import numpy as np


class GaussianNaiveBayes:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        """Learn one Gaussian per (class, feature).

        Must set:
            self.classes_      (n_classes,)
            self.class_prior_  (n_classes,)              fraction of training rows in each class
            self.theta_        (n_classes, n_features)   per-class feature means
            self.var_          (n_classes, n_features)   per-class feature variances

        TODO:
        1. classes_ = np.unique(y).
        2. For each class: prior, mean and variance of every feature over that class's rows.
        3. Add var_smoothing * (largest feature variance of X) to var_ so no variance is zero.
        Return self.
        """
        raise NotImplementedError("Implement GaussianNaiveBayes.fit")

    def _joint_log_likelihood(self, X):
        """Return an (n_samples, n_classes) array of log P(class) + log P(x | class).

        TODO: for every class c,
            log prior_c + sum over features j of
                -0.5 * log(2 * pi * var_cj) - (x_j - mean_cj)^2 / (2 * var_cj)
        Work in logs: multiplying many small probabilities underflows to 0.
        """
        raise NotImplementedError("Implement GaussianNaiveBayes._joint_log_likelihood")

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]
