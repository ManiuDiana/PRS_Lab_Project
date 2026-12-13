"""Spatial cross-validation, metrics and baselines."""
import numpy as np


def block_folds(block_ids, n_folds, seed):
    """Yield (train_idx, test_idx) so that every spatial block lands entirely in train or in test."""
    block_ids = np.asarray(block_ids)
    unique_blocks = np.unique(block_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_blocks)
    for test_blocks in np.array_split(unique_blocks, n_folds):
        test_mask = np.isin(block_ids, test_blocks)
        yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def confusion_matrix(y_true, y_pred, n_classes):
    """Rows = real class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)), 1)
    return cm


def accuracy(cm):
    return float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    predicted = cm.sum(axis=0)
    actual = cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true)
    ss_res = np.sum((y_true - np.asarray(y_pred)) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def dominant_class_baseline(train_df, test_df, pct_columns, target="anomaly"):
    """Predict, for each test patch, the mean training anomaly of patches with the same dominant land use."""
    train_dominant = train_df[pct_columns].to_numpy().argmax(axis=1)
    test_dominant = test_df[pct_columns].to_numpy().argmax(axis=1)
    train_target = train_df[target].to_numpy()
    fallback = train_target.mean()
    class_means = {
        c: train_target[train_dominant == c].mean() for c in np.unique(train_dominant)
    }
    return np.array([class_means.get(c, fallback) for c in test_dominant])
