"""Step 5: spatial cross-validation of all models, report figures, and final models for the demo.

Run:  python -m src.train_evaluate            (your own algorithms)
      python -m src.train_evaluate --sklearn  (scikit-learn reference versions)
"""
import argparse
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd

import config
from src import evaluation as ev
from src import models, plots
from src.algorithms.scaler import StandardScaler
from src.features import FEATURE_COLUMNS, PCT_COLUMNS
from src.labels import assign_zones, fit_zone_centers


def transform_features(train_X, test_X, use_pca, use_sklearn):
    """Standardize (and optionally PCA) using statistics from the training rows only."""
    scaler = StandardScaler().fit(train_X)
    train_X, test_X = scaler.transform(train_X), scaler.transform(test_X)
    pca = None
    if use_pca:
        pca = models.make_pca(config.PCA_COMPONENTS, use_sklearn).fit(train_X)
        train_X, test_X = pca.transform(train_X), pca.transform(test_X)
    return train_X, test_X, scaler, pca


def cross_validate(df, use_sklearn):
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["anomaly"].to_numpy()
    records = []
    confusion = defaultdict(lambda: np.zeros((config.N_ZONES, config.N_ZONES), dtype=int))
    oof_real = np.zeros(len(df), dtype=int)
    oof_pred = defaultdict(lambda: np.zeros(len(df), dtype=int))

    for fold, (tr, te) in enumerate(ev.block_folds(df["block_id"], config.N_FOLDS, config.RANDOM_SEED)):
        centers = fit_zone_centers(y[tr], use_sklearn=use_sklearn)
        z_tr, z_te = assign_zones(y[tr], centers), assign_zones(y[te], centers)
        oof_real[te] = z_te

        def add_classifier(name, features, predicted):
            cm = ev.confusion_matrix(z_te, predicted, config.N_ZONES)
            confusion[(name, features)] += cm
            oof_pred[(name, features)][te] = predicted
            records.append(dict(fold=fold, model=name, features=features,
                                accuracy=ev.accuracy(cm), macro_f1=ev.macro_f1(cm)))

        def add_regressor(name, features, predicted):
            records.append(dict(fold=fold, model=name, features=features,
                                rmse=ev.rmse(y[te], predicted), r2=ev.r2(y[te], predicted)))

        add_regressor("baseline_zero", "-", np.zeros(len(te)))
        add_regressor("baseline_dominant_class", "pct",
                      ev.dominant_class_baseline(df.iloc[tr], df.iloc[te], PCT_COLUMNS))

        for use_pca in (False, True):
            features = "pca" if use_pca else "raw"
            X_tr, X_te, _, _ = transform_features(X[tr], X[te], use_pca, use_sklearn)
            for k in config.K_VALUES:
                clf = models.make_knn_classifier(k, use_sklearn).fit(X_tr, z_tr)
                add_classifier(f"knn_clf_k{k}", features, clf.predict(X_te))
                reg = models.make_knn_regressor(k, use_sklearn).fit(X_tr, y[tr])
                add_regressor(f"knn_reg_k{k}", features, reg.predict(X_te))
            nb = models.make_naive_bayes(use_sklearn).fit(X_tr, z_tr)
            add_classifier("naive_bayes", features, nb.predict(X_te))

    results = (
        pd.DataFrame(records).drop(columns="fold")
        .groupby(["model", "features"]).mean().reset_index()
    )
    return results, confusion, oof_real, oof_pred


def best_k(results, prefix, metric, features, higher_is_better):
    subset = results[results["model"].str.startswith(prefix) & (results["features"] == features)]
    idx = subset[metric].idxmax() if higher_is_better else subset[metric].idxmin()
    return int(subset.loc[idx, "model"].split("_k")[1])


def fit_final_models(df, k_clf, k_reg, use_sklearn):
    """Fit everything on all patches and save it for the what-if demo."""
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["anomaly"].to_numpy()
    centers = fit_zone_centers(y, use_sklearn=use_sklearn)
    zones = assign_zones(y, centers)
    X_t, _, scaler, pca = transform_features(X, X[:1], config.FINAL_USE_PCA, use_sklearn)

    bundle = dict(
        scaler=scaler,
        pca=pca,
        centers=centers,
        knn_clf=models.make_knn_classifier(k_clf, use_sklearn).fit(X_t, zones),
        knn_reg=models.make_knn_regressor(k_reg, use_sklearn).fit(X_t, y),
        naive_bayes=models.make_naive_bayes(use_sklearn).fit(X_t, zones),
        k_clf=k_clf,
        k_reg=k_reg,
    )
    with open(config.MODELS_FILE, "wb") as f:
        pickle.dump(bundle, f)
    return zones


def explain_pca(df, zones, use_sklearn):
    X = StandardScaler().fit_transform(df[FEATURE_COLUMNS].to_numpy(dtype=float))
    pca = models.make_pca(config.PCA_COMPONENTS, use_sklearn).fit(X)
    ratios = np.asarray(pca.explained_variance_ratio_)
    print(f"\nPCA explained variance: {np.round(ratios, 3)} (total {ratios.sum():.1%})")
    for i in range(2):
        weights = np.asarray(pca.components_)[i]
        top = np.argsort(-np.abs(weights))[:4]
        print(f"  PC{i + 1}: " + ", ".join(f"{weights[j]:+.2f} {FEATURE_COLUMNS[j]}" for j in top))
    plots.plot_pca_scatter(pca.transform(X), zones, ratios, config.FIGURES_DIR / "04_pca_scatter.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sklearn", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(config.FEATURES_FILE)
    print(f"{len(df)} patches, {df['block_id'].nunique()} spatial blocks, {config.N_FOLDS}-fold spatial CV")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results, confusion, oof_real, oof_pred = cross_validate(df, args.sklearn)
    results.to_csv(config.RESULTS_FILE, index=False)

    with pd.option_context("display.width", 120, "display.precision", 3):
        print("\nClassification (zones):")
        print(results.dropna(subset=["macro_f1"])[["model", "features", "accuracy", "macro_f1"]]
              .sort_values("macro_f1", ascending=False).to_string(index=False))
        print("\nRegression (anomaly in degrees C):")
        print(results.dropna(subset=["rmse"])[["model", "features", "rmse", "r2"]]
              .sort_values("rmse").to_string(index=False))

    features = "pca" if config.FINAL_USE_PCA else "raw"
    k_clf = best_k(results, "knn_clf", "macro_f1", features, higher_is_better=True)
    k_reg = best_k(results, "knn_reg", "rmse", features, higher_is_better=False)
    print(f"\nBest k ({features} features): classifier k={k_clf}, regressor k={k_reg}")

    for name in (f"knn_clf_k{k_clf}", "naive_bayes"):
        plots.plot_confusion(confusion[(name, features)], f"{name} ({features})",
                             config.FIGURES_DIR / f"02_confusion_{name}_{features}.png")
    plots.plot_prediction_map(df, oof_real, oof_pred[(f"knn_clf_k{k_clf}", features)],
                              config.FIGURES_DIR / "03_prediction_map.png")

    zones = fit_final_models(df, k_clf, k_reg, args.sklearn)
    explain_pca(df, zones, args.sklearn)
    print(f"\nSaved {config.RESULTS_FILE}, {config.MODELS_FILE} and figures in {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
