"""Checks for the feature extraction and the evaluation loop on a tiny synthetic city."""
import numpy as np
import pandas as pd

import config
from src.features import FEATURE_COLUMNS, PCT_COLUMNS, build_feature_table, distance_maps
from src.train_evaluate import cross_validate


def make_city():
    landuse = np.full((60, 60), 1, dtype=np.uint8)  # dense urban
    landuse[:, 40:] = 5                               # park on the right
    landuse[50:, :] = 8                               # river at the bottom
    anomaly = np.where(landuse == 1, 3.0, -2.0).astype(np.float32)
    return landuse, anomaly


def test_distance_transform():
    landuse, _ = make_city()
    dist_green, dist_water = distance_maps(landuse)
    assert np.all(dist_green[landuse == 5] == 0)
    assert dist_green[0, 39] == config.PIXEL_SIZE_M
    assert np.all(dist_water[landuse == 8] == 0)


def test_feature_table():
    landuse, anomaly = make_city()
    table = build_feature_table(landuse, anomaly)
    assert len(table) == 36
    assert set(FEATURE_COLUMNS) <= set(table.columns)
    assert np.allclose(table[PCT_COLUMNS].sum(axis=1), 1.0)

    park = table[(table["row"] == 0) & (table["col"] == 4)].iloc[0]
    assert park["pct_urban_green"] == 1.0
    assert park["dist_green_m"] == 0
    assert park["n_pieces"] == 1
    assert park["anomaly"] == -2.0


def test_cross_validation_runs_with_sklearn():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(rng.random((n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df["anomaly"] = 4 * df["pct_dense_urban"] - 3 * df["pct_urban_green"] + rng.normal(0, 0.3, n)
    df["row"], df["col"] = np.divmod(np.arange(n), 20)
    df["block_id"] = (df["row"] // 5) * 4 + df["col"] // 5

    results, confusion, _, _ = cross_validate(df, use_sklearn=True)
    assert {"baseline_zero", "baseline_dominant_class", "naive_bayes"} <= set(results["model"])
    assert confusion[("naive_bayes", "pca")].sum() == n
