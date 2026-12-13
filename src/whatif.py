"""Step 6: what-if demo. Change the land use of one patch and compare predictions before and after.

Run:  python -m src.whatif --row 30 --col 35 --to urban_green
      (row / col are patch indices, the same as in patch_features.csv)
"""
import argparse
import pickle

import pandas as pd

import config
from src.features import FEATURE_COLUMNS, distance_maps, patch_features

GROUP_BY_NAME = {name: group_id for group_id, name in config.LANDUSE_GROUPS.items()}


def predict_patches(landuse, positions, bundle):
    """Recompute features (including distance maps, which the edit can change) and predict."""
    dist_green, dist_water = distance_maps(landuse)
    p = config.PATCH_PX
    rows, kept = [], []
    for r, c in positions:
        features = patch_features(landuse, dist_green, dist_water, r * p, c * p)
        if features is not None:
            rows.append(features)
            kept.append((r, c))

    X = bundle["scaler"].transform(pd.DataFrame(rows)[FEATURE_COLUMNS].to_numpy(dtype=float))
    if bundle["pca"] is not None:
        X = bundle["pca"].transform(X)
    return kept, bundle["knn_reg"].predict(X), bundle["knn_clf"].predict(X)


def main():
    from src.raster_io import read_raster

    parser = argparse.ArgumentParser()
    parser.add_argument("--row", type=int, required=True)
    parser.add_argument("--col", type=int, required=True)
    parser.add_argument("--to", choices=list(GROUP_BY_NAME), required=True)
    args = parser.parse_args()

    landuse, _ = read_raster(config.LANDUSE_FILE)
    with open(config.MODELS_FILE, "rb") as f:
        bundle = pickle.load(f)

    positions = [(args.row + dr, args.col + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
    kept, anomaly_before, zone_before = predict_patches(landuse, positions, bundle)
    if (args.row, args.col) not in kept:
        raise SystemExit("That patch has too little land-use data. Pick another one from patch_features.csv.")

    edited = landuse.copy()
    p = config.PATCH_PX
    patch = edited[args.row * p:(args.row + 1) * p, args.col * p:(args.col + 1) * p]
    patch[patch > 0] = GROUP_BY_NAME[args.to]
    _, anomaly_after, zone_after = predict_patches(edited, kept, bundle)

    names = config.ZONE_NAMES
    print(f"Patch ({args.row}, {args.col}) changed to '{args.to}'. Edited patch marked with *.\n")
    print(f"{'patch':<12}{'before':>9}{'after':>9}{'delta T':>9}   zone (k-NN vote)")
    for i, (r, c) in enumerate(kept):
        marker = "*" if (r, c) == (args.row, args.col) else " "
        delta = anomaly_after[i] - anomaly_before[i]
        print(f"{marker}({r:>3},{c:>3})  {anomaly_before[i]:+8.2f} {anomaly_after[i]:+8.2f} {delta:+8.2f}   "
              f"{names[zone_before[i]]} -> {names[zone_after[i]]}")


if __name__ == "__main__":
    main()
