"""Step 3: temperature anomaly map and k-means thermal zones.

Run:  python -m src.labels            (uses your own k-means)
      python -m src.labels --sklearn  (uses scikit-learn's k-means)
"""
import argparse

import numpy as np

import config
from src import models


def compute_anomaly(lst, landuse):
    """Temperature minus the city median, only where both temperature and land use are known."""
    valid = np.isfinite(lst) & (landuse > 0)
    anomaly = np.full(lst.shape, np.nan, dtype=np.float32)
    anomaly[valid] = lst[valid] - np.median(lst[valid])
    return anomaly


def fit_zone_centers(train_anomalies, n_zones=config.N_ZONES, use_sklearn=False):
    """Run 1D k-means on anomaly values; return the cluster centres sorted coolest -> hottest."""
    kmeans = models.make_kmeans(n_zones, use_sklearn)
    kmeans.fit(np.asarray(train_anomalies, dtype=float).reshape(-1, 1))
    return np.sort(np.asarray(kmeans.cluster_centers_).ravel())


def assign_zones(anomalies, centers):
    """Zone index (0 = coolest) of the nearest centre for each anomaly value."""
    values = np.asarray(anomalies, dtype=float).reshape(-1, 1)
    return np.argmin(np.abs(values - np.asarray(centers).reshape(1, -1)), axis=1)


def main():
    from src import plots
    from src.raster_io import read_raster, write_raster

    parser = argparse.ArgumentParser()
    parser.add_argument("--sklearn", action="store_true")
    args = parser.parse_args()

    lst, profile = read_raster(config.LST_FILE)
    landuse, _ = read_raster(config.LANDUSE_FILE)

    anomaly = compute_anomaly(lst, landuse)
    write_raster(config.ANOMALY_FILE, anomaly, profile, nodata=np.nan)

    # Whole-city zones are only for the overview figure; the experiments refit k-means per training fold.
    valid_values = anomaly[np.isfinite(anomaly)]
    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = rng.choice(valid_values, size=min(50_000, valid_values.size), replace=False)
    centers = fit_zone_centers(sample, use_sklearn=args.sklearn)
    print("Zone centres (degrees C vs. city median):")
    for name, center in zip(config.ZONE_NAMES, centers):
        print(f"  {name:<8} {center:+.2f}")

    zone_map = np.full(anomaly.shape, -1, dtype=np.int8)
    zone_map[np.isfinite(anomaly)] = assign_zones(valid_values, centers)

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plots.plot_maps(landuse, anomaly, zone_map, config.FIGURES_DIR / "01_maps.png")
    print(f"Saved {config.ANOMALY_FILE} and {config.FIGURES_DIR / '01_maps.png'}")


if __name__ == "__main__":
    main()
