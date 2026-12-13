"""Step 4: cut the city into patches and compute one feature vector per patch.

Run:  python -m src.features
"""
import numpy as np
import pandas as pd
from scipy import ndimage

import config

GROUP_IDS = sorted(config.LANDUSE_GROUPS)
PCT_COLUMNS = [f"pct_{config.LANDUSE_GROUPS[g]}" for g in GROUP_IDS]
FEATURE_COLUMNS = PCT_COLUMNS + ["ring_green", "dist_green_m", "dist_water_m", "n_pieces", "edge_density"]


def distance_maps(landuse):
    """Distance in metres from every pixel to the nearest green / water pixel (distance transform)."""
    return (
        _distance_to(np.isin(landuse, config.GREEN_GROUPS)),
        _distance_to(np.isin(landuse, config.WATER_GROUPS)),
    )


def _distance_to(mask):
    if not mask.any():
        diagonal = np.hypot(*mask.shape) * config.PIXEL_SIZE_M
        return np.full(mask.shape, diagonal, dtype=np.float32)
    return (ndimage.distance_transform_edt(~mask) * config.PIXEL_SIZE_M).astype(np.float32)


def patch_features(landuse, dist_green, dist_water, r0, c0):
    """Feature dict for the patch whose top-left pixel is (r0, c0), or None if it has too little data."""
    p = config.PATCH_PX
    patch = landuse[r0:r0 + p, c0:c0 + p]
    valid = patch > 0
    if patch.shape != (p, p) or valid.mean() < config.MIN_VALID_FRACTION:
        return None

    values = patch[valid]
    features = {col: float(np.mean(values == g)) for col, g in zip(PCT_COLUMNS, GROUP_IDS)}
    features["ring_green"] = _ring_green_fraction(landuse, r0, c0)
    features["dist_green_m"] = float(dist_green[r0:r0 + p, c0:c0 + p][valid].mean())
    features["dist_water_m"] = float(dist_water[r0:r0 + p, c0:c0 + p][valid].mean())
    features["n_pieces"] = _count_pieces(patch)
    features["edge_density"] = _edge_density(patch)
    return features


def _ring_green_fraction(landuse, r0, c0):
    """Share of green in a ring around the patch: dilate the patch, subtract the patch itself."""
    p, ring = config.PATCH_PX, config.RING_PX
    r1, c1 = max(r0 - ring, 0), max(c0 - ring, 0)
    r2, c2 = min(r0 + p + ring, landuse.shape[0]), min(c0 + p + ring, landuse.shape[1])
    window = landuse[r1:r2, c1:c2]

    patch_mask = np.zeros(window.shape, dtype=bool)
    patch_mask[r0 - r1:r0 - r1 + p, c0 - c1:c0 - c1 + p] = True
    dilated = ndimage.binary_dilation(patch_mask, structure=np.ones((3, 3)), iterations=ring)
    in_ring = dilated & ~patch_mask & (window > 0)
    if not in_ring.any():
        return 0.0
    return float(np.isin(window[in_ring], config.GREEN_GROUPS).mean())


def _count_pieces(patch):
    """Number of connected land-use pieces in the patch (connected components per class)."""
    total = 0
    for group in np.unique(patch[patch > 0]):
        _, n_components = ndimage.label(patch == group)
        total += n_components
    return total


def _edge_density(patch):
    """Fraction of neighbouring pixel pairs that belong to different classes."""
    horizontal = patch[:, 1:] != patch[:, :-1]
    vertical = patch[1:, :] != patch[:-1, :]
    return float((horizontal.sum() + vertical.sum()) / (horizontal.size + vertical.size))


def build_feature_table(landuse, anomaly):
    """One row per valid patch: features, mean anomaly (the label), position and spatial block id."""
    dist_green, dist_water = distance_maps(landuse)
    p = config.PATCH_PX
    block_px = p * config.BLOCK_PATCHES
    n_block_cols = int(np.ceil(landuse.shape[1] / block_px))

    rows = []
    for r0 in range(0, landuse.shape[0] - p + 1, p):
        for c0 in range(0, landuse.shape[1] - p + 1, p):
            target = anomaly[r0:r0 + p, c0:c0 + p]
            if np.isfinite(target).mean() < config.MIN_VALID_FRACTION:
                continue
            features = patch_features(landuse, dist_green, dist_water, r0, c0)
            if features is None:
                continue
            features.update(
                row=r0 // p,
                col=c0 // p,
                block_id=(r0 // block_px) * n_block_cols + c0 // block_px,
                anomaly=float(np.nanmean(target)),
            )
            rows.append(features)
    return pd.DataFrame(rows)


def main():
    from src.raster_io import read_raster

    landuse, _ = read_raster(config.LANDUSE_FILE)
    anomaly, _ = read_raster(config.ANOMALY_FILE)

    table = build_feature_table(landuse, anomaly)
    config.FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.FEATURES_FILE, index=False)

    print(f"Patches: {len(table)}, spatial blocks: {table['block_id'].nunique()}")
    print(table[FEATURE_COLUMNS + ["anomaly"]].describe().T[["mean", "std", "min", "max"]].round(2))
    print(f"Saved {config.FEATURES_FILE}")


if __name__ == "__main__":
    main()
