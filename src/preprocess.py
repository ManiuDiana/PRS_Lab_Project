"""Step 2: rasterize Urban Atlas onto the Landsat grid and clean the temperature map.

Run:  python -m src.preprocess
"""
import numpy as np

import config
from src.raster_io import read_raster, write_raster


def rasterize_urban_atlas(profile):
    """Burn grouped Urban Atlas classes (1..8, 0 = no data) onto the raster grid given by `profile`."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import array_bounds
    from shapely.geometry import box

    height, width = profile["height"], profile["width"]
    raster_crs = profile["crs"].to_wkt()
    area = gpd.GeoSeries([box(*array_bounds(height, width, profile["transform"]))], crs=raster_crs)

    read_kwargs = {"bbox": area}
    if config.URBAN_ATLAS_LAYER is not None:
        read_kwargs["layer"] = config.URBAN_ATLAS_LAYER
    ua = gpd.read_file(config.URBAN_ATLAS_FILE, **read_kwargs).to_crs(raster_crs)
    print(f"Urban Atlas polygons in the area: {len(ua)}")

    codes = ua[config.URBAN_ATLAS_CODE_FIELD].astype(int)
    groups = codes.map(config.UA_CODE_TO_GROUP).fillna(0).astype(np.uint8)
    unknown = sorted(set(codes[groups == 0]))
    if unknown:
        print(f"Warning: codes without a group (left as no data): {unknown}")

    shapes = ((geom, int(group)) for geom, group in zip(ua.geometry, groups) if group > 0)
    return rasterize(
        shapes,
        out_shape=(height, width),
        transform=profile["transform"],
        fill=0,
        dtype="uint8",
    )


def main():
    lst_raw, profile = read_raster(config.LST_RAW_FILE)
    lst = lst_raw.astype(np.float32)
    lst[~np.isfinite(lst) | (lst <= -100)] = np.nan
    print(f"Temperature grid: {lst.shape}, valid pixels: {np.isfinite(lst).mean():.1%}")

    landuse = rasterize_urban_atlas(profile)

    write_raster(config.LST_FILE, lst, profile, nodata=np.nan)
    write_raster(config.LANDUSE_FILE, landuse, profile, nodata=0)

    print("Land-use composition:")
    valid = landuse > 0
    for group_id, name in config.LANDUSE_GROUPS.items():
        print(f"  {name:<14} {np.mean(landuse[valid] == group_id):6.1%}")
    print(f"Saved {config.LST_FILE} and {config.LANDUSE_FILE}")


if __name__ == "__main__":
    main()
