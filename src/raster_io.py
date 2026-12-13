"""Small helpers for reading and writing single-band GeoTIFFs."""
from pathlib import Path


def read_raster(path):
    import rasterio

    with rasterio.open(path) as src:
        array = src.read(1)
        profile = src.profile.copy()
    return array, profile


def write_raster(path, array, profile, nodata):
    import rasterio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype=str(array.dtype), nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(array, 1)
