"""Step 1: download a cloud-masked median summer surface temperature map from Earth Engine.

Run:  python -m src.download_landsat
"""
import ee
import requests

import config

LANDSAT_COLLECTIONS = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]

# QA_PIXEL bits: 1 = dilated cloud, 3 = cloud, 4 = cloud shadow
CLOUD_BITS = (1, 3, 4)


def to_celsius_masked(image):
    qa = image.select("QA_PIXEL")
    clear = ee.Image.constant(1)
    for bit in CLOUD_BITS:
        clear = clear.And(qa.bitwiseAnd(1 << bit).eq(0))
    lst_c = image.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
    return lst_c.updateMask(clear).rename("lst_c")


def main():
    ee.Initialize(project=config.GEE_PROJECT)

    region = ee.Geometry.Point(list(config.CITY_CENTER_LONLAT)).buffer(config.HALF_SIZE_M).bounds()

    collection = ee.ImageCollection(LANDSAT_COLLECTIONS[0])
    for name in LANDSAT_COLLECTIONS[1:]:
        collection = collection.merge(ee.ImageCollection(name))
    collection = (
        collection.filterBounds(region)
        .filterDate(config.DATE_START, config.DATE_END)
        .filter(ee.Filter.calendarRange(config.SUMMER_MONTHS[0], config.SUMMER_MONTHS[1], "month"))
        .filter(ee.Filter.lt("CLOUD_COVER", config.MAX_CLOUD_COVER))
    )

    n_scenes = collection.size().getInfo()
    print(f"Scenes found: {n_scenes}")
    if n_scenes == 0:
        raise SystemExit("No scenes found. Relax MAX_CLOUD_COVER or widen the date range in config.py.")
    for date in collection.aggregate_array("DATE_ACQUIRED").getInfo():
        print(f"  {date}")

    median = collection.map(to_celsius_masked).median().unmask(config.LST_NODATA).toFloat()
    url = median.getDownloadURL(
        {
            "region": region,
            "scale": config.PIXEL_SIZE_M,
            "crs": config.TARGET_CRS,
            "format": "GEO_TIFF",
        }
    )

    print("Downloading...")
    response = requests.get(url, timeout=600)
    response.raise_for_status()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.LST_RAW_FILE.write_bytes(response.content)
    print(f"Saved {config.LST_RAW_FILE}")


if __name__ == "__main__":
    main()
