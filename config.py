"""Project settings. Change values here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# --- Area of interest -------------------------------------------------------
CITY_NAME = "Bucharest"
CITY_CENTER_LONLAT = (26.1025, 44.4268)
HALF_SIZE_M = 10_000  # 20 x 20 km square around the center
TARGET_CRS = "EPSG:32635"  # UTM zone 35N, Landsat's native grid for Romania
PIXEL_SIZE_M = 30

# --- Landsat (Google Earth Engine) -----------------------------------------
GEE_PROJECT = "urbanplanning-506620"
DATE_START = "2018-01-01"
DATE_END = "2019-12-31"
SUMMER_MONTHS = (6, 8)  # June..August
MAX_CLOUD_COVER = 20  # percent, scene-level filter
LST_NODATA = -9999.0

# --- Urban Atlas -------------------------------------------------------------
# Point this to the file you downloaded (.gpkg or .fgb both work).
URBAN_ATLAS_FILE = RAW_DIR / "CLMS_UA_LCU_S2018_V025ha_RO001L1_BUCURESTI_03035_V01_R01_20250227.fgb"
URBAN_ATLAS_LAYER = None  # set if the GeoPackage has several layers
URBAN_ATLAS_CODE_FIELD = "code_2018"

# --- Files produced by the pipeline -----------------------------------------
LST_RAW_FILE = RAW_DIR / "lst_summer_median.tif"
LANDUSE_FILE = PROCESSED_DIR / "landuse_grouped.tif"
LST_FILE = PROCESSED_DIR / "lst_celsius.tif"
ANOMALY_FILE = PROCESSED_DIR / "anomaly.tif"
FEATURES_FILE = PROCESSED_DIR / "patch_features.csv"
MODELS_FILE = PROCESSED_DIR / "models.pkl"
RESULTS_FILE = OUTPUTS_DIR / "results.csv"

# --- Patches and spatial split ----------------------------------------------
PATCH_PX = 10  # 10 x 30 m = 300 m patches
RING_PX = 10  # width of the context ring around a patch (300 m)
MIN_VALID_FRACTION = 0.8  # skip patches with more missing pixels than this
BLOCK_PATCHES = 7  # blocks of 7 x 7 patches (~2.1 km) are kept together in a split
N_FOLDS = 5
RANDOM_SEED = 42

# --- Models -------------------------------------------------------------------
N_ZONES = 3
ZONE_NAMES = ["cool", "neutral", "hot"]  # must have N_ZONES entries, coolest first
K_VALUES = [3, 5, 7, 11, 15]
PCA_COMPONENTS = 5
FINAL_USE_PCA = True  # feature set used by the saved models / what-if demo

# --- Land-use grouping ---------------------------------------------------------
LANDUSE_GROUPS = {
    1: "dense_urban",
    2: "sparse_urban",
    3: "industrial",
    4: "roads_rail",
    5: "urban_green",
    6: "agri_open",
    7: "forest",
    8: "water",
}
GREEN_GROUPS = (5, 7)
WATER_GROUPS = (8,)

UA_CODE_TO_GROUP = {
    11100: 1, 11210: 1,                                   # continuous / dense urban fabric
    11220: 2, 11230: 2, 11240: 2, 11300: 2,               # medium-to-very-low density, isolated
    12100: 3, 12300: 3, 12400: 3, 13100: 3, 13300: 3,     # industrial, ports, airports, mines, construction
    12210: 4, 12220: 4, 12230: 4,                         # fast transit roads, other roads, railways
    14100: 5, 14200: 5,                                   # green urban areas, sports and leisure
    13400: 6, 21000: 6, 22000: 6, 23000: 6, 24000: 6,
    25000: 6, 32000: 6, 33000: 6,                         # agriculture, herbaceous, open land
    31000: 7,                                             # forests
    40000: 8, 50000: 8,                                   # wetlands, water
}
