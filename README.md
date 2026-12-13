# Urban thermal zone recognition from land use (PRS project)

Predict, from the land use around an area of Bucharest, which thermal zone it belongs to
(cool / neutral / hot) and how many degrees it differs from the city median. Then change the land use
of a patch and see how the prediction changes.

- **Labels:** Landsat 8/9 summer surface temperature, converted to an anomaly (minus the city median)
  and grouped into zones with k-means.
- **Inputs:** Copernicus Urban Atlas 2018 land use, turned into 13 features per 300 m patch.
- **Algorithms you write yourself:** k-means, PCA, k-NN (classification and regression), Gaussian Naive Bayes.

## 1. What you need

| Item | Why | Where |
|---|---|---|
| Python 3.10+ | everything runs in Python | already installed |
| Google Earth Engine account + a Google Cloud project | downloading Landsat | [code.earthengine.google.com/register](https://code.earthengine.google.com/register) (choose noncommercial / academic) |
| Copernicus EU Login account | downloading Urban Atlas | [land.copernicus.eu](https://land.copernicus.eu/en/products/urban-atlas/urban-atlas-2018) |
| QGIS (recommended) | opening the `.tif` / `.gpkg` files to check they line up | [qgis.org](https://qgis.org) |

Register for Earth Engine and Copernicus on day 1: approval and data downloads can take a while.

## 2. Setup (PowerShell)

```powershell
cd $HOME\Desktop\thermal-zones-prs
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
earthengine authenticate               # opens a browser, log in with your Earth Engine account
```

Then open `config.py` and set `GEE_PROJECT` to your Google Cloud project id.

## 3. Get the data

**Landsat (automatic):**

```powershell
python -m src.download_landsat
```

It prints the dates of the scenes it used. You want at least 3. If there are fewer, raise
`MAX_CLOUD_COVER` or widen `DATE_START` / `DATE_END` in `config.py`.

**Urban Atlas (manual):**

1. On the Urban Atlas 2018 page, open the download section and pick the functional urban area
   **RO001L1 Bucuresti**.
2. Unzip it into `data/raw/` and set `URBAN_ATLAS_FILE` in `config.py` to the `.gpkg` / `.fgb` file.
3. Check the layer and the code column:

   ```powershell
   python -c "import pyogrio; print(pyogrio.list_layers(r'data/raw/YOUR_FILE.gpkg'))"
   python -c "import geopandas as gpd; print(gpd.read_file(r'data/raw/YOUR_FILE.gpkg', rows=5).columns)"
   ```

   If there are several layers, set `URBAN_ATLAS_LAYER` to the land-use one. The code column should be
   `code_2018`; otherwise change `URBAN_ATLAS_CODE_FIELD`.

## 4. Run the pipeline

Run from the project folder, in this order:

| Step | Command | Produces |
|---|---|---|
| 1 | `python -m src.download_landsat` | `data/raw/lst_summer_median.tif` |
| 2 | `python -m src.preprocess` | `data/processed/lst_celsius.tif`, `landuse_grouped.tif` |
| 3 | `python -m src.labels` | `anomaly.tif`, `outputs/figures/01_maps.png` |
| 4 | `python -m src.features` | `data/processed/patch_features.csv` |
| 5 | `python -m src.train_evaluate` | `outputs/results.csv`, confusion matrices, PCA plot, `models.pkl` |
| 6 | `python -m src.whatif --row 30 --col 35 --to urban_green` | before/after table in the terminal |

Add `--sklearn` to steps 3 and 5 to use the scikit-learn versions of the algorithms. This lets you run
the whole pipeline before your own code is finished, and later compare the two.

After step 2, open both rasters in QGIS on top of each other to check they line up.

## 5. Your part: the algorithms

The files in `src/algorithms/` contain the method signatures and step-by-step TODOs:

| File | Algorithm | Used for |
|---|---|---|
| `kmeans.py` | k-means | temperature anomaly -> zones (labels) |
| `pca.py` | PCA | 13 features -> 5 uncorrelated components |
| `knn.py` | k-NN classifier and regressor | zone / anomaly prediction |
| `naive_bayes.py` | Gaussian Naive Bayes | zone prediction |

Check each one against scikit-learn:

```powershell
python -m pytest -v
```

`tests/test_algorithms.py` fails until you implement the algorithms; `tests/test_pipeline.py` should
already pass.

## 6. Project structure

```
config.py                 all settings (area, dates, patch size, class grouping, k values)
src/download_landsat.py   step 1  Earth Engine: cloud mask, Kelvin -> C, summer median
src/preprocess.py         step 2  rasterize Urban Atlas onto the Landsat grid
src/labels.py             step 3  anomaly map + k-means zones
src/features.py           step 4  patch features (composition, ring, distance transform, connected components)
src/train_evaluate.py     step 5  spatial cross-validation, baselines, figures, final models
src/whatif.py             step 6  change land use of a patch, compare predictions
src/evaluation.py         block split, confusion matrix, accuracy, macro-F1, RMSE, R2, baselines
src/models.py             switch between your algorithms and scikit-learn
src/plots.py              figures for the report
src/algorithms/           YOUR implementations (+ a ready-made StandardScaler)
tests/                    checks against scikit-learn and on a synthetic city
```

## 7. Four-week checklist

- **Week 1 - data:** accounts, setup, steps 1-3. Look at `01_maps.png`: do parks and water look cool,
  industry and dense areas hot?
- **Week 2 - features and PCA:** step 4, implement `pca.py` and `kmeans.py`, look at the PCA scatter.
- **Week 3 - classifiers:** implement `knn.py` and `naive_bayes.py`, run step 5, compare raw vs. PCA
  features and different k, compare with `--sklearn`.
- **Week 4 - demo and report:** 2-3 what-if scenarios, report, presentation.

## 8. Things to explain in the report

- Why the split is by spatial blocks (neighbouring patches are nearly identical, a random split would
  inflate the scores).
- Why k-means and PCA are fitted on training data only (no information from the test areas leaks in).
- Results against the two baselines (always 0, and the dominant land-use class average).
- Limitations: Landsat measures surface (not air) temperature at about 10:30 in the morning, its thermal
  band is 100 m (resampled to 30 m), and the model learns correlations, not physics.
