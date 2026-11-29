# Google Earth Engine (GEE) Extraction & Local Compute Strategy

## 1. Core Principle: GEE as Extractor, Local Python as Compute

Instead of running heavy resampling, band math, or terrain hydrology inside Google Earth Engine, use **GEE strictly as a fast, batched raw-data extractor** and run **all reprojection, resampling, index math, and gap-filling locally in Python** on your master `EPSG:32614` (`167 × 278` pixels at `1,000 m × 1,000 m`) grid.

* **Why this wins:**
  * **Minimal EECU cost (~800–2,000 EECU-seconds total, ~0.2–0.5 EECU-hours):** Avoiding `.reproject()`, `reduceResolution()`, and 3,929 separate daily tasks cuts compute by ~10×.
  * **81× smaller coarse exports:** Exporting `SMAP L4` (9 km) and `ERA5-Land` (~11 km) at their native resolutions (~19 × 31 pixels/day) instead of upsampling to 1 km in GEE keeps Google Drive exports tiny and fast.
  * **Exact grid & hygiene control:** Reprojecting locally in `rasterio`/`rioxarray` guarantees every band aligns pixel-for-pixel to `EPSG:32614` with consistent permanent-water masking and Daymet leap-year handling.

---

## 2. Verified GEE Availability & Export Split (Northern Oklahoma, 2015-03-31 to 2025-12-31)

All collections below were verified live in the GEE Code Editor over `[-98.8, 35.8, -95.7, 37.3]` through `2025-12-31` (zero late-2025 lag):

| Dataset | GEE Collection ID & Verified Count | Exported Bands (Native Resolution) | What We Do in GEE | What We Do Locally in Python |
| :--- | :--- | :--- | :--- | :--- |
| **SMAP L4 `SPL4SMGP` V8** | `NASA/SMAP/SPL4SMGP/008`<br>**3,929 images** (`13:30 UTC`) | `sm_surface`<br>(Native ~10.6 km) | Filter `hour` 12–14 UTC, clip to `roi`, stack yearly (`toBands()`). | Bilinearly resample to `EPSG:32614` 1 km, mask `-9999`/water, compute `dSMAP_1d`. |
| **ERA5-Land Hourly** | `ECMWF/ERA5_LAND/HOURLY`<br>**3,929 images** (`12:00 UTC`) | `skin_temperature`, `snow_cover`<br>(Native ~11.1 km) | Filter `hour == 12 UTC`, clip to `roi`, stack yearly. | Bilinearly resample to 1 km for Diffusion LST baseline & snow/freeze masking. |
| **Daymet V4 R1** | `NASA/ORNL/DAYMET_V4`<br>**3,926 images** | `prcp`, `tmax`, `tmin`, `srad`, `vp`, `swe`<br>(Native 1 km) | Clip to `roi`, stack yearly. | Reproject to `EPSG:32614`, fill 3 leap-year Dec 31 dates (`2016`, `2020`, `2024`), compute `VPD`, `VPD_3d_mean`, `prcp_lag1`, `API_7d/14d/30d`, `days_since_rain`, `APEI`. |
| **MODIS Terra & Aqua LST** | `MODIS/061/MOD11A1` (**3,908**)<br>`MODIS/061/MYD11A1` (**3,913**) | `LST_Day_1km`, `LST_Night_1km`, `QC_Day`, `QC_Night`<br>(Native ~927 m) | Clip to `roi`, stack yearly. | Filter QC, merge Terra + Aqua, treat ~16–21 missing dates as fully masked frames (`lst_imputed_mask = 1`), run 3-Day Diffusion LST gap-filler on RTX 4070. |
| **MODIS `MCD43A4` NBAR** | `MODIS/061/MCD43A4`<br>**3,929 images** | `Nadir_Reflectance_Band1..3` + `Mandatory_Quality_Band1..3`<br>(Native ~463 m) | Clip to `roi`, stack yearly/half-yearly. | Compute `NDVI` & `EVI` at ~500 m, block-average to 1 km `EPSG:32614`, apply light temporal smoothing. |
| **POLARIS (0–5 cm)** | `projects/sat-io/open-datasets/polaris/{sand,clay,bd,ksat}_mean` | `b1` filtered to `0_5` (`sand_0_5`, `clay_0_5`, `bd_0_5`, `ksat_0_5`)<br>(Native 30 m) | Filter `system:index` containing `0_5`, mosaic, rename `b1`, export once. | Mask water `NaN`s, keep `ksat` as-is (already `log10(cm/hr)`), derive `theta_sat = 1 - bd/2.65`, aggregate 30 m → 1 km. |
| **Copernicus GLO-30 DEM** | `COPERNICUS/DEM/GLO30` | `DEM`<br>(Native 30 m) | Mosaic, clip to `roi`, export once. | Compute `Slope` & `TWI` at 30 m (`pysheds`/`richdem`/`whitebox`), then aggregate 30 m → 1 km (`Slope_std`). |
| **Permanent Water Mask** | `JRC/GSW1_4/GlobalSurfaceWater` | `occurrence` | Export once at 30 m (or 1 km). | Threshold `occurrence > 80%` to mask Kaw, Keystone, Oologah, and Grand Lake across all layers. |

---

## 3. GEE Export Best Practices (Avoid Common Pitfalls)

1. **Batch by Year (Not by Day):**
   * Loop over `2015..2025` and export **1 multi-band GeoTIFF per year per collection** using `.toBands()` (with a matching 1-line CSV/text list of band dates, or `YYYYMMDD` in band names). That turns ~23,000 individual tasks into ~60–70 clean tasks.
   * For `MCD43A4` (6 bands × 365 days = 2,190 bands/year at 500 m), export **half-yearly (`H1`/`H2`)** stacks (~1,095 bands each) so GeoTIFF exports stay well below Drive file-size limits.
2. **Never Call `.sort(...).first()` on Full Collections:**
   * Always use `.limit(1, 'system:time_start', true/false)` when inspecting endpoints to avoid `Earth Engine memory capacity exceeded`.
3. **Never Compute 30 m `TWI` or Resampling in GEE:**
   * GEE has no fast native 30 m D8/D-inf flow-accumulation routine for `TWI`, and `.reproject()` forces expensive tile materialization. Downloading raw 30 m `DEM` once takes seconds and lets you compute `Slope`, `Slope_std`, and `TWI` cleanly on your CPU.
4. **Watch the Two Verified Data Quirks:**
   * **Daymet `3,926` vs `3,929`:** Daymet drops Dec 31 on leap years (`2016-12-31`, `2020-12-31`, `2024-12-31`)—fill those 3 dates locally when building the aligned stack.
   * **POLARIS `ksat` units:** `ksat_0_5` is **already in `log10(cm/hr)`**, so do not take `log(ksat)` again during standardization.
