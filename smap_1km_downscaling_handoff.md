# Handoff Specification: SMAP 9 km to 1 km Soil Moisture Downscaling (Northern Oklahoma)

## 1. Objective & Spatial-Temporal Domain

Build a reproducible deep learning pipeline to downscale coarse **9 km SMAP L4 surface soil moisture** to **1 km daily resolution** over Northern Oklahoma, trained and validated against raw **ISMN in-situ ground stations**.

* **Bounding Box:** `35.8°N to 37.3°N`, `98.8°W to 95.7°W`
* **Target Grid & CRS:** **UTM Zone 14N (`EPSG:32614`)** at exact `1,000 m × 1,000 m` resolution (~167 × 278 pixels; ~46,400 cells/day)
* **Study Window:** **March 31, 2015 – December 31, 2025**

---

## 2. Ground Truth Rules (ISMN)

* **Networks (0–5 cm Surface Target):**
  * `ARM` (18 stations), `USCRN` (`Stillwater_2_W`, `Stillwater_5_WNW`), `PBO_H2O` (`Okla2`, `SMAPSITEA2`, `SMAPSITED`), and `SOILSCAPE` (20 nodes near `36.0°N, 98.6°W`).
  * `COSMOS` (`ARM-1`, `SMAP-OK`): Exclude from 0–5 cm training due to deeper (~15–70 cm) sensing depth; optionally retain strictly as an untrained ~300–600 m footprint benchmark (`ubRMSE` and `R` only, ignoring `Bias`).
* **Strict Preprocessing Constraints:**
  * **Zero ML Imputation on Targets:** Leave missing station dates as `NaN` so validation is never circular or inflated.
  * **Quality Filtering:** Keep only `G` (Good) ISMN flags; drop dead `SOILSCAPE` nodes (`node104`, `node109`, `node110`, `node113`).
  * **Spatial Aggregation:** Average co-located `G`-flagged stations falling inside the same 1 km `EPSG:32614` cell into one daily target value.
  * **Temporal Alignment:** Aggregate 5–15 minute ISMN probe readings to the exact timestamp/daily window used for 3-hourly SMAP L4.

---

## 3. Input Feature Stack (22 Bands on Common 1 km Grid)

| Group | Bands (Count) | Dataset & Preprocessing |
| :--- | :--- | :--- |
| **Coarse Baseline** | `sm_surface` (1) | [SMAP L4 `SPL4SMGP` V8](https://nsidc.org/data/spl4smgp/versions/8) (9 km, 3-hourly, gap-free); match to ISMN time window and bilinearly resample to 1 km. |
| **Precipitation & Memory** | `prcp`, `API_7d`, `API_14d` (3) | [Daymet V4 R1](https://search.earthdata.nasa.gov/portal/ornldaac/search?fpj=daymet) (1 km daily); compute 7-day and 14-day exponential-decay Antecedent Precipitation Index. |
| **Thermal Inertia** | `LST_Day`, `LST_Night`, `DTR`, `lst_imputed_mask` (4) | [MOD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1) / [MYD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1) V6.1 (1 km); gap-fill cloudy pixels using a local LightGBM model trained on clear-sky pixels with `ERA5-Land` skin temp, Daymet `tmax`/`tmin`/`srad`, and `GLO-30` elevation. |
| **Evaporative Demand** | `VPD`, `srad`, `tmax` (3) | [Daymet V4 R1](https://www.earthdata.nasa.gov/data/projects/daymet) (1 km daily); derive `VPD` from Daymet vapor pressure (`vp`), `tmax`, and `tmin`. |
| **Vegetation Canopy** | `NDVI`, `EVI` (2) | [MODIS `MCD43A4` V6.1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD43A4) (500 m daily NBAR); compute indices, aggregate to 1 km, and apply light temporal smoothing for residual gaps. |
| **Seasonality** | `sin(DOY)`, `cos(DOY)` (2) | Cyclical day-of-year encoding for seasonal regime separation. |
| **Soil Hydraulics (Static)** | `Sand %`, `Clay %`, `Bulk Density`, `Ksat` (4) | [POLARIS](https://gee-community-catalog.org/projects/polaris/) (30 m, 0–5 cm layer) aggregated to 1 km. |
| **Topography (Static)** | `Elevation`, `Slope`, `Slope_std`, `TWI` (4) | [Copernicus GLO-30](https://portal.opentopography.org/raster?opentopoID=OTSDEM.032021.4326.3) (30 m); compute `Slope` and `TWI` at 30 m **before** aggregating to 1 km, and retain `Slope_std` for sub-grid roughness. |

*Note: Pull late-2025 granules directly from NASA Earthdata / NSIDC / ORNL DAAC if Google Earth Engine mirrors lag behind December 2025.*

---

## 4. Model Architecture & Two-Stage Training

Use a **Residual Attention U-Net** with **GroupNorm** (do not use BatchNorm, as sparse daily masks have only ~5–20 valid pixels):

1. **Stage 1 — Dense Pretraining (Learn 1 km Spatial Texture):**
   * Aggregate the 21 dynamic/static covariates to 9 km and train LightGBM/Random Forest to predict 9 km SMAP L4.
   * Apply the trained tree model to the 1 km covariates to generate a gap-free daily 1 km proxy map.
   * Pretrain the Residual Attention U-Net across all ~46,400 pixels/day to predict the **residual** ($\Delta\theta = \theta_{\text{proxy}} - \theta_{\text{SMAP\_L4}}$), applying occasional SMAP-channel dropout so the encoder cannot rely on an identity shortcut.
2. **Stage 2 — Sparse Fine-Tuning (Anchor to Ground Truth):**
   * Freeze the U-Net encoder (or unfreeze only the deepest encoder block at `1e-6` LR) and fine-tune the GroupNorm decoder at `1e-5` LR against raw `G`-flagged ISMN training cells.
   * Use **Masked Huber Loss** computed strictly on `mask == 1` pixels, normalized by active station count per day (`loss.sum() / mask.sum().clamp(min=1)`), with year-stratified sampling so 2015–2016 (`SOILSCAPE`) does not dominate 2020–2025 (`ARM`/`USCRN`).

---

## 5. Validation & Required Baselines

* **5-Fold Spatial Block Cross-Validation:** Group 1 km station cells into spatially separated 30–50 km blocks so clustered probes (`SOILSCAPE`, `Stillwater` USCRN pair) never split across train and test folds.
* **Metrics (Strictly on Un-Imputed Test Observations):** `ubRMSE`, `RMSE`, `Bias`, and Pearson `R`.
* **Mandatory Baselines:** Evaluate **raw 9 km SMAP L4** and the **Stage 1 LightGBM 1 km proxy** on the exact same 5-fold CV splits to confirm Stage 2 U-Net gains.

---

## 6. Implementation Order for Next AI

1. **Data Ingestion & Grid Alignment:** Build the `EPSG:32614` 1 km master grid; align `SPL4SMGP` V8, `Daymet V4 R1`, `MCD43A4` V6.1, `POLARIS`, and 30 m-derived `GLO-30` terrain.
2. **MODIS LST Gap-Filler:** Train and validate the local LightGBM cloudy-pixel LST reconstructor (`LST_Day`, `LST_Night`, `DTR`, `lst_imputed_mask`).
3. **ISMN Curation & Spatial CV Splits:** Filter `G` flags, aggregate co-located cells, and export the 5-fold spatial block assignments.
4. **Stage 1 Proxy & U-Net Pretraining:** Train 9 km LightGBM, generate 1 km proxy, and pretrain the Residual Attention U-Net.
5. **Stage 2 Fine-Tuning & Benchmark Report:** Run Masked Huber fine-tuning per fold and output fold-wise `ubRMSE`, `RMSE`, `Bias`, and `R` against both baselines.
