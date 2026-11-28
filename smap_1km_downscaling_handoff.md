# Handoff Specification v2: SMAP 9 km to 1 km Soil Moisture Downscaling (Northern Oklahoma)

## 1. Objective & Spatial-Temporal Domain

Build a reproducible deep learning pipeline to downscale coarse **9 km SMAP L4 surface soil moisture** to **1 km daily resolution** over Northern Oklahoma, trained and validated against raw **ISMN in-situ ground stations**, and sized to train cleanly on a single **RTX 4070 (12 GB VRAM)**.

* **Bounding Box:** `35.8°N to 37.3°N`, `98.8°W to 95.7°W`
* **Target Grid & CRS:** **UTM Zone 14N (`EPSG:32614`)** at exact `1,000 m × 1,000 m` resolution (~167 × 278 pixels, padded to `176 × 288` for U-Net downsampling; ~46,400 cells/day)
* **Study Window:** **March 31, 2015 – December 31, 2025** (~3,928 days)
* **Daily Overpass Alignment (`06:00 AM` Local Solar Time / `~12:00 UTC`):** Use **1 sample per day** aligned to SMAP's descending morning overpass (`10:30–13:30 UTC` / `13:30 UTC` `SPL4SMGP` V8 window) rather than 8× three-hourly training or 24-hour averaging.
  * *Reasoning:* All high-resolution covariates (`Daymet`, `MODIS`, `POLARIS`, `GLO-30`) are daily or static, so 3-hourly training repeats identical covariate maps 8 times per day without adding spatial signal. Anchoring to `06:00 AM` local solar time matches the thermal-equilibrium overpass standard used in [Xu et al. (2021)](https://www.researchgate.net/publication/350508505_Downscaling_SMAP_Soil_Moisture_Products_With_Convolutional_Neural_Network) and [Fang et al. (2022)](https://climatedataguide.ucar.edu/climate-data/smap-derived-1-km-downscaled-surface-soil-moisture).

---

## 2. Ground Truth Rules & Data-Hygiene Guards

* **Primary ISMN Networks (0–5 cm Surface Target):**
  * `ARM` (18 stations), `USCRN` (`Stillwater_2_W`, `Stillwater_5_WNW`), `PBO_H2O` (`Okla2`, `SMAPSITEA2`, `SMAPSITED`), and `SOILSCAPE` (20 nodes near `36.0°N, 98.6°W`).
  * `PBO_H2O` Note: Unlike `ARM`/`USCRN` point probes, `PBO_H2O` uses GPS-IR interferometry (~300 m footprint) and ended operations well before 2025; verify its exact active date range during curation so post-2018 absence is not treated as missing data.
  * `COSMOS` (`ARM-1`, `SMAP-OK`): Exclude from 0–5 cm training due to deeper (~15–70 cm) sensing depth; optionally retain strictly as an untrained ~300–600 m footprint benchmark (`ubRMSE` and `R` only, ignoring `Bias`).
* **Optional Unseen Network Holdout (`Oklahoma Mesonet` 5 cm):**
  * If accessible, evaluate **Oklahoma Mesonet** 5 cm stations inside the bounding box strictly as an unseen, non-ISMN spatial generalization benchmark (never used in Stage 2 training), following [Xu et al. (2021)](https://www.researchgate.net/publication/350508505_Downscaling_SMAP_Soil_Moisture_Products_With_Convolutional_Neural_Network), [Tai et al. (2025)](https://essd.copernicus.org/articles/17/4587/2025/), and [SMAP-HydroBlocks (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8505542/).
* **Strict Preprocessing Constraints:**
  * **Zero ML Imputation on Targets:** Leave missing station dates as `NaN` so validation is never circular or inflated.
  * **Quality Filtering:** Keep only `G` (Good) ISMN flags; drop dead `SOILSCAPE` nodes (`node104`, `node109`, `node110`, `node113`).
  * **Frozen Soil & Snow Masking:** Mask out observations where **ISMN soil temperature `< 1–2°C`** (or `Daymet`/`ERA5-Land` indicates snow cover / sub-freezing soil) during Stage 2 training and core validation—dielectric probes under-read liquid water in frozen soil even when ISMN flags remain `G` (optionally report winter metrics separately).
  * **Spatial Aggregation:** Average co-located `G`-flagged stations falling inside the same 1 km `EPSG:32614` cell into one daily target value.
  * **Temporal Alignment:** Average 5–15 minute ISMN probe readings strictly over the exact 3-hour `SPL4SMGP` UTC window (`10:30–13:30 UTC` / `13:30 UTC`) rather than a 24-hour mean, eliminating diurnal phase mismatch.
* **Domain-Wide Data Hygiene:**
  * **Permanent Water Mask:** Mask major Northern Oklahoma reservoirs (Kaw, Keystone, Oologah, Grand Lake) consistently across `POLARIS` (`NaN`s), `SPL4SMGP` (`-9999` fill values), and all 1 km inputs before normalization and before computing the 9 km mass-conservation loss.
  * **Daymet 365-Day Leap-Year Calendar:** `Daymet V4 R1` omits December 31 on leap years (`2016-12-31`, `2020-12-31`, `2024-12-31`). Forward-fill or interpolate those 3 dates cleanly during ingestion to prevent date-join failures.

---

## 3. Input Feature Stack (30 Bands on Common 1 km Grid)

| Group | Bands (Count) | Dataset & Preprocessing | Reasoning for Inclusion / Update |
| :--- | :--- | :--- | :--- |
| **Coarse Baseline & Tendency** | `sm_surface`, `dSMAP_1d` (2) | [SMAP L4 `SPL4SMGP` V8](https://nsidc.org/data/spl4smgp/versions/8) (9 km, 3-hourly, gap-free); select morning overpass window, bilinearly resample to 1 km, and compute `dSMAP_1d = sm_surface(t) - sm_surface(t-1)`. | `dSMAP_1d` signals active wetting vs. dry-down without stacking raw `sm_surface` lags that worsen identity-shortcut collapse. |
| **Precipitation & Memory** | `prcp`, `prcp_lag1`, `API_7d`, `API_14d`, `API_30d`, `days_since_rain`, `APEI` (7) | [Daymet V4 R1](https://search.earthdata.nasa.gov/portal/ornldaac/search?fpj=daymet) (1 km daily); compute `prcp(t-1)`, 7/14/30-day exponential-decay `API`, `days_since_rain` (`prcp > 1 mm`), and `APEI` (precipitation weighted against `VPD`/`tmax` evaporative demand). | `prcp_lag1` captures rain falling *before* the 06:00 AM overpass (since Daymet `prcp(t)` is a 24h calendar total); `API_30d` captures slow dry-downs ([Zhang et al., 2025](https://www.mdpi.com/2073-4441/17/6/819)); `days_since_rain` separates crusting vs. long dry spells; `APEI` adjusts memory for summer heat ([Multimodal DL, 2025](https://www.researchgate.net/publication/393610927_A_Multimodal_Deep_Learning_Approach_for_Soil_Moisture_Downscaling_Using_Remote_Sensing_and_Weather_Data)). |
| **Thermal Inertia & Uncertainty** | `LST_Day`, `LST_Night`, `DTR`, `lst_imputed_mask`, `lst_uncertainty` (5) | [MOD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1) / [MYD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1) V6.1 (1 km); merge Terra + Aqua, then gap-fill clouds via the **3-Day Spatiotemporal Residual Diffusion / Rectified Flow U-Net** (Section 4A), taking the 5-sample ensemble mean and std-dev (`lst_uncertainty`). | Predicts `MODIS_LST − ERA5_Land_skt` to preserve under-cloud cooling ([ESSD, 2024](https://essd.copernicus.org/articles/16/3795/2024/)), eliminates regression blur under heavy cloud cover, and gives the SMAP U-Net continuous confidence weights (`lst_uncertainty`). |
| **Evaporative Demand** | `VPD`, `VPD_3d_mean`, `srad`, `tmax` (4) | [Daymet V4 R1](https://www.earthdata.nasa.gov/data/projects/daymet) (1 km daily); derive `VPD` from `vp`, `tmax`, and `tmin`, plus 3-day rolling `VPD_3d_mean`. | `VPD_3d_mean` separates an isolated cloudy day from a sustained multi-day dry-down in 1 band instead of raw daily lags. |
| **Vegetation Canopy** | `NDVI`, `EVI` (2) | [MODIS `MCD43A4` V6.1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD43A4) (500 m daily NBAR); compute indices, aggregate to 1 km, and apply light temporal smoothing. | Already uses a 16-day BRDF window; light smoothing handles residual multi-week cloud gaps without redundant lag channels. |
| **Seasonality** | `sin(DOY)`, `cos(DOY)` (2) | Cyclical day-of-year encoding. | Separates seasonal phenological and radiation regimes cleanly across year boundaries. |
| **Soil Hydraulics (Static)** | `Sand %`, `Clay %`, `Bulk Density`, `Ksat` (4) | [POLARIS](https://gee-community-catalog.org/projects/polaris/) (30 m, 0–5 cm layer) aggregated to 1 km. | Also used to derive physical porosity `theta_sat = 1 - (Bulk_Density / 2.65)` for physics-informed bounds. |
| **Topography (Static)** | `Elevation`, `Slope`, `Slope_std`, `TWI` (4) | [Copernicus GLO-30](https://portal.opentopography.org/raster?opentopoID=OTSDEM.032021.4326.3) (30 m); compute `Slope` and `TWI` at 30 m **before** aggregating to 1 km, retaining `Slope_std`. | Preserves sub-grid drainage and roughness controls lost if computed at 1 km. |

*Storage & RAM Note (RTX 4070):* Store the 8 static bands once (~1.5 MB) and stream the 22 dynamic bands (~16 GB `float32`, ~8 GB `fp16`) from memory-mapped `.npy` or Zarr chunks rather than loading all 3,928 days into system RAM at once. Pull late-2025 granules directly from NASA Earthdata / NSIDC / ORNL DAAC if Google Earth Engine mirrors lag behind December 2025.

---

## 4. Model Architecture, Cloud Imputation & Two-Stage Training

### 4A. Cloud-Gap LST Reconstruction (3-Day Residual Conditional Diffusion / Rectified Flow)
* **Architecture & Target:** `176 × 288` Residual U-Net predicting `MODIS_LST − ERA5_Land_skt` using **10–20 step DDIM** (or 4-step Rectified Flow), conditioned on `ERA5-Land skt(t)`, 3-day masked Terra+Aqua `MODIS_LST(t-1, t, t+1)` + valid masks, `Daymet` (`srad`, `tmax`, `tmin`, `prcp`), `NDVI`/`EVI`, `POLARIS` (`Sand`, `Clay`), and `GLO-30` (`Elevation`, `Slope`, `TWI`).
* **Training & Ensembling:** Train via self-supervised synthetic cloud masking (copying real cloud masks onto clear-sky days) with Masked Huber + velocity/noise loss. At inference, draw a **5-sample ensemble** per day (~5–15 min total on RTX 4070) to output the **ensemble mean** (`LST_Day`, `LST_Night`, `DTR`) and **ensemble std-dev** (`lst_uncertainty`).
* **Baseline Check:** Compare against a fast 2-minute CPU LightGBM residual model on held-out synthetic cloud masks to confirm `RMSE` gains.

### 4B. SMAP Downscaling Backbone (Residual Attention U-Net)
Use a **Residual Attention U-Net** with **GroupNorm** (never BatchNorm, as sparse daily masks have only ~5–20 valid pixels), backed by skip connections validated in [MDPI (Dec 2025)](https://www.mdpi.com/2072-4292/18/1/84) to improve sparse-data generalization.

#### Stage 1 — Dense Pretraining (Learn 1 km Spatial Texture)
1. Aggregate the 28 non-SMAP dynamic/static covariates to 9 km and train LightGBM/Random Forest to predict 9 km SMAP L4.
2. Apply the trained tree model to the 1 km covariates to generate a gap-free daily 1 km proxy map.
3. Pretrain the Residual Attention U-Net across all ~46,400 pixels/day to predict the **residual** ($\Delta\theta = \theta_{\text{proxy}} - \theta_{\text{SMAP\_L4}}$), applying occasional SMAP-channel dropout so the encoder cannot rely on an identity shortcut.
4. **Stage 1 Loss (`Huber + SSIM`):** Combine pixel-wise Huber loss with a weighted **SSIM (Structural Similarity)** term ([MDPI, Apr 2024](https://www.mdpi.com/2072-4292/16/8/1394)) to keep riparian, `TWI`, and soil-texture boundaries sharp.

#### Stage 2 — Sparse Fine-Tuning (Anchor to Ground Truth + Physics)
Freeze the U-Net encoder (or unfreeze only the deepest encoder block at `1e-6` LR) and fine-tune the GroupNorm decoder at `1e-5` LR against raw `G`-flagged, unfrozen ISMN training cells using year-stratified sampling (so 2015–2016 `SOILSCAPE` does not dominate 2020–2025 `ARM`/`USCRN`).

Use a **4-component composite loss** (computed on non-water cells):
1. **Masked Huber Loss (Primary Station Fit):** Computed strictly on `mask == 1` pixels, normalized by active station count per day (`loss.sum() / mask.sum().clamp(min=1)`).
2. **Coarse-Scale Mean-Preserving Consistency Loss:** $\lambda_{\text{mass}} \cdot \text{Huber}(\overline{\theta}_{1\text{km}\to 9\text{km}}, \theta_{\text{SMAP\_L4}})$ across all 9 km footprints ([MPhy, 2026](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215)), anchoring unmasked cells to SMAP L4's regional water balance.
3. **Station-Centered Anomaly (`ubRMSE`) Term:** Penalize centered temporal residuals $((\hat{\theta}_{i,t} - \overline{\hat{\theta}}_i) - (\theta_{i,t} - \overline{\theta}_i))$ per training station alongside raw Huber loss so static micro-site offsets at the 18 `ARM` sites don't hurt spatial generalization.
4. **Physical Porosity Boundary Penalty:** Soft penalty $\lambda_{\text{bnd}} \cdot (\text{ReLU}(\hat{\theta} - \theta_{\text{sat}})^2 + \text{ReLU}(-\hat{\theta})^2)$ where $\theta_{\text{sat}} = 1 - \rho_b / 2.65$ from POLARIS Bulk Density ([PhySoilNet, 2024](https://www.researchgate.net/publication/386253814_PhySoilNet_A_deep_learning_downscaling_model_for_microwave_satellite_soil_moisture_with_physical_rule_constraint); [MPhy, 2026](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215)).

---

## 5. Validation, Diagnostics & Required Baselines

* **5-Fold Spatial Block Cross-Validation:** Group 1 km station cells into spatially separated 30–50 km blocks so clustered probes (`SOILSCAPE`, `Stillwater` USCRN pair) never split across train and test folds.
* **Core Metrics (Strictly on Un-Imputed, Unfrozen Test Observations):** `ubRMSE`, `RMSE`, `Bias`, and Pearson `R`.
* **Added-Value & Consistency Diagnostics:**
  * **Point-Scale Downscaling (`PSD1` & `PSD2`):** Evaluate `PSD1` (station temporal error variance reduction) and `PSD2` (daily spatial correlation across dense `SOILSCAPE` and `ARM` clusters) per [MPhy (2026)](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215).
  * **9 km Re-Aggregation Consistency:** Report $R^2$ and RMSE between upscaled 1 km predictions and original 9 km `SPL4SMGP` V8.
* **Stratified Error Breakdowns:**
  * **SMAP Instrument Outage Windows:** Report metrics separately inside vs. outside SMAP brightness-temperature outage periods (June 19–July 23, 2019; Aug 6–Sep 20, 2022), when `SPL4SMGP` V8 runs as an open-loop land-surface model ([MDPI, 2026a](https://www.mdpi.com/2072-4292/18/19/3285)).
  * **Soil Texture, Cloud-Imputation & Winter:** Stratify by POLARIS clay % ([Tai et al., 2025](https://essd.copernicus.org/articles/17/4587/2025/)), `lst_imputed_mask` (`0` vs. `1`), and frozen/winter vs. warm-season periods.
* **Mandatory Baselines:** Evaluate **raw 9 km SMAP L4** and the **Stage 1 LightGBM 1 km proxy** on the exact same 5-fold CV splits (plus optional unseen Oklahoma Mesonet) to isolate Stage 2 U-Net gains.

---

## 6. Implementation Order for Next AI

1. **Data Ingestion, Water Masking & Grid Alignment:** Build the `EPSG:32614` 1 km master grid and permanent water mask; align morning-overpass `SPL4SMGP` V8 (`sm_surface`, `dSMAP_1d`), `Daymet V4 R1` (handling leap-year Dec 31 and computing `prcp_lag1`, `API_7d/14d/30d`, `days_since_rain`, `APEI`, `VPD_3d_mean`), `MCD43A4` V6.1, `POLARIS` (incl. `theta_sat`), and 30 m-derived `GLO-30` terrain into memory-mapped chunks.
2. **Diffusion MODIS LST Gap-Filler:** Merge Terra/Aqua `MOD11A1`/`MYD11A1`, train the 3-day Residual Conditional Diffusion/Rectified Flow U-Net over `ERA5-Land skt` (benchmarked against LightGBM), and generate the 5-sample ensemble `LST_Day`, `LST_Night`, `DTR`, `lst_imputed_mask`, and `lst_uncertainty`.
3. **ISMN Curation & Spatial CV Splits:** Filter `G` flags and frozen-soil days (`T_soil < 1–2°C`), align 5–15 min probes to the exact `SPL4SMGP` morning UTC window, aggregate co-located cells, and export the 5-fold spatial block assignments.
4. **Stage 1 Proxy & U-Net Pretraining:** Train 9 km LightGBM, generate 1 km proxy, and pretrain the Residual Attention U-Net with `Huber + SSIM` loss and SMAP-channel dropout.
5. **Stage 2 Fine-Tuning & Benchmark Report:** Run Stage 2 composite-loss fine-tuning per fold and output fold-wise `ubRMSE`, `RMSE`, `Bias`, `R`, `PSD1`/`PSD2`, 9 km consistency, and outage/clay/LST-mask/winter stratifications against both baselines.