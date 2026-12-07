# Thesis Experiment Plan: SMAP 9 km to 1 km Soil Moisture Downscaling

## Purpose and Status

This document defines the Step 4B downscaling design contract and candidate experiment roadmap. **Current status:**
* **Gate A (`downscale` v2 data contract) is COMPLETE and verified:** `3,929` daily frames (`2015-03-31`–`2025-12-31`), `167 × 278` `EPSG:32614` grid, verified SMAP `13:30 UTC` (`[12:00, 15:00]` UTC `window_mean`) alignment, `135,771` clean station-days (`126,623` pixel-days) excluding dead `ARM:Tyro`, dead `SOILSCAPE` nodes, `PBO_H2O`, and `COSMOS`, plus unsupervised per-pixel climatology (`pixel_clim_stats.npz`).
* **Legacy `EXP-00 v1` (two-stage Stage 1 LGBM proxy + 30-band full-grid U-Net) is AUDITED & SUPERSEDED:** Stage 1 `delta_lgbm` learned static POLARIS county-border seam noise (`0.0929 -> 0.0946` 5-fold `ubRMSE`) and all Stage 2 variants stalled on Fold 1 (`ubRMSE = 0.0813–0.0876`, `R = 0.61–0.64`) due to static fingerprinting, global `sm_surface` soil-bias confounding, and strict `r2_9km >= 0.95` enforcement. Legacy v1 artifacts remain untouched under `Outputs/Step4B/exp00/` and `Checkpoints/Step4B/exp00/`.
* **`EXP-00 v2` (End-to-End `Pixel-Z` Downscaling) is IMPLEMENTED, VERIFIED (`113/113` tests), and SCREENED on Fold 0 (`inner_val` Fold 1):** `S1` (`local_res_attn_unet`), `S2` (`hydro_st_net`, 14-day causal TCN), `S3` (`+SPCA` reaching `cal_ubRMSE = 0.0600`, `cal_R = 0.8192`, `cal_StMed R² = 0.7183`), `S4` (`+Static-FiLM` reaching `ubRMSE = 0.0658`, `R = 0.7777`, `StMed R² = 0.7112`), and `S5` (strict 9 km Pareto) all beat raw SMAP (`0.0833`) and `Pixel-Z` LightGBM (`0.0720–0.0732`) with zero porosity violations and zero bullseyes/seams. **Immediate next step:** run combined `Static-FiLM + SPCA` (`S6` on Fold 0, then 5-fold `--mode cv5`).

The objective, domain, ground-truth rules, and validation constraints below serve as the shared experimental contract. All architecture comparisons must use identical target definitions, dates, masks, folds, and metrics unless an experiment explicitly tests an input change.

## 1. Objective & Spatial-Temporal Domain

Build a reproducible deep learning pipeline to downscale coarse **9 km SMAP L4 surface soil moisture** to **1 km daily resolution** over Northern Oklahoma, trained and 5-fold spatially cross-validated against raw **5 cm in-situ point-probe ground stations** (`Oklahoma Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`), and engineered as **3-tier portable** code: 4 GB VRAM-safe on a local **RTX 3050 A** (WSL2), scaling cleanly to a local **RTX 4070 (12 GB VRAM)** when available, and reserving **Colab (200 compute units/month)** strictly for heavy finalist/foundation-model workloads.

* **Bounding Box:** `35.8°N to 37.3°N`, `98.8°W to 95.7°W`
* **Target Grid & CRS:** **UTM Zone 14N (`EPSG:32614`)** at exact `1,000 m × 1,000 m` resolution (~167 × 278 pixels, padded via **reflection padding** to `176 × 288` for U-Net downsampling; ~46,400 cells/day, with all losses and metrics scored strictly on the unpadded `167 × 278` core)
* **Study Window:** **March 31, 2015 – December 31, 2025** (~3,928 days)
* **Daily Prediction Time:** Target one daily SMAP morning-overpass estimate, nominally about `12:30 UTC` (`06:00` local solar time in this region). The export notebook currently filters SMAP timestamps to UTC hours `12–14`, while this handoff has also referred to `10:30–13:30 UTC` and `13:30 UTC`. Before the final data build, inspect the exported image timestamps and product temporal support, choose one exact timestamp/window, and record it consistently. Do not treat a timestamp and a three-hour averaging window as interchangeable.
  * *Reasoning:* The high-resolution covariates are mostly daily or static, so using all eight SMAP 3-hourly frames as separate daily labels would repeat the same fine-resolution inputs. Retain the native 3-hourly SMAP history for a temporal-context ablation, but use one clearly defined daily target time for the baseline. The morning-overpass convention is consistent with [Xu et al. (2021)](https://www.researchgate.net/publication/350508505_Downscaling_SMAP_Soil_Moisture_Products_With_Convolutional_Neural_Network) and [Fang et al. (2022)](https://climatedataguide.ucar.edu/climate-data/smap-derived-1-km-downscaled-surface-soil-moisture).

---

## 2. Ground Truth Rules & Data-Hygiene Guards

* **Primary 5 cm Point-Probe Networks (Pooled into 5-Fold Spatial Block CV):**
  * `Oklahoma Mesonet` (`CSI-229L`, 5 cm), `ARM` (18 nominal stations, dropping dead/inverted `Tyro` where raw SMAP correlation was `-0.315`), `USCRN` (`Stillwater_2_W`, `Stillwater_5_WNW`), and `SOILSCAPE` (20 nodes near `36.0°N, 98.6°W`, dropping dead nodes `node104`, `node109`, `node110`, `node113`). Yielded **135,771** clean station-days (**126,623** cell-averaged pixel-days) under the verified `window_mean` contract (`[12:00, 15:00]` UTC centered at `13:30 UTC`).
  * All four networks are pooled into the `40 km × 40 km` spatial block CV (`spatial_folds.npy`) so every test fold evaluates strictly unseen spatial blocks. Co-located stations from different sensor physics (`ARM:Pawhuska` dielectric vs. `Mesonet:FORA` `CSI-229L` matric-potential sharing one 1 km cell) are aggregated separately into `day_obs_diel` and `day_obs_mat` for `SPCA` routing, while pooled validation reports overall, per-fold, non-SOILSCAPE station median `R²` (`StMed R²`), and per-network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`) breakdowns.
* **Excluded Networks (Incompatible Footprint / Sensor Physics):**
  * `PBO_H2O` (GPS-IR interferometry, ~300 m footprint, ended ~2018) and `COSMOS` (`ARM-1`, `SMAP-OK`; cosmic-ray neutron probe, ~300–600 m footprint, ~15–70 cm sensing depth): **excluded from both training and validation** because their sensor methodology and spatial support differ fundamentally from 5 cm point probes.
* **Strict Preprocessing Constraints:**
  * **Zero ML Imputation on Targets:** Leave missing station dates as `NaN` so validation is never circular or inflated.
  * **Quality Filtering:** Keep only `G` (Good) ISMN flags; drop dead `ARM` (`Tyro`) and dead `SOILSCAPE` nodes (`node104`, `node109`, `node110`, `node113`).
  * **Frozen Soil & Snow Masking:** Mask out observations where **ISMN soil temperature `< 1.5°C`** (or `Daymet`/`ERA5-Land` indicates snow cover / sub-freezing soil) during training and core validation—dielectric probes under-read liquid water in frozen soil even when ISMN flags remain `G` (optionally report winter metrics separately).
  * **Spatial Aggregation:** Average co-located `G`-flagged stations falling inside the same 1 km `EPSG:32614` cell into one daily target value (and per sensor family `diel` vs. `mat` when `SPCA` is active).
  * **Temporal Alignment (Locked Gate A Contract):** Inspected exported SMAP L4 GeoTIFF timestamps (`13:30 UTC`, `SPL4SMGP` V8 `12:00–15:00 UTC` 3-hour window) via `thesis-sm audit-timestamps`; locked `window_mean` over `[12:00, 15:00]` UTC in `configs/oklahoma.yaml` before any `EXP-00 v2` training.
* **Domain-Wide Data Hygiene & Feature Scaling:**
  * **Permanent Water Mask:** Mask major Northern Oklahoma reservoirs (Kaw, Keystone, Oologah, Grand Lake) consistently across `POLARIS` (`NaN`s), `SPL4SMGP` (`-9999` fill values), and all 1 km inputs before normalization and before computing the 9 km consistency loss.
  * **Daymet Leap-Year Calendar:** `Daymet V4 R1` omits December 31 on leap years (`2016-12-31`, `2020-12-31`, `2024-12-31`). The current processing code fills these dates using the midpoint of the preceding available day and following January 1; retain this explicit calendar-gap fill and do not generalize it into a blanket temporal interpolation rule.
  * **Zero-Fingerprint `Pixel-Z` & Fold-Strict Standardization:** To eliminate static spatial fingerprinting without touching validation labels, compute an unsupervised per-pixel temporal climatology (`mean`/`std` over all `3,929` days for 10 land-surface/SMAP channels, applying `log1p` to `API_7d` and `API_30d`, saved to `Data/Oklahoma/Compiled/downscale/pixel_clim_stats.npz`). Compute global fold-strict forcing and static `mean`/`std` strictly on each training fold (`scalers.json`). Do **not** apply `log()` to POLARIS `ksat_0_5`, which is already stored in `log10(cm/hr)`.

---

## 3. Input Feature Stack (30 Bands on Common 1 km Grid)

| Group | Bands (Count) | Dataset & Preprocessing | Reasoning for Inclusion / Update |
| :--- | :--- | :--- | :--- |
| **Coarse Baseline & Tendency** | `sm_surface`, `dSMAP_1d` (2) | [SMAP L4 `SPL4SMGP` V8](https://nsidc.org/data/spl4smgp/versions/8) (9 km, 3-hourly, gap-free); select the verified morning-overpass timestamp/window, bilinearly resample to 1 km, and compute `dSMAP_1d = sm_surface(t) - sm_surface(t-1)`. | `dSMAP_1d` signals active wetting vs. dry-down. The daily baseline uses one SMAP frame; an ablation may encode the preceding 3-hourly history. |
| **Precipitation & Memory** | `prcp`, `prcp_lag1`, `API_7d`, `API_14d`, `API_30d`, `days_since_rain`, `APEI` (7) | [Daymet V4 R1](https://search.earthdata.nasa.gov/portal/ornldaac/search?fpj=daymet) (1 km daily); retain daily precipitation and derive the lag, 7/14/30-day exponential-decay `API`, `days_since_rain` (`prcp > 1 mm`), and `APEI` (precipitation weighted against `VPD`/`tmax` evaporative demand). | These features describe antecedent wetting and dry-down, but Daymet daily totals are not overpass-time accumulations. Treat `prcp_lag1` as an approximate antecedent-rain feature; do not assume it isolates rain before the overpass until Daymet's accumulation convention is verified. |
| **Thermal Inertia & Uncertainty** | `LST_Day`, `LST_Night`, `DTR`, `lst_imputed_mask`, `lst_uncertainty` (5) | [MOD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD11A1) / [MYD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1) V6.1 (daily, 1 km); merge Terra + Aqua, then gap-fill clouds via the **3-Day Spatiotemporal Residual Diffusion / Rectified Flow U-Net** (Section 4A), taking the ensemble mean and std-dev (`lst_uncertainty`). | The daily product has clear-sky gaps. The current symmetric three-day reconstruction uses adjacent dates, including `t+1`, and is therefore a retrospective estimate. A past-only version is required for a causal/near-real-time claim. |
| **Evaporative Demand** | `VPD`, `VPD_3d_mean`, `srad`, `tmax` (4) | [Daymet V4 R1](https://www.earthdata.nasa.gov/data/projects/daymet) (1 km daily); derive `VPD` from `vp`, `tmax`, and `tmin`, plus a trailing 3-day `VPD_3d_mean`. | Daily atmospheric demand and a short antecedent average describe dry-down; they are daily summaries, not overpass-hour measurements. |
| **Vegetation Canopy** | `NDVI`, `EVI` (2) | [MODIS `MCD43A4` V6.1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD43A4) (500 m, daily-indexed NBAR based on a 16-day BRDF window); compute indices, aggregate to 1 km, then apply the current 11-date, order-2 Savitzky–Golay smoother. | These are temporally composited/smoothed features, not independent daily observations. The centered smoother may use later dates; compare it with unsmoothed and past-only features, especially for causal evaluation. |
| **Seasonality** | `sin(DOY)`, `cos(DOY)` (2) | Cyclical day-of-year encoding. | Separates seasonal phenological and radiation regimes cleanly across year boundaries. |
| **Soil Hydraulics (Static)** | `Sand %`, `Clay %`, `Bulk Density`, `Ksat` (4) | [POLARIS](https://gee-community-catalog.org/projects/polaris/) (30 m, 0–5 cm layer) aggregated to 1 km. | Also used to derive physical porosity `theta_sat = 1 - (Bulk_Density / 2.65)` for physics-informed bounds. |
| **Topography (Static)** | `Elevation`, `Slope`, `Slope_std`, `TWI` (4) | [Copernicus GLO-30](https://portal.opentopography.org/raster?opentopoID=OTSDEM.032021.4326.3) (30 m); compute `Slope` and `TWI` at 30 m **before** aggregating to 1 km, retaining `Slope_std`. | Preserves sub-grid drainage and roughness controls lost if computed at 1 km. |

### Temporal Cadence, Alignment & Interpolation Policy

The common model calendar is daily, but the source observations have different temporal support. Spatial reprojection to the 1 km grid does not make them temporally equivalent.

* **SMAP L4:** Native 3-hourly; the current export filters UTC hours `12–14` and the current processing bilinearly resamples selected frames to 1 km. Verify the actual exported timestamps and L4 interval semantics before fixing the overpass sample. Other 3-hourly frames are not averaged into the baseline daily sample.
* **ERA5-Land:** Native hourly; the current export selects `12:00 UTC` for `skin_temperature` and `snow_cover`, then bilinearly resamples spatially to 1 km. This is a selected hourly value, not a daily mean.
* **Daymet:** Daily, native 1 km; spatially reprojected to the target grid. `prcp_lag1`, APIs, `days_since_rain`, VPD and APEI are derived from daily values. The leap-year December 31 fill is the midpoint of the preceding available day and following January 1; it is a calendar-gap fill, not a general temporal interpolation policy.
* **MODIS LST:** Daily Terra/Aqua day/night retrievals at 1 km, with cloud-related missing values. The Step 4A model fills these gaps from meteorological/static conditions and a three-day LST context; clear observations remain observed. The symmetric `t-1,t,t+1` context is for retrospective mapping.
* **MODIS NBAR:** MCD43A4 is daily-indexed but each value is derived from a 16-day BRDF window; the current 11-date Savitzky–Golay filter adds further temporal smoothing. For a retrospective product this can be retained and declared. For causal mapping, regenerate features using only data available by the prediction time; merely shifting final date labels is insufficient.
* **Static inputs:** POLARIS and terrain layers have no temporal interpolation. Their fine-resolution values are aggregated/reprojected to the 1 km grid.

**Candidate temporal ablations (not part of the current 30-band baseline):**

1. Add event-aligned precipitation accumulations over the 6, 24, and 72 hours ending at the verified prediction time. Candidate sources include hourly ERA5-Land precipitation or half-hourly GPM IMERG; these add temporal detail but remain much coarser spatially than Daymet, so compare against the existing daily Daymet features.
2. Add a compact causal temporal encoder over preceding daily dynamic features (e.g. 7- and 30-day windows) and preceding 3-hourly SMAP frames. Compare it with the current engineered lag/API features; every input must be available at or before the target time.
3. Compare symmetric and past-only LST gap-filling. Use multi-day synthetic cloud masks sampled from real cloud-mask patterns, and report skill by gap duration.
4. Compare current smoothed NDVI/EVI against unsmoothed and past-only variants. Include the MCD43A4 temporal window and smoothing in any temporal holdout/causality statement.

### EXP-00 v2 Zero-Fingerprint Input Formulation (25 Dynamic + Optional 8 Static-FiLM)

Diagnostic probes proved that passing raw `sm_surface` alongside unregularized static bands on ~35 training station pixels caused severe spatial fingerprinting (`22 Dyn+LST` LGBM `R² = +0.511` vs `30f` `R² = +0.284`), whereas converting slow/biased spatial variables to per-pixel temporal anomalies raised tabular LGBM performance to 5-fold pooled `R² = +0.5553` (`R = 0.7453`, `StMed R² = 0.7143`). `EXP-00 v2` therefore builds on GPU via `PixelZGPUInputPreprocessor`:
* **10 `Pixel-Z` Anomaly Channels:** `sm_surface`, `VPD`, `APEI`, `log1p(API_7d)`, `log1p(API_30d)`, `NDVI_smooth`, `EVI_smooth`, `LST_Day`, `LST_Night`, `DTR` standardized per pixel using `pixel_clim_stats.npz`.
* **15 Translation-Invariant Forcing Channels:** `dSMAP_1d`, `log1p(prcp)`, `log1p(prcp_lag1)`, `log1p(API_7d)`, `log1p(API_14d)`, `log1p(API_30d)`, `log1p(days_since_rain)`, `APEI`, `VPD`, `VPD_3d_mean`, `srad`, `tmax`, `sin_doy`, `cos_doy`, `lst_imputed_mask` (fold-strict `mean`/`std` from `scalers.json`).
* **Optional Regularized `Static-FiLM` (8 POLARIS/Terrain Bands):** Conditioned via a bounded (`±15%` tanh) FiLM modulator with Gaussian noise (`0.15`), `Dropout2d(0.30)`, and high weight decay (`0.10`), disabled in `S1`/`S2`/`S3` controls and enabled in `S4` (`--use-static-film 1`).
* **Exact Porosity Upper Bound:** Raw `theta_sat` acts strictly as the deterministic physical saturation multiplier $\theta_{\text{phys}} = \theta_{\text{sat}} \cdot \sigma(\text{logit})$ (`0.0` porosity violations guaranteed by construction).

*Storage & RAM Note:* Keep the 8 static bands + pixel climatology cache on GPU/RAM (~5 MB) and read `dynamic_base.dat` / `lst_recon_4a.dat` in bounded 96-day slabs (`PixelZTemporalDataset`, safe within 9.7 GB WSL2 host RAM and 4 GB RTX 3050 A VRAM).

---

## 4. Model Architecture, Cloud Imputation & Two-Stage Training

### 4A. Cloud-Gap LST Reconstruction (3-Day Residual Conditional Diffusion / Rectified Flow)
* **Architecture & Target:** `176 × 288` Residual U-Net (bilinear/nearest upsampling + `3×3` conv, reflection padding) predicting `MODIS_LST − ERA5_Land_skt` using **10–20 step DDIM** (or 4-step Rectified Flow), conditioned on `ERA5-Land skt(t)`, 3-day masked Terra+Aqua `MODIS_LST(t-1, t, t+1)` + valid masks, `Daymet` (`srad`, `tmax`, `tmin`, `prcp`), `NDVI`/`EVI`, `POLARIS` (`Sand`, `Clay`), and `GLO-30` (`Elevation`, `Slope`, `TWI`). This symmetric context is a retrospective configuration; train/evaluate a separate past-only `t,t-1,t-2` configuration if near-real-time use is claimed.
* **Training & Ensembling:** Train via self-supervised synthetic cloud masking (copying real cloud masks onto clear-sky days) with Masked Huber + velocity/noise loss. At inference, draw a **5-sample ensemble** per day (~5–15 min total on RTX 4070) to output the **ensemble mean** (`LST_Day`, `LST_Night`, `DTR`) and **ensemble std-dev** (`lst_uncertainty`).
* **Baseline Check:** Compare against a fast 2-minute CPU LightGBM residual model on held-out synthetic cloud masks to confirm `RMSE` gains.

### 4B. SMAP Downscaling Backbone & Training Discipline (Residual Attention U-Net)
* **Architecture Tweaks:** Use a **Residual Attention U-Net** with **GroupNorm** (never BatchNorm), **bilinear (or nearest-neighbor) upsampling + `3×3` conv** instead of `ConvTranspose2d` to prevent checkerboard artifacts ([MERRA21C-ML](https://github.com/afahadabdullah/MERRA21C-ML)), and **2D Spatial Dropout (`Dropout2d` 0.15–0.20)** in decoder blocks to prevent station-pixel "bullseyes" ([PMC10690831](https://pmc.ncbi.nlm.nih.gov/articles/PMC10690831/)).
* **Optimizer & Stabilization:** Train with **`AdamW`** (`weight_decay = 1e-4`), **linear warmup + cosine LR decay**, **gradient clipping (`norm = 1.0`)**, and **Exponential Moving Average (`EMA`)** weights for validation and final checkpointing (`best.pt`), fixing random seeds per fold ([arXiv:2610.16816](https://arxiv.org/html/2610.16816); [MERRA21C-ML](https://github.com/afahadabdullah/MERRA21C-ML)).
* **Temporal-Context Ablation:** Keep the 30-band daily stack as the baseline. Compare it with a lightweight temporal branch encoding only pre-target inputs: preceding 3-hourly SMAP states and 7-/30-day daily dynamic sequences. Add event-aligned precipitation features only as a separate ablation. Do not expose future dates to a causal model; keep the symmetric LST/centered-NBAR configuration explicitly labeled retrospective.

#### Legacy Reference Control (`EXP-00 v1`, Audited & Superseded)

The original two-stage specification in [`step4b_handoff.md`](./step4b_handoff.md) (`exp00_res_attn_unet` with 30 globally standardized bands, 4-level `~150 km` RF, Stage 1 LGBM residual proxy + `0.15*(1-SSIM)`, and Stage 2 frozen encoder + strict `r2_9km >= 0.95`) was implemented and evaluated on Oklahoma. **Audit result:** all variants stalled at Fold-1 `ubRMSE = 0.0813–0.0876` (`R = 0.61–0.64`) because Stage 1 `delta_lgbm` learned static POLARIS county-border seam noise (`0.0929 -> 0.0946`), global `sm_surface` mixed SMAP regional soil-model biases with temporal signal, the ~150 km RF memorized static training-station patches, and `r2_9km >= 0.95` forced raw SMAP errors onto downscaled predictions.

#### Active Reference Control (`EXP-00 v2`): End-to-End `Pixel-Z` Downscaling

`EXP-00 v2` replaces the two-stage proxy pipeline with single-stage, end-to-end supervised training on random `32 × 32` non-water patches (D4 flip/rot90 augmentation + `20%` station dropout) using two compact architectures with **per-pixel `PixelGroupNorm`** (grid-size invariant, strictly causal/local):
1. **`LocalResAttnUNet` (`local_res_attn_unet`, `L=1`, `283,603` params, `0.60 GB` VRAM):** `1×1` pointwise `in_proj` (`25 -> 32`) + 2-level Residual Attention U-Net (`[32, 64]`, `Dropout2d(0.10)`, bounded RF) + pointwise residual skip `h + h0` + porosity-bounded head `theta_sat * sigmoid(logit)`.
2. **`HydroSTNet` (`hydro_st_net`, `L=14`, `263,359` params, `1.70 GB` VRAM):** `1×1` projection + 3-block causal dilated 1D-TCN (`dilations=[1, 2, 4]`, left-only zero padding, attention + latest-frame pool) + bounded-RF multi-scale local spatial CNN (`<= 15 km`) + porosity-bounded head.

* **Optional Regularized `Static-FiLM` (`StaticFiLMModulator`):** Injects static soil/terrain controls via bounded multiplicative/additive modulation (`±15%` tanh, `noise=0.15`, `dropout=0.30`, `wd=0.10`), capturing physical drainage/alluvial contrasts (`S4`) without POLARIS county seams.
* **Optional 2-Parameter Sensor-Physics Calibration Adapter (`SPCA`, `SensorPhysicsAdapter`):** Anchors unadapted volumetric predictions `theta_phys` at `(1, 0)` on dielectric probes (`ARM`, `USCRN`, `SOILSCAPE`) while applying learned `(scale_mp, shift_mp)` solely to heat-dissipation matric-potential probes (`CSI-229L` / `Campbell-229`). Always reports **both** `theta_phys` and calibrated `pred_cal`.
* **Single-Stage Composite Loss (`EndToEndDownscaleLoss`):**
  1. **Masked Station Fit:** `Huber(delta=0.04) + 0.5 * MSE` on `train_station_mask == 1` (`lambda_station = 1.0`, routing matric vs. dielectric targets through `SPCA` when enabled).
  2. **Detached Anomaly (`ubRMSE`) Fit:** `lambda_anom = 1.0` with per-station running bias `e_bar_i` (`momentum = 0.95`, refreshed periodically on full training grids).
  3. **Shift/Scale-Invariant 9 km Volumetric Consistency:** `lambda_9km_corr = 0.015` on `(1 - cos_sim(p_z, s_z)) + 0.25 * Huber(p_z, s_z)` between `pred_9km` and volumetric `smap_9km` (`min_pearson_r_9km = 0.80` for primary selection, plus optional `lambda_mass_raw` for strict `r2_9km` Pareto sensitivity checks).
  4. **Local Smoothness (`TV`):** `lambda_tv = 0.002` across adjacent land pixels.

#### Legacy Reference Control Detail (`EXP-00 v1` Specification)

Use the Step 4B handoff's specified **30 input bands** as the common reference: 17 daily dynamic bands, 5 Step 4A LST-derived bands, and 8 static bands. Keep `theta_sat` and the water mask available for physical constraints and masking, not as ordinary model inputs unless explicitly tested. Pad each `167 × 278` example to `176 × 288`, use the same fold-specific transformations/scalers, and score only the unpadded non-water core.

The control follows the handoff's two training stages: (1) dense proxy pretraining from a fold-controlled 1 km LightGBM/RF proxy against the SMAP L4 constraint, using residual prediction and `Huber + SSIM`; (2) sparse ISMN fine-tuning with masked station fit, 9 km re-aggregation consistency, station-centered anomaly loss, and porosity-boundary penalty. Preserve the proposed GroupNorm, bilinear upsampling plus convolution, decoder `Dropout2d`, AdamW, clipping, and EMA settings. Record exact parameter count, runtime, peak VRAM, seed, best validation epoch, and fold metrics so each alternative can be compared to this control.

Before calling EXP-00 a reproduced baseline, verify the Step 4B input file shapes/channel order, target timestamp and ISMN match policy, fold assignments, water/frozen masks, and that Stage 1 proxy generation does not use any held-out ground-station labels. Treat any change to target alignment or predictor availability as a dataset-version change, not an architecture improvement.

#### Stage 1 — Dense Pretraining (Learn 1 km Spatial Texture)
1. Aggregate the 28 non-SMAP dynamic/static covariates to 9 km and train LightGBM/Random Forest with conservative tree regularization (`max_depth` / `min_child_samples` tuned on 9 km spatial blocks) to prevent blocky step-function artifacts.
2. Apply the trained tree model to the 1 km covariates to generate a gap-free daily 1 km proxy map.
3. Pretrain the Residual Attention U-Net across all unpadded `167 × 278` non-water pixels/day to predict the **residual** ($\Delta\theta = \theta_{\text{proxy}} - \theta_{\text{SMAP\_L4}}$), applying occasional SMAP-channel dropout so the encoder cannot rely on an identity shortcut.
4. **Stage 1 Loss (`Huber + SSIM`):** Combine pixel-wise Huber loss with a weighted **SSIM (Structural Similarity)** term ([MDPI, Apr 2024](https://www.mdpi.com/2072-4292/16/8/1394)) to keep riparian, `TWI`, and soil-texture boundaries sharp and smooth tree-split staircasing.

#### Stage 2 — Sparse Fine-Tuning (Anchor to Ground Truth + Physics)
Freeze the U-Net encoder (or unfreeze only the deepest encoder block at `1e-6` LR) and fine-tune the GroupNorm + `Dropout2d` decoder (`1e-5` → `1e-6` cosine decay) against raw `G`-flagged, unfrozen ISMN training cells using year-stratified sampling (so 2015–2016 `SOILSCAPE` does not dominate 2020–2025 `ARM`/`USCRN`).

Use a **4-component composite loss** (computed on non-water cells inside the unpadded `167 × 278` core):
1. **Masked Huber Loss (Primary Station Fit):** Computed strictly on `mask == 1` pixels, normalized by active station count per day (`loss.sum() / mask.sum().clamp(min=1)`).
2. **Coarse-Scale Mean-Preserving Consistency Loss:** $\lambda_{\text{mass}} \cdot \text{Huber}(\overline{\theta}_{1\text{km}\to 9\text{km}}, \theta_{\text{SMAP\_L4}})$ across all 9 km footprints ([MPhy, 2026](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215)), anchoring unmasked cells to SMAP L4's regional water balance.
3. **Station-Centered Anomaly (`ubRMSE`) Term:** Penalize centered temporal residuals $((\hat{\theta}_{i,t} - \overline{\hat{\theta}}_i) - (\theta_{i,t} - \overline{\theta}_i))$ per training station alongside raw Huber loss so static micro-site offsets at the 18 `ARM` sites don't hurt spatial generalization.
4. **Physical Porosity Boundary Penalty:** Soft penalty $\lambda_{\text{bnd}} \cdot (\text{ReLU}(\hat{\theta} - \theta_{\text{sat}})^2 + \text{ReLU}(-\hat{\theta})^2)$ where $\theta_{\text{sat}} = 1 - \rho_b / 2.65$ from POLARIS Bulk Density ([PhySoilNet, 2024](https://www.researchgate.net/publication/386253814_PhySoilNet_A_deep_learning_downscaling_model_for_microwave_satellite_soil_moisture_with_physical_rule_constraint); [MPhy, 2026](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215)).

---

## 5. Validation, Diagnostics & Required Baselines

* **5-Fold Spatial Block Cross-Validation:** Group 1 km station cells (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`) into spatially separated `40 km × 40 km` blocks (`spatial_folds.npy`) so clustered probes (`SOILSCAPE`, `Stillwater` USCRN pair) never split across train and test folds. Inside each outer fold, use **Tune Spatial, Then Refit** (inner spatial validation fold for hyperparameter/epoch tuning, then refit on all 4 training folds; outer fold strictly locked).
* **Temporal & Climate-Regime Evaluation:** Report dry/wet/drought annual breakdowns across all 11 years on the 5-fold Spatial CV for all models, and run **full 10-year Leave-One-Year-Out CV (`2016–2025`, 16-day boundary embargo)** on Colab/RTX 4070 for the single winning finalist to rigorously test inter-annual climate non-stationarity.
* **Core Metrics (Strictly on Un-Imputed, Unfrozen Test Observations):** `ubRMSE`, `RMSE`, `Bias`, Pearson `R`, `r²`, pooled `R²`, and per-station non-SOILSCAPE median `R²` (`StMed R²`) / anomaly `R²` (`StMed Anom R²`).
* **Added-Value & Consistency Diagnostics:**
  * **Point-Scale Downscaling (`PSD1` & `PSD2`):** Evaluate `PSD1` (station temporal error variance reduction) and `PSD2` (daily spatial correlation across dense `SOILSCAPE` and `ARM` clusters) per [MPhy (2026)](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215).
  * **9 km Re-Aggregation Consistency & Map Hygiene:** Report Pearson `r_9km`, `R²_9km`, `RMSE_9km`, and `Bias_9km` between upscaled 1 km predictions (`theta_phys`) and original 9 km `SPL4SMGP` V8, `bullseye_jump_mean`, porosity violation rate, and visual sanity-map inspection (`Dry P10`, `Median P50`, `Wet P95`) verifying absence of POLARIS seams or station bullseyes.
  * **Sensor-Physics Separation (`SPCA`):** When `--use-spca 1` is active, report both unadapted `theta_phys` metrics (`report_phys`) and sensor-calibrated `pred_cal` metrics (`report_cal`) plus the learned `(scale_mp, shift_mp)` parameters.
* **Stratified Error Breakdowns:**
  * **SMAP Instrument Outage Windows:** Report metrics separately inside vs. outside SMAP brightness-temperature outage periods (June 19–July 23, 2019; Aug 6–Sep 20, 2022), when `SPL4SMGP` V8 runs as an open-loop land-surface model ([MDPI, 2026a](https://www.mdpi.com/2072-4292/18/19/3285)).
  * **Soil Texture, Cloud-Imputation & Winter:** Stratify by POLARIS clay % ([Tai et al., 2025](https://essd.copernicus.org/articles/17/4587/2025/)), `lst_imputed_mask` (`0` vs. `1`), and frozen/winter vs. warm-season periods.
* **Mandatory Baselines:** Evaluate **raw 9 km SMAP L4 (clean)**, **reproducible 5-fold `Pixel-Z` LightGBM (`1d` 25f and `14d` 50f)**, and **legacy `Stage 1 LGBM` / `EXP-00 v1`** on the exact same 5-fold CV splits.

### Fold 0 (`inner_val` Fold 1, `n = 32,875`) `EXP-00 v2` Screening Results (Verified)

| Variant | Fold-1 `ubRMSE` | `R` | Pooled `R²` | `StMed R²` | `StMean ubRMSE` | `9km_r` | `R²_9km` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw SMAP L4 (clean) | `0.0833` | `0.6207` | `+0.3618` | `0.5666` | `0.0617` | `1.000` | `1.000` |
| Legacy `EXP-00 v1` Stage 2 Best | `0.0813` | `0.641` | `—` | `—` | `—` | `~0.97` | `>=0.948` |
| `Pixel-Z` LGBM (`1d`, 25f) | `0.0732` | `0.7173` | `+0.4878` | `0.7341` | `0.0510` | `—` | `—` |
| `Pixel-Z` LGBM (`14d`, 50f) | `0.0720` | `0.7268` | `+0.5009` | `0.7430` | `0.0503` | `—` | `—` |
| **`S1`** `local_res_attn_unet` (L=1) | `0.0709` | `0.7353` | `+0.4933` | `0.7050` | `0.0523` | `0.8259` | `+0.4481` |
| **`S2`** `hydro_st_net` (L=14) | `0.0704` | `0.7398` | `+0.4957` | `0.7066` | `0.0518` | `0.8343` | `+0.4482` |
| **`S3`** `local_unet + SPCA` (`theta_phys` / `pred_cal`) | `0.0714` / **`0.0600`** | `0.7335` / **`0.8192`** | `+0.5242` / **`+0.6252`** | `0.7085` / **`0.7183`** | `0.0519` / **`0.0496`** | `0.8221` | **`+0.6687`** |
| **`S4`** `local_unet + Static-FiLM` | **`0.0658`** | **`0.7777`** | `+0.5193` | **`0.7112`** | `0.0512` | **`0.8644`** | `+0.5354` |
| **`S5`** `local_unet` Strict 9km Pareto (`lambda_mass_raw=2.0`) | `0.0713` | `0.7317` | `+0.5248` | `0.6961` | `0.0527` | `0.8391` | `+0.5907` |

---

## 6. Experiment Contract and Shared Implementation Rules

### 6.1 Data and evaluation gates

1. **Freeze the target definition first.** Resolve the `12–14 UTC` export filter versus the nominal `12:30 UTC` target, inspect actual SMAP image timestamps/product temporal support, and make the ISMN nearest-reading versus window-average choice once for the benchmark. Do not tune the target definition against test scores.
2. **Publish two availability tracks if needed.**
   * **Retrospective mapping:** may use the current symmetric LST reconstruction and centered/composited vegetation features, but must label their temporal support and not claim real-time availability.
   * **Causal/as-of-time mapping:** every input must have been available by the prediction timestamp. Rebuild same-day weather/rain and LST/vegetation inputs as needed; changing only the date label is insufficient.
3. **Keep evaluation identical:** use the same spatial folds, train-only scalers, station quality/frozen masks, dates, and held-out locations for all model comparisons. Tune hyperparameters only using training/validation data within each outer fold. Preserve the Mesonet and COSMOS sources as untouched external checks, where their data contracts permit.
4. **Report paired metrics:** `ubRMSE`, RMSE, bias, Pearson `R`, 9 km consistency, station/network-level metrics, and uncertainty across folds/seeds. Also report subgroup performance by network, season/frozen status, soil texture, and SMAP outage periods.
5. **No silent model complexity wins (Locked Promotion Gate):** Screen candidates on **Fold 0 + Fold 1** first (must beat `EXP-00` on both folds), then run full 5-fold CV and promote only if mean held-out `ubRMSE` improves by **≥ 0.0015 m³/m³** (or **≥ 3% relative**) on **≥ 4/5 folds** with no material degradation in `|Bias|` (`> 0.003`), 9 km re-aggregation $R^2$ (`> 0.01`), or any individual network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`).

### 6.2 Shared code and artifact pattern

Implement one reference training/evaluation path and make architecture variants selectable components, not copied notebooks with drifting preprocessing. Reuse the Step 4B memmap/channel metadata and fold loaders where verified. Cache derived inputs (hourly rainfall windows, HLS features, graph edges) separately with source/version/time-support metadata; never overwrite the existing 30-band baseline arrays. Save fold-specific scalers, model/config, seed, feature manifest, checkpoints, and per-station predictions/metrics for every run. Add optional dependencies such as a graph library only if the graph experiment is chosen.

---

## 7. Candidate Experiments

### EXP-01 — Event-Aligned Precipitation Features (high priority, low-to-medium effort)

**Question:** Does rainfall timing add information beyond daily Daymet precipitation, `prcp_lag1`, API, and `days_since_rain`?

**Implementation**

1. Verify the prediction timestamp and the source rainfall accumulation intervals, then ingest **NOAA NCEP Stage IV (~4 km hourly radar+gauge QPE)** (selected over coarser ~11 km ERA5-Land/IMERG and un-harmonized raw MRMS for highest 2015–2025 Oklahoma precipitation accuracy and RFC quality control).
2. For each target time `t`, calculate accumulations over `[t−6 h,t]`, `[t−24 h,t]`, and `[t−72 h,t]`, respecting source interval bounds, missing-data/quality flags, and UTC boundaries. Store per-window coverage/validity indicators; do not treat unavailable intervals as zero rainfall.
3. Keep the existing Daymet channels in place. Add each window first as a separate, interpretable feature ablation; apply training-fold-only scaling/transforms.
4. Compare EXP-00 + each rainfall window and a combined-window variant on the same station/date folds. Check event-stratified skill around rain and dry-down periods.

**Interpretation constraint:** hourly reanalysis/satellite rainfall supplies temporal detail but is much coarser than the 1 km grid. It must not be presented as 1 km observed rainfall. Any downscaled rainfall field would be a separate experiment requiring independent validation.

### EXP-02 — Causal Temporal Convolution Branch (highest-priority architecture experiment)

**Question:** Does learning from short history outperform engineered lag/API summaries?

**Input design:** Export recent SMAP L4 3-hourly frames ending at or before `t` (the current collection filter is not sufficient for a full history); use preceding 7- and 30-day sequences for daily weather and available LST inputs. Exclude same-day full-day summaries if their accumulations/availability extend past `t`. Carry observation-validity masks and time offsets with sequence values. Test 7-day and 30-day histories separately before combining them.

**Architecture:** Keep the spatial U-Net as the backbone. At the encoder bottleneck, reshape each spatial location's history to `[time, channels]` and encode it with a small causal 1D temporal convolution stack (shared weights across locations). Project its output to a compact feature map and concatenate it with the U-Net bottleneck before decoding. The baseline 30-band current-date path remains unchanged. Initialize the added branch conservatively and train it jointly with the same station, mass-consistency, anomaly, and boundary losses.

**Ablations:** (a) existing engineered features only (EXP-00); (b) preceding SMAP sequence only; (c) daily weather/LST sequence only; (d) both sequences; (e) add EXP-01 rainfall windows. Do not start with the full combination if the single-source tests show no benefit.

### EXP-03 — Temporal Transformer Branch (medium priority)

**Question:** Does temporal attention capture useful long/short lag interactions beyond the smaller convolutional branch?

**Architecture:** Reuse EXP-02's exact input tensors, cutoff rules, missingness masks, spatial U-Net, loss, folds, and output head. Replace only the temporal convolution with a compact pre-normalized Transformer encoder operating over time at each U-Net bottleneck location. Start with a small configuration (for example 2 encoder blocks and 4 attention heads); use learned/encoded relative time offsets and a causal attention mask. Avoid global attention over all `167 × 278` pixels. Cache or recompute sequence features with a bounded spatial tile/batch size.

**Comparison rule:** First compare to EXP-02 with matched data and similar parameter count. Only test larger width/depth if the compact version consistently beats EXP-00 and EXP-02 on held-out stations. Report parameter count, memory, runtime, and fold variance; a lower training loss alone is not evidence for the transformer.

### EXP-03S — Spatial Transformer at the U-Net Bottleneck (optional)

This isolates spatial self-attention from temporal sequence learning. Keep the 30-band inputs and U-Net encoder/decoder; tokenize only the downsampled bottleneck feature map and add one or two compact Transformer blocks with 2D positional information before decoding. Do not tokenize all `167 × 278` input pixels for global attention. Compare against EXP-00 with a parameter-matched convolutional bottleneck block, identical loss and folds. Promote this variant only if it improves held-out spatial-block results without erasing fine-scale texture or worsening runtime substantially.

### EXP-04 — Prithvi-EO-2.0 HLS Feature Encoder (foundation-model experiment)

**Question:** Do pretrained multi-temporal optical representations improve 1 km soil-moisture predictions beyond NDVI/EVI and the existing covariates?

**Candidate:** Start with the smaller [Prithvi-EO-2.0-100M-TL](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL), not the 300M/600M variants. Its published input is six HLS bands—Blue, Green, Red, Narrow NIR, SWIR 1, SWIR 2—and its pretraining is on multi-temporal HLS imagery. It is not a drop-in replacement for the project's 30-band feature stack or a soil-moisture model.

**Implementation**

1. Confirm HLS data access, licensing, date coverage, cloud/quality flags, CRS, reflectance scaling, and acquisition-time support for the chosen evaluation dates. Use only the same target dates available to all compared models.
2. Generate temporally ordered, georeferenced HLS patches using the official model input conventions. Preserve per-band cloud/validity masks and dates. For causal runs, exclude acquisitions or composite support not available by the target time; otherwise label the experiment retrospective.
3. Run the pretrained encoder on overlapping tiles using its official TerraTorch configuration; spatially pool/aggregate encoder feature maps onto the exact 1 km model grid and cache them. Verify alignment with known grid coordinates before training.
4. First **freeze the encoder** and train a small feature projection/fusion layer with the reference U-Net decoder and the same Stage 2 losses. Fuse at one or more matching encoder scales; keep the original 30 bands available.
5. Compare against (a) EXP-00; (b) EXP-00 plus raw/standard HLS-derived inputs with a randomly initialized equivalent fusion head; and (c) frozen pretrained Prithvi features. This separates benefit from extra optical data from benefit due to pretraining.
6. Only if frozen Prithvi features improve outer-fold results, try partial fine-tuning of the last encoder block or small adapters at a lower learning rate. Full fine-tuning is not the first experiment because station supervision is sparse.

**Evidence caution:** IBM's [soil-moisture GFM study](https://research.ibm.com/publications/soil-moisture-estimation-with-geospatial-foundation-models-and-satellite-imagery) demonstrates a closely related setup using Sentinel-1/2 and Texas soil sensors, but reports its U-Net baselines while describing Prithvi fine-tuning as ongoing. Treat Prithvi benefit here as an open hypothesis.

### EXP-05 — U-Net with a Sparse Grid-Graph Residual Branch (high effort, exploratory)

**Question:** Do explicit spatial or terrain-connected relations add value beyond convolutional neighborhoods?

**Graph definition**

* **Nodes:** one node per valid non-water 1 km cell in the unpadded `167 × 278` grid. Keep the same cell index mapping used by rasters and station masks.
* **Base edges:** undirected 8-neighbor adjacency between valid cells, excluding edges across water and the domain boundary. Store a sparse `edge_index` once and test normalized GraphSAGE message passing as the simple graph baseline.
* **Optional terrain edges:** add a separately flagged, directed downslope/flow edge derived from the high-resolution DEM and aggregated to the 1 km grid. Keep these separate from local edges so their value can be ablated. Do not assume a static flow edge proves water transfer or impose it as a hard physical law.
* **Node inputs:** the U-Net's final full-resolution decoder feature vector (one vector per 1 km cell), selected static descriptors (elevation/slope/TWI/soil texture), and optionally its provisional soil-moisture estimate. Do not include station target values as node inputs.

**Spatial graph architecture and training:** Use the trained EXP-00 U-Net to produce a provisional prediction and final full-resolution decoder feature map. Project the decoder feature at each valid cell to one graph-node embedding, run two small residual GraphSAGE layers with a gated skip connection, and predict a bounded residual correction `delta_theta` per cell. Final output is `theta_unet + delta_theta`, clipped/penalized by the same physical bounds. Initialize the graph correction near zero. First freeze the U-Net and train the graph branch against the fold-specific Stage 1 proxy plus sparse Stage 2 station/mass losses; only consider joint fine-tuning of the last decoder block if the frozen correction is useful.

**Optional spatiotemporal extension (only after the spatial graph wins):** Build a short space-time graph at the U-Net bottleneck, not at full 1 km pixel resolution. Each node represents one bottleneck cell at one input time; connect spatial neighbors within each frame and connect the same cell to its immediately preceding frame with a directed causal edge. Use a short history (for example 7 daily steps); keep the 3-hourly SMAP history as a separate channel group or add it only in a later ablation. Apply shared message-passing layers and read out the target-time nodes to a residual map. This tests explicit spatial-plus-temporal propagation without constructing a graph over every cell for all 30 days. All sequence nodes and edges must obey the same as-of-time cutoff as EXP-02/03.

**Ablations:** (a) U-Net control; (b) local 8-neighbor graph correction; (c) local plus DEM-derived flow edges. Keep graph construction independent of labels and fold-invariant; compute all training losses only on training stations. Validate memory/runtime with one tile/day and sparse operations before full temporal training. Compare against a parameter-matched convolutional residual head so gains are not merely extra capacity.

**Leakage and risks:** station targets must never be node features or passed along edges. Message passing over covariates in held-out blocks is transductive; report this explicitly and optionally cut edges at outer-fold boundaries as a stricter inductive check. The regular grid already suits convolution; graph message passing may smooth away fine texture, and terrain links may encode an incorrect hydrologic assumption. This experiment is lower priority than temporal inputs or the pretrained HLS encoder unless diagnostic residuals show spatially connected errors.

### EXP-06 — Granite LST as a Step 4A Comparator (optional, separate track)

The [Granite Geospatial LST model](https://huggingface.co/ibm-granite/granite-geospatial-land-surface-temperature) is a possible alternative LST reconstruction method, not a soil-moisture predictor. Its documented training uses HLS and ERA5-Land over cities, which differs from this project's MODIS-based rural setting. Only test it against Step 4A on identical synthetic cloud masks and clear-sky held-out targets; evaluate day/night and multi-day gap performance before feeding any output into EXP-00. Keep it separate from Step 4B architecture comparisons until its LST gains and input availability are established.

### EXP-07 — Prithvi WxC / Granite WxC (not a direct SMAP candidate)

The [Granite WxC downscaling model](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling) is trained for weather/climate fields such as temperature and wind, not soil moisture. Do not use its output as a 1 km SMAP estimate. Consider it only in a distinct experiment that downscales an atmospheric covariate and validates that covariate against independent fine-resolution observations; without such reference data, omit it.

---

## 8. Run Order and Next Steps

1. **Gate A — Data contract (`DONE`):** SMAP `13:30 UTC` / `window_mean` locked, `ARM:Tyro` excluded (`135,771` clean obs verified), and `pixel_clim_stats.npz` built.
2. **Gate B — `EXP-00 v2` reference (`IN PROGRESS — Fold-0 Screen DONE`):**
   * Reproducible 5-fold `Pixel-Z` LightGBM (`1d`/`14d`) baselines and Fold-0 `S1–S5` screen completed.
   * **Immediate Next Steps:** Confirm combined **`S6` (`LocalResAttnUNet + Static-FiLM + SPCA`)** on Fold 0 `inner_val`, run full 5-fold CV (`--mode cv5`) on the winning variant (plus optional 5-fold `HydroSTNet` comparison), and lock Gate B diagnostics (`06_exp00_diagnostics.ipynb` + `gate-b-exp00-reference`).
3. **Screen inputs first:** run EXP-01 rainfall windows, then extend EXP-02 temporal convolution (building on `HydroSTNet` `S2` by adding pre-target 3-hourly SMAP and 7-/30-day weather sequences).
4. **Screen Transformer variants:** run EXP-03 with the same sequence as EXP-02; run EXP-03S separately to isolate spatial attention at the bottleneck.
5. **Foundation model:** run EXP-04 if HLS access and temporal alignment are feasible; begin frozen, then selectively fine-tune only if justified.
6. **Graph experiment:** run EXP-05 after the U-Net residual diagnostics are available; begin with the spatial local-edge graph, then test terrain edges. Attempt the short spatiotemporal graph only if the spatial graph adds value.
7. **Separate LST/weather experiments:** EXP-06 and EXP-07 do not enter the main soil-moisture leaderboard unless they produce independently validated inputs.
8. **Finalist confirmation:** rerun only the strongest one or two candidates with multiple seeds and the rolling-origin/contiguous-year evaluation. Select based on consistent held-out station performance, uncertainty, calibration/bias, subgroup robustness, and coarse-scale consistency—not one best fold.
