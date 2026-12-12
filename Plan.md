# Thesis Experiment Plan: SMAP 9 km to 1 km Soil Moisture Downscaling

## Purpose and Status

This document defines the Step 4B downscaling design contract and candidate experiment roadmap. **Current status:**
* **Gate A (`downscale` v2 data contract) is COMPLETE and verified:** `3,929` daily frames (`2015-03-31`–`2025-12-31`), `167 × 278` `EPSG:32614` grid, verified SMAP `13:30 UTC` (`[12:00, 15:00]` UTC `window_mean`) alignment, `135,771` clean station-days (`126,623` pixel-days) excluding dead `ARM:Tyro`, dead `SOILSCAPE` nodes, `PBO_H2O`, and `COSMOS`, plus unsupervised per-pixel climatology (`pixel_clim_stats.npz`).
* **Legacy `EXP-00 v1` (two-stage Stage 1 LGBM proxy + 30-band full-grid U-Net) is AUDITED & SUPERSEDED:** Stage 1 `delta_lgbm` learned static POLARIS county-border seam noise (`0.0929 -> 0.0946` 5-fold `ubRMSE`) and all Stage 2 variants stalled on Fold 1 (`ubRMSE = 0.0813–0.0876`, `R = 0.61–0.64`) due to static fingerprinting, global `sm_surface` soil-bias confounding, and strict `r2_9km >= 0.95` enforcement. Legacy v1 artifacts remain untouched under `Outputs/Step4B/exp00/` and `Checkpoints/Step4B/exp00/`.
* **`EXP-00 v2` (End-to-End `Pixel-Z` Downscaling) is IMPLEMENTED, VERIFIED (`113/113` tests), and LOCKED as Champion (`cv5_film_spca_sfam`):** 5-fold pooled `ubRMSE = 0.0683`, `RMSE = 0.0685`, `Bias = +0.0052`, `R = 0.7690`, `R² = +0.5839`, `StMed R² = 0.7121` (`~349.3s` / `5.8 min` per fold on RTX 3050 A).
* **`EXP-01` (NOAA MRMS 1 km QPE `06H`/`24H`/`72H`) is IMPLEMENTED and FAILED Promotion Gate:** `mrms_all/cv5` achieved 5-fold `ubRMSE = 0.0679` (`ΔubRMSE = +0.0005` vs `EXP-00 v2`, `R² = +0.5889`, improved `3/5` folds, below the `0.0015` / `4/5` gate).
* **`EXP-02` (`local_res_attn_unet_tcn`, 14-day `hydro_core` dual-fusion causal TCN) is IMPLEMENTED (`133/133` tests) and TERMINATED EARLY after Fold 0:** Fold 0 (`n = 18,206`) yielded `cal_ubRMSE = 0.0761` vs. `0.0762` for `cv5_film_spca_sfam` (`ΔubRMSE = +0.0001`, far below the `0.0015` promotion gate) at **`4.32×` the runtime** (`1,510.5s` / `25.2 min` vs. `349.3s`). `EXP-00 v2` (`cv5_film_spca_sfam`) remains the locked champion.
* **`EXP-04` (`dual_film_kge_prior`) is IMPLEMENTED and FAILED promotion:** On all `135,771` matched held-out station-days, `pred_cal` pooled `ubRMSE = 0.07355`, `R² = +0.5177` versus champion `0.06829`, `+0.5839`; it regressed `4/5` folds. It did improve 9 km consistency (`R²_9km = 0.7794` vs. `0.7517`), but that did not offset materially worse point-scale skill. The champion remains locked; see the champion-only audit in [10_champion_error_diagnostics.ipynb](./notebooks/visualization/10_champion_error_diagnostics.ipynb).
* **Pixel-day-averaged target ablation is COMPLETE and NOT PROMOTED:** The champion backbone was retrained with station observations averaged within sensor-family profiles, then equal-weight profile means used as one pixel-day target. Five-fold mean pixel-day `ubRMSE` was `0.06578 ± 0.00494` vs. `0.06582 ± 0.00459` for the locked champion (`Δ = -0.00004`); calibrated station `ubRMSE` was `0.06808 ± 0.00554` vs. `0.06814 ± 0.00560` (`Δ = -0.00006`). Neither metric met the `0.0015` / `3%` improvement threshold on any fold (`0/5` qualifying); there were also absolute-bias regressions, 9 km consistency regressions, and an ARM bias regression. The locked `cv5_film_spca_sfam` champion remains unchanged. See the [pixel-day comparison report](./Outputs/Step4B/exp00_v2/pixel_day_average/cv5/pixel_day_average_report.md) and [full Step 4B diagnostics](./Outputs/Step4B/exp00_v2/pixel_day_average/cv5/eval_4b_report.json).
* **Champion temporal holdout is COMPLETE (supplementary, not a promotion test):** Train `2015-03-31`–`2024-12-31`, test once on 2025 (`n = 9,626`, 34 non-SOILSCAPE StMed stations): calibrated `ubRMSE = 0.05914`, `R² = 0.6497`, `Bias = +0.0066`, `StMed R² = 0.6987`, `R_9km = 0.8742`. Because every test station was seen in training, this is interannual generalization at known sites; it is not comparable to the spatial-CV headline (see §8.4).
* **Static-bias, headroom and station-sensitivity diagnostics are COMPLETE** ([`11_static_bias_diagnostics.ipynb`](./notebooks/visualization/11_static_bias_diagnostics.ipynb), [`12_station_removal_sensitivity.ipynb`](./notebooks/visualization/12_station_removal_sensitivity.ipynb)): current static and climatology features cannot predict station bias out of fold, and the champion is mildly over-dispersed rather than tail-compressed. §8.4 lists the consequences, which supersede the bias- and tail-targeted parts of §8.1–§8.3. A nested out-of-fold blend screen (§8.4.4) finds that only an **anomaly-only** U-Net/LGBM blend gives a robust gain (`ΔubRMSE = −0.0015`, CI `[−0.0022, −0.0008]`, `4/5` folds improved). This is the starting point for `EXP-05A`.
* **`EXP-03` (Spatial Transformer at the U-Net Bottleneck) is ABANDONED:** Post-`EXP-02` error anatomy diagnostics ([`09_error_anatomy_and_bottlenecks.ipynb`](./notebooks/visualization/09_error_anatomy_and_bottlenecks.ipynb)) proved that `85.7%` of temporal residual variance is strictly local (`1 km`), with pairwise residual correlation dropping to `r = 0.10–0.15` at `30–120 km`.
* **Revised Plan of Action (`EXP-04`–`EXP-09`) is DOCUMENTED (Section 8):** These are hypotheses and staged candidates, not validated gains. The champion-only support/error audit and post-`EXP-04` experiment priorities are in §8.3. All candidates retain a **strictly satellite/weather-only inference contract (zero ground soil moisture stations as model inputs)** and strict NLCD urban masking for any spatial expansion.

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
* **Temporal & Climate-Regime Evaluation:** Report dry/wet/drought annual breakdowns across all 11 years on the 5-fold Spatial CV for all models. For the locked `cv5_film_spca_sfam` champion, use a single temporal holdout: train on `2015-03-31`–`2024-12-31`, then test once on `2025-01-01`–`2025-12-31`; do not cross-validate or tune on the 2025 test period.
* **Core Metrics (Strictly on Un-Imputed, Unfrozen Test Observations):** `ubRMSE`, `RMSE`, `Bias`, Pearson `R`, `r²`, pooled `R²`, and per-station non-SOILSCAPE median `R²` (`StMed R²`) / anomaly `R²` (`StMed Anom R²`).
* **Error-Decomposition Reporting (mandatory for every candidate from `EXP-05A` onward):** Alongside the headline, report (a) the between-station / within-station MSE split, (b) within-station `ubRMSE` (the component a 1 km dynamic model can realistically change, §8.4), (c) pixel-cluster bootstrap 95% CIs for Δ vs. champion (SOILSCAPE counted as one cluster), and (d) a per-station **do-no-harm table** listing stations whose calibrated SSE exceeds raw 9 km SMAP SSE. Post-hoc station-removal curves (notebook 12) are sensitivity diagnostics only and must never be used to select stations or report performance.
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

1. Verify the prediction timestamp (`13:30 UTC` overpass midpoint) and the source rainfall accumulation intervals, then ingest **NOAA MRMS 1 km (`0.01° × 0.01°`) QPE (`06H`, `24H`, `72H` ending at `13:00 UTC`)**:
   - **MRMS v11 (`2015-03-31`–`2020-10-14`):** `GaugeCorr_QPE_{06H,24H,72H}` from Iowa Environmental Mesonet (`mtarchive.geol.iastate.edu`) with `RadarOnly_QPE_*` fallback.
   - **MRMS v12+ (`2020-10-15`–`2025-12-31`):** `MultiSensor_QPE_{06H,24H,72H}_Pass2` from NOAA Open Data Dissemination (`noaa-mrms-pds.s3.amazonaws.com`, IEM mirror) with `Pass1` / `RadarOnly_QPE_*` fallback.
   - Track per-day `source_tier` (`0=missing`, `1=primary`, `2=fallback`) and run an explicit `v11 → v12` continuity audit across `2020-10-15` (and report `by_mrms_era` in diagnostics).
2. For each target day `t` (`13:00 UTC` cutoff, strictly `<= 13:30 UTC`), store `mrms_prcp_{6h,24h,72h}` and binary validity indicators `mrms_valid_{6h,24h,72h}`. Leave missing days and MRMS negative sentinels (`-3.0`/`-1.0`) strictly as `NaN` (`mrms_valid_* = 0.0`); never treat unavailable intervals as zero rainfall.
3. Keep the existing Daymet channels in place in a zero-overwrite versioned sidecar cache (`Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip/`). Add each window first as a separate, interpretable feature ablation (`+6h`, `+24h`, `+72h`, `+all`); apply training-fold-only `log1p` mean/std scaling to `mrms_prcp_*` while keeping `mrms_valid_*` unscaled in `[0, 1]`.
4. Compare `EXP-00 v2` (`cv5_film_spca_sfam`) + each rainfall window and a combined-window variant on the same station/date folds (screening Fold 0 + Fold 1 first before 5-fold CV). Check event-stratified skill around rain and dry-down periods (`by_rain_regime`, `by_heavy_rain`, `by_mrms_era`).

**Interpretation note:** MRMS 1 km QPE matches the `EPSG:32614` 1 km target grid directly without 4× spatial upsampling, while remaining a radar+gauge QPE product subject to radar-beam/gauge-density uncertainty and the `2020-10-15` `v11 → v12` algorithm transition.

### EXP-02 — Causal Temporal Convolution Branch (highest-priority architecture experiment)

**Question:** Does learning from short history outperform engineered lag/API summaries?

**Input design:** Export recent SMAP L4 3-hourly frames ending at or before `t` (the current collection filter is not sufficient for a full history); use preceding 7- and 30-day sequences for daily weather and available LST inputs. Exclude same-day full-day summaries if their accumulations/availability extend past `t`. Carry observation-validity masks and time offsets with sequence values. Test 7-day and 30-day histories separately before combining them.

**Architecture:** Keep the spatial U-Net as the backbone. At the encoder bottleneck, reshape each spatial location's history to `[time, channels]` and encode it with a small causal 1D temporal convolution stack (shared weights across locations). Project its output to a compact feature map and concatenate it with the U-Net bottleneck before decoding. The baseline 30-band current-date path remains unchanged. Initialize the added branch conservatively and train it jointly with the same station, mass-consistency, anomaly, and boundary losses.

**Ablations:** (a) existing engineered features only (EXP-00); (b) preceding SMAP sequence only; (c) daily weather/LST sequence only; (d) both sequences; (e) add EXP-01 rainfall windows. Do not start with the full combination if the single-source tests show no benefit.

**Outcome (Terminated Early after Fold 0):** Implemented `LocalResAttnUNetTCN` (`local_res_attn_unet_tcn`, `309,646` params) using 14-day daily `hydro_core` sequences (`v2_raw_fp16.dat`, `dual` zero-initialized fusion) on top of the locked `cv5_film_spca_sfam` champion, and evaluated Outer Fold 0 (`n = 18,206`). Training was terminated after Fold 0 because the 14-day TCN branch delivered virtually no accuracy gain over the `L=1` champion while increasing wall-clock runtime by **`4.32×`** on the RTX 3050 A ([`exp02_ablation_report.md`](./Outputs/Step4B/exp02/exp02_ablation_report.md)):

| Variant (Outer Fold 0, `n=18,206`) | `cal_ubRMSE` | `RMSE` | `Bias` | `R` | `R²` | `StMed R²` | `R²_9km` | Wall Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `EXP-00 v2` (`cv5_film_spca_sfam`, `L=1`) | `0.0762` | `0.0762` | `-0.0003` | `0.7347` | `+0.5266` | `0.7454` | `+0.7710` | `349.3s` (`5.8 min`) |
| `EXP-02` (`tcn_14d_hydro_core`, `L=14`) | `0.0761` | `0.0762` | `-0.0022` | `0.7337` | `+0.5269` | `0.7453` | `+0.7777` | `1,510.5s` (`25.2 min`) |

*Takeaway:* The existing day-`t` engineered lag/API/VPD/LST + `Pixel-Z` features already capture virtually all multi-day surface soil-moisture memory on this dataset; adding a 14-day 3D-TCN sequence branch does not justify >4× training cost.

### EXP-03 — Spatial Transformer at the U-Net Bottleneck (ABANDONED)

**Status: ABANDONED** (never implemented). Post-`EXP-02` error anatomy diagnostics ([`09_error_anatomy_and_bottlenecks.ipynb`](./notebooks/visualization/09_error_anatomy_and_bottlenecks.ipynb)) showed that **85.7% of within-station temporal residual variance is strictly local (`1 km`)**: pairwise station temporal residual correlation drops to `r = 0.15` at `30–50 km` and `r = 0.10` at `80–120 km`, and explicit 5-fold residual kriging across training stations only moved `ubRMSE` from `0.0683` to `0.0674` (`-0.0009`). Adding global/mesoscale spatial self-attention on the same 25-band input stack would therefore yield another `< 0.001` dead end.

### EXP-03T — Bottleneck Temporal Transformer (deferred / optional)

**Status:** **Deferred** because `EXP-02` showed 14-day daily sequences added `4.32×` runtime for `ΔubRMSE = +0.0001` over `EXP-00 v2`. If revisited later, it must build directly on **`EXP-00 v2` (`cv5_film_spca_sfam`)** using bottleneck-only (`H/4 × W/4`) sequence pooling to avoid 1 km 3D-tensor overhead, and be benchmarked directly against `EXP-00 v2`.

---

## 8. Post-`EXP-02` Error Anatomy Diagnosis & Revised Plan of Action (`EXP-04` – `EXP-09`)

Full diagnostic figures and tables are saved in [`notebooks/visualization/09_error_anatomy_and_bottlenecks.ipynb`](./notebooks/visualization/09_error_anatomy_and_bottlenecks.ipynb).

### 8.1 Root-Cause Error Audit Summary

1. **Exact MSE Variance Decomposition (`EXP-00 v2`, `cv5_film_spca_sfam`, $n = 135{,}771$, `ubRMSE = 0.0683`, `R² = +0.5839`):**
   $$\text{MSE}\;(0.0685^2) = \underbrace{0.0052^2\;(0.6\%)}_{\text{Global Bias}} + \underbrace{0.0439^2\;(\mathbf{41.1\%})}_{\text{Between-Station Static Bias}} + \underbrace{0.0200^2\;(\mathbf{8.6\%})}_{\text{Amplitude Mismatch}} + \underbrace{0.0483^2\;(\mathbf{49.7\%})}_{\text{Within-Station Temporal Pattern}}$$
   * **Oracle ceilings:** Solving between-station static bias alone yields `ubRMSE = 0.0523` (`R² = 0.7572`); solving both static bias and amplitude mismatch yields `ubRMSE = 0.0483` (`R² = 0.7928`).
   * **Concentrated station error:** The worst 15 stations account for **52.3% of total squared error**, driven primarily by static mean offsets even where temporal correlation is already strong ($R = 0.82\text{–}0.89$, e.g., `Mesonet:CHER` `bias = +0.111, R = 0.819`; `ARM:Ringwood` `mean_obs = 0.086, bias = +0.107, R = 0.815`; `ARM:Tryon` `bias = -0.089, R = 0.884`; `Mesonet:PAWN` `bias = -0.083, R = 0.861`; `ARM:Byron` `bias = -0.079`).
   * **`SOILSCAPE` single-pixel spread:** All 16 `SOILSCAPE` nodes fall inside a single 1 km cell (`row=149, col=16`), yet their `mean_obs` spans `0.101` to `0.346` (`BetweenBias_std = 0.0779`, 100% in Fold 0). Cell-averaging alone shifts `EXP-00 v2` `ubRMSE` from `0.0683` to `0.0667` (`R² = 0.6050`), though the primary benchmark remains locked to `n = 135,771` for parity.
2. **Temporal Residual Persistence & Spatial Locality (Why `EXP-01`, `EXP-02`, and `EXP-03` Stall):**
   * Within-station temporal residuals $e'_{i,t}$ exhibit multi-week persistence: **`r(1d) = +0.844`**, `r(3d) = +0.669`, **`r(7d) = +0.475`**, **`r(14d) = +0.328`**, **`r(30d) = +0.205`**. Daily precipitation timing (`EXP-01`) and 14-day local convolutions (`EXP-02`) do not fix multi-week water-balance drift.
   * **`85.7%` of temporal residual variance is strictly local (`1 km`)**: pairwise residual correlation drops to `r = 0.15` at `30–50 km` and `r = 0.10` at `80–120 km`.
   * **Seasonal winter-wheat phenology spike:** April is the worst month (`ubRMSE = 0.0767`, `R = 0.673`), followed by March (`0.0718`) and May (`0.0700`), compared to October (`0.0635`, `R = 0.819`), with a summer dry-down wet bias in July (`+0.0164`).
3. **Verified Code, Loss & Normalization Bottlenecks in `EXP-00 v2`:**
   * **`StaticFiLM` neutralization bug:** In [`src/thesis_sm/models/local_unet.py#L389-L393`](./src/thesis_sm/models/local_unet.py#L389-L393), `self.static_film(feat, x_static)` (already bounded to `±15%` with `0.15` noise and `0.30` dropout) is immediately passed into `self.head_norm(feat)` (`PixelGroupNorm`), which normalizes away channel-group shifts and scaling before `head_conv`.
   * **Extreme tail compression (SUPERSEDED by §8.4: calibration slope `obs ~ pred` is `0.89` within-station, i.e. mildly over-dispersed; the obs-binned pattern below is regression dilution):** Sigmoid saturation + `Huber(delta=0.04)` compresses dynamic range (`mean std_pred / std_obs = 0.933` vs. `0.988` for LGBM), causing `+0.067` bias on dry extremes (`obs <= 0.12`, `+0.035` within-station) and `-0.079` bias on wet extremes (`obs > 0.42`, `-0.040` within-station).
   * **`Pixel-Z` regional dryness erasure & U-Net/LGBM complementarity:** `Pixel-Z` removes `cm_sm_surface` (e.g., `CHER` has `cm_sm_surface = 0.13`, yet `Pixel-Z` + POLARIS predicts `0.28`). Meanwhile, `Pixel-Z LGBM 14d` beats `EXP-00 v2` on Folds 0, 2, and 4 and wins temporal `ubRMSE` at `41/62` stations (`WithinTemp = 0.0518` vs `0.0523`); a simple 50/50 blend of `EXP-00 v2` + `Pixel-Z LGBM 14d` immediately lowers 5-fold `ubRMSE` from `0.0683` to `0.0656` (`R²: 0.5839 -> 0.6175`, or `0.0653` / `R² = 0.6217` with `3d..90d` EWM features).
4. **Hard Information & Spatial Sample Ceilings:**
   * With ~36 independent training station pixels per fold and zero 1 km microwave/SWIR moisture observations, zero root-zone/ET fluxes, zero crop/land-cover maps, and zero subsurface soil hydraulics / `HAND`, existing 30-band features hit a hard information ceiling.
   * **Locked User Constraints:** (a) **No ground soil moisture stations as model inputs at inference time** (remote-sensing and gridded weather/reanalysis inputs only); (b) new GEE data sources are approved; (c) any geographic training expansion must **strictly mask urban/impervious areas** (e.g., via NLCD).

### 8.2 Revised Experiment Roadmap (Priority-Ordered, Design Only)

#### Tier 1 — Immediate Wins on Existing 30-Band Data (Target: `ubRMSE ~0.061–0.064`, `R² ~0.63–0.66`)

* **`EXP-04` — `PostNorm-DualFiLM` + Extreme-Preserving KGE/Tail Loss + Low-Rank Climate/Soil Prior:**
  * Move `StaticFiLM` **after** `head_norm` and split it into explicit **mean-offset** and **amplitude-scale** modulation heads.
  * Add a heavily regularized, low-rank (4–5 parameter) linear/pedotransfer prior on `[cm_sm_surface, cm_API_30d, sand_0_5, clay_0_5, twi_1km]` so regional aridity (`CHER`) is preserved without station fingerprinting.
  * Replace `Huber(0.04)` + saturating `sigmoid` with a **Kling-Gupta Efficiency (KGE) / variance-preserving MSE** + tail-weighted loss (`obs < 0.15` and `obs > 0.38`) and temperature-scaled/linear-clamped porosity head.
* **`EXP-05` — Hybrid GBDT + Local U-Net Residual Stacker with `3d..90d` Multi-Scale Memory (`SPCA-v2`):**
  * Exploit the proven `0.0683 -> 0.0653` (`+0.038 R²`) complementarity between tree models (`WithinTemp`, sharp regime splits, un-compressed tails) and `LocalResAttnUNet` (`Between`, 9 km consistency, spatial smoothness) by training the U-Net to predict the spatially regularized residual on top of a leak-free fold-OOF GBDT baseline enriched with `3d..90d` EWM memory and `SPCA-v2`.

#### Tier 2 — Breaking the 30-Band Information Ceiling via New GEE Data (Target: `ubRMSE ~0.052–0.058`, `R² ~0.68–0.74`)

* **`EXP-06` — Physics-Complete Water-Balance + MODIS SWIR/OPTRAM + Hydraulics/`HAND`/Crop Stack:**
  * **MODIS `MCD43A4` SWIR Bands 6 & 7 (500 m → 1 km daily):** Derive **OPTRAM STR** (`(1 − R_swir)² / (2 R_swir)`) and **NDMI/NMDI** for direct daily 1 km optical water absorption.
  * **SMAP L4 & ERA5-Land Water-Balance Fluxes (~10 km):** Add `SMAP L4` `sm_rootzone`, `sm_profile`, `land_evapotranspiration_flux`, `soil_temp_layer1`, latent/sensible heat fluxes, and `LAI`, plus `ERA5-Land` `swvl1/swvl2`, `wind_10m`, and `total_evaporation` to directly target 7–30 day drift (`r_lag14 = 0.33`).
  * **One-Time 30 m → 1 km Static Hydraulics, `HAND` & Land Cover:** Add `POLARIS` `om_mean`, `theta_s`, `theta_r`, `alpha`, `n`, and subsurface `clay_5_15`/`clay_15_30`; `MERIT Hydro HAND` (Height Above Nearest Drainage) to separate upland sand (`Ringwood`) from alluvial bottomland (`Byron`); and `USDA CDL` / `NLCD` crop/land-cover fractions (winter wheat, row crops, pasture, forest, plus urban/impervious mask) to target the March–May phenology error spike (`April ubRMSE = 0.0767`).
* **`EXP-07` — Sentinel-1 C-Band SAR Fusion (`COPERNICUS/S1_GRD`) with Irregular-Time Kalman-Gated U-Net:**
  * Ingest `Sentinel-1` `VV`, `VH`, `VH/VV` Radar Vegetation Index, and orbit-normalized backscatter anomalies / Soil Moisture Index (`10 m → 1 km`) to provide all-weather, cloud-penetrating 0–5 cm dielectric observations (critical because ~50% of days have cloud-imputed MODIS LST).
  * Fuse irregular 6–12 day SAR revisits using a **Continuous-Time Assimilation / Kalman-Gated U-Net** conditioned on `(latest S1_VV_anom, S1_VH_VV, days_since_S1)`.

#### Tier 3 — Differentiable Physics & Spatial Generalization

* **`EXP-08` — Differentiable 2-Layer Hydrological Water-Balance Layer (`δHydro-SM`):**
  * Embed a differentiable 2-layer water-balance model (5 cm surface + 100 cm rootzone driven by Daymet/MRMS `P`, VPD/srad/wind/NDVI `ET`, van Genuchten drainage, and a learnable Kalman update nudging toward SMAP L4 + Sentinel-1), with a compact neural pedotransfer net predicting bounded hydraulic parameters from POLARIS/`HAND`/CDL.
* **`EXP-09` — Self-Supervised Multi-Sensor Pretraining & Optional Rural-Only Multi-Region Expansion:**
  * Pretrain the 1 km backbone across all `46,426` unlabeled Northern Oklahoma pixels × `3,929` days via cross-modal masked reconstruction (`Sentinel-1` backscatter + `OPTRAM` SWIR + 9 km SMAP mass balance), then fine-tune only a low-capacity physical head + `SPCA`.
  * Optionally expand training data to rural stations across the rest of the Oklahoma Mesonet (~120 stations) / neighboring USCRN/SCAN sites while **strictly masking urban/impervious pixels via NLCD** and keeping the Northern Oklahoma 5-fold CV as the locked evaluation benchmark.

### 8.3 Champion-Only Error Audit & Revised Next Experiments

The independent [`10_champion_error_diagnostics.ipynb`](./notebooks/visualization/10_champion_error_diagnostics.ipynb) loads only the locked `cv5_film_spca_sfam` held-out predictions. It confirms the champion's main limitations and adds a measurement-support diagnosis:

* **Error is not a global-bias problem:** For `pred_cal`, global bias is `+0.0052`; exact pooled MSE decomposition assigns about `0.6%` to global bias, `41.1%` to between-station bias variance, and `58.4%` to within-station residual variance (the last component includes amplitude and temporal error).
* **One 1 km map value cannot fit multiple point probes in the same pixel-day:** Of `126,623` pixel-days, `6,468` (`5.1%`) contain multiple station profiles, with up to 15 profiles sharing a pixel-day. The physical prediction is identical across profiles at a given pixel-day. All 16 SOILSCAPE probes occupy one 1 km cell; across the saved 3,218 station-days their station means span `0.101`–`0.346 m³/m³`. The within-pixel target-variance component alone is about `0.0190 m³/m³` RMSE under station-row weighting. Keep station-day metrics as the locked benchmark, but report pixel-day aggregation and support sensitivity separately; do not claim a model can recover sub-pixel probe differences.
* **A global range/bias correction has little headroom:** Calibrated predictions have standard deviation `0.84×` the observed standard deviation; observed-dry cases (`obs <= 0.12`) have mean error `+0.067`, while observed-wet cases (`obs > 0.42`) have mean error `-0.079`. However, an intentionally optimistic affine calibration fit and scored on all held-out labels improves `pred_cal` ubRMSE by only `0.00042` (`0.06829` to `0.06788`); it is not a valid CV result, but indicates that a simple global rescaling is unlikely to meet the promotion threshold.
* **Residual persistence is descriptive, not an available predictor:** The existing champion audit finds strong lagged within-station residual correlation, but station residual history and station identity remain prohibited inference inputs. A residual model must prove out-of-location predictability from permitted gridded inputs before it is worth implementing.

**Revised execution order (supersedes §8.2 where it conflicts):**

1. **Close `EXP-04` as failed.** Do not continue its FiLM/loss/prior bundle or treat partial component runs as evidence that an individual change will promote.
2. **`EXP-05A` — Leakage-safe U-Net/Pixel-Z LGBM blend screen.** Select blend weights and EWM horizons only inside each outer training fold; freeze them and evaluate once on its untouched spatial test fold. Compare the simple blend against both components before implementing the more complex residual U-Net stacker.
3. **`EXP-10` — Residual observability gate.** Before training any residual corrector, generate residual targets from base predictions that excluded both each inner-held-out training block and the outer test fold. Use only deployment-available predictors and no station identifiers, station coordinates as lookup, or historical station residuals; score once on the outer fold. Proceed to a stacker only if this nested test shows generalizable residual skill.
4. **Stage `EXP-06` features instead of bundling them:** first test crop/land-cover phenology inputs against the March–May error peak, then evaluate SWIR and SAR feature groups separately. Preserve the champion and promotion gates, and continue treating the §8.2 performance ranges as hypotheses rather than expected outcomes.

### 8.4 Static-Bias & Headroom Diagnostics (Notebooks 11–12, Temporal Holdout) and Re-Prioritized Roadmap

Sources: [`11_static_bias_diagnostics.ipynb`](./notebooks/visualization/11_static_bias_diagnostics.ipynb) (summary JSON: `Outputs/Step4B/diagnostics/11_static_bias_diag.json`), [`12_station_removal_sensitivity.ipynb`](./notebooks/visualization/12_station_removal_sensitivity.ipynb), and the [temporal holdout report](./Outputs/Step4B/exp00_v2/temporal_holdout_sfam/temporal_holdout_train_2015_2024_test_2025/temporal_holdout_report.md). The findings below supersede §8.1–§8.3 where they conflict.

> [!WARNING]
> In notebook 11, `NEW_DIR` was auto-detected as the **temporal-holdout** run, not a post-norm FiLM candidate. The "new" rows in Sections A/D/E/F come from a model that trained on the same stations (2015–2024) it is scored on in 2025. Its `−0.0035` ubRMSE gain, and the nested "stack" that includes it, are **not** candidate or promotion evidence. Sections A–F are also restricted to the 2025 overlap (`9,626` rows, 33 pixel clusters), so they have low power. Repin `NEW_DIR` explicitly before reusing the notebook for a candidate.

#### 8.4.1 What the diagnostics establish

1. **Between-station bias cannot be learned from the current inputs.** Leave-fold-out prediction of station bias from static + climatology features has negative skill (`ExtraTrees R²_cv = −0.137`, permutation `p = 0.70`; ridge `−2.70`). Applying that predicted bias as a correction worsens ubRMSE (`0.0669 → 0.0696` ET, `0.0989` ridge). The `0.0522` "no station bias" oracle in §8.1 is therefore **not a reachable target** with the current 30-band stack. This explains why `EXP-04`'s FiLM, prior and loss bundle failed.
2. **Seeing the stations during training barely changes their bias.** The temporal-holdout model trained on every station for 10 years. Its 2025 station biases correlate `0.968` with the spatial-CV champion's (bias std `0.0343` vs. `0.0386`), and it corrects a similar share of the raw SMAP station offset (`0.71` vs. `0.685`). The spatial-extrapolation penalty is small, about `0.0035 m³/m³`. Most of the remaining error comes from information and representativeness limits, not from failing to transfer to unseen locations.
3. **The representativeness floor is large.** Within the single SOILSCAPE pixel, the variance of node means is `1.94×` the between-station variance of all other stations' means (node-mean std `0.073` vs. `0.052`). Station-mean differences of the size the model is penalized for occur routinely below 1 km.
4. **Tail compression does not hold up.** The calibration slope `obs ~ pred` is `0.92` pooled and `0.89` on within-station anomalies (champion), so predictions are mildly **over-dispersed**. The obs-binned "dry `+0.067` / wet `−0.079`" pattern is regression dilution. KGE, variance-preserving or tail-weighted losses push in the wrong direction, so they are retired.
5. **U-Net/LGBM complementarity is temporal, not static.** LGBM station biases correlate only `0.706` with the champion's. LGBM has better within-station ubRMSE (`Δ = −0.0033`, CI `[−0.0052, −0.0013]`) but worse total ubRMSE (`+0.0084`) because its between-station bias is larger (bias std `0.0555` vs. `0.0386`). On the 2025 subset, a nested 50/50 blend was neutral (`+0.0005`, CI `[−0.0036, +0.0040]`). The theoretical equal-weight **temporal-only** blend lowers within-station ubRMSE from `0.0494` to `0.0461`. This conflicts with the all-years `0.0683 → 0.0656` blend in §8.1(3); `EXP-05A` must settle it on all `135,771` rows.
6. **Topographic convergence predicts temporal failure.** `TWI` is the only feature with an FDR-significant association (normalized within-station error, Spearman `ρ = +0.51`, `q = 0.01`). Convergent and bottomland sites, where lateral redistribution and shallow groundwater matter, are tracked worst. No feature is significantly associated with station bias (best `q = 0.97`).
7. **The spring error peak is real.** After normalizing by monthly signal variance, April normalized error exceeds the other months by `+0.117` (CI `[+0.080, +0.155]`). This supports a crop/phenology input test.
8. **Error concentrates at a few stations, and the model harms some of them.** The top 10% of station-days carry `47.8%` of calibrated SSE, about the same as raw SMAP (`45.8%`). The top 7 stations carry `30.5%`. At some stations the champion's share of SSE is several times raw SMAP's: `Mesonet:CHER` `6.81%` vs. `1.02%`, `ARM:Tryon` `3.65%` vs. `1.14%`, `ARM:Ringwood` `4.48%` vs. `2.10%`. The Pixel-Z/static path is overriding a 9 km signal that was closer at these sites (consistent with the `CHER` dryness-erasure finding in §8.1(3)).
9. **Station-removal sensitivity is descriptive only.** All-station calibrated `StMed R² = 0.668` (62 stations, including SOILSCAPE, whose nodes have the lowest `r²`, `0.01–0.20`). Greedy removal raises it only because selection and scoring use the same data, so it must not be reported as performance.

#### 8.4.2 Implications for the experiment design

* **Retire architecture or loss changes aimed at between-station bias** (FiLM placement or variants, low-rank climate priors, KGE/tail losses, global affine rescaling). The evidence says current inputs hold no recoverable station-bias signal.
* **Realistic targets:** About `58%` of MSE is within-station. Tier-1 work on existing data should be judged mainly on **within-station ubRMSE**, with an honest pooled target of `≈0.065–0.067` (the `0.0015` gate), not `0.061–0.064`. Pooled targets below `~0.060` require new static information that first passes the observability gate below. The §8.2 Tier-2 ranges remain unvalidated hypotheses.
* **Any new static layer must prove it is predictive before it is used for training.**

#### 8.4.3 Re-prioritized execution order (supersedes §8.3 where it conflicts)

1. **`EXP-05A` — Decomposed U-Net/LGBM blend (cheap; existing OOF predictions only).** Take the long-term pixel mean from the U-Net. Blend only the anomaly component: `ŷ = μ̂_UNet(pixel) + w·a_LGBM + (1−w)·a_UNet`, where each model's anomaly is relative to its **own predicted** pixel climatology over training dates, which is available at deployment with no station data. Also compare against the plain blend and both components. Choose `w` and EWM horizons only inside each outer training fold, evaluate once per outer fold, and report the §5 decomposition and bootstrap CIs. Gate: pooled `ΔubRMSE ≤ −0.0015` on `≥ 4/5` folds, with within-station ubRMSE CI excluding 0. **The screen in §8.4.4 already shows the decomposed form is the only robust one** (`−0.0015`, CI excludes 0, but only `3/5` folds reach `−0.0015`). Next step: build the full-map version (pixel climatology taken from the predicted 1 km maps over training dates, not station-day means). Then try to strengthen the anomaly signal with a stronger LGBM anomaly model (`3d..90d` EWM memory, direct anomaly target) and season- or TWI-gated anomaly weights (`≤ 4` parameters, nested).
2. **`EXP-06-0` — Static-feature observability gate (diagnostic, no deep training).** One-time export of candidate statics (needs explicit user approval for any live GEE export): `MERIT Hydro HAND`, distance-to-stream, groundwater/water-table depth, `POLARIS` subsurface clay and van Genuchten parameters, and `USDA CDL` / `NLCD` fractions. Repeat notebook 11 Sections B and G on the leave-fold-out targets: station bias, normalized within-station error, and the champion-vs-SMAP do-no-harm gap. Promote a layer to training only if it shows positive CV skill with permutation `p < 0.05`. TWI's `ρ = 0.51` makes HAND and groundwater the priority hydrology layers.
3. **`EXP-06A` — CDL/phenology dynamic inputs** (April excess is confirmed). Test alone against the March–May normalized error, then add SWIR/OPTRAM as a separate group.
4. **`EXP-07` — Sentinel-1 SAR.** This is the only planned source of **dynamic 1 km moisture information**, so it is the main lever on the `58%` within-station share. Run it after `EXP-06A`. Keep the satellite/weather-only inference contract.
5. **`EXP-10` residual observability gate:** keep as specified in §8.3, but use within-station residuals only (station-bias residuals are shown to be unpredictable).
6. **Do-no-harm follow-up:** A *global* shrinkage toward the 9 km field was tested in §8.4.4 and **failed**: it was worse on every fold. A feature-gated version is worth trying only if `EXP-06-0` finds a deployment-available covariate that separates the 10 harmed stations (`CHER`, `node121`, `HECT`, `Tryon`, `Anthony`, `CARL`, `OILT`, `Ringwood`, …) from the rest. Otherwise drop it.
7. **Deferred:** `EXP-08` and `EXP-09` wait until `EXP-06-0` and `EXP-07` show which information sources carry signal. Rural multi-region expansion (`EXP-09`) is the only listed path that adds independent station pixels (currently about 36 per fold). It is the most direct test of whether between-station bias is sample-limited or representativeness-limited.

#### 8.4.4 Nested Blend / Shrinkage Screen on Existing OOF Predictions (no training)

Reproduce with `.venv/bin/python -m thesis_sm.eval.blend_screen` ([`blend_screen.py`](./src/thesis_sm/eval/blend_screen.py); writes `Outputs/Step4B/diagnostics/exp05a_blend_screen.json`). Inputs: all `135,771` matched held-out rows (62 stations, 45 pixels) from the champion `pred_cal` and the 5-fold `Pixel-Z LGBM 14d`. For each outer fold, weights are chosen on a `0.05` grid using the other four folds' rows only. CIs come from a 2,000-draw pixel-cluster bootstrap of `ΔubRMSE` vs. the champion.

| Candidate | Pooled ubRMSE | Within-station ubRMSE | ΔubRMSE [95% CI] | Folds improved / `≤ −0.0015` | Nested weights |
|---|---:|---:|---|:---:|---|
| Champion (`pred_cal`) | `0.06829` | `0.05232` | — | — | — |
| `Pixel-Z LGBM 14d` | `0.07081` | `0.05178` | `+0.0025` [`−0.0041`, `+0.0089`] | 3 / 3 | — |
| Plain blend `(1−w)U + wL` | `0.06614` | `0.05056` | `−0.0022` [`−0.0050`, `+0.0009`] | 3 / 3 | `w = 0.30–0.50` |
| Fixed 50/50 blend (§8.1 claim) | `0.06563` | `0.05022` | `−0.0027` [`−0.0063`, `+0.0011`] | 3 / 3 | fixed |
| **Decomposed (U mean + blended anomalies)** | `0.06677` | **`0.05031`** | **`−0.0015` [`−0.0022`, `−0.0008`]** | **4 / 3** | `w = 0.50–0.60` |
| Decomposed, fixed `w = 0.5` | `0.06670` | `0.05022` | `−0.0016` (per fold `−0.0019`, `−0.0002`, `−0.0025`, `−0.0013`, `−0.0019`) | **5 / 3** | fixed |
| Separate mean `v` + anomaly `w` | `0.06623` | `0.05031` | `−0.0021` (per fold `−0.0042`, `+0.0024`, `−0.0052`, `+0.0006`, `−0.0044`) | 3 / 3 | `v = 0.20–0.45` |
| Anomaly shrinkage `μ_U + s·a_U` | `0.06836` | `0.05240` | `+0.0001` [`−0.0001`, `+0.0003`] | 0 / 0 | `s = 0.95–1.0` |
| Shrink toward SMAP `S + k(U − S)` | `0.06867` | `0.05244` | `+0.0004` [`+0.0000`, `+0.0007`] | 0 / 0 | `k = 0.95–1.0` |

Conclusions:

* **The complementarity is real but sits in the anomalies.** Averaging LGBM and U-Net anomalies reduces within-station error on every fold. Mixing in LGBM's **mean level** gives larger gains on folds 0/2/4 and losses on folds 1/3. Which model has the better station mean is not predictable fold to fold, which matches §8.4.1(1). The headline `0.0656` from a fixed 50/50 blend is real on average, but its CI includes 0 and it depends on which stations fall in each fold, so it cannot be promoted.
* **Shrinkage has no headroom.** Neither shrinking anomalies nor shrinking toward SMAP helps; nested selection lands on `s, k ≈ 1`. The `0.89` within-station calibration slope is too small to exploit, and the 10 stations the champion harms cannot be fixed by a global pull toward 9 km.
* **Caveat:** the U-Net and LGBM out-of-fold predictions for the training folds came from models that saw the outer fold, so the scalar weight choice has a small indirect leak. Here the per-station prediction means stand in for each model's own pixel climatology. Both caveats must be removed in the full `EXP-05A` run before promotion is considered.
