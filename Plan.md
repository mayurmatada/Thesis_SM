# Thesis Experiment Plan: SMAP 9 km to 1 km Soil Moisture Downscaling

## Purpose and Status

This is a proposal for selecting and implementing the next Step 4B experiments; no experiment in this plan has been implemented or selected as the winner. The reference SMAP model is the Residual Attention U-Net described in Section 4B, [`step4b_handoff.md`](./step4b_handoff.md), and the concrete Gate A + `EXP-00` implementation runbook in [`EXP00_CHECKLIST.md`](./EXP00_CHECKLIST.md). That is a specification, not proof that a Step 4B training implementation exists: the modeling directory currently contains the Step 4A LST notebook, so the first implementation task must establish a reproducible Step 4B reference run on the **Retrospective primary track**.

The current objective, domain, input stack, ground-truth rules, and validation constraints are retained below as the shared experimental contract. All architecture comparisons must use the same target definition, data dates, masks, folds, and metrics unless an experiment explicitly tests a change in those inputs.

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
  * `Oklahoma Mesonet` (`CSI-229L`, 5 cm), `ARM` (18 stations), `USCRN` (`Stillwater_2_W`, `Stillwater_5_WNW`), and `SOILSCAPE` (20 nodes near `36.0°N, 98.6°W`, dropping dead nodes `node104`, `node109`, `node110`, `node113`).
  * All four networks are pooled into the `40 km × 40 km` spatial block CV (`spatial_folds.npy`) so every test fold evaluates strictly unseen spatial blocks while dramatically increasing domain-wide supervision (~125k+ pixel-days). Metrics are reported both pooled and **separately per network** (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`) so sensor-methodology differences (`CSI-229L` vs. dielectric probes) stay transparent.
* **Excluded Networks (Incompatible Footprint / Sensor Physics):**
  * `PBO_H2O` (GPS-IR interferometry, ~300 m footprint, ended ~2018) and `COSMOS` (`ARM-1`, `SMAP-OK`; cosmic-ray neutron probe, ~300–600 m footprint, ~15–70 cm sensing depth): **excluded from both training and validation** because their sensor methodology and spatial support differ fundamentally from 5 cm point probes.
* **Strict Preprocessing Constraints:**
  * **Zero ML Imputation on Targets:** Leave missing station dates as `NaN` so validation is never circular or inflated.
  * **Quality Filtering:** Keep only `G` (Good) ISMN flags; drop dead `SOILSCAPE` nodes (`node104`, `node109`, `node110`, `node113`).
  * **Frozen Soil & Snow Masking:** Mask out observations where **ISMN soil temperature `< 1–2°C`** (or `Daymet`/`ERA5-Land` indicates snow cover / sub-freezing soil) during Stage 2 training and core validation—dielectric probes under-read liquid water in frozen soil even when ISMN flags remain `G` (optionally report winter metrics separately).
  * **Spatial Aggregation:** Average co-located `G`-flagged stations falling inside the same 1 km `EPSG:32614` cell into one daily target value.
  * **Temporal Alignment:** Match ISMN observations to the verified SMAP timestamp/window selected above. The current [ground-data compilation notebook](./notebooks/data_processing/compile_ground_data.ipynb) selects the single reading closest to `12:30 UTC`; this differs from the intended three-hour-window average described in earlier notes. Treat the current compiled targets as nearest-observation targets. For the next target build, compare that baseline with a quality-filtered mean over the verified SMAP window (and report the time-offset distribution); select the target definition before model evaluation, not by whichever gives the best test score.
* **Domain-Wide Data Hygiene & Feature Scaling:**
  * **Permanent Water Mask:** Mask major Northern Oklahoma reservoirs (Kaw, Keystone, Oologah, Grand Lake) consistently across `POLARIS` (`NaN`s), `SPL4SMGP` (`-9999` fill values), and all 1 km inputs before normalization and before computing the 9 km mass-conservation loss.
  * **Daymet Leap-Year Calendar:** `Daymet V4 R1` omits December 31 on leap years (`2016-12-31`, `2020-12-31`, `2024-12-31`). The current processing code fills these dates using the midpoint of the preceding available day and following January 1; retain this explicit calendar-gap fill and do not generalize it into a blanket temporal interpolation rule.
  * **Heavy-Tail Transforms & Fold-Strict Standardization:** Apply `log1p(x)` to `prcp`, `prcp_lag1`, `API_*`, `days_since_rain` *before* computing per-channel `mean`/`std` strictly on each training fold's split ([arXiv:2610.16816](https://arxiv.org/html/2610.16816)), saving fold-specific scalers (`scalers_4b_v2.json`) so test-fold statistics never leak. Do **not** apply `log()` to POLARIS `ksat_0_5`, which is already stored in `log10(cm/hr)`.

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

*Storage & RAM Note (RTX 4070):* Store the 8 static bands once (~1.5 MB) and stream the 22 dynamic bands (~16 GB `float32`, ~8 GB `fp16`) from memory-mapped `.npy` or Zarr chunks rather than loading all 3,928 days into system RAM at once. Pull late-2025 granules directly from NASA Earthdata / NSIDC / ORNL DAAC if Google Earth Engine mirrors lag behind December 2025.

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

#### Reference Control (EXP-00): Residual Attention U-Net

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
* **Core Metrics (Strictly on Un-Imputed, Unfrozen Test Observations):** `ubRMSE`, `RMSE`, `Bias`, and Pearson `R`.
* **Added-Value & Consistency Diagnostics:**
  * **Point-Scale Downscaling (`PSD1` & `PSD2`):** Evaluate `PSD1` (station temporal error variance reduction) and `PSD2` (daily spatial correlation across dense `SOILSCAPE` and `ARM` clusters) per [MPhy (2026)](https://www.tandfonline.com/doi/full/10.1080/15481603.2026.2745215).
  * **9 km Re-Aggregation Consistency:** Report $R^2$ and RMSE between upscaled 1 km predictions and original 9 km `SPL4SMGP` V8.
* **Stratified Error Breakdowns:**
  * **SMAP Instrument Outage Windows:** Report metrics separately inside vs. outside SMAP brightness-temperature outage periods (June 19–July 23, 2019; Aug 6–Sep 20, 2022), when `SPL4SMGP` V8 runs as an open-loop land-surface model ([MDPI, 2026a](https://www.mdpi.com/2072-4292/18/19/3285)).
  * **Soil Texture, Cloud-Imputation & Winter:** Stratify by POLARIS clay % ([Tai et al., 2025](https://essd.copernicus.org/articles/17/4587/2025/)), `lst_imputed_mask` (`0` vs. `1`), and frozen/winter vs. warm-season periods.
* **Mandatory Baselines:** Evaluate **raw 9 km SMAP L4** and the **Stage 1 LightGBM 1 km proxy** on the exact same 5-fold CV splits (plus optional unseen Oklahoma Mesonet) to isolate Stage 2 U-Net gains.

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

## 8. Proposed Run Order and Selection

1. **Gate A — Data contract:** finalize timestamp/target alignment and choose retrospective versus causal track. If the causal contract is chosen, regenerate or exclude non-causal inputs before comparing architectures.
2. **Gate B — EXP-00 reference:** implement and reproduce the reference U-Net on the fixed folds; save predictions, station-level metrics, runtime, and config. Do not rank new architectures until this is stable.
3. **Screen inputs first:** run EXP-01 rainfall windows, then EXP-02 temporal convolution. These directly test the strongest physical hypothesis and are cheaper to interpret than a larger model.
4. **Screen Transformer variants:** run EXP-03 with the same sequence as EXP-02; run EXP-03S separately to isolate spatial attention at the bottleneck.
5. **Foundation model:** run EXP-04 if HLS access and temporal alignment are feasible; begin frozen, then selectively fine-tune only if justified.
6. **Graph experiment:** run EXP-05 after the U-Net residual diagnostics are available; begin with the spatial local-edge graph, then test terrain edges. Attempt the short spatiotemporal graph only if the spatial graph adds value.
7. **Separate LST/weather experiments:** EXP-06 and EXP-07 do not enter the main soil-moisture leaderboard unless they produce independently validated inputs.
8. **Finalist confirmation:** rerun only the strongest one or two candidates with multiple seeds and the rolling-origin/contiguous-year evaluation. Select based on consistent held-out station performance, uncertainty, calibration/bias, subgroup robustness, and coarse-scale consistency—not one best fold.

This plan intentionally leaves the winning architecture undecided. The next decision is which experiment(s) to implement after EXP-00 and the data-availability gates are confirmed.
