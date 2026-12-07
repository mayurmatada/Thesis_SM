# Step 4B Implementation Checklist: Gate A + `EXP-00` (`v2` Reference Baseline & Ablations)

This checklist tracks the execution of **Gate A** (v2 data contract) and **Gate B** (`EXP-00` reference models, baselines, and diagnostics) from [`Plan.md`](./Plan.md). Legacy `EXP-00 v1` (two-stage Stage 1 LGBM + 30-band full-grid U-Net) is preserved as the audited superseded baseline; **`EXP-00 v2`** (`Pixel-Z` end-to-end downscaling with `LocalResAttnUNet`, `HydroSTNet`, regularized `Static-FiLM`, and `SPCA`) is now the active Gate B track ready for final combined `Static-FiLM + SPCA` 5-fold CV.

---

## Locked Design Contract (Quick Reference)

| Dimension | Locked Decision |
| :--- | :--- |
| **Compute Strategy** | **3-tier portable**: 4 GB VRAM-safe by default on local **RTX 3050 A** (WSL2, Python 3.14; `S1/S3/S4` `0.60 GB`, `S2` `1.70 GB`), scales to local **RTX 4070 (12 GB)** when available, and reserves **200 Colab compute units/month** strictly for heavy jobs (e.g., final 10-year LOYO-CV or Prithvi extraction). |
| **Temporal Track** | **Retrospective primary track**: keep existing symmetric Step 4A LST (`lst_recon_4a.dat`, 3,929/3,929 days, 0 land NaNs) + `MCD43A4` 16-day BRDF / 11-day SavGol `NDVI_smooth`/`EVI_smooth`; explicitly declare temporal support in Methods. |
| **Ground Truth Pool** | **5 cm point probes only** pooled into 5-fold spatial block CV (`40 km × 40 km` blocks in `spatial_folds.npy`): **`Oklahoma Mesonet` (`CSI-229L`) + `ARM` + `USCRN` + `SOILSCAPE`** (`135,771` obs / `126,623` pixel-days, dropping dead `ARM:Tyro` and dead `SOILSCAPE` nodes `104, 109, 110, 113`). **Exclude `PBO_H2O`** and **`COSMOS`** completely. Separate `day_obs_diel` and `day_obs_mat` cell targets for co-located sites (`ARM:Pawhuska` vs. `Mesonet:FORA`). |
| **Data Contract** | **Non-destructive v2** alongside legacy `Data/Oklahoma/Compiled/` files: verified SMAP `13:30 UTC` (`window_mean` over `[12:00, 15:00]` UTC), fixed `ksat_0_5` scaler (`log_static_channels: []`), `NDVI_smooth`/`EVI_smooth`, and unsupervised per-pixel climatology cache (`pixel_clim_stats.npz`). |
| **Code Architecture** | Modular Python package + YAML configs under `src/thesis_sm/` (`models/`, `modeling/`, `eval/`) invoked via `thesis-sm` CLI (`build-pixel-clim`, `train-pixelz-lgbm`, `train-v2`, `eval-4b`). |
| **1 km ↔ 9 km Operator** | Masked **`9 × 9` km non-water block average** on the `167 × 278` 1 km UTM grid (shared across 9 km consistency loss and 9 km re-aggregation evaluation). |
| **Legacy v1 vs. v2 Baselines** | **Legacy `EXP-00 v1`** (Stage 1 LGBM + 4-level full-grid U-Net) **audited & superseded** (`ubRMSE = 0.0813–0.0876` on Fold 1). **Active tabular baselines:** reproducible 5-fold **`Pixel-Z` LightGBM** (`1d` 25f and `14d` 50f). |
| **`EXP-00 v2` Inputs & Backbones** | Zero-fingerprint **25 dynamic channels** (`10 Pixel-Z` anomalies + `15` fold-strict forcings), optional regularized **8 static `Static-FiLM`** (`±15%` tanh, `noise=0.15`, `dropout=0.30`, `wd=0.10`), exact porosity head `theta_sat * sigmoid(logit)`. Screened **`LocalResAttnUNet`** (`[32,64]`, `L=1`, `283.6K` params, `1×1` `in_proj` + `h + h0` skip, `PixelGroupNorm`) vs. **`HydroSTNet`** (`L=14` causal dilated TCN `[1,2,4]` + bounded-RF `<=15 km` spatial CNN, `263.4K` params). |
| **`EXP-00 v2` Training & Loss** | Single-stage end-to-end training on `32 × 32` non-water patches (D4 aug, `20%` station dropout, `Dropout2d(0.10)`). Composite `EndToEndDownscaleLoss`: `Huber(0.04) + 0.5*MSE` station fit (`1.0`) + detached station anomaly loss (`1.0`) + shift/scale-invariant volumetric 9 km correlation (`lambda_9km_corr=0.015`, `min_pearson_r_9km=0.80`) + `TV(0.002)`, plus `S5` Pareto comparator (`lambda_mass_raw=2.0`, `min_r2_9km=0.95`). |
| **Sensor Physics (`SPCA`)** | Optional 2-parameter `SensorPhysicsAdapter`: anchors unadapted physical `theta_phys` at `(1, 0)` on dielectric probes while learning `(scale_mp, shift_mp)` on heat-dissipation matric-potential probes (`CSI-229L` / `Campbell-229`). Always logs and evaluates **both** `theta_phys` and calibrated `pred_cal`. |
| **Inner Validation & Promotion** | Fold-0 `inner_val` (`train [2,3,4] -> eval Fold 1`, outer Fold `0` locked) screen `S1–S5` + `S6` (`FiLM + SPCA`), followed by full 5-fold CV (`--mode cv5`). Promote future branches (`EXP-01`+) only if mean `ubRMSE` improves by **≥ 0.0015 m³/m³** (or **≥ 3% relative**) on **≥ 4/5 folds** with no regression in `|Bias|`, 9 km consistency, or any network. |
| **Temporal Validation** | Annual dry/wet/drought year stratification on 5-fold Spatial CV for all models; **full 10-year Leave-One-Year-Out CV (`2016–2025`, 16-day boundary embargo)** on Colab/RTX 4070 for the single winning finalist. |

---

## Phase 0 — Gate A: Freeze Downscaling Data Contract

> **Safety Rule:** Never overwrite or delete existing Step 4A / base files in `Data/Oklahoma/Compiled/` (`dynamic_base.dat`, `lst_recon_4a.dat`, `scalers_4a.json`, `static_1km.npy`, `spatial_folds.npy`, `metadata.json`). Write all prepared downscaling outputs under `Data/Oklahoma/Compiled/downscale/`.

### 0.1 Verify SMAP L4 Timestamps & Ground-Target Alignment Policy
- [x] Write a small diagnostic CLI command `thesis-sm audit-timestamps --config configs/oklahoma.yaml` (in `src/thesis_sm/data/audit.py`) that:
  - [x] Inspects band descriptions across all `Data/Oklahoma/Satellite/Raw/SMAP_L4_smap_l4_*.tif` files (`2015–2025`) to verify exact UTC timestamps (confirming `13:30 UTC`, i.e., `SPL4SMGP` V8's `12:00–15:00 UTC` 3-hour time-averaged window) and checks for any days with 0 or >1 exported frames.
  - [x] Reads `Data/Oklahoma/Ground_SM/ISMN_ground_data.parquet` and `Data/Oklahoma/Ground_SM/mesonet_soil_moisture_derived.parquet` (filtering to `Mesonet`, `ARM`, `USCRN`, `SOILSCAPE` 0–5 cm, excluding `PBO_H2O`, `COSMOS`, and dead `SOILSCAPE` nodes).
  - [x] Compares two target-matching rules over the verified SMAP interval (`12:00–15:00 UTC`, center `13:30 UTC`):
    1. `nearest` to verified SMAP center (`13:30 UTC`, with max tolerance ±90 min), vs.
    2. `window_mean` of all QA-passing observations inside `[12:00, 15:00]` UTC.
  - [x] Prints and saves a JSON/Markdown diagnostic report (`Outputs/downscale/timestamp_audit.json`) showing valid pixel-days per network, time-offset quantiles (`P5/P50/P95`), and missing-day differences between the two policies.
- [x] **Decision Gate (Pre-Modeling):** Inspect `timestamp_audit.json` and lock `target_utc_time`, `overpass_window_utc`, and `ismn_match_policy` (`window_mean`) in `configs/oklahoma.yaml` *before* any model training or evaluation.

### 0.2 Build Canonical Downscaling Ground Targets & Fold-Strict Scalers
- [x] Update `configs/oklahoma.yaml` with:
  - [x] Verified `time.target_utc_time` (`"13:30"`), `time.overpass_window_utc` (`["12:00", "15:00"]`), and `time.ismn_match_policy` (`window_mean`).
  - [x] `ground.primary_networks: [ARM, USCRN, SOILSCAPE, Mesonet]` (pooling Mesonet with identical timestamp/window alignment before daily cell averaging).
  - [x] `ground.excluded_networks: [PBO_H2O, COSMOS]`.
  - [x] `compile.log_static_channels: []` (fixing the legacy `ksat_0_5` double-log clipping bug).
  - [x] `step_4b_dyn` using `NDVI_smooth` and `EVI_smooth` (0 land NaNs).
- [x] Implement `thesis-sm prepare-downscale --config configs/oklahoma.yaml` (in `src/thesis_sm/data/downscale_dataset.py`, non-destructive) to generate under `Data/Oklahoma/Compiled/downscale/`:
  - [x] `Data/Oklahoma/Compiled/downscale/valid_land_mask.npy` — `(167, 278)` `bool` mask excluding permanent water and 128 static border/shoreline NaN pixels.
  - [x] `Data/Oklahoma/Compiled/downscale/ground_train.dat` — `(3929, 167, 278)` `float32` memmap of daily unfrozen (`soil_temp_c >= 1.5°C`), snow-free (`swe == 0`, `snow_cover == 0`), QA-passing, cell-averaged 5 cm targets across `Mesonet + ARM + USCRN + SOILSCAPE` (`NaN` elsewhere; zero ML imputation).
  - [x] `Data/Oklahoma/Compiled/downscale/ground_station_obs.parquet` — per-station-day table `(time_idx, date, row, col, fold, network, station_id, sensor, soil_moisture, soil_temp_c, minutes_from_target)` for exact per-network / per-station / `PSD1` / `PSD2` evaluation.
  - [x] `Data/Oklahoma/Compiled/downscale/scalers.json` — fold-strict `mean`/`std` for folds `0..4` over the 30 bands (`log1p` on `prcp`, `prcp_lag1`, `API_7d`, `API_14d`, `API_30d`, `days_since_rain`; **no log transform on `ksat_0_5`**; `lst_imputed_mask` kept unnormalized `mean=0.0, std=1.0`).
  - [x] `Data/Oklahoma/Compiled/downscale/metadata.json` — channel manifest, timestamps, contract version (`downscale_retrospective`), and per-fold / per-network sample counts.

### 0.3 Gate A Verification Checks
- [x] Run automated verification (`thesis-sm verify-downscale --config configs/oklahoma.yaml`) asserting:
  - [x] All 30 downscaling input channels (`17` dyn + `5` Step 4A LST + `8` static) have **0 `NaN`/Inf on valid land pixels** across all `3,929` days (`dSMAP_1d` verified for `t >= 1`).
  - [x] `ksat_0_5` scaler mean/std in `scalers.json` reflects raw POLARIS `log10(cm/hr)` distribution (no `-13.8` clipping artifact).
  - [x] Zero `PBO_H2O` or `COSMOS` records appear in `ground_train.dat` or `ground_station_obs.parquet`.
  - [x] Every outer spatial fold (`0..4`) has verified station & pixel-day counts printed per network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`), and no station appears in more than one fold.
  - [x] Zero water pixels (`water_mask_1km == 1`) contain ground targets or enter fold scalers.
  - [x] Existing base/legacy files in `Data/Oklahoma/Compiled/` are byte-for-byte untouched.

---

## Phase 1 — Modular Step 4B Package, Runtime & Test Scaffolding

### 1.1 Module Layout under `src/thesis_sm/`
- [x] `src/thesis_sm/modeling/config.py` — Typed dataclasses for experiment YAML configs (`configs/exp00_unet.yaml`): data paths (`v2`), model architecture, Stage 1 LGBM params, Stage 1 U-Net params, Stage 2 loss/schedule params, hardware/seed settings.
- [x] `src/thesis_sm/modeling/runtime.py` — Single-path GPU/CPU runtime bootstrap:
  - [x] Entry guard: `os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)` and `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")`.
  - [x] Deterministic seed setter (`random`, `numpy`, `torch`, `cuda`).
  - [x] Explicit YAML `micro_batch_size=4, grad_accum_steps=4` (`effective_batch_size=16`) + `get_device()` / `amp_autocast()` helpers.
  - [x] Optional `torch.compile(model, mode="default")` with `torch._dynamo.config.suppress_errors = True` (disabled cleanly in `--smoke-test` or when `--no-compile` is passed).
  - [x] Atomic checkpoint save/load (`last.pt.tmp` → `os.replace` → `last.pt`, `best.pt`, `KeyboardInterrupt` safe) + MLflow SQLite logger (`sqlite:///Outputs/Step4B/mlflow.db`) + plain `tqdm`.
- [x] `src/thesis_sm/modeling/spatial_ops.py` — Shared geospatial tensor helpers:
  - [x] Reflection pad `(B, C, 167, 278) → (B, C, 176, 288)` and exact unpad slice `(..., :167, :278)` (or symmetric pad `[left, right, top, bottom] = [5, 5, 4, 5]` — verify exact slice indices in unit tests!).
  - [x] Masked `9 × 9` km non-water block aggregation operator (`aggregate_9km(tensor, valid_mask)`) used identically by Stage 1 LightGBM, Stage 2 mass-conservation loss, and 9 km $R^2$/RMSE evaluation.
- [x] `src/thesis_sm/modeling/dataset.py` — Shared read-only `np.memmap` + `ThreadPoolExecutor` batch streamer (`num_workers=0`, Python 3.14 safe):
  - [x] Loads 30 v2 channels on the fly with fold-strict `log1p` + standardization from `scalers_4b_v2.json`.
  - [x] Returns normalized input `x (30, 167, 278)`, raw `sm_surface (1, 167, 278)`, `theta_sat (1, 167, 278)`, `land_mask`, `fold_mask`, and Stage 1 target `delta_lgbm` or Stage 2 target `y_ground` + `station_mask`.
  - [x] Year-stratified day sampler for Stage 2 (equal expected samples per calendar year `2015–2025` among days with ≥1 active training station).
- [x] `src/thesis_sm/models/unet.py` & `src/thesis_sm/models/registry.py` — Selectable architecture registry (`exp00_res_attn_unet` first; future branches register new models cleanly without duplicating training loops):
  - [x] 4-level Residual Attention U-Net: channels `[32, 64, 128, 256]`, bottleneck `11 × 18` (`256` ch), `GroupNorm(8)`, `SiLU`, residual skip per block, Oktay additive Attention Gates on all 4 skip connections, bilinear `2×` upsampling + `3×3` conv (no `ConvTranspose2d`), `Dropout2d(0.15)` in decoder blocks.
  - [x] Forward pass outputs residual `delta_theta` on `176 × 288`, unpads to `167 × 278`, and returns `theta_hat = sm_surface + delta_theta`.
- [x] `src/thesis_sm/modeling/losses.py`:
  - [x] Stage 1: Masked Land `Huber(delta=0.02)` + weighted masked `1 - SSIM` (`w_ssim = 0.15`), restricted to `land_mask & (spatial_folds != val_fold)`.
  - [x] Stage 2 4-component composite loss (strictly on unpadded `167 × 278` non-water core):
    1. **Masked Huber (Stations):** `huber(theta_hat - y, delta=0.02)` on `train_station_mask == 1`, normalized by `mask.sum().clamp(min=1)`.
    2. **9 km Mass-Conservation Consistency:** `lambda_mass * huber(agg9km(theta_hat), agg9km(sm_surface), delta=0.02)` across all valid non-water 9 km blocks.
    3. **Station-Centered Anomaly (`ubRMSE`) Term:** Maintain a detached 1D buffer of per-station-pixel running residual bias $\overline{e}_i$ (recomputed exactly across training days at the start of each epoch and EMA-smoothed with `momentum=0.95` within epoch); compute `lambda_anom * huber((theta_hat - y) - stopgrad(e_bar_i), delta=0.02)` on active training pixels.
    4. **Porosity Boundary Penalty:** `lambda_bnd * mean_land(ReLU(theta_hat - theta_sat)^2 + ReLU(-theta_hat)^2)`.
- [x] `src/thesis_sm/eval/metrics.py` & `src/thesis_sm/eval/diagnostics.py`:
  - [x] Core metrics: `ubRMSE`, `RMSE`, `Bias`, Pearson `R` (overall, per-fold mean ± std, per-network `Mesonet`/`ARM`/`USCRN`/`SOILSCAPE`, and per-station).
  - [x] Added-value diagnostics: `PSD1` (temporal error variance reduction vs. 9 km SMAP), `PSD2` (daily spatial correlation across active stations), 9 km re-aggregation $R^2$ & RMSE, and porosity bound violation rate (`< 0` or `> theta_sat`).
  - [x] Stratified breakdowns: SMAP outage windows (`2019-06-19..2019-07-23`, `2022-08-06..2022-09-20`), POLARIS clay % terciles/bins, `lst_imputed_mask` (`0` vs `1`), winter (DJF/cold) vs. warm season, and annual dry/wet/drought year breakdown (`2015–2025`).
- [x] Wire CLI commands in `src/thesis_sm/cli.py`: `audit-timestamps`, `build-4b-v2`, `verify-4b-v2`, `train-stage1-lgbm`, `train-stage1-unet`, `train-stage2-unet`, `eval-4b`.

### 1.2 Automated Unit & Smoke Tests (`tests/`)
- [x] Write stdlib `unittest` tests (running strictly in temporary directories):
  - [x] `test_spatial_ops.py`: reflection pad/unpad roundtrip, masked `9 × 9` km aggregation invariance to water `NaN`s, exact mass conservation of residual-corrected proxy.
  - [x] `test_unet_exp00.py`: forward shape `(B, 30, 167, 278) → (B, 1, 167, 278)`, parameter count (~4–5M), `channels_last` + `fp16` autocast, no `BatchNorm`/`ConvTranspose2d` layers, SMAP-channel dropout mask check.
  - [x] `test_losses_4b.py`: Stage 1 masked `Huber + SSIM` ignores water & held-out fold pixels; Stage 2 loss gradients finite, porosity penalty zero inside `[0, theta_sat]` and positive outside, detached running-bias `ubRMSE` loss invariant to adding a constant per-station offset!
  - [x] `test_metrics_4b.py`: exact `ubRMSE^2 + Bias^2 == RMSE^2` identity, `PSD1`/`PSD2` formulas, per-network and SMAP outage stratification masks.
- [x] Exclude dead/inverted station `ARM:Tyro` (`ground.dead_stations` in `configs/oklahoma.yaml`), rebuild `Data/Oklahoma/Compiled/downscale/` (`135,771` obs, `126,623` pixel-days), pass `verify-downscale`, and save clean raw SMAP baseline (`Outputs/Step4B/baselines/smap_raw_v2_clean_5fold_metrics.json`).
- [x] Implement `EXP-00 v2` modules & configs: `src/thesis_sm/modeling/pixel_climatology.py`, `src/thesis_sm/modeling/pixelz_lgbm.py`, `src/thesis_sm/models/local_unet.py` (`LocalResAttnUNet`, `PixelGroupNorm`, `StaticFiLMModulator`, `SensorPhysicsAdapter`), `src/thesis_sm/models/hydro_st_net.py` (`HydroSTNet`), `PixelZTemporalDataset` (slab-buffered patch + `iter_full_grid_batches`), `EndToEndDownscaleLoss` (volumetric `smap_9km` correlation), `src/thesis_sm/modeling/train_v2.py`, `configs/exp00_v2_local_unet.yaml`, `configs/exp00_v2_hydro_st.yaml`, and CLI commands (`build-pixel-clim`, `train-pixelz-lgbm`, `train-v2`).
- [x] Pass full automated test suite: `.venv/bin/python -m unittest discover -s tests -v` (**Ran 113 tests ... OK**, including `tests/test_v2_models_and_clim.py` and `tests/test_metrics_4b.py`).

---

## Phase 2 — Mandatory Baselines & Stage 1 Fold-Strict LightGBM Proxy

### 2.1 Raw 9 km SMAP L4 Baseline
- [x] Evaluate bilinearly resampled `sm_surface` directly against `ground_station_obs.parquet` on all 5 outer spatial folds (`0..4`).
- [x] Save `Outputs/Step4B/baselines/smap_raw_5fold_metrics.json` and `smap_raw_station_preds.parquet`.

### 2.2 Fold-Strict Stage 1 LightGBM Proxy (5 Folds)
- [x] Implement `src/thesis_sm/modeling/stage1_lgbm.py`:
  - [x] Aggregate the 28 non-SMAP bands (15 dynamic + 5 Step 4A LST + 8 static) and `sm_surface` via the masked `9 × 9` km operator (keeping only 9 km blocks with ≥50% valid land pixels and assigning each 9 km block to its majority spatial fold).
  - [x] For each outer fold `k ∈ {0..4}`:
    - [x] Train LightGBM strictly on 9 km blocks with `fold != k` (tune conservative regularization `max_depth ∈ {6, 8}`, `min_child_samples ∈ {50, 100, 200}`, `num_leaves`, `colsample_bytree=0.8` once on Fold 0's inner 9 km spatial block validation Fold `1`, then lock across folds).
    - [x] Predict at 1 km for all `3,929` days → `theta_proxy_1km`.
    - [x] Apply exact 9 km residual correction: $\Delta\theta_{\text{LGBM}} = \theta_{\text{proxy},1\text{km}} - \overline{\theta_{\text{proxy}}}_{9\text{km}}$ (so $\theta_{\text{LGBM,corr}} = \theta_{\text{SMAP\_L4}} + \Delta\theta_{\text{LGBM}}$ conserves 9 km SMAP mean identically).
    - [x] Cache `Data/Oklahoma/Compiled/downscale/proxies/lgbm_delta_fold_{k}.dat` (`(3929, 167, 278)` `float32`, ~0.73 GB/fold; water = `NaN`).
  - [x] Save fold LightGBM models + feature importances to `Outputs/Step4B/stage1_lgbm/`.
- [x] Score **Stage 1 LightGBM (residual-corrected)** on exact 5-fold CV splits against `ground_station_obs.parquet` and save `Outputs/Step4B/baselines/stage1_lgbm_5fold_metrics.json`.
- [x] **Sanity Check:** Verify 9 km re-aggregation RMSE of $\theta_{\text{LGBM,corr}}$ vs `sm_surface` is `~0.000` (`1.08e-08`) and inspect 1 km proxy visual maps (no blocky staircasing artifacts or reservoir edge blowups).

---

## Phase 3 — `EXP-00` Stage 1: Dense Residual Attention U-Net Pretraining

- [x] Run fast smoke test on local RTX 3050 A:
  - [x] `thesis-sm train-stage1-unet --config configs/exp00_unet.yaml --fold 0 --smoke-test`
  - [x] Verify peak VRAM `< 3.8 GB`, finite `Huber + SSIM` loss, `channels_last` + `fp16` throughput, atomic `last.pt` save/resume, and MLflow logging to `Outputs/Step4B/mlflow.db`.
- [x] Run Stage 1 U-Net pretraining for each outer fold `k ∈ {0..4}` (`seed = 42 + k`):
  - [x] Loss computed strictly on `land_mask & (spatial_folds != k)` against `lgbm_delta_fold_{k}.dat`.
  - [x] Loss: `Huber(delta=0.02) + 0.15 * (1 - SSIM)` on $\Delta\theta$.
  - [x] SMAP-channel dropout (`p = 0.20` per sample zeroing normalized `sm_surface` and `dSMAP_1d` input channels).
  - [x] Optimizer: `fused=True` `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), linear warmup (2 epochs) + cosine decay to `1e-5`, `grad_clip = 1.0`, EMA (`decay = 0.995` with warmup).
  - [x] Monitor inner spatial fold `(k + 1) % 5` pixel loss for early stopping / `best.pt`; save `Checkpoints/Step4B/exp00/stage1/fold_{k}/best.pt`.
- [x] Evaluate **Stage 1 U-Net (zero-shot, before ground fine-tuning)** on the 5-fold ground-station splits (`Outputs/Step4B/exp00/stage1_unet_5fold_metrics.json`) to isolate Stage 1 → Stage 2 gain.

---

## Phase 4 — Legacy `EXP-00 v1` Stage 2 (Audited & Superseded)

> **Status:** All legacy Stage 2 U-Net runs stalled at Fold-1 `ubRMSE = 0.0813–0.0876` (`R = 0.61–0.64`) due to Stage 1 POLARIS seam noise, ~150 km static fingerprinting, raw `sm_surface` soil-model bias confounding, and strict `r2_9km >= 0.95`. Legacy `Outputs/Step4B/exp00/` and `Checkpoints/Step4B/exp00/` are preserved read-only; do **not** run legacy Phase 4.2/4.3.

### 4.1 Smoke Test (Completed on Legacy v1)
- [x] Run `thesis-sm train-stage2-unet --config configs/exp00_unet.yaml --fold 0 --mode inner_val --smoke-test`:
  - [x] Verify shallow encoder blocks have `requires_grad == False`, bottleneck/deepest block uses `1e-6` LR, decoder uses `1e-5` LR.
  - [x] Verify detached running-bias $\overline{e}_i$ initializes cleanly across training stations and produces finite gradients on `micro_bs=4`.
  - [x] Verify peak VRAM `< 3.2 GB` and atomic checkpoint save/resume.

### 4.2 Legacy Phase 4A — Archived (Superseded by `Phase 4-v2`)
- [x] Archived Fold-1 diagnostic sweep in `Outputs/Step4B/exp00/_bench_fixes/` (confirmed ceiling `val R = 0.637–0.641`, `ubRMSE = 0.0813–0.0816`, proving redesign to `v2` was required).

---

## Phase 4-v2 — `EXP-00 v2`: End-to-End `Pixel-Z` Screen, Ablations & 5-Fold CV

### 4-v2.1 Precomputation, Tabular Baselines & Smoke Tests
- [x] Build unsupervised pixel climatology cache: `.venv/bin/thesis-sm build-pixel-clim --config configs/exp00_v2_hydro_st.yaml` → `Data/Oklahoma/Compiled/downscale/pixel_clim_stats.npz` (3.72 MB).
- [x] Run reproducible 5-fold `Pixel-Z` LightGBM baselines: `.venv/bin/thesis-sm train-pixelz-lgbm --config configs/exp00_v2_hydro_st.yaml` → `Outputs/Step4B/exp00_v2/baselines/pixelz_lgbm_{1d,14d}_5fold_metrics.json`:
  - `1d` (25f): 5-fold `ubRMSE = 0.0713`, `R = 0.7411`, `R² = +0.5491`, `StMed R² = 0.7129` (`Fold 1`: `ubRMSE = 0.0732`, `R = 0.7173`, `R² = +0.4878`, `StMed R² = 0.7341`).
  - `14d` (50f): 5-fold `ubRMSE = 0.0708`, `R = 0.7453`, `R² = +0.5553`, `StMed R² = 0.7143` (`Fold 1`: `ubRMSE = 0.0720`, `R = 0.7268`, `R² = +0.5009`, `StMed R² = 0.7430`).
- [x] Verify GPU `--smoke-test` for both `local_res_attn_unet` (`VRAM = 0.58 GB`) and `hydro_st_net` (`eval_batch_size=2`, slab-buffered `iter_full_grid_batches`, `VRAM = 1.66 GB`, `0.0` porosity violations).

### 4-v2.2 Fold 0 (`inner_val` Fold 1, `n = 32,875`) Architecture Screen & Ablations (`S1–S5`)
- [x] **`S1` (`local_res_attn_unet`, `L=1`, `0.60 GB` VRAM):** `.venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --tag _S1_base`
  - Fold 1: `ubRMSE = 0.0709`, `R = 0.7353`, `r² = 0.5407`, `R² = +0.4933`, `StMed R² = 0.7050`, `StMean ubRMSE = 0.0523`, `9km_r = 0.8259`, `R2_9km = +0.4481`, `0.0` porosity violations, `bullseye_jump_mean = 0.0`.
- [x] **`S2` (`hydro_st_net`, `L=14`, 20 ep, `1.70 GB` VRAM):** `.venv/bin/thesis-sm train-v2 --config configs/exp00_v2_hydro_st.yaml --mode inner_val --fold 0 --epochs 20 --tag _S2_base`
  - Fold 1: `ubRMSE = 0.0704`, `R = 0.7398`, `r² = 0.5473`, `R² = +0.4957`, `StMed R² = 0.7066`, `StMean ubRMSE = 0.0518`, `9km_r = 0.8343`, `R2_9km = +0.4482`, `0.0` porosity violations, `bullseye_jump_mean = 1.93e-6`.
  - Selection: `local_res_attn_unet` kept as ablation backbone (`S2` within `0.0005` ubRMSE / `+0.0016` `StMed R²` at ~2x runtime & 2.8x VRAM).
- [x] **`S3` (`+SPCA` on `local_res_attn_unet`):** `--use-spca 1 --tag _S3_spca` (learned `scale_mp = 1.1497`, `shift_mp = +0.0204`):
  - `theta_phys`: `ubRMSE = 0.0714`, `R = 0.7335`, `R² = +0.5242`, `StMed R² = 0.7085`, `9km_r = 0.8221`, **`R2_9km = +0.6687`** (`bias_9km = +0.0072`).
  - `pred_cal`: **`ubRMSE = 0.0600`**, **`R = 0.8192`**, **`R² = +0.6252`**, **`StMed R² = 0.7183`**, **`StMean ubRMSE = 0.0496`**.
- [x] **`S4` (`+Static-FiLM` on `local_res_attn_unet`):** `--use-static-film 1 --tag _S4_film`
  - Fold 1: **`ubRMSE = 0.0658`**, **`R = 0.7777`**, `r² = 0.6048`, `R² = +0.5193`, **`StMed R² = 0.7112`**, `StMean ubRMSE = 0.0512`, **`9km_r = 0.8644`**, `R2_9km = +0.5354`. Visual inspection confirms zero POLARIS seams and crisp alluvial/terrain texture.
- [x] **`S5` (Strict 9 km Pareto comparator):** `--lambda-mass-raw 2.0 --min-r2-9km 0.95 --tag _S5_pareto95`
  - Fold 1: `ubRMSE = 0.0713`, `R = 0.7317`, `R² = +0.5248`, `StMed R² = 0.6961`, `9km_r = 0.8391`, `R2_9km = +0.5907` (documents the strict-9km Pareto tradeoff vs. ground fit).
- [x] Visually verified all 5 sanity map PNGs (`Outputs/Step4B/exp00_v2/*/sanity_maps_inner_val_fold_0_S*.png`): zero station bullseyes, zero POLARIS county seams.

### 4-v2.3 Next Steps
- [x] **Step 1 — Combined Ablation Check (`S6`: `Static-FiLM + SPCA` on Fold 0 `inner_val`):**
  - Stabilized `StaticFiLMModulator` (clamped inputs `[-4, 4]`, `PixelGroupNorm(4, 16)`, `static_lr_scale=0.5`) and ran `.venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode inner_val --fold 0 --use-static-film 1 --use-spca 1 --tag _S6_film_spca --overwrite` (`1.31 GB` VRAM, learned `scale_mp = 1.1508`, `shift_mp = +0.0193`):
  - `theta_phys`: **`ubRMSE = 0.0658`**, `RMSE = 0.0663`, `Bias = -0.0081`, **`R = 0.7818`**, **`R² = +0.5978`**, `StMed R² = 0.7089`, `StMean ubRMSE = 0.0509`, **`9km_r = 0.8745`**, **`R2_9km = +0.7635`**, `0.0` porosity violations, `bullseye_jump_mean = 0.0`.
  - `pred_cal`: **`ubRMSE = 0.0554`**, `RMSE = 0.0607`, `Bias = +0.0247`, **`R = 0.8482`**, **`R² = +0.6634`**, **`StMed R² = 0.7200`**, **`StMean ubRMSE = 0.0485`**. Visually verified `sanity_maps_inner_val_fold_0_S6_film_spca.png` (zero seams, zero bullseyes).
- [x] **Step 2 — Full 5-Fold Outer Spatial CV (`--mode cv5`):**
  - Ran `.venv/bin/thesis-sm train-v2 --config configs/exp00_v2_local_unet.yaml --mode cv5 --use-static-film 1 --use-spca 1 --tag _film_spca` across all 5 outer folds `{0..4}` (`21m 07s` total with `v2_raw_fp16.dat` + `torch.compile` + multi-epoch patch buffer, `0.0` porosity violations, `9km_r = 0.8779`, `R2_9km = +0.7485`):
  - `theta_phys` (`n = 135,771`): `ubRMSE = 0.0735`, `RMSE = 0.0807`, `Bias = -0.0333`, `R = 0.7225`, `R² = +0.4227`, `StMed R² = 0.6778` (`fold_ubRMSE = 0.0717 ± 0.0058`).
  - `pred_cal` (`n = 135,771`): **`ubRMSE = 0.0697`**, **`RMSE = 0.0699`**, **`Bias = +0.0050`**, **`R = 0.7581`**, **`R² = +0.5665`**, `StMed R² = 0.6954` (`fold_ubRMSE = 0.0692 ± 0.0073`).
  - *(Optional thesis comparator)* `hydro_st_net` (`configs/exp00_v2_hydro_st.yaml --epochs 20`) skipped for now since `local_res_attn_unet` was selected as the Gate B reference backbone.
- [x] **Step 3 — Outer-Fold `eval-4b` Parity & Unified Artifacts:**
  - Aggregated all 5 outer-fold prediction parquets (`Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca/preds_fold_{0..4}.parquet`) into `eval_report.json`, `summary_9km_and_porosity.json`, and `run_manifest.json`, and saved the unified 5-fold parity comparison (`Outputs/Step4B/exp00_v2/exp00_v2_5fold_comparison.{json,md}`) comparing `Raw SMAP L4 (clean)`, `Legacy Stage 1 LGBM (clean parity)`, `Pixel-Z LGBM (1d & 14d)`, and `EXP-00 v2` (`theta_phys` & `pred_cal`).

---

## Phase 5 — Gate B Sign-Off: Full Diagnostics & Reference Artifact Bundle

- [x] Generate the full 5-fold paired comparison report under `Outputs/Step4B/exp00_v2/` (`exp00_v2_5fold_comparison.{json,md}` covering `Raw SMAP L4 clean` vs. `Legacy Stage 1 LGBM` vs. `Legacy EXP-00 v1 Stage 1 U-Net` vs. `Pixel-Z LGBM 1d/14d` vs. `EXP-00 v2` `theta_phys` & `pred_cal`, plus `diagnostic_maps_4regimes.npz`):
  - [x] **Core 5-fold metrics:** `ubRMSE`, `RMSE`, `Bias`, Pearson `R`, `r²`, pooled `R²`, `StMed R²` (5-fold mean ± std across folds `0..4`, **plus** 4-fold mean ± std over strictly untouched folds `{0, 2, 3, 4}`).
  - [x] **Per-network breakdown:** Separate metrics for `Mesonet` (`CSI-229L`), `ARM`, `USCRN`, and `SOILSCAPE` (plus learned `SPCA` `(scale_mp, shift_mp)` per fold).
  - [x] **Added-value & physics diagnostics:** `PSD1`, `PSD2`, 9 km re-aggregation `pearson_r_9km` (`0.8779`), $R^2$ (`+0.7485`), RMSE (`0.0435`), Bias (`-0.0069`), porosity violation fraction (`0.000000`), and bullseye jump mean (`0.000456`).
  - [x] **Stratified error breakdowns:**
    - [x] SMAP outage windows (`2019-06-19..2019-07-23`, `2022-08-06..2022-09-20`) vs. nominal SMAP days.
    - [x] POLARIS `clay_0_5` texture bins (`<15%`, `15–22%`, `>=22%`).
    - [x] `lst_imputed_mask == 0` (clear-sky) vs. `1` (Step 4A cloud-filled), reported overall and per fold (`fold_0..fold_4`).
    - [x] Winter (DJF) vs. warm season, plus annual breakdown across all 11 years (`2015–2025`, tagged with hydrological regimes `Wet / Pluvial` vs. `Dry / Drought`).
  - [x] **Run provenance manifest (`run_manifest.json`):** exact YAML config, git commit hash (`85edfcc6b0f0389300de5e04e72db55c8e67c300`), parameter count (`284,869`), peak VRAM (`1.309 GB`), wall-clock time per fold (`228.8–292.8 s`, `1,214.9 s` total), seed (`42`), and 33-feature manifest.
- [x] Build thin diagnostic notebook [`notebooks/visualization/06_exp00_diagnostics.ipynb`](./notebooks/visualization/06_exp00_diagnostics.ipynb) reading `Outputs/Step4B/exp00_v2/` to plot:
  - [x] 1 km predicted soil moisture & residual ($\Delta\theta$) spatial maps on dry (`P10`), median (`P50`), wet (`P95`), and peak storm (`2019-05-20`) days (confirming zero station bullseyes, zero POLARIS seams, and sharp riparian/terrain detail).
  - [x] Predicted vs. observed hexbin scatter plots and representative station time series per network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`).
  - [x] Baseline progression bar chart (`Raw SMAP → Legacy Stage 1 LGBM → Legacy Stage 1 U-Net → Pixel-Z LGBM 1d/14d → EXP-00 v2`), Fold-0 `S1–S6` ablation & Pareto plot, and stratified diagnostics.
- [x] **Gate B Sign-Off Criteria (Required before branching `EXP-01`+):**
  - [x] `EXP-00 v2` (`pred_cal`) decisively beats raw 9 km SMAP L4 (`ubRMSE 0.0697` vs `0.0930`, `R 0.7581` vs `0.5434`, `R² +0.5665` vs `+0.1577`, `StMed R² 0.6954` vs `0.5396`) and beats `Pixel-Z LGBM 14d` on pooled `ubRMSE` (`0.0697` vs `0.0708`), `R` (`0.7581` vs `0.7453`), `R²` (`+0.5665` vs `+0.5553`), `PSD1 > 0` (`96.8%` vs `87.1%`), and `PSD2` (`0.5107` vs `0.3594`), with clean 9 km correlation consistency (`pearson_r_9km = 0.8779 >= 0.80` alongside documented `S5` Pareto tradeoff), `0.0` porosity violations, and clean visual sanity maps.
- [ ] Commit & tag `main` at `gate-b-exp00-reference` *(pending user review & merge of `Baseline_U_Net` into `main`)*.

---

## Phase 6 — Post-EXP-00 Rules (For Future Branches)

- [ ] Implement each candidate experiment on its own git branch off `gate-b-exp00-reference` (`exp/01-stage4-precip`, `exp/02-causal-tcn`, `exp/03-transformers`, `exp/04-prithvi-hls`, `exp/05-grid-graph`), reusing `v2` data, `spatial_folds.npy`, and `eval-4b` identically.
- [ ] For `EXP-01`, use **NOAA NCEP Stage IV (~4 km hourly radar+gauge QPE)** over `[t-6h, t]`, `[t-24h, t]`, `[t-72h, t]` with explicit coverage masks.
- [ ] Apply the **two-step promotion gate** to every candidate: must beat `EXP-00` on **Fold 0 + Fold 1** first → then run full 5-fold CV and promote only if mean `ubRMSE` improves by **≥ 0.0015 m³/m³** (or **≥ 3% relative**) on **≥ 4/5 folds** with no regression in `|Bias|` (`> 0.003`), 9 km $R^2$ (`> 0.01`), or any individual network.
- [ ] Run **Finalist Confirmation** on the winning model (plus `EXP-00` control) using **multi-seed 5-fold CV** and **full 10-year Leave-One-Year-Out CV (`2016–2025`, 16-day boundary embargo)** on Colab / RTX 4070.
