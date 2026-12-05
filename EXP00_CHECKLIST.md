# Step 4B Implementation Checklist: Gate A + `EXP-00` (Reference Residual Attention U-Net)

This checklist turns the locked design decisions from [`Plan.md`](./Plan.md) into an executable, step-by-step engineering runbook for **Gate A** (v2 data contract) and **Gate B** (`EXP-00` reference model + baselines + diagnostics). All subsequent candidate experiments (`EXP-01`–`EXP-05`) will branch off `main` only after Gate B passes.

---

## Locked Design Contract (Quick Reference)

| Dimension | Locked Decision |
| :--- | :--- |
| **Compute Strategy** | **3-tier portable**: 4 GB VRAM-safe by default on local **RTX 3050 A** (WSL2, Python 3.14), scales to local **RTX 4070 (12 GB)** when available, and reserves **200 Colab compute units/month** strictly for heavy jobs (e.g., final 10-year LOYO-CV or Prithvi extraction). |
| **Temporal Track** | **Retrospective primary track**: keep existing symmetric Step 4A LST (`lst_recon_4a.dat`, 3,929/3,929 days, 0 land NaNs) + `MCD43A4` 16-day BRDF / 11-day SavGol `NDVI_smooth`/`EVI_smooth`; explicitly declare temporal support in Methods. *(Note: `lst_recon_4a.dat` was inferred using Fold-0 Step 4A weights; Step 4A never saw soil moisture labels, and we stratify Step 4B metrics by `lst_imputed_mask` across all folds.)* |
| **Ground Truth Pool** | **5 cm point probes only** pooled into 5-fold spatial block CV (`40 km × 40 km` blocks in `spatial_folds.npy`): **`Oklahoma Mesonet` (`CSI-229L`) + `ARM` + `USCRN` + `SOILSCAPE`** (dropping dead `SOILSCAPE` nodes `104, 109, 110, 113`). **Exclude `PBO_H2O`** (GPS-IR ~300 m) and **`COSMOS`** (cosmic-ray ~300–600 m, 15–70 cm) completely due to incompatible sensor physics and footprint. |
| **Data Contract** | **Non-destructive v2** alongside legacy `Data/Oklahoma/Compiled/` files: verified SMAP timestamps, unified SMAP-aligned ISMN + Mesonet target rule, fixed `ksat_0_5` scaler (`log_static_channels: []`), and `NDVI_smooth`/`EVI_smooth` in `step_4b_dyn`. |
| **Code Architecture** | Modular Python package + YAML configs under `src/thesis_sm/` (`models/`, `training/`, `eval/`) invoked via `thesis-sm` CLI; thin Jupyter notebooks strictly for plots/diagnostics. |
| **1 km ↔ 9 km Operator** | Masked **`9 × 9` km non-water block average** on the `167 × 278` 1 km UTM grid (shared identically across Stage 1 LightGBM, Stage 2 mass-conservation loss, and 9 km re-aggregation metrics). |
| **Stage 1 Proxy** | **Fold-strict LightGBM** (5 models, 1 per outer fold) trained on 9 km blocks of the 28 non-SMAP bands → **residual-corrected 9 km mass-conserving 1 km target** $\Delta\theta_{\text{LGBM}} = \theta_{\text{proxy},1\text{km}} - \overline{\theta_{\text{proxy}}}_{9\text{km}}$, cached per fold as memmaps. |
| **EXP-00 Backbone** | Compact **32-base Residual Attention U-Net** (`[32, 64, 128, 256]`, ~4–5M params), `GroupNorm(8)`, `SiLU`, Oktay additive Attention Gates on skip connections, bilinear `2×` upsample + `3×3` conv, decoder `Dropout2d(0.15)`, reflection pad `167×278 → 176×288`, residual head $\hat{\theta} = \theta_{\text{SMAP\_L4}} + \Delta\theta$. |
| **Stage 2 Fine-Tuning** | Freeze shallow encoder blocks; unfreeze bottleneck/deepest encoder block (`1e-6` LR) + decoder (`1e-5` LR). **Year-stratified day sampling** + **equal weight per active 1 km station pixel-day**. 4-component composite loss with **detached per-station running bias $\overline{e}_i$** for batch-size-invariant `ubRMSE` anomaly loss. |
| **Inner Validation** | **Tune Spatial, Then Refit**: 9-config sweep ($\lambda_{\text{mass}} \in \{0.2, 0.5, 1.0\} \times \lambda_{\text{anom}} \in \{0.25, 0.5, 1.0\}$, fixed $\lambda_{\text{bnd}}=1.0$) on Fold 0's inner split (train Folds `2,3,4` → val Fold `1`; outer Fold `0` locked), lock best weights + epoch budget, then refit all 5 outer folds on their 4 training folds. |
| **Promotion Gate** | Fold 0 + Fold 1 screen → full 5-fold CV: promote over `EXP-00` only if mean `ubRMSE` improves by **≥ 0.0015 m³/m³** (or **≥ 3% relative**) on **≥ 4/5 folds** with no regression in `|Bias|` (`> 0.003`), 9 km $R^2$ (`> 0.01`), or any individual network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`). |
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
- [ ] `src/thesis_sm/modeling/config.py` — Typed dataclasses for experiment YAML configs (`configs/exp00_unet.yaml`): data paths (`v2`), model architecture, Stage 1 LGBM params, Stage 1 U-Net params, Stage 2 loss/schedule params, hardware/seed settings.
- [ ] `src/thesis_sm/modeling/runtime.py` — Portable 3-tier GPU bootstrap:
  - [ ] Entry guard: `os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)` and `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")`.
  - [ ] Deterministic seed setter (`random`, `numpy`, `torch`, `cuda`).
  - [ ] Auto-tuning micro-batch / grad-accum helper (`MICRO_BATCH_SIZE=4, GRAD_ACCUM_STEPS=4` on 4 GB VRAM; scales cleanly to `8×2` or `16×1` on 12 GB+ GPUs for fixed effective batch size `16`).
  - [ ] Optional `torch.compile(model, mode="default")` with `torch._dynamo.config.suppress_errors = True` (disabled cleanly in `--smoke-test` or when `--no-compile` is passed).
  - [ ] Atomic checkpoint save/load (`last.pt.tmp` → `os.replace` → `last.pt`, `best.pt`, `KeyboardInterrupt` safe) + MLflow SQLite logger (`sqlite:///Outputs/Step4B/mlflow.db`) + plain `tqdm`.
- [ ] `src/thesis_sm/modeling/spatial_ops.py` — Shared geospatial tensor helpers:
  - [ ] Reflection pad `(B, C, 167, 278) → (B, C, 176, 288)` and exact unpad slice `(..., :167, :278)` (or symmetric pad `[left, right, top, bottom] = [5, 5, 4, 5]` — verify exact slice indices in unit tests!).
  - [ ] Masked `9 × 9` km non-water block aggregation operator (`aggregate_9km(tensor, valid_mask)`) used identically by Stage 1 LightGBM, Stage 2 mass-conservation loss, and 9 km $R^2$/RMSE evaluation.
- [ ] `src/thesis_sm/modeling/dataset.py` — Shared read-only `np.memmap` + `ThreadPoolExecutor` batch streamer (`num_workers=0`, Python 3.14 safe):
  - [ ] Loads 30 v2 channels on the fly with fold-strict `log1p` + standardization from `scalers_4b_v2.json`.
  - [ ] Returns normalized input `x (30, 167, 278)`, raw `sm_surface (1, 167, 278)`, `theta_sat (1, 167, 278)`, `land_mask`, `fold_mask`, and Stage 1 target `delta_lgbm` or Stage 2 target `y_ground` + `station_mask`.
  - [ ] Year-stratified day sampler for Stage 2 (equal expected samples per calendar year `2015–2025` among days with ≥1 active training station).
- [ ] `src/thesis_sm/models/unet.py` & `src/thesis_sm/models/registry.py` — Selectable architecture registry (`exp00_res_attn_unet` first; future branches register new models cleanly without duplicating training loops):
  - [ ] 4-level Residual Attention U-Net: channels `[32, 64, 128, 256]`, bottleneck `11 × 18` (`256` ch), `GroupNorm(8)`, `SiLU`, residual skip per block, Oktay additive Attention Gates on all 4 skip connections, bilinear `2×` upsampling + `3×3` conv (no `ConvTranspose2d`), `Dropout2d(0.15)` in decoder blocks.
  - [ ] Forward pass outputs residual `delta_theta` on `176 × 288`, unpads to `167 × 278`, and returns `theta_hat = sm_surface + delta_theta`.
- [ ] `src/thesis_sm/modeling/losses.py`:
  - [ ] Stage 1: Masked Land `Huber(delta=0.02)` + weighted masked `1 - SSIM` (`w_ssim = 0.15`), restricted to `land_mask & (spatial_folds != val_fold)`.
  - [ ] Stage 2 4-component composite loss (strictly on unpadded `167 × 278` non-water core):
    1. **Masked Huber (Stations):** `huber(theta_hat - y, delta=0.02)` on `train_station_mask == 1`, normalized by `mask.sum().clamp(min=1)`.
    2. **9 km Mass-Conservation Consistency:** `lambda_mass * huber(agg9km(theta_hat), agg9km(sm_surface), delta=0.02)` across all valid non-water 9 km blocks.
    3. **Station-Centered Anomaly (`ubRMSE`) Term:** Maintain a detached 1D buffer of per-station-pixel running residual bias $\overline{e}_i$ (recomputed exactly across training days at the start of each epoch and EMA-smoothed with `momentum=0.95` within epoch); compute `lambda_anom * huber((theta_hat - y) - stopgrad(e_bar_i), delta=0.02)` on active training pixels.
    4. **Porosity Boundary Penalty:** `lambda_bnd * mean_land(ReLU(theta_hat - theta_sat)^2 + ReLU(-theta_hat)^2)`.
- [ ] `src/thesis_sm/eval/metrics.py` & `src/thesis_sm/eval/diagnostics.py`:
  - [ ] Core metrics: `ubRMSE`, `RMSE`, `Bias`, Pearson `R` (overall, per-fold mean ± std, per-network `Mesonet`/`ARM`/`USCRN`/`SOILSCAPE`, and per-station).
  - [ ] Added-value diagnostics: `PSD1` (temporal error variance reduction vs. 9 km SMAP), `PSD2` (daily spatial correlation across active stations), 9 km re-aggregation $R^2$ & RMSE, and porosity bound violation rate (`< 0` or `> theta_sat`).
  - [ ] Stratified breakdowns: SMAP outage windows (`2019-06-19..2019-07-23`, `2022-08-06..2022-09-20`), POLARIS clay % terciles/bins, `lst_imputed_mask` (`0` vs `1`), winter (DJF/cold) vs. warm season, and annual dry/wet/drought year breakdown (`2015–2025`).
- [ ] Wire CLI commands in `src/thesis_sm/cli.py`: `audit-timestamps`, `build-4b-v2`, `verify-4b-v2`, `train-stage1-lgbm`, `train-stage1-unet`, `train-stage2-unet`, `eval-4b`.

### 1.2 Automated Unit & Smoke Tests (`tests/`)
- [ ] Write stdlib `unittest` tests (running strictly in temporary directories):
  - [ ] `test_spatial_ops.py`: reflection pad/unpad roundtrip, masked `9 × 9` km aggregation invariance to water `NaN`s, exact mass conservation of residual-corrected proxy.
  - [ ] `test_unet_exp00.py`: forward shape `(B, 30, 167, 278) → (B, 1, 167, 278)`, parameter count (~4–5M), `channels_last` + `fp16` autocast, no `BatchNorm`/`ConvTranspose2d` layers, SMAP-channel dropout mask check.
  - [ ] `test_losses_4b.py`: Stage 1 masked `Huber + SSIM` ignores water & held-out fold pixels; Stage 2 loss gradients finite, porosity penalty zero inside `[0, theta_sat]` and positive outside, detached running-bias `ubRMSE` loss invariant to adding a constant per-station offset!
  - [ ] `test_metrics_4b.py`: exact `ubRMSE^2 + Bias^2 == RMSE^2` identity, `PSD1`/`PSD2` formulas, per-network and SMAP outage stratification masks.
- [ ] Pass `.venv/bin/python -m unittest discover -s tests -v`.

---

## Phase 2 — Mandatory Baselines & Stage 1 Fold-Strict LightGBM Proxy

### 2.1 Raw 9 km SMAP L4 Baseline
- [ ] Evaluate bilinearly resampled `sm_surface` directly against `ground_station_obs_v2.parquet` on all 5 outer spatial folds (`0..4`).
- [ ] Save `Outputs/Step4B/baselines/smap_raw_5fold_metrics.json` and `smap_raw_station_preds.parquet`.

### 2.2 Fold-Strict Stage 1 LightGBM Proxy (5 Folds)
- [ ] Implement `src/thesis_sm/modeling/stage1_lgbm.py`:
  - [ ] Aggregate the 28 non-SMAP bands (15 dynamic + 5 Step 4A LST + 8 static) and `sm_surface` via the masked `9 × 9` km operator (keeping only 9 km blocks with ≥50% valid land pixels and assigning each 9 km block to its majority spatial fold).
  - [ ] For each outer fold `k ∈ {0..4}`:
    - [ ] Train LightGBM strictly on 9 km blocks with `fold != k` (tune conservative regularization `max_depth ∈ {6, 8}`, `min_child_samples ∈ {50, 100, 200}`, `num_leaves`, `colsample_bytree=0.8` once on Fold 0's inner 9 km spatial block validation Fold `1`, then lock across folds).
    - [ ] Predict at 1 km for all `3,929` days → `theta_proxy_1km`.
    - [ ] Apply exact 9 km residual correction: $\Delta\theta_{\text{LGBM}} = \theta_{\text{proxy},1\text{km}} - \overline{\theta_{\text{proxy}}}_{9\text{km}}$ (so $\theta_{\text{LGBM,corr}} = \theta_{\text{SMAP\_L4}} + \Delta\theta_{\text{LGBM}}$ conserves 9 km SMAP mean identically).
    - [ ] Cache `Data/Oklahoma/Compiled/proxies_v2/lgbm_delta_fold_{k}.dat` (`(3929, 167, 278)` `float16` or `float32`, ~0.36–0.73 GB/fold; water = `NaN`).
  - [ ] Save fold LightGBM models + feature importances to `Outputs/Step4B/stage1_lgbm/`.
- [ ] Score **Stage 1 LightGBM (residual-corrected)** on exact 5-fold CV splits against `ground_station_obs_v2.parquet` and save `Outputs/Step4B/baselines/stage1_lgbm_5fold_metrics.json`.
- [ ] **Sanity Check:** Verify 9 km re-aggregation RMSE of $\theta_{\text{LGBM,corr}}$ vs `sm_surface` is `~0.000` and inspect 1 km proxy visual maps (no blocky staircasing artifacts or reservoir edge blowups).

---

## Phase 3 — `EXP-00` Stage 1: Dense Residual Attention U-Net Pretraining

- [ ] Run fast smoke test on local RTX 3050 A:
  - [ ] `thesis-sm train-stage1-unet --config configs/exp00_unet.yaml --fold 0 --smoke-test`
  - [ ] Verify peak VRAM `< 3.2 GB`, finite `Huber + SSIM` loss, `channels_last` + `fp16` throughput, atomic `last.pt` save/resume, and MLflow logging to `Outputs/Step4B/mlflow.db`.
- [ ] Run Stage 1 U-Net pretraining for each outer fold `k ∈ {0..4}` (`seed = 42 + k`):
  - [ ] Loss computed strictly on `land_mask & (spatial_folds != k)` against `lgbm_delta_fold_{k}.dat`.
  - [ ] Loss: `Huber(delta=0.02) + 0.15 * (1 - SSIM)` on $\Delta\theta$.
  - [ ] SMAP-channel dropout (`p = 0.20` per sample zeroing normalized `sm_surface` and `dSMAP_1d` input channels).
  - [ ] Optimizer: `fused=True` `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), linear warmup (2 epochs) + cosine decay to `1e-5`, `grad_clip = 1.0`, EMA (`decay = 0.995` with warmup).
  - [ ] Monitor inner spatial fold `(k + 1) % 5` pixel loss for early stopping / `best.pt`; save `Checkpoints/Step4B/exp00/stage1/fold_{k}/best.pt`.
- [ ] Evaluate **Stage 1 U-Net (zero-shot, before ground fine-tuning)** on the 5-fold ground-station splits (`Outputs/Step4B/exp00/stage1_unet_5fold_metrics.json`) to isolate Stage 1 → Stage 2 gain.

---

## Phase 4 — `EXP-00` Stage 2: Sparse Ground Fine-Tuning ("Tune Spatial, Then Refit")

### 4.1 Smoke Test
- [ ] Run `thesis-sm train-stage2-unet --config configs/exp00_unet.yaml --fold 0 --mode inner_val --smoke-test`:
  - [ ] Verify shallow encoder blocks have `requires_grad == False`, bottleneck/deepest block uses `1e-6` LR, decoder uses `1e-5` LR.
  - [ ] Verify detached running-bias $\overline{e}_i$ initializes cleanly across training stations and produces finite gradients on `micro_bs=4`.
  - [ ] Verify peak VRAM `< 3.2 GB` and atomic checkpoint save/resume.

### 4.2 Phase 4A — Targeted Fold-0 Inner Spatial Sweep (9 Configs)
- [ ] Initialize from `Checkpoints/Step4B/exp00/stage1/fold_0/best.pt`.
- [ ] Split strictly inside Fold 0's training pool: **train Folds `{2, 3, 4}`**, **inner spatial val Fold `1`**, **outer Fold `0` strictly locked/untouched**.
- [ ] Run 9-config grid over:
  - [ ] $\lambda_{\text{mass}} \in \{0.2, 0.5, 1.0\}$
  - [ ] $\lambda_{\text{anom}} \in \{0.25, 0.5, 1.0\}$
  - [ ] Fixed $\lambda_{\text{bnd}} = 1.0$, year-stratified day sampling, equal per-pixel weight, cosine decay (`1e-5 → 1e-6` decoder; `1e-6 → 1e-7` deepest encoder/bottleneck), EMA weights for validation.
- [ ] Select winning $(\lambda_{\text{mass}}^*, \lambda_{\text{anom}}^*)$ and optimal epoch budget $E^*$ maximizing inner-val `ubRMSE` subject to 9 km re-aggregation $R^2 \ge 0.95$ and no porosity blowup. Save sweep table to `Outputs/Step4B/exp00/stage2_inner_sweep.json`.

### 4.3 Phase 4B — 5-Fold Outer Refit (All 4 Training Folds)
- [ ] Lock $(\lambda_{\text{mass}}^*, \lambda_{\text{anom}}^*, \lambda_{\text{bnd}}=1.0, E^*)$ in `configs/exp00_unet.yaml`.
- [ ] For each outer fold `k ∈ {0..4}`:
  - [ ] Load `Checkpoints/Step4B/exp00/stage1/fold_{k}/best.pt`.
  - [ ] Refit Stage 2 on **all 4 training folds** (`spatial_folds != k`) for $E^*$ epochs (fixed cosine schedule, EMA checkpoint saved to `Checkpoints/Step4B/exp00/stage2/fold_{k}/final_ema.pt`).
  - [ ] Score once on strictly locked outer test fold `k` and export per-station-day predictions to `Outputs/Step4B/exp00/preds_fold_{k}.parquet`.

---

## Phase 5 — Gate B Sign-Off: Full Diagnostics & Reference Artifact Bundle

- [ ] Run `thesis-sm eval-4b --run-dir Outputs/Step4B/exp00` to generate the full paired comparison report (`Raw SMAP L4` vs. `Stage 1 LightGBM` vs. `Stage 1 U-Net` vs. `Stage 2 EXP-00`):
  - [ ] **Core 5-fold metrics:** `ubRMSE`, `RMSE`, `Bias`, Pearson `R` (5-fold mean ± std across folds, **plus** 4-fold mean over strictly untouched folds `{0, 2, 3, 4}` to verify zero Fold-1 hyperparam-selection optimism).
  - [ ] **Per-network breakdown:** Separate `ubRMSE`, `RMSE`, `Bias`, `R` for `Mesonet`, `ARM`, `USCRN`, and `SOILSCAPE`.
  - [ ] **Added-value & physics diagnostics:** `PSD1`, `PSD2`, 9 km re-aggregation $R^2$ & RMSE, and porosity violation fraction (`θ_hat < 0` or `θ_hat > θ_sat`).
  - [ ] **Stratified error breakdowns:**
    - [ ] SMAP outage windows (`2019-06-19..2019-07-23`, `2022-08-06..2022-09-20`) vs. nominal SMAP days.
    - [ ] POLARIS `clay_0_5` texture bins.
    - [ ] `lst_imputed_mask == 0` (clear-sky) vs. `1` (Step 4A cloud-filled), reported per fold.
    - [ ] Winter vs. warm season, plus annual breakdown across all 11 years (`2015–2025`, tagging dry/drought vs. wet/pluvial years).
  - [ ] **Run provenance manifest (`run_manifest.json`):** exact YAML config, git commit hash, parameter count, peak VRAM (GB), wall-clock time per fold, seed, and feature manifest.
- [ ] Build thin diagnostic notebook `notebooks/visualization/06_exp00_diagnostics.ipynb` reading `Outputs/Step4B/exp00/` to plot:
  - [ ] 1 km predicted soil moisture & residual ($\Delta\theta$) spatial maps on wet, dry, and storm days (checking for station bullseyes, checkerboard artifacts, and riparian/terrain sharpness).
  - [ ] Predicted vs. observed scatter plots and time series per network (`Mesonet`, `ARM`, `USCRN`, `SOILSCAPE`).
  - [ ] Baseline progression bar chart (`Raw SMAP → Stage 1 LGBM → Stage 1 U-Net → Stage 2 EXP-00`).
- [ ] **Gate B Sign-Off Criteria (Required before branching `EXP-01`+):**
  - [ ] `EXP-00` Stage 2 beats raw 9 km SMAP L4 on 5-fold `ubRMSE` and `R` with clean 9 km re-aggregation consistency ($R^2 \ge 0.95$), negligible bound violations, and no visual station bullseyes.
  - [ ] Commit & tag `main` at `gate-b-exp00-reference`.

---

## Phase 6 — Post-EXP-00 Rules (For Future Branches)

- [ ] Implement each candidate experiment on its own git branch off `gate-b-exp00-reference` (`exp/01-stage4-precip`, `exp/02-causal-tcn`, `exp/03-transformers`, `exp/04-prithvi-hls`, `exp/05-grid-graph`), reusing `v2` data, `spatial_folds.npy`, and `eval-4b` identically.
- [ ] For `EXP-01`, use **NOAA NCEP Stage IV (~4 km hourly radar+gauge QPE)** over `[t-6h, t]`, `[t-24h, t]`, `[t-72h, t]` with explicit coverage masks.
- [ ] Apply the **two-step promotion gate** to every candidate: must beat `EXP-00` on **Fold 0 + Fold 1** first → then run full 5-fold CV and promote only if mean `ubRMSE` improves by **≥ 0.0015 m³/m³** (or **≥ 3% relative**) on **≥ 4/5 folds** with no regression in `|Bias|` (`> 0.003`), 9 km $R^2$ (`> 0.01`), or any individual network.
- [ ] Run **Finalist Confirmation** on the winning model (plus `EXP-00` control) using **multi-seed 5-fold CV** and **full 10-year Leave-One-Year-Out CV (`2016–2025`, 16-day boundary embargo)** on Colab / RTX 4070.
