# Implementation Plan: `EXP-01` — Event-Aligned Precipitation Features (NOAA MRMS 1 km QPE)

## Goal Description

`EXP-01` tests whether **sub-daily, overpass-aligned 1 km precipitation timing** adds predictive skill for 1 km daily surface soil moisture downscaling beyond daily Daymet totals (`prcp`, `prcp_lag1`, `API_7d/14d/30d`, `days_since_rain`).

**Background & Locked Baseline:**
* **Gate A (`downscale` v2 data contract)** is locked (`3,929` daily frames `2015-03-31`–`2025-12-31`, `167 × 278` `EPSG:32614` grid, SMAP `13:30 UTC` / `[12:00, 15:00]` UTC `window_mean`, `135,771` clean station-days).
* **Gate B (`EXP-00 v2` reference)** is complete. The strongest locked 5-fold reference is `cv5_film_spca_sfam` (`LocalResAttnUNet + Static-FiLM + SPCA(sensor_family)`):
  * Calibrated (`pred_cal`): `ubRMSE = 0.0683`, `RMSE = 0.0685`, `Bias = +0.0052`, `R = 0.7690`, `R² = +0.5839`, `StMed R² = 0.7121`
  * Physical (`theta_phys`): `ubRMSE = 0.0737`, `RMSE = 0.0762`, `Bias = -0.0194`, `R = 0.7203`, `9km r = 0.878`
* **Why NOAA MRMS 1 km QPE:**
  * Native **`0.01° × 0.01°` (~1 km)** CONUS radar+gauge grid — matches our 1 km `EPSG:32614` `MasterGrid` directly without 4× spatial upsampling (unlike 4 km Stage IV or ~11 km ERA5-Land/IMERG).
  * Publishes **native `06H`, `24H`, and `72H` gauge-corrected accumulation GRIB2 files directly at `13:00 UTC`**, requiring only **3 tiny `.grib2.gz` files/day (`11,787` files total)** instead of `94,368` hourly files — an **8× speedup** with unauthenticated HTTPS access.

**What this change accomplishes:**
1. Ingests **NOAA MRMS 1 km QPE (`06H`, `24H`, `72H`) at `13:00 UTC`** for `2015-03-31`–`2025-12-31`:
   * **MRMS v11 (`2015-03-31`–`2020-10-14`):** `GaugeCorr_QPE_{06H,24H,72H}` from Iowa Environmental Mesonet (`mtarchive.geol.iastate.edu`).
   * **MRMS v12+ (`2020-10-15`–`2025-12-31`):** `MultiSensor_QPE_{06H,24H,72H}_Pass2` from NOAA Open Data Dissemination on AWS (`noaa-mrms-pds.s3.amazonaws.com`, with IEM fallback).
2. Verifies GRIB2 accumulation-ending timestamps and units natively via `rasterio` (GDAL `3.12.2` GRIB driver), audits the `v11 → v12` continuity across `2020-10-15`, and compiles a **zero-overwrite versioned sidecar cache** (`Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip/`) with 6 channels (`mrms_prcp_{6h,24h,72h}` + `mrms_valid_{6h,24h,72h}`) and fold-strict training scalers.
3. Wires optional sidecar channels cleanly into `V2TrainConfig`, `PixelZTemporalDataset`, `PixelZGPUInputPreprocessor`, `train_v2.py`, and `pixelz_lgbm.py` without modifying `dynamic_base.dat`, `v2_raw_fp16.dat`, or `scalers.json`.
4. Adds **event-stratified rain & dry-down diagnostics** (`by_rain_regime`) and an automated `EXP-01` ablation & promotion-gate report against `cv5_film_spca_sfam`.

---

## Locked Decisions

> [!NOTE]
> All key design decisions for `EXP-01` are finalized below:
> 1. **Locked Reference Backbone:** `cv5_film_spca_sfam` (`LocalResAttnUNet`, `use_static_film=true`, `use_spca=true`, `spca_mode=sensor_family`) as the `EXP-00 v2` control for all `EXP-01` ablations, plus a fast 5-fold `Pixel-Z LGBM` tabular sanity screen.
> 2. **Strict Causal UTC Cutoff (`13:00 UTC`):** Pull MRMS `06H`, `24H`, and `72H` accumulations with valid timestamp `YYYYMMDD-130000` UTC (strictly `<= 13:30 UTC` overpass midpoint, zero future leakage):
>    * `mrms_prcp_6h`: `07:00–13:00 UTC`
>    * `mrms_prcp_24h`: `day-1 13:00` → `day 13:00 UTC`
>    * `mrms_prcp_72h`: `day-3 13:00` → `day 13:00 UTC`
> 3. **MRMS v11 → v12 Sources & Tiered Fallback:**
>    * `2015-03-31`–`2020-10-14` (MRMS v11): `GaugeCorr_QPE_{06H,24H,72H}` (IEM `mtarchive`) → `RadarOnly_QPE_*` fallback.
>    * `2020-10-15`–`2025-12-31` (MRMS v12+): `MultiSensor_QPE_{06H,24H,72H}_Pass2` (AWS `noaa-mrms-pds`, IEM mirror) → `Pass1` → `RadarOnly_QPE_*` fallback.
>    * Track exact `source_tier` per day/window (`0=missing`, `1=primary`, `2=pass1/radar_fallback`). Leave missing days and MRMS negative sentinels (`-3.0`/`-1.0`) strictly as `NaN` with `mrms_valid_* = 0.0` (never zero-imputed).
>    * Run an **11-year availability probe** (1 sample date per year `2015..2025`) before bulk download to confirm `06H`/`24H`/`72H` presence across all years (with optional `01H`-sum fallback if any early year lacks a multi-hour archive).
>    * Run an explicit **v11 vs. v12 continuity audit** (mean, P95, rain-day frequency, and correlation/bias vs Daymet daily `prcp` pre- vs. post-`2020-10-15`) and report `by_mrms_era` (`v11_2015_2020` vs `v12_2020_2025`) in `EXP-01` diagnostics.
> 4. **Normalization Policy:** Standardize `mrms_prcp_{6h,24h,72h}` as **translation-invariant forcing channels** (fold-strict global `log1p` mean/std, matching Daymet `prcp`/`prcp_lag1`, rather than per-pixel Z-scoring which amplifies noise on dry western pixels) and keep `mrms_valid_{6h,24h,72h}` unscaled in `[0, 1]`.
> 5. **Storage & Compute Discipline:** Crop GRIB2 files immediately to Northern Oklahoma (`167 × 278`) into yearly NetCDFs (~0.35 GB total) + a zero-overwrite `float16` sidecar memmap (~1.1 GB). Screen `+6h`, `+24h`, `+72h`, and `+all` on **Fold 0 + Fold 1** first; run full **5-fold CV (`--mode cv5`)** only on variant(s) that beat `EXP-00 v2` on both folds.
> 6. **Documentation Sync:** Update `Plan.md` §7 (`EXP-01`) during execution to document the switch from 4 km Stage IV to native 1 km MRMS and the v11→v12 continuity audit.

---

## Architecture & Data Flow

```mermaid
flowchart TD
    A1["IEM MTArchive (2015-03-31..2020-10-14)\nGaugeCorr_QPE_{06H,24H,72H} @ 13:00 UTC"] --> B["mrms_precip.py: ingest-mrms\nVerify GRIB2 valid time & units\n-> Bilinear warp 0.01 deg to 167x278 EPSG:32614"]
    A2["AWS noaa-mrms-pds (2020-10-15..2025-12-31)\nMultiSensor_QPE_{06H,24H,72H}_Pass2 @ 13:00 UTC"] --> B
    B --> C["Data/Oklahoma/Satellite/Processed/MRMS/\nmrms_qpe_1km_{year}.nc (~0.35 GB total)"]
    C --> D["mrms_precip.py: build-mrms-features\nValid masks + v11->v12 continuity audit\nFold-strict log1p scalers (folds 0..4)"]
    D --> E["Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip/\nmrms_precip_1km.dat (fp16, 3929x6x167x278, ~1.1 GB)\nmrms_scalers.json + mrms_meta.json"]
    E --> F["PixelZTemporalDataset + PixelZGPUInputPreprocessor\nReads untouched v2_raw_fp16.dat (25ch) +\nselected sidecar channels (+2ch or +6ch)"]
    F --> G["LocalResAttnUNet + Static-FiLM + SPCA(sensor_family)\nin_channels = 27 (single window) or 31 (combined)"]
    G --> H["eval/diagnostics.py\nCore + PSD1/2 + 9km + by_rain_regime\n+ check_promotion_gate vs cv5_film_spca_sfam"]
```

---

## Proposed Changes

### Component 1: NOAA MRMS 1 km QPE Ingestion & Sidecar Compiler

#### [NEW] [mrms_precip.py](src/thesis_sm/data/mrms_precip.py)

Handles end-to-end MRMS 1 km QPE acquisition, verification, reprojection, continuity auditing, and sidecar compilation using `rasterio` (GDAL `3.12.2` native `GRIB` driver + `/vsigzip/`):

* **Constants & Channel Contract:**
  ```python
  MRMS_WINDOWS_HOURS: tuple[int, ...] = (6, 24, 72)
  MRMS_CHANNEL_NAMES: tuple[str, ...] = (
      "mrms_prcp_6h",
      "mrms_valid_6h",
      "mrms_prcp_24h",
      "mrms_valid_24h",
      "mrms_prcp_72h",
      "mrms_valid_72h",
  )
  MRMS_LOG1P_CHANNELS: frozenset[str] = frozenset(
      {"mrms_prcp_6h", "mrms_prcp_24h", "mrms_prcp_72h"}
  )
  MRMS_TARGET_CUTOFF_UTC_HOUR: int = 13  # strictly causal <= 13:30 UTC
  MRMS_V12_SWITCH_DATE: str = "2020-10-15"
  ```
* **URL Resolution & Fallback Chain (`resolve_mrms_urls`):**
  * For `date < 2020-10-15` (MRMS v11):
    1. Primary: `https://mtarchive.geol.iastate.edu/{Y}/{M:02d}/{D:02d}/mrms/ncep/GaugeCorr_QPE_{W:02d}H/GaugeCorr_QPE_{W:02d}H_00.00_{YMD}-{H:02d}0000.grib2.gz`
    2. Fallback: `RadarOnly_QPE_{W:02d}H` at the same IEM path (tagged `tier=2` in metadata).
  * For `date >= 2020-10-15` (MRMS v12+):
    1. Primary: `https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_{W:02d}H_Pass2_00.00/{YMD}/MRMS_MultiSensor_QPE_{W:02d}H_Pass2_00.00_{YMD}-{H:02d}0000.grib2.gz`
    2. Fallback 1: IEM `mtarchive` `MultiSensor_QPE_{W:02d}H_Pass2`
    3. Fallback 2: AWS `MultiSensor_QPE_{W:02d}H_Pass1` (tagged `tier=2`)
  * Supports `--source-dir <path>` for offline/local pre-downloaded GRIB2 files as well.
* **GRIB2 Verification & Reprojection (`read_and_warp_mrms_grib2`):**
  * Decompresses `.grib2.gz` in memory / temp file and opens with `rasterio.open`.
  * Inspects band 1 GRIB tags (`GRIB_VALID_TIME`, `GRIB_UNIT`, `GRIB_COMMENT`) on verification pass to confirm `mm` / `kg/m^2` units and `13:00 UTC` valid time.
  * Converts MRMS missing/no-coverage sentinels (`< 0.0`, e.g., `-3.0` / `-1.0`, or `>= 9999.0`) strictly to `np.nan` before reprojection.
  * Crops the CONUS `0.01° × 0.01°` grid to a buffered Oklahoma bounding box (`bbox ± 0.25°`) first (fast!) and warps via `rasterio.warp.reproject(..., resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)` onto `MasterGrid` (`167 × 278`, `EPSG:32614`).
* **Resumable Yearly Ingestion (`ingest_mrms_qpe`):**
  * Processes year by year (`2015..2025`), skipping completed `mrms_qpe_1km_{year}.nc` files unless `--overwrite`.
  * Uses bounded `ThreadPoolExecutor` (e.g., `workers=4` polite for IEM, `workers=8` for AWS S3) with exponential backoff on HTTP 429/5xx.
  * Writes `Data/Oklahoma/Satellite/Processed/MRMS/mrms_qpe_1km_{year}.nc` containing `prcp_6h`, `prcp_24h`, `prcp_72h` (`float32`, compressed), plus `source_tier_{6h,24h,72h}(time)` (`int8`: `0=missing, 1=primary_gauge_corr_or_pass2, 2=fallback`), logging per-day atomic progress to `/tmp/thesis_sm_progress.log`.
* **Sidecar Cache & Fold-Strict Scaler Builder (`build_mrms_feature_cache`):**
  * Reads the yearly NetCDFs aligned to `metadata.json["dates"]` (`3,929` days).
  * For each window `W in (6, 24, 72)`:
    * `valid_W = (np.isfinite(prcp_W) & valid_land_mask).astype(np.float32)` (`1.0` if valid land observation, `0.0` if missing/water).
    * `prcp_W = np.where(valid_W > 0.5, np.clip(prcp_W, 0.0, None), np.nan)`.
  * Writes atomic sidecar files under `Data/Oklahoma/Compiled/downscale/extra_features/mrms_precip/`:
    * `mrms_precip_1km.dat`: `float16` memmap `(3929, 6, 167, 278)` (~1.11 GB).
    * `mrms_scalers.json`: fold-strict (`fold_0..4`) `{mean, std}` computed strictly on `valid_land_mask & (spatial_folds != val_fold)` after `log1p(clip(x, 0, None))` for `mrms_prcp_*`, and `{mean: 0.0, std: 1.0}` for `mrms_valid_*` (preserving exact `[0, 1]` validity indicator semantics like `lst_imputed_mask`).
    * `mrms_meta.json`: full provenance (`v11_product`, `v12_product`, `v12_switch_date`, `cutoff_utc_hour: 13`, `native_resolution_km: 1.0`, `channel_names`, `log1p_channels`, `unscaled_channels`, per-year missing-day counts, and **v11 vs. v12 continuity stats** comparing pre- and post-`2020-10-15` distributions and correlation with Daymet `prcp`).
* **Verification (`verify_mrms_feature_cache`):**
  * Validates shapes, dtypes, finite rates, non-negativity, `valid in {0, 1}`, fold-strict scalers, v11→v12 continuity ratios, and prints `mrms_prcp_24h` vs Daymet daily `prcp` correlation & bias at Oklahoma station pixels.

---

### Component 2: Zero-Overwrite Sidecar Wiring in Modeling Pipeline

#### [MODIFY] [config.py](src/thesis_sm/modeling/config.py)

Add two optional fields to `V2TrainConfig` (defaulting to `None` / `()` so all existing `EXP-00 v2` configs remain untouched):

```python
@dataclass
class V2TrainConfig:
    ...
    extra_feature_dir: Path | None = None
    extra_feature_channels: tuple[str, ...] = ()
```

In `V2TrainConfig.__post_init__`, normalize `extra_feature_dir` to `Path | None` and `extra_feature_channels` to `tuple[str, ...]`, validating that `extra_feature_dir` is set whenever `extra_feature_channels` is non-empty.

#### [MODIFY] [dataset.py](src/thesis_sm/modeling/dataset.py)

Extend `PixelZTemporalDataset` and `PixelZGPUInputPreprocessor` cleanly without modifying `v2_raw_fp16.dat`:

* **`PixelZTemporalDataset.__init__`**:
  * Accept `extra_feature_dir: str | Path | None = None` and `extra_feature_channels: Sequence[str] = ()`.
  * Auto-discover `<extra_feature_dir>/mrms_meta.json` (or generic `meta.json`) and `<extra_feature_dir>/mrms_scalers.json` (or `scalers.json`) for `fold_{val_fold}`, validating `n_days` and `grid_shape`.
  * Open read-only `self.extra_mm = np.memmap(..., dtype=np.float16, mode="r", shape=(n_days, n_extra_total, h, w))`.
  * Append requested channels to `self.channel_names` (`self.n_channels = 25 + len(extra_feature_channels)`), increment `self.n_raw`, append `0.0` offsets, and concatenate `extra_mm[...][:, extra_sel_idx]` in `_read_raw_days` and `_read_selected_days`.
  * `prefetch_patch_epochs`, `iter_buffered_train_patch_batches`, `iter_full_grid_batches`, and the `0.50 GB` RAM budget automatically carry the extra channels with zero duplicated buffering code.
* **`PixelZGPUInputPreprocessor`**:
  * Register `extra_src_idx`, `extra_log1p_mask`, `extra_mean`, `extra_inv_std`.
  * In `transform_train_patch_batch` and `transform_full_grid_batch`, normalize extra channels (`log1p` where flagged, `(x - mean) * inv_std`, masking `NaN`/water to `0.0`) and concatenate `x_seq = torch.cat([z_norm, f_norm, e_norm], dim=1)`.
  * `x_seq` flows identically through 3-bit GPU D4 augmentation and `channels_last` conversion.

#### [MODIFY] [train_v2.py](src/thesis_sm/modeling/train_v2.py)

* Pass `extra_feature_dir=v2.extra_feature_dir` and `extra_feature_channels=v2.extra_feature_channels` into `PixelZTemporalDataset`.
* Resolve `in_channels = train_ds.n_channels` when calling `build_v2_model` (`27` for single-window ablations, `31` for combined).
* Print active `extra_feature_channels` in the startup banner and log them + MRMS provenance (`cutoff_utc_hour`, `native_resolution_km`, `v12_switch_date`) to MLflow and `run_manifest.json`.

#### [MODIFY] [pixelz_lgbm.py](src/thesis_sm/modeling/pixelz_lgbm.py)

* Add optional `extra_feature_dir` and `extra_feature_channels` support so we can run a 2-minute 5-fold tabular `Pixel-Z LGBM` ablation (`+6h`, `+24h`, `+72h`, `+all`) before GPU runs.

---

### Component 3: Event-Stratified Rain & Dry-Down Diagnostics + Promotion Gate Report

#### [MODIFY] [baselines.py](src/thesis_sm/eval/baselines.py)

* Update `load_enriched_ground_obs(...)` to attach `daymet_prcp`, `days_since_rain`, and — when the MRMS sidecar exists — `mrms_prcp_6h`, `mrms_prcp_24h`, `mrms_prcp_72h`, `mrms_valid_24h`.

#### [MODIFY] [diagnostics.py](src/thesis_sm/eval/diagnostics.py)

* Add `tag_rain_regime(df: pd.DataFrame) -> np.ndarray`:
  * `active_rain_6h`: `mrms_prcp_6h >= 1.0 mm` (pre-overpass wetting event)
  * `recent_rain_24h`: `mrms_prcp_6h < 1.0 mm` and `mrms_prcp_24h >= 2.0 mm`
  * `early_drydown_72h`: `mrms_prcp_24h < 2.0 mm` and `mrms_prcp_72h >= 2.0 mm`
  * `extended_dry`: `mrms_prcp_72h < 2.0 mm` (falls back to `days_since_rain` when MRMS columns are absent)
* Add `by_rain_regime`, `by_heavy_rain` (`>= 10.0 mm` in 24h), and `by_mrms_era` (`v11_2015_2020` vs `v12_2020_2025`) to `evaluate_predictions_table(...)` when MRMS columns are present.
* Add `build_exp01_ablation_report(...)` comparing all `EXP-01` runs against `cv5_film_spca_sfam` with `check_promotion_gate(...)`, writing `Outputs/Step4B/exp01/exp01_ablation_report.{json,md}`.

---

### Component 4: CLI Subcommands, Documentation & Experiment Configs

#### [MODIFY] [cli.py](src/thesis_sm/cli.py)

Add CLI subcommands and flags:
* `thesis-sm ingest-mrms --config configs/oklahoma.yaml [--start-year Y] [--end-year Y] [--workers 4] [--source-dir PATH] [--overwrite]`
* `thesis-sm build-mrms-features --config configs/oklahoma.yaml [--overwrite]`
* `thesis-sm verify-mrms-features --config configs/oklahoma.yaml`
* `thesis-sm build-exp01-report --config configs/exp01_mrms_all.yaml --ref-dir Outputs/Step4B/exp00_v2/local_unet/cv5_film_spca_sfam --exp01-dir Outputs/Step4B/exp01`
* Add `--extra-channels` optional override on `train-v2` and `train-pixelz-lgbm`.

#### [MODIFY] [Plan.md](Plan.md)

* Update §7 (`EXP-01`) to document the switch from 4 km Stage IV to native 1 km NOAA MRMS QPE (`GaugeCorr_QPE` v11 + `MultiSensor_QPE_Pass2` v12 at `13:00 UTC`), the tiered fallback policy (`source_tier`), and the `v11 → v12` continuity audit.

#### [NEW] Experiment Configs under `configs/`

All 4 configs inherit the exact locked `cv5_film_spca_sfam` hyperparameters (`arch: local_res_attn_unet`, `use_static_film: true`, `use_spca: true`, `spca_mode: sensor_family`, seed=42), differing **only** in `extra_feature_channels`, `in_channels`, and checkpoint/output directories:
* [NEW] [exp01_mrms_6h.yaml](configs/exp01_mrms_6h.yaml) — `[mrms_prcp_6h, mrms_valid_6h]` (`in_channels: 27`)
* [NEW] [exp01_mrms_24h.yaml](configs/exp01_mrms_24h.yaml) — `[mrms_prcp_24h, mrms_valid_24h]` (`in_channels: 27`)
* [NEW] [exp01_mrms_72h.yaml](configs/exp01_mrms_72h.yaml) — `[mrms_prcp_72h, mrms_valid_72h]` (`in_channels: 27`)
* [NEW] [exp01_mrms_all.yaml](configs/exp01_mrms_all.yaml) — all 6 channels (`in_channels: 31`)

---

### Component 5: Automated Unit Tests

#### [NEW] [test_exp01_mrms.py](tests/test_exp01_mrms.py)

Self-contained tests in temporary directories:
1. **URL resolution & v11/v12 switch test:** Verifies `2020-10-14` routes to IEM `GaugeCorr_QPE_*` and `2020-10-15` routes to AWS `MultiSensor_QPE_*_Pass2`, with exact `130000` UTC timestamps.
2. **Missing-sentinel & validity mask test:** Verifies MRMS negative sentinels (`-3.0`, `-1.0`) become `NaN` with `mrms_valid_* = 0.0` and never leak as `0.0` rain into scalers.
3. **Fold-strict scaler test:** Verifies `mrms_scalers.json` excludes held-out `val_fold` and water pixels, applies `log1p` to `mrms_prcp_*`, and keeps `mrms_valid_*` at `mean=0, std=1`.
4. **Dataset & GPU preprocessor parity test:** Tests `PixelZTemporalDataset` + `PixelZGPUInputPreprocessor` with 2 and 6 extra channels (27ch & 31ch), `NaN` handling, and D4 augmentation alignment.
5. **End-to-end `train_v2` smoke test & rain-regime diagnostics test:** Runs `LocalResAttnUNet + Static-FiLM + SPCA(sensor_family)` on synthetic temp data with 27ch and 31ch, and verifies `tag_rain_regime` + `by_rain_regime` + `by_mrms_era` in `evaluate_predictions_table`.

---

## Verification Plan

### Automated Tests
```bash
.venv/bin/python -m unittest tests.test_exp01_mrms -v
.venv/bin/python -m unittest tests.test_v2_models_and_clim tests.test_metrics_4b -v
.venv/bin/python -m unittest discover -s tests -v
```

### Data & Scientific Verification (Staged Execution After Approval)
1. **11-year availability & sample GRIB2 probe (1 sample date/year `2015..2025`):** Verify `GRIB_VALID_TIME`, `mm` units, `-3.0` missing sentinels, `06H`/`24H`/`72H` archive presence, and alignment onto the `167 × 278` `EPSG:32614` MasterGrid before running the full download.
2. **Full MRMS ingestion & continuity verification:**
   ```bash
   .venv/bin/thesis-sm ingest-mrms --config configs/oklahoma.yaml
   .venv/bin/thesis-sm build-mrms-features --config configs/oklahoma.yaml
   .venv/bin/thesis-sm verify-mrms-features --config configs/oklahoma.yaml
   ```
   Confirm missing-day rate, v11 (`2015–2020`) vs v12 (`2020–2025`) distribution continuity, and strong correlation between `mrms_prcp_24h` and Daymet `prcp` at Oklahoma stations.
3. **Fast tabular sanity check (`Pixel-Z LGBM`):** Run 5-fold `Pixel-Z LGBM` with `+6h`, `+24h`, `+72h`, `+all`.
4. **GPU smoke test & VRAM/throughput check:**
   ```bash
   .venv/bin/thesis-sm train-v2 --config configs/exp01_mrms_all.yaml --mode inner_val --fold 0 --smoke-test
   ```
5. **Fold 0 + Fold 1 Screen (`+6h`, `+24h`, `+72h`, `+all`) → 5-Fold CV (`--mode cv5`) & Promotion Gate:**
   Screen on Fold 0 + Fold 1 first; run full 5-fold CV on winning variant(s) and evaluate via `thesis-sm build-exp01-report` against `cv5_film_spca_sfam` (`ubRMSE` gain `>= 0.0015 m³/m³` or `>= 3%` on `>= 4/5` folds).
