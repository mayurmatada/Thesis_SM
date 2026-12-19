# Thesis_SM — Multi-Region 9 km → 1 km SMAP Soil Moisture Downscaling

End-to-end, config-driven deep learning pipeline that downscales 9 km **SMAP L4 (`SPL4SMGP` V8)** surface soil moisture to **1 km daily (0–5 cm, m³/m³)** using multi-modal Earth observation data, Rectified Flow LST gap-filling (**Step 4A**), spatiotemporal neural networks stacked with a decomposed anomaly LightGBM hybrid (**Step 4B**), full-map 5-fold ensemble GeoTIFF inference, and an automated 22-figure publication diagnostic suite.

---

## Champion Architecture & Verified 5-Fold Spatial CV Results

The locked champion pipeline is **`exp05a_p5`**:

- **Neural backbone:** `P5_mega48_mrms_sar_swir_reg` — `MegaSMNet [48, 96]` with `Static-FiLM` conditioning, `SPCA(sensor_family)` invariance, **1 km NOAA MRMS QPE** precipitation, **Sentinel-1 SAR** backscatter/RVI anomalies, and **MODIS SWIR** optical water-index sidecars (`configs/colab_pruned_sweep.yaml`).
- **Hybrid stacker:** **`EXP-05A`** — 161-feature decomposed anomaly LightGBM trained strictly out-of-fold (`thesis-sm train-exp05a-hybrid`).

### Verified 5-Fold 40 km Spatial Block CV Summary (2015-03-31 – 2025-12-31)

| Region | Config | Stations (Obs) | Networks | `cal_ubRMSE` | `within_ubRMSE` | `between_std` | Bias | `R²_9km` (P5 neural) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Northern Oklahoma** (`167 × 278`) | [`configs/oklahoma.yaml`](configs/oklahoma.yaml) | 62 (135,771) | Mesonet, ARM, USCRN, SOILSCAPE | **0.06488** | 0.04771 | 0.04397 | +0.00604 | 0.6781 (0.7518) |
| **TxSON** | [`configs/txson.yaml`](configs/txson.yaml) | 36 (86,446) | TxSON | **0.06342** | 0.03176 | 0.05489 | -0.01442 | 0.7387 (0.7876) |
| **Full Upper (Southern Great Plains)** | [`configs/full_upper.yaml`](configs/full_upper.yaml) | 301 (732,969) | Mesonet, ARM, SCAN, SOILSCAPE, TWDB, USCRN, WTM | **0.06758** | 0.05186 | 0.04334 | +0.00591 | 0.7461 (0.8063) |

- Northern Oklahoma full-map `exp05a_p5` also achieves `cal_R² = 0.6334` and `cal_st_med_r2 = 0.7709`.
- Source reports: [`Outputs/Step4B/exp05a_p5/full_promotion_gate_report.json`](Outputs/Step4B/exp05a_p5/full_promotion_gate_report.json), [`Outputs/Step4B/TxSON_exp05a_p5/full_promotion_gate_report.json`](Outputs/Step4B/TxSON_exp05a_p5/full_promotion_gate_report.json), and [`Outputs/Step4B/Full_Upper_exp05a_p5/full_promotion_gate_report.json`](Outputs/Step4B/Full_Upper_exp05a_p5/full_promotion_gate_report.json).

---

## Full Pipeline Capabilities

### 1. Satellite Data Ingestion & Extra Sidecars
- **Google Earth Engine (GEE) exports** (`export-gee`, `status-gee`, `sync-drive`): Resumable batch exports for SMAP L4, Daymet V4, `MOD11A1`/`MYD11A1` LST, `MCD43A4` NBAR/SWIR, Sentinel-1 SAR, ERA5-Land, POLARIS soil properties, DEM/hydrology (via `pysheds`), and JRC surface water.
- **NOAA MRMS 1 km QPE** (`ingest-mrms`, `build-mrms-features`, `verify-mrms-features`): 06H, 24H, and 72H radar-gauge precipitation accumulations aligned to the SMAP overpass window (13:00 UTC), stored as zero-overwrite `fp16` sidecar caches with fold-strict scalers.
- **Extra feature sidecars (`G1`–`G4`)** (`build-extra-sidecars`, [`src/thesis_sm/data/extra_sidecars.py`](src/thesis_sm/data/extra_sidecars.py)): Zero-overwrite sidecar groups written under `Compiled/downscale/extra_features/`:
  - `G1` (`static_hydro_subsurface.npy`): POLARIS subsurface & MERIT Hydro static covariates.
  - `G2` (`cdl_nlcd.dat`): Annual-to-daily USDA CDL crop and NLCD land-cover fractions.
  - `G3` (`swir_flux.dat`): Daily `MCD43A4` SWIR optical water indices (`optram_str`, `ndmi`, `nmdi`) plus SMAP/ERA5 flux, rootzone, and profile channels with Pixel-Z climatology.
  - `G4` (`s1_sar.dat`): Causal Sentinel-1 VV/VH backscatter anomalies, RVI, and days-since-overpass.
- **Extensible datasets:** Add any GEE collection under `datasets.extra_sources` in a region YAML (see [`configs/template_region.yaml`](configs/template_region.yaml)) to automatically export, reproject, and stack into `dynamic_base.dat`.
- **Multi-region streaming processor** (`stream-process`): Streams raw GEE GeoTIFFs stage-by-stage from Drive across one or more overlapping regions to keep disk usage minimal.

### 2. Ground Networks, Interactive Coverage Designer & Scientific Contract
- **Compatible 5 cm point-probe networks:** Automatically pools surface probes across `Oklahoma Mesonet` ([`src/thesis_sm/data/ground_mesonet.py`](src/thesis_sm/data/ground_mesonet.py)), `ARM`, `USCRN`, `SOILSCAPE`, `SCAN`, `TxSON`, and `TexMesonet` (`TWDB` + `WTM` via public S3 scraper `scrape-texmesonet`), reusing the shared pool under `Data/Shared/Ground_SM/`.
- **Strict exclusions:** Drops `PBO_H2O` (GPS-IR ~300 m) and `COSMOS` (~300–600 m, 15–70 cm) due to incompatible sensor physics and measurement footprints.
- **Data hygiene:** Zero ML imputation on ground targets (`NaN` stays `NaN`), frozen-soil (`soil_temp_c < 1.5 °C`) and snow masking, and **40 km spatial block cross-validation** folds.
- **Interactive coverage & region designer (`audit-ground-coverage`, [`src/thesis_sm/data/ground_coverage.py`](src/thesis_sm/data/ground_coverage.py)):** Evaluates candidate bounding boxes with SMAP 9 km snapping and outputs `ground_coverage_summary.md`, `station_map.png`, and an interactive `station_map.html` map (with US state overlays, existing config bounding boxes, and built-in Champion P5 region YAML generation). `audit-timestamps` inspects raw SMAP L4 UTC overpass matching policies.

### 3. 1 km Metric Grid & Memory-Mapped Compilation
- **`MasterGrid`** (`src/thesis_sm/grid.py`): Auto-selects center UTM zone (`EPSG:326xx`/`327xx`), metric 1 km dimensions, and U-Net-divisible padding.
- **Analytic MODIS Sinusoidal warp** (`sinu-sphere-lonlat-passthrough-v2`): Avoids GDAL/PROJ 9.8's ~17.6 km north datum shift.
- **Memory-mapped outputs:** Produces `fp16`/`fp32` `.dat` memmaps, `metadata.json`, fold-strict scalers (`scalers_4a.json`, `scalers_4b.json`), and unsupervised per-pixel climatology (`build-pixel-clim`) under `Data/<region>/Compiled/`.

### 4. Step 4A — Rectified Flow LST Reconstruction
- `train-step4a` trains and ensembles a 5-fold **Rectified Flow U-Net** to reconstruct cloud-gapped MODIS Day/Night LST with posterior uncertainty estimation, emitting `lst_recon_4a.dat` and `scalers_4b.json`.
- Supports sliding-window tiled inference (`--crop-size`, `--tile-overlap`) for large regional domains.

### 5. Step 4B — Downscaling Models, Baselines & Hybrid Stacking
Registered neural architectures in `src/thesis_sm/models/`:

| Registry Name | Module | Description |
| :--- | :--- | :--- |
| `mega_sm_net` | [`src/thesis_sm/models/mega_sm_net.py`](src/thesis_sm/models/mega_sm_net.py) | Champion backbone (`P5_mega48_mrms_sar_swir_reg`) |
| `local_res_attn_unet` | [`src/thesis_sm/models/local_unet.py`](src/thesis_sm/models/local_unet.py) | Local residual-attention U-Net with Static-FiLM / SPCA |
| `local_res_attn_unet_tcn` | [`src/thesis_sm/models/temporal_unet.py`](src/thesis_sm/models/temporal_unet.py) | Temporal-TCN fusion U-Net (`dual`, `bottleneck`, `fullres`) |
| `hydro_st_net` | [`src/thesis_sm/models/hydro_st_net.py`](src/thesis_sm/models/hydro_st_net.py) | Spatiotemporal hydrological network |
| `exp00_res_attn_unet` | [`src/thesis_sm/models/unet.py`](src/thesis_sm/models/unet.py) | EXP-00 residual-attention U-Net baseline |

Key modeling features:
- **Conditioning & invariance:** `Static-FiLM` (`pre_norm` / `post_norm_dual`), `SPCA` (`binary`, `network`, `sensor_family`, `sensor_family_v2`), porosity-bounded heads (`sigmoid`, `linear_clamped`, `temp_sigmoid`), and 9 km mass-conservation + KGE/tail-weighted losses.
- **Baselines & two-stage workflows:** Raw SMAP 9 km baseline (`eval-smap-baseline`), Stage 1 LightGBM proxy (`train-stage1-lgbm`), Stage 1/2 U-Net (`train-stage1-unet`, `train-stage2-unet`), and 1d/14d Pixel-Z LightGBM (`train-pixelz-lgbm`).
- **Hybrid stacking & temporal holdout:** `train-exp05a-hybrid` (5-fold decomposed anomaly LightGBM) and `train-v2-temporal-holdout` (train 2015–2024, test once on 2025).
- **Sweep queue & hardware portability:** `batch-run` orchestrates multi-model Colab/local queues with Fold 0+1 gating, resume support, Drive sync, MLflow/TensorBoard logging, and auto-profiles (`rtx_4gb`, `gpu_12gb`, `colab_t4`, `colab_l4`, `colab_a100_g4`, `cpu`).

### 6. Evaluation, Full-Map Ensemble Inference & 22-Figure Diagnostics
- **Promotion & diagnostic gates:** 6-gate full-map promotion evaluation ([`src/thesis_sm/eval/exp05a_fullmap_gate.py`](src/thesis_sm/eval/exp05a_fullmap_gate.py)), `static-gate` (ExtraTrees + Spearman BH-FDR), `eval-4b`, `build-phase5-report`, `build-exp01-report`, and `build-exp02-report`.
- **Full-map ensemble inference:** [`src/thesis_sm/eval/ensemble_inference.py`](src/thesis_sm/eval/ensemble_inference.py) and [`notebooks/colab/fullmap_ensemble_inference.ipynb`](notebooks/colab/fullmap_ensemble_inference.ipynb) generate 5-fold `fp16` ensemble memmaps, daily stats, mean maps, and GeoTIFFs under `Outputs/Final/<region>/`.
- **22-figure diagnostic suite:** [`src/thesis_sm/eval/final_viz.py`](src/thesis_sm/eval/final_viz.py) produces scorecards, `st_med` distributions, R² ladders, error decompositions, spatial error maps, hydrographs, residual ACFs, climatology/seasonal maps, and dynamic/static atlases under `Outputs/Final_Viz/<region>/`.
- **Executed regional results notebooks:**
  - [`notebooks/visualization/15_final_results_txson.ipynb`](notebooks/visualization/15_final_results_txson.ipynb)
  - [`notebooks/visualization/16_final_results_northern_ok_ref.ipynb`](notebooks/visualization/16_final_results_northern_ok_ref.ipynb)
  - [`notebooks/visualization/17_final_results_full_upper.ipynb`](notebooks/visualization/17_final_results_full_upper.ipynb)

### 7. Cloud, Colab, Azure VM Processing & Archival Portability
- **Colab runners:** [`notebooks/colab/colab_batch_runner.ipynb`](notebooks/colab/colab_batch_runner.ipynb), [`notebooks/colab/colab_region_runner.ipynb`](notebooks/colab/colab_region_runner.ipynb), [`notebooks/colab/fullmap_ensemble_inference.ipynb`](notebooks/colab/fullmap_ensemble_inference.ipynb).
- **Ephemeral Azure VM processing:**
  - [`scripts/azure_process_regions.sh`](scripts/azure_process_regions.sh): Launches Spot or On-Demand Ubuntu 24.04 VMs with live Azure quota & Retail Prices API SKU discovery (`--list-skus`, `--dry-run`, `--spot` / `--on-demand`, `--auto-poweroff`), uploads `rclone.conf`, and starts processing in a detached `tmux` session.
  - [`scripts/azure_vm_bootstrap.sh`](scripts/azure_vm_bootstrap.sh): Auto-detects/mounts attached NVMe or SCSI data disks, creates a 32 GB swapfile, installs dependencies, pulls shared ground data, runs `stream-process`, and writes a completion marker to Drive.
- **Stage-aware disk cleanup ([`cleanup.sh`](cleanup.sh)):** `./cleanup.sh <region.yaml> [stage] [--dry-run] [--yes]` cleans regenerable artifacts by stage (`auto`, `post-compile`, `post-downscale`, `post-sidecars`, `all`, `workspace-legacy`) while protecting `Data/Shared/` and champion checkpoints/outputs.
- **Bundles & verified archives:** `pack-colab-bundle`, `pack-colab-step4a`, `sync-colab-data`, and SHA-256 verified `.tar.zst` `archive-region` / `restore-region` commands.

### 8. Notebook Suite (`notebooks/`)
- `data_collection/`: GEE download, Mesonet retrieval/scraping, and Colab MRMS 1 km ingestion.
- `data_processing/`: Satellite preprocessing, ISMN & ground compilation, and dataset preparation.
- `modeling/`: Step 4A Rectified Flow LST reconstruction.
- `visualization/`: Diagnostics `03`–`14` (satellite checks, baselines, SPCA comparisons, error anatomy, static bias, station-removal sensitivity, TxSON audit) and executed final results notebooks `15`–`17` (`TxSON`, `northern_ok_ref`, `Full_Upper`).
- `colab/`: Batch sweep runner, region runner, and full-map ensemble inference notebooks.

---

## Installation & Quickstart

Run all commands inside your WSL Ubuntu `.venv` from the repository root:

```bash
cd /home/mayur/Code/Thesis_SM
source .venv/bin/activate

# Install editable offline
pip install --no-build-isolation --no-deps -e .

# Read-only check of the Northern Oklahoma setup
thesis-sm info --config configs/oklahoma.yaml
thesis-sm verify --config configs/oklahoma.yaml --check-4b
```

---

## Spinning Up a New Region (End-to-End)

1. **Create a region config** by copying [`configs/champion_p5_template.yaml`](configs/champion_p5_template.yaml) or [`configs/template_region.yaml`](configs/template_region.yaml) (e.g., `configs/kansas.yaml`):
   - Set `region.name`, `region.bbox` (`[west, south, east, north]`), and `time.start_date` / `time.end_date`.
   - Leave `region.crs: auto` and `region.grid_shape: null` to auto-select the UTM zone and metric 1 km dimensions.
   - Leave `ground.primary_networks: auto` to pool all compatible surface ISMN networks (excluding `PBO_H2O` / `COSMOS`).

2. **Prepare ground observations & export satellite data** (uses your authenticated WSL Earth Engine account):
   ```bash
   # Put ISMN .stm files under Data/<region.name>/Ground_SM/ISMN/
   # Optional: scrape TexMesonet (TWDB + WTM) or audit candidate bboxes
   thesis-sm export-gee --config configs/kansas.yaml --dry-run
   thesis-sm export-gee --config configs/kansas.yaml
   thesis-sm status-gee --config configs/kansas.yaml
   thesis-sm sync-drive --config configs/kansas.yaml --method rclone
   ```

3. **Compile, train & stack**:
   ```bash
   thesis-sm run-local --config configs/kansas.yaml
   thesis-sm train-step4a --config configs/kansas.yaml
   thesis-sm prepare-downscale --config configs/kansas.yaml
   thesis-sm build-mrms-features --config configs/kansas.yaml
   thesis-sm build-extra-sidecars --config configs/kansas.yaml --groups G3 G4
   thesis-sm train-v2 --config configs/colab_pruned_sweep.yaml --region-config configs/kansas.yaml --mode cv5
   thesis-sm train-exp05a-hybrid --region-config configs/kansas.yaml --preds-dir <cv5_dir> --out-dir <out_dir>
   ```
   For large or overlapping regions, use `thesis-sm stream-process` to process raw GeoTIFFs stage-by-stage directly from Drive.

---

## CLI Command Reference (`thesis-sm`)

All subcommands defined in [`src/thesis_sm/cli.py`](src/thesis_sm/cli.py):

### Inspection, GEE & Streaming
| Command | Purpose |
| :--- | :--- |
| `info` | Print resolved grid, dates, datasets, and file status |
| `export-gee` | Submit resumable GEE export tasks (supports `--dry-run`, `--datasets`) |
| `status-gee` | Summarize recent GEE batch tasks |
| `sync-drive` | Download GEE Drive exports to `Raw/` via `rclone` or Drive API |
| `stream-process` | Stream raw GEE GeoTIFFs stage-by-stage across one or more regions |

### Satellite, MRMS & Sidecars
| Command | Purpose |
| :--- | :--- |
| `process-satellite` | Reproject raw GeoTIFFs to processed NetCDFs and static TIFs |
| `ingest-mrms` | Ingest NOAA MRMS 1 km QPE (`06H`, `24H`, `72H` at 13:00 UTC) |
| `build-mrms-features` | Build zero-overwrite MRMS `fp16` sidecar cache and fold scalers |
| `verify-mrms-features` | Verify MRMS cache, scalers, and Daymet correlation |
| `build-extra-sidecars` | Build extra feature sidecars (`G1`–`G4`) |

### Ground Data & Coverage
| Command | Purpose |
| :--- | :--- |
| `compile-ismn` | Scan ISMN `.stm` files into `ISMN_ground_data.parquet` |
| `compile-ground` | Compile ISMN (+ optional holdouts) into `Total_ground.parquet` |
| `scrape-texmesonet` | Scrape TexMesonet (`TWDB` + `WTM`) 5 cm SM/TS from public S3 |
| `audit-ground-coverage` | Audit 5 cm station coverage and score candidate bounding boxes |
| `audit-timestamps` | Audit raw SMAP L4 UTC timestamps and ground matching policies |

### Dataset Compilation & Verification
| Command | Purpose |
| :--- | :--- |
| `compile-dataset` | Compile NetCDFs + ground targets into `Compiled/` memmaps & scalers |
| `run-local` | Run `process-satellite` → `compile-ismn` → `compile-ground` → `compile-dataset` → `verify` |
| `verify` | Read-only integrity check on `Compiled/` (add `--check-4b` for Step 4A outputs) |
| `prepare-downscale` | Build `Compiled/downscale/` ground targets, valid mask, and fold scalers |
| `patch-downscale-ground` | Live-patch ground parquet/memmap/metadata without rebuilding scalers |
| `verify-downscale` | Integrity, NaN, scaler, and base-file safety checks for downscaling data |
| `build-pixel-clim` | Compute unsupervised per-pixel climatology for Pixel-Z normalization |

### Step 4A (LST Reconstruction)
| Command | Purpose |
| :--- | :--- |
| `train-step4a` | Train/infer 5-fold Rectified Flow LST model → `lst_recon_4a.dat` & `scalers_4b.json` |

### Step 4B Training, Baselines & Hybrid
| Command | Purpose |
| :--- | :--- |
| `eval-smap-baseline` | Evaluate raw 9 km SMAP L4 baseline across 5 spatial folds |
| `train-stage1-lgbm` | Train fold-strict Stage 1 LightGBM 9 km → 1 km residual proxy |
| `train-stage1-unet` | Stage 1 dense proxy U-Net pretraining and zero-shot evaluation |
| `train-stage2-unet` | Stage 2 sparse ground fine-tuning (`inner_val`, `inner_sweep`, `refit`) |
| `train-pixelz-lgbm` | Train/score 1d and 14d Pixel-Z LightGBM baselines across 5-fold CV |
| `train-v2` | Train/evaluate end-to-end Step 4B models (`inner_val`, `screen`, `cv5`) |
| `train-v2-temporal-holdout` | Train locked champion on 2015–2024 and test once on 2025 |
| `train-exp05a-hybrid` | Train 5-fold EXP-05A decomposed anomaly LightGBM hybrid |
| `batch-run` | Run multi-model sweep queue with Fold 0+1 gate, resume, and Drive sync |

### Evaluation & Reporting
| Command | Purpose |
| :--- | :--- |
| `eval-4b` | Compute Step 4B core, network, PSD1/PSD2, and stratified diagnostics |
| `static-gate` | Run EXP-06-0 static observability gate (ExtraTrees + Spearman BH-FDR) |
| `build-phase5-report` | Build Phase 5 Gate B comparison JSON/Markdown and 4-regime maps |
| `build-exp01-report` | Compare EXP-01 variants against EXP-00 v2 reference |
| `build-exp02-report` | Compare EXP-02 temporal-TCN variants against EXP-00 v2 reference |

### Colab Sync & Regional Archival
| Command | Purpose |
| :--- | :--- |
| `pack-colab-bundle` | Pack `downscale/` (excluding `proxies/`), static, folds, and metadata |
| `pack-colab-step4a` | Pack minimal Step 4A inputs into `.tar.zst` |
| `sync-colab-data` | Sync uncompressed `Compiled/` (excluding `proxies/`) to Drive via `rclone` |
| `archive-region` | Pack finished region artifacts into SHA-256 verified `.tar.zst` bundles |
| `restore-region` | Verify SHA-256 and extract `.tar.zst` master bundles |

### Standalone Module CLIs (`python -m ...`)
| Module | Purpose |
| :--- | :--- |
| `python -m thesis_sm.eval.ensemble_inference` | Run full-domain 5-fold ensemble daily inference (`fp16` memmap, mean map, daily stats, GeoTIFFs) |
| `python -m thesis_sm.eval.exp05a_fullmap_gate` | Run 6-gate full-map promotion evaluation (fold deltas, bootstrap CI, bias, `R²_9km`, network non-regression, error decomposition, porosity violation rate) |
| `python -m thesis_sm.eval.blend_screen` | Nested out-of-fold blend weight screening with pixel-clustered bootstrap deltas |

---

## Repository Layout

```text
Thesis_SM/
├── cleanup.sh      # Stage-aware, YAML-driven disk cleanup (protects Data/Shared/ & champion artifacts)
├── configs/        # Region & experiment YAML configs (oklahoma, txson, full_upper, templates, sweeps)
├── src/thesis_sm/
│   ├── cli.py      # Unified `thesis-sm` CLI entry point
│   ├── config.py   # Pydantic region/pipeline config schema
│   ├── grid.py     # MasterGrid auto-UTM projection & analytic MODIS warp
│   ├── data/       # GEE export, satellite/MRMS processing, ISMN/TexMesonet, streaming, archiving
│   ├── modeling/   # Step 4A Rectified Flow LST, Step 4B trainers, EXP-05A LightGBM, batch runner
│   ├── models/     # Registered PyTorch architectures (MegaSMNet, LocalUNet, TCN, HydroSTNet, UNet)
│   └── eval/       # Metrics, 6-gate promotion, static gate, ensemble inference, 22-fig final_viz
├── notebooks/      # data_collection/, data_processing/, modeling/, visualization/, colab/
├── scripts/        # Azure VM bootstrap & batch region processing scripts
├── tests/          # stdlib unittest suite
├── Plans/          # Experiment plans, checklists, and handoff specs
├── Data/           # Region data trees (Raw/, Processed/, Ground_SM/, Compiled/)
├── Checkpoints/    # Saved model checkpoints (e.g., P5_mega48_mrms_sar_swir_reg/)
└── Outputs/        # Metrics, promotion gates, Final/ GeoTIFFs, and Final_Viz/ diagnostic figures
```

---

## Testing

Tests use stdlib `unittest` (`pytest` is not required):

```bash
# Targeted test module during iteration
.venv/bin/python -m unittest tests.<module> -v

# Full test suite
.venv/bin/python -m unittest discover -s tests -v
```
