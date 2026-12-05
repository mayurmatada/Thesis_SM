# Thesis_SM — SMAP 9 km → 1 km Soil Moisture Downscaling

Modular, config-driven pipeline for Google Earth Engine raw extraction, local 1 km metric grid alignment, ISMN ground compilation, and memory-mapped dataset preparation.

## Environment & WSL Quickstart

Run all commands inside your WSL Ubuntu `.venv` from the repository root:

```bash
cd /home/mayur/Code/Thesis_SM
source .venv/bin/activate
```

Install (or update) the local `thesis_sm` package in editable mode offline:

```bash
pip install --no-build-isolation --no-deps -e .
```

Check your existing Northern Oklahoma setup (read-only):

```bash
thesis-sm info --config configs/oklahoma.yaml
thesis-sm verify --config configs/oklahoma.yaml --check-4b
```

---

## Spinning Up a New Region or Date Range (3 Steps)

As long as you provide raw ISMN `.stm` files, you can run the entire data workflow without editing Python code:

1. **Create a region config** by copying [`configs/template_region.yaml`](configs/template_region.yaml) (for example, `configs/kansas.yaml`):
   - Set `region.name`, `region.bbox` (`[west, south, east, north]`), and `time.start_date` / `time.end_date`.
   - Leave `region.crs: auto` and `region.grid_shape: null` to auto-select the center UTM zone (`EPSG:326xx`/`327xx`) and metric 1 km dimensions.
   - Leave `ground.primary_networks: auto` to automatically include all surface ISMN networks in your `.stm` files (excluding `COSMOS` / `excluded_networks`), with no Mesonet required.

2. **Place ISMN data & export satellite data via GEE** (uses your already-authenticated WSL Earth Engine account):
   - Put ISMN `.stm` files under `Data/<region.name>/Ground_SM/ISMN/`.
   - Preview and submit GEE Drive tasks:
     ```bash
     thesis-sm export-gee --config configs/kansas.yaml --dry-run
     thesis-sm export-gee --config configs/kansas.yaml
     thesis-sm status-gee --config configs/kansas.yaml
     thesis-sm sync-drive --config configs/kansas.yaml --method rclone
     ```

3. **Run the full local compilation pipeline**:
   ```bash
   thesis-sm run-local --config configs/kansas.yaml
   ```
   This runs `process-satellite` → `compile-ismn` → `compile-ground` → `compile-dataset` → `verify`, producing ready-to-train arrays under `Data/<region.name>/Compiled/`.

---

## Adding a New Satellite Dataset

To add another GEE collection (e.g., hourly ERA5-Land precipitation or a new static raster), add an entry under `datasets.extra_sources` in your YAML config (see the commented example in [`configs/template_region.yaml`](configs/template_region.yaml)). When `compile_into_base: true`, `export-gee`, `process-satellite`, and `compile-dataset` automatically export, reproject, and stack the new bands into `dynamic_base.dat` and `metadata.json`.

---

## Project Guardrails (WSL2 + RTX 3050 4 GB + Data Hygiene)

- **GEE credentials:** WSL holds the active Earth Engine authentication (`earthengine`). Do not call `ee.Authenticate()` unless explicitly re-authenticating.
- **POLARIS `ksat_0_5`:** Already stored in `log10(cm/hr)` — keep `compile.log_static_channels: []` for new regions/rebuilds so it is not double-logged.
- **Daymet leap-year Dec 31:** Handled automatically via `calendar.isleap(yr)` inside `process_daymet`.
- **MODIS Sinusoidal datum safety:** All `MOD11A1`, `MYD11A1`, and `MCD43A4` warps use `MasterGrid`'s exact analytic sphere pass-through (`sinu-sphere-lonlat-passthrough-v2`) to avoid GDAL/PROJ's ~17.6 km north shift.
- **PyTorch / WSL2 / Python 3.14:**
  - Unset `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments:True` fails `cuMemMap` on WSL2).
  - Never use `DataLoader(num_workers > 0)` on Python 3.14 in Jupyter (`forkserver` raises `BrokenPipeError`); use a shared read-only `np.memmap` + `ThreadPoolExecutor`.
