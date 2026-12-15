#!/usr/bin/env bash
# cleanup.sh — Stage-aware, YAML-driven disk cleanup for Thesis_SM regions.
#
# Usage:
#   ./cleanup.sh <region.yaml> [stage] [--dry-run] [--yes]
#
# Stages:
#   auto             (default) Smart cleanup based on completed downstream files:
#                    - Always removes unused extras (cdl_nlcd, proxies, raw POLARIS_Extra/MERIT/CDL/NLCD)
#                    - Removes Processed/{Daymet,MODIS_*,SMAP,ERA5_Land} once dynamic_base or v2_raw_fp16 exists
#                    - Removes dynamic_base.dat once downscale/v2_raw_fp16.dat + ground_station_obs.parquet exist
#                    - Removes Satellite/Raw/ once extra_features/{s1_sar,swir_flux} exist
#   post-compile     Delete regenerable Satellite/Processed/ NetCDFs (keeps MRMS & Static) + unused extras
#   post-downscale   post-compile + dynamic_base.dat + proxies + cdl_nlcd + legacy ground_ismn_train.dat
#   post-sidecars    post-downscale + Satellite/Raw/ + lst_recon_4a.dat (keeps Compiled/downscale/ for Colab)
#   all              Delete the entire Data/<region.name>/ directory (after training & Drive sync are done)
#   workspace-legacy Delete non-champion Checkpoints, legacy Outputs/Step4B, mlruns, tensorboard, pip/uv cache
#
# Protected (NEVER deleted by this script):
#   - Data/Shared/
#   - Checkpoints/P5_mega48_mrms_sar_swir_reg/
#   - Outputs/Step4B/exp05a_p5/, colab_mega/, mlflow.db, baselines/

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

usage() {
  sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 1
}

[[ $# -lt 1 ]] && usage

YAML_PATH=""
STAGE="auto"
DRY_RUN=0
ASSUME_YES=0

for arg in "$@"; do
  case "$arg" in
    -h|--help) usage ;;
    --dry-run|-n) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    auto|post-compile|post-downscale|post-sidecars|all|region-done|workspace-legacy)
      STAGE="$arg"
      ;;
    *)
      if [[ -z "$YAML_PATH" ]]; then
        YAML_PATH="$arg"
      else
        echo "ERROR: Unexpected argument: $arg" >&2
        usage
      fi
      ;;
  esac
done

if [[ -z "$YAML_PATH" ]]; then
  echo "ERROR: Missing region YAML path." >&2
  usage
fi

if [[ ! -f "$YAML_PATH" ]]; then
  echo "ERROR: YAML file not found: $YAML_PATH" >&2
  exit 1
fi

PY_BIN=".venv/bin/python"
[[ ! -x "$PY_BIN" ]] && PY_BIN="python3"

REGION_NAME="$("$PY_BIN" - "$YAML_PATH" <<'PY'
import sys, pathlib, re
p = pathlib.Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
try:
    import yaml
    cfg = yaml.safe_load(text) or {}
    name = (cfg.get("region") or {}).get("name")
except Exception:
    name = None
if not name:
    m = re.search(r"^\s*name\s*:\s*['\"]?([A-Za-z0-9_\-]+)['\"]?", text, re.M)
    name = m.group(1) if m else ""
print(name or "")
PY
)"

if [[ -z "$REGION_NAME" ]]; then
  echo "ERROR: Could not parse region.name from $YAML_PATH" >&2
  exit 1
fi

if [[ "$REGION_NAME" == "Shared" || "$REGION_NAME" == "." || "$REGION_NAME" == ".." ]]; then
  echo "ERROR: Refusing to operate on protected region name: $REGION_NAME" >&2
  exit 1
fi

REGION_DIR="Data/${REGION_NAME}"
COMP_DIR="${REGION_DIR}/Compiled"
DOWN_DIR="${COMP_DIR}/downscale"
SAT_DIR="${REGION_DIR}/Satellite"
RAW_DIR="${SAT_DIR}/Raw"
PROC_DIR="${SAT_DIR}/Processed"
GND_DIR="${REGION_DIR}/Ground_SM"

TARGETS=()
add_if_exists() {
  local p
  for p in "$@"; do
    if [[ -e "$p" ]]; then
      TARGETS+=("$p")
    fi
  done
}

add_unused_extras() {
  add_if_exists \
    "${DOWN_DIR}/proxies" \
    "${DOWN_DIR}/extra_features/cdl_nlcd" \
    "${DOWN_DIR}/extra_features/static_hydro_subsurface" \
    "${COMP_DIR}/ground_ismn_train.dat"
  shopt -s nullglob
  add_if_exists \
    "${RAW_DIR}"/*POLARIS_Extra* \
    "${RAW_DIR}"/*MERIT_Hydro* \
    "${RAW_DIR}"/*USDA_CDL* \
    "${RAW_DIR}"/*NLCD*
  shopt -u nullglob
}

add_processed_netcdfs() {
  add_if_exists \
    "${PROC_DIR}/Daymet" \
    "${PROC_DIR}/MODIS_NBAR" \
    "${PROC_DIR}/SMAP" \
    "${PROC_DIR}/MODIS_LST" \
    "${PROC_DIR}/ERA5_Land"
}

case "$STAGE" in
  auto)
    add_unused_extras
    if [[ -f "${COMP_DIR}/dynamic_base.dat" || -f "${DOWN_DIR}/v2_raw_fp16.dat" ]]; then
      add_processed_netcdfs
    fi
    if [[ -f "${DOWN_DIR}/v2_raw_fp16.dat" && -f "${DOWN_DIR}/ground_station_obs.parquet" ]]; then
      add_if_exists "${COMP_DIR}/dynamic_base.dat"
    fi
    if [[ -d "${DOWN_DIR}/extra_features/s1_sar" && -d "${DOWN_DIR}/extra_features/swir_flux" ]]; then
      add_if_exists "${RAW_DIR}"
    fi
    if [[ -f "Data/Shared/Ground_SM/ISMN_ground_data.parquet" && -d "${GND_DIR}/ISMN" ]]; then
      add_if_exists "${GND_DIR}/ISMN"
    fi
    ;;
  post-compile)
    add_unused_extras
    add_processed_netcdfs
    ;;
  post-downscale)
    add_unused_extras
    add_processed_netcdfs
    add_if_exists "${COMP_DIR}/dynamic_base.dat"
    if [[ -f "Data/Shared/Ground_SM/ISMN_ground_data.parquet" ]]; then
      add_if_exists "${GND_DIR}/ISMN"
    fi
    ;;
  post-sidecars)
    add_unused_extras
    add_processed_netcdfs
    add_if_exists \
      "${COMP_DIR}/dynamic_base.dat" \
      "${COMP_DIR}/lst_recon_4a.dat" \
      "${RAW_DIR}"
    if [[ -f "Data/Shared/Ground_SM/ISMN_ground_data.parquet" ]]; then
      add_if_exists "${GND_DIR}/ISMN"
    fi
    ;;
  all|region-done)
    add_if_exists "${REGION_DIR}"
    ;;
  workspace-legacy)
    # Non-champion Checkpoints (STRICTLY preserve P5_mega48_mrms_sar_swir_reg)
    if [[ -d "Checkpoints" ]]; then
      for p in Checkpoints/*; do
        [[ ! -e "$p" ]] && continue
        base="$(basename "$p")"
        if [[ "$base" == "P5_mega48_mrms_sar_swir_reg" ]]; then
          continue
        fi
        TARGETS+=("$p")
      done
    fi
    # Legacy Outputs/Step4B (STRICTLY preserve exp05a_p5, colab_mega, mlflow.db, baselines, diagnostics)
    for p in \
      Outputs/Step4B/exp00_v2 \
      Outputs/Step4B/exp05a_p1 \
      Outputs/Step4B/exp05a \
      Outputs/Step4B/exp01 \
      Outputs/Step4B/exp04 \
      Outputs/Step4B/stage1_lgbm; do
      add_if_exists "$p"
    done
    add_if_exists mlruns tensorboard
    if [[ -d "${HOME}/.cache/pip" ]]; then TARGETS+=("${HOME}/.cache/pip"); fi
    if [[ -d "${HOME}/.cache/uv" ]]; then TARGETS+=("${HOME}/.cache/uv"); fi
    ;;
esac

# Deduplicate TARGETS
if [[ ${#TARGETS[@]} -gt 0 ]]; then
  mapfile -t TARGETS < <(printf '%s\n' "${TARGETS[@]}" | awk '!seen[$0]++')
fi

echo "=== Thesis_SM Cleanup ==="
echo "Config : $YAML_PATH"
echo "Region : $REGION_NAME ($REGION_DIR)"
echo "Stage  : $STAGE"
echo "Mode   : $([[ $DRY_RUN -eq 1 ]] && echo 'DRY-RUN (no files deleted)' || echo 'LIVE DELETE')"
echo ""

if [[ ${#TARGETS[@]} -eq 0 ]]; then
  echo "Nothing to clean for region '${REGION_NAME}' at stage '${STAGE}'."
  exit 0
fi

echo "Targets to remove:"
du -shc "${TARGETS[@]}" 2>/dev/null || true
echo ""

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[DRY-RUN] Re-run without --dry-run to delete these paths."
  exit 0
fi

if [[ $ASSUME_YES -ne 1 ]]; then
  read -r -p "Proceed with deleting the paths above? [y/N] " reply
  case "$reply" in
    [yY]|[yY][eE][sS]) ;;
    *) echo "Aborted."; exit 0 ;;
  esac
fi

for p in "${TARGETS[@]}"; do
  if ! rm -rf -- "$p" 2>/dev/null; then
    echo "[WARN] Could not remove $p (check permissions or run in your shell)."
  fi
done

echo ""
echo "Cleanup complete."
echo "NOTE (WSL2): To reclaim freed space on your Windows drive, run in Administrator PowerShell:"
echo "  wsl --shutdown"
echo "  Optimize-VHD -Path \"<path-to-ext4.vhdx>\" -Mode Full   # or diskpart -> compact vdisk"
echo "  wsl --manage <DistroName> --set-sparse true"
