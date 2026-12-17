#!/usr/bin/env bash
# Unattended Azure VM bootstrap script for streaming Full_Upper + High_dens_texas processing.
# Logs progress to /tmp/thesis_sm_progress.log.

set -euo pipefail

REPO_URL="https://github.com/mayurmatada/Thesis_SM.git"
REPO_BRANCH="main"
AUTO_POWEROFF=0
LOG_FILE="/tmp/thesis_sm_progress.log"
MIN_FREE_GB=400

usage() {
  cat <<'EOF'
Usage: azure_vm_bootstrap.sh [OPTIONS]

Options:
  --repo-url <url>       Git repository URL
  --repo-branch <branch> Git branch (default: main)
  --auto-poweroff        Power off the VM after completion
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --repo-branch) REPO_BRANCH="$2"; shift 2 ;;
    --auto-poweroff) AUTO_POWEROFF=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

log() {
  echo "[$(date -u '+%Y-%m-%dT%H:%M:%SZ')] $*" | tee -a "${LOG_FILE}"
}

export KMP_DUPLICATE_LIB_OK="TRUE"
export PYTHONUNBUFFERED="1"
unset PYTORCH_CUDA_ALLOC_CONF || true

log "=== Starting Azure VM Bootstrap ==="

# 1. Prepare /mnt/work (detect Azure NVMe v6/v7 or SCSI v4/v5 data disk, else /mnt temp disk)
WORK_ROOT="/mnt/work"
DATA_DEV=""
for cand in /dev/disk/azure/data/by-lun/0 /dev/disk/azure/scsi1/lun0; do
  if [[ -b "${cand}" ]]; then
    DATA_DEV="${cand}"
    break
  fi
done
if [[ -z "${DATA_DEV}" ]]; then
  # Fallback: find any unmounted whole disk >= 400 GiB (handles NVMe devices without udev symlinks)
  DATA_DEV="$(lsblk -dpno NAME,SIZE,TYPE,MOUNTPOINT -b | awk '$3=="disk" && $2>=400000000000 && $4=="" {print $1; exit}')"
fi

if [[ -n "${DATA_DEV}" && -b "${DATA_DEV}" ]]; then
  log "Detected attached Azure data disk at ${DATA_DEV}; preparing /datadrive..."
  if ! mountpoint -q /datadrive; then
    sudo mkdir -p /datadrive
    if ! sudo blkid "${DATA_DEV}" >/dev/null 2>&1; then
      sudo mkfs.ext4 -F -m 1 "${DATA_DEV}"
    fi
    sudo mount -o discard,defaults "${DATA_DEV}" /datadrive
    sudo chown -R "$(id -u):$(id -g)" /datadrive
  fi
  sudo mkdir -p /datadrive/work /mnt
  sudo chown -R "$(id -u):$(id -g)" /datadrive/work
  if [[ -d /mnt/work && ! -L /mnt/work ]]; then
    sudo rmdir /mnt/work 2>/dev/null || true
  fi
  if [[ ! -e /mnt/work ]]; then
    sudo ln -s /datadrive/work /mnt/work
  fi

  # Ensure 32 GB swapfile on /datadrive so 16 GB RAM VMs do not OOM during pysheds/raster steps
  if [[ ! -f /datadrive/swapfile ]]; then
    log "Creating 32 GB swapfile on /datadrive/swapfile..."
    sudo fallocate -l 32G /datadrive/swapfile
    sudo chmod 600 /datadrive/swapfile
    sudo mkswap /datadrive/swapfile >/dev/null
  fi
  if ! swapon --show | grep -q '/datadrive/swapfile'; then
    sudo swapon /datadrive/swapfile
    log "Activated 32 GB swapfile (/datadrive/swapfile)."
  fi
else
  sudo mkdir -p /mnt/work
  sudo chown -R "$(id -u):$(id -g)" /mnt/work
fi

FREE_KB="$(df -Pk /mnt/work | awk 'NR==2 {print $4}')"
TOTAL_KB="$(df -Pk /mnt/work | awk 'NR==2 {print $2}')"
FREE_GB="$(( FREE_KB / 1024 / 1024 ))"
TOTAL_GB="$(( TOTAL_KB / 1024 / 1024 ))"
if [[ -f /mnt/work/Thesis_SM/Data/Full_Upper/stream_state.json ]]; then
  REQ_FREE_GB=100
else
  REQ_FREE_GB="${MIN_FREE_GB}"
fi
log "Scratch workspace /mnt/work has ${FREE_GB} GB free / ${TOTAL_GB} GB total (required free: ${REQ_FREE_GB} GB)."
if (( FREE_GB < REQ_FREE_GB )); then
  log "ERROR: Insufficient disk space at /mnt/work (${FREE_GB} GB < ${REQ_FREE_GB} GB)."
  exit 1
fi

# 2. Install system packages
log "Installing system dependencies (zstd, tmux, git, python3-venv, libgdal-dev, current rclone)..."
sudo apt-get update -qq
sudo apt-get install -y -qq zstd tmux git python3-venv python3-dev build-essential libgdal-dev curl unzip

if ! command -v rclone >/dev/null 2>&1 || rclone version | head -n 1 | grep -q 'v1\.60\.'; then
  log "Installing latest rclone (replacing outdated apt rclone if present)..."
  curl -fsSL https://rclone.org/install.sh | sudo bash
fi

if [[ ! -f "${HOME}/.config/rclone/rclone.conf" ]]; then
  log "ERROR: Missing ~/.config/rclone/rclone.conf"
  exit 1
fi

# 3. Clone & install Thesis_SM inside /mnt/work/Thesis_SM
REPO_DIR="/mnt/work/Thesis_SM"
if [[ -d "${REPO_DIR}/.git" ]]; then
  log "Updating existing repo in ${REPO_DIR}..."
  git -C "${REPO_DIR}" fetch --all --prune
  git -C "${REPO_DIR}" checkout -f "${REPO_BRANCH}"
  git -C "${REPO_DIR}" reset --hard "origin/${REPO_BRANCH}"
else
  log "Cloning ${REPO_URL} (branch: ${REPO_BRANCH}) into ${REPO_DIR}..."
  git clone --branch "${REPO_BRANCH}" --depth 1 "${REPO_URL}" "${REPO_DIR}"
fi

cd "${REPO_DIR}"
if [[ ! -d ".venv" ]]; then
  log "Creating Python virtual environment..."
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch -q
.venv/bin/pip install numba requests scikit-learn -q
.venv/bin/pip install -e . -q

# 4. Pull shared ground data (595 MB)
log "Pulling Data/Shared/Ground_SM from gdrive:Thesis_SM_Regions/Shared_Ground/..."
mkdir -p Data/Shared/Ground_SM
rclone copy gdrive:Thesis_SM_Regions/Shared_Ground Data/Shared/Ground_SM --transfers 8 --progress

# 5. Run streaming pipeline for Full_Upper + High_dens_texas
N_CORES="$(nproc)"
MRMS_WORKERS=$(( N_CORES > 8 ? N_CORES : 8 ))
log "Starting thesis-sm stream-process with ${N_CORES} vCPUs (mrms-workers=${MRMS_WORKERS})..."
.venv/bin/thesis-sm stream-process \
  --config configs/full_upper.yaml \
  --extra-regions configs/high_dens_texas.yaml \
  --source-remote gdrive:Full_Upper_Satellite_Raw \
  --scratch-raw-dir /mnt/work/raw_scratch \
  --sidecar-groups G3 G4 \
  --with-mrms --mrms-workers "${MRMS_WORKERS}" \
  --prune-intermediate \
  --upload-dest gdrive:Thesis_SM_Regions

# 6. Write completion marker to Google Drive
DONE_MSG="Completed stream-process for Full_Upper and High_dens_texas at $(date -u '+%Y-%m-%dT%H:%M:%SZ') on $(hostname) (${N_CORES} vCPUs)."
printf '%s\n' "${DONE_MSG}" | rclone rcat gdrive:Thesis_SM_Regions/Full_Upper/_STREAM_DONE.txt
log "Wrote completion marker to gdrive:Thesis_SM_Regions/Full_Upper/_STREAM_DONE.txt"
log "=== Bootstrap Complete ==="

if [[ "${AUTO_POWEROFF}" -eq 1 ]]; then
  log "Auto-poweroff enabled; shutting down VM..."
  sudo poweroff
fi
