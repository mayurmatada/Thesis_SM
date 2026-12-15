#!/usr/bin/env bash
# Launch an ephemeral Azure VM to stream-process Full_Upper + High_dens_texas.
# Usage:
#   bash scripts/azure_process_regions.sh                           # Spot in polandcentral (default)
#   bash scripts/azure_process_regions.sh --on-demand               # On-demand in indiasouthcentral
#   bash scripts/azure_process_regions.sh --list-skus               # List live available SKUs & prices
#   bash scripts/azure_process_regions.sh --dry-run                 # Preview without creating resources

set -euo pipefail

LOCATION=""
LOCATION_SET=0
VM_SIZE="auto"
USE_SPOT=1
LIST_SKUS=0
RG="thesis-sm-proc-rg"
VM_NAME="thesis-sm-proc-vm"
ADMIN_USER="azureuser"
REPO_URL="https://github.com/mayurmatada/Thesis_SM.git"
REPO_BRANCH="main"
AUTO_POWEROFF=0
DRY_RUN=0
RCLONE_CONF="${HOME}/.config/rclone/rclone.conf"

usage() {
  cat <<'EOF'
Usage: scripts/azure_process_regions.sh [OPTIONS]

Options:
  --location <region>      Azure region (default: polandcentral for Spot, indiasouthcentral for --on-demand)
  --vm-size <sku|auto>     VM SKU or 'auto' live quota/price discovery (default: auto)
  --spot                   Use Azure Spot pricing with Deallocate eviction (default: ON)
  --on-demand              Use On-Demand pricing instead of Spot
  --list-skus              Query live quotas, available x64 Gen2 SKUs (RAM >= 16 GB), and prices, then exit
  --rg <name>              Resource group name (default: thesis-sm-proc-rg)
  --vm-name <name>         VM name (default: thesis-sm-proc-vm)
  --repo-url <url>         Git repo URL (default: https://github.com/mayurmatada/Thesis_SM.git)
  --repo-branch <branch>   Git branch to checkout (default: main)
  --rclone-conf <path>     Local rclone.conf to upload (default: ~/.config/rclone/rclone.conf)
  --auto-poweroff          Power off VM when bootstrap finishes
  --dry-run                Print planned Azure commands without executing
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --location) LOCATION="$2"; LOCATION_SET=1; shift 2 ;;
    --vm-size) VM_SIZE="$2"; shift 2 ;;
    --spot) USE_SPOT=1; shift ;;
    --on-demand) USE_SPOT=0; shift ;;
    --list-skus) LIST_SKUS=1; shift ;;
    --rg) RG="$2"; shift 2 ;;
    --vm-name) VM_NAME="$2"; shift 2 ;;
    --repo-url) REPO_URL="$2"; shift 2 ;;
    --repo-branch) REPO_BRANCH="$2"; shift 2 ;;
    --rclone-conf) RCLONE_CONF="$2"; shift 2 ;;
    --auto-poweroff) AUTO_POWEROFF=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "${LOCATION_SET}" -eq 0 ]]; then
  if [[ "${USE_SPOT}" -eq 1 ]]; then
    LOCATION="polandcentral"
  else
    LOCATION="indiasouthcentral"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOOTSTRAP_LOCAL="${SCRIPT_DIR}/azure_vm_bootstrap.sh"

if [[ ! -f "${BOOTSTRAP_LOCAL}" ]]; then
  echo "ERROR: Missing bootstrap script at ${BOOTSTRAP_LOCAL}" >&2
  exit 1
fi

if [[ "${DRY_RUN}" -eq 0 && "${LIST_SKUS}" -eq 0 && ! -f "${RCLONE_CONF}" ]]; then
  echo "ERROR: rclone config not found at ${RCLONE_CONF}" >&2
  exit 1
fi

if ! command -v az >/dev/null 2>&1; then
  if [[ "${DRY_RUN}" -eq 1 && "${LIST_SKUS}" -eq 0 ]]; then
    echo "[dry-run] Azure CLI ('az') not found locally; showing planned workflow."
  else
    echo "ERROR: Azure CLI ('az') is required. Install via: curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash" >&2
    exit 1
  fi
fi

# Dynamic live SKU, quota, and Retail Prices API discovery
discover_skus() {
  local loc="$1"
  local spot="$2"
  local list_only="$3"
  local requested_sku="$4"

  local usage_file skus_file
  usage_file="$(mktemp)"
  skus_file="$(mktemp)"
  trap 'rm -f "${usage_file:-}" "${skus_file:-}"' RETURN

  if ! az vm list-usage --location "${loc}" --output json > "${usage_file}" 2>/dev/null; then
    echo "ERROR: Failed to query Azure quota for location '${loc}'. Check 'az login'." >&2
    return 1
  fi
  if ! az vm list-skus --location "${loc}" --resource-type virtualMachines --output json > "${skus_file}" 2>/dev/null; then
    echo "ERROR: Failed to query Azure VM SKUs for location '${loc}'." >&2
    return 1
  fi

  python3 - "${loc}" "${spot}" "${list_only}" "${requested_sku}" "${usage_file}" "${skus_file}" <<'PY'
import json
import sys
import urllib.parse
import urllib.request

loc = sys.argv[1]
use_spot = int(sys.argv[2]) == 1
list_only = int(sys.argv[3]) == 1
requested_sku = sys.argv[4]
with open(sys.argv[5], encoding="utf-8") as f:
    usage_rows = json.load(f)
with open(sys.argv[6], encoding="utf-8") as f:
    sku_rows = json.load(f)

usage = {}
for r in usage_rows:
    key = r.get("name", {}).get("value", "")
    limit = int(r.get("limit", 0))
    cur = int(r.get("currentValue", 0))
    if key:
        usage[key] = max(0, limit - cur)

max_spot_vcpus = usage.get("lowPriorityCores", 0)
max_regional_vcpus = usage.get("cores", 0)

def fetch_retail_price(sku_name: str, is_spot: bool) -> float | None:
    try:
        flt = f"serviceName eq 'Virtual Machines' and armRegionName eq '{loc}' and armSkuName eq '{sku_name}' and priceType eq 'Consumption'"
        url = "https://prices.azure.com/api/retail/prices?" + urllib.parse.urlencode({"$filter": flt})
        req = urllib.request.Request(url, headers={"User-Agent": "ThesisSM/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("Items", [])
        linux_items = [
            it for it in items
            if "windows" not in (it.get("productName", "") + " " + it.get("skuName", "")).lower()
            and "low priority" not in it.get("meterName", "").lower()
        ]
        if is_spot:
            spot_items = [
                it for it in linux_items
                if "spot" in (it.get("skuName", "") + " " + it.get("meterName", "")).lower()
            ]
            cand = spot_items or linux_items
        else:
            od_items = [
                it for it in linux_items
                if "spot" not in (it.get("skuName", "") + " " + it.get("meterName", "")).lower()
            ]
            cand = od_items or linux_items
        prices = [float(it["retailPrice"]) for it in cand if it.get("retailPrice") is not None]
        return min(prices) if prices else None
    except Exception:
        return None

candidates = []
for s in sku_rows:
    restr = s.get("restrictions", [])
    if any(r.get("type") == "Location" for r in restr):
        continue
    # Only skip zone restrictions if EVERY listed zone in the location is restricted
    loc_zones = set()
    for li in s.get("locationInfo", []):
        loc_zones.update(li.get("zones", []) or [])
    restr_zones = set()
    for r in restr:
        if r.get("type") == "Zone":
            restr_zones.update((r.get("restrictionInfo") or {}).get("zones", []) or [])
    if loc_zones and loc_zones.issubset(restr_zones):
        continue
    caps = {c["name"]: c["value"] for c in s.get("capabilities", []) if "name" in c and "value" in c}
    arch = caps.get("CpuArchitectureType", "x64")
    if arch != "x64":
        continue
    hvg = caps.get("HyperVGenerations", "")
    if "V2" not in hvg.split(","):
        continue
    try:
        vcpus = int(float(caps.get("vCPUs", 0)))
        ram_gb = float(caps.get("MemoryGB", 0))
    except ValueError:
        continue
    if vcpus <= 0 or ram_gb < 16.0:
        continue

    temp_mb = 0.0
    for k in ("NVMeSizeInMiB", "ResourceDiskSizeInMB", "MaxResourceVolumeMB"):
        if k in caps:
            try:
                temp_mb = max(temp_mb, float(caps[k]))
            except ValueError:
                pass
    temp_gb = int(temp_mb // 1024)

    family = s.get("family", "")
    if use_spot:
        if vcpus > max_spot_vcpus:
            continue
    else:
        if vcpus > max_regional_vcpus:
            continue
        if family in usage and vcpus > usage[family]:
            continue

    candidates.append({
        "name": s["name"],
        "vcpus": vcpus,
        "ram_gb": ram_gb,
        "temp_gb": temp_gb,
        "family": family,
    })

if not candidates:
    print(f"ERROR: No eligible x64 Gen2 SKUs (RAM >= 16 GB) fit remaining quota in '{loc}' (spot={use_spot}).", file=sys.stderr)
    print(f"  lowPriorityCores free: {max_spot_vcpus}, regional cores free: {max_regional_vcpus}", file=sys.stderr)
    sys.exit(1)

# Sort by highest vCPUs, preferred known SKUs, largest temp disk, smallest RAM >= 16
preferred_order = {"Standard_F2ams_v7": 0, "Standard_E4as_v4": 1}
candidates.sort(
    key=lambda c: (
        -c["vcpus"],
        preferred_order.get(c["name"], 99),
        -(1 if c["temp_gb"] >= 400 else 0),
        c["ram_gb"],
        c["name"],
    )
)

# Fetch live prices for top 15 candidates (or requested SKU)
to_price = candidates[:15]
if requested_sku != "auto":
    matched = [c for c in candidates if c["name"] == requested_sku]
    if not matched:
        print(f"ERROR: Requested SKU '{requested_sku}' is unavailable or exceeds quota in '{loc}'.", file=sys.stderr)
        sys.exit(1)
    to_price = matched

for c in to_price:
    c["price"] = fetch_retail_price(c["name"], use_spot)

if list_only:
    mode_lbl = "Spot" if use_spot else "On-Demand"
    print(f"=== Available {mode_lbl} x64 Gen2 SKUs (RAM >= 16 GB) in '{loc}' ===")
    print(f"Quota remaining: lowPriorityCores={max_spot_vcpus}, cores={max_regional_vcpus}")
    print(f"{'SKU':<24} {'vCPU':>4} {'RAM(GB)':>8} {'Temp(GB)':>9} {'Price($/hr)':>12}  Family")
    print("-" * 80)
    for c in to_price:
        p_str = f"${c['price']:.4f}" if c["price"] is not None else "n/a"
        print(f"{c['name']:<24} {c['vcpus']:>4} {c['ram_gb']:>8.1f} {c['temp_gb']:>9} {p_str:>12}  {c['family']}")
    sys.exit(0)

if requested_sku != "auto":
    chosen = to_price[0]
else:
    # Prefer highest vCPUs, then lowest known price (with preferred SKU tie-breaker)
    top_vcpu = to_price[0]["vcpus"]
    top_tier = [c for c in to_price if c["vcpus"] == top_vcpu]
    top_tier.sort(
        key=lambda c: (
            c["price"] if c["price"] is not None else 999.0,
            preferred_order.get(c["name"], 99),
            -(1 if c["temp_gb"] >= 400 else 0),
        )
    )
    chosen = top_tier[0]

data_disk_gb = 0 if chosen["temp_gb"] >= 400 else 512
price_str = f"${chosen['price']:.4f}/hr" if chosen["price"] is not None else "price unavailable"
print(f"SELECTED_SKU={chosen['name']}")
print(f"DATA_DISK_GB={data_disk_gb}")
print(f"SKU_INFO={chosen['vcpus']} vCPU, {chosen['ram_gb']:.0f} GB RAM, {chosen['temp_gb']} GB temp disk, {price_str}")
PY
}

SELECTED_SKU="${VM_SIZE}"
DATA_DISK_GB=0
SKU_INFO="specified manually"

if [[ "${LIST_SKUS}" -eq 1 ]]; then
  discover_skus "${LOCATION}" "${USE_SPOT}" 1 "auto"
  exit 0
fi

if [[ "${DRY_RUN}" -eq 1 && "${VM_SIZE}" == "auto" ]]; then
  if [[ "${USE_SPOT}" -eq 1 ]]; then
    SELECTED_SKU="Standard_F2ams_v7 (live auto-discovered at runtime)"
    SKU_INFO="2 vCPU, 16 GB RAM, Spot in ${LOCATION}"
  else
    SELECTED_SKU="Standard_E4as_v4 (live auto-discovered at runtime)"
    SKU_INFO="4 vCPU, 32 GB RAM, On-Demand in ${LOCATION}"
  fi
  DATA_DISK_GB=512
else
  DISCOVERY_OUT="$(discover_skus "${LOCATION}" "${USE_SPOT}" 0 "${VM_SIZE}")"
  SELECTED_SKU="$(grep '^SELECTED_SKU=' <<<"${DISCOVERY_OUT}" | cut -d= -f2-)"
  DATA_DISK_GB="$(grep '^DATA_DISK_GB=' <<<"${DISCOVERY_OUT}" | cut -d= -f2-)"
  SKU_INFO="$(grep '^SKU_INFO=' <<<"${DISCOVERY_OUT}" | cut -d= -f2-)"
fi

echo "=== Azure Ephemeral Processing Plan ==="
echo "  Resource Group : ${RG}"
echo "  Location       : ${LOCATION}"
echo "  VM Name        : ${VM_NAME}"
echo "  OS Image       : Ubuntu2404 (Ubuntu Server 24.04 LTS - x64 Gen2)"
echo "  VM SKU         : ${SELECTED_SKU} (${SKU_INFO})"
echo "  Extra Data Disk: ${DATA_DISK_GB} GB StandardSSD_LRS"
echo "  Spot Pricing   : ${USE_SPOT} (eviction-policy: Deallocate)"
echo "  Repo / Branch  : ${REPO_URL} (${REPO_BRANCH})"
echo "  Auto Poweroff  : ${AUTO_POWEROFF}"
echo "======================================="

VM_CREATE_ARGS=(
  --resource-group "${RG}"
  --name "${VM_NAME}"
  --location "${LOCATION}"
  --image "Ubuntu2404"
  --size "${SELECTED_SKU}"
  --admin-username "${ADMIN_USER}"
  --generate-ssh-keys
  --public-ip-sku Standard
  --os-disk-size-gb 64
  --storage-sku StandardSSD_LRS
)

if [[ "${DATA_DISK_GB}" -gt 0 ]]; then
  VM_CREATE_ARGS+=(--data-disk-sizes-gb "${DATA_DISK_GB}" --data-disk-caching ReadWrite)
fi

if [[ "${USE_SPOT}" -eq 1 ]]; then
  VM_CREATE_ARGS+=(--priority Spot --max-price -1 --eviction-policy Deallocate)
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] az group create --name ${RG} --location ${LOCATION}"
  echo "[dry-run] az vm create ${VM_CREATE_ARGS[*]}"
  echo "[dry-run] scp ${RCLONE_CONF} ${ADMIN_USER}@<VM_IP>:~/.config/rclone/rclone.conf (chmod 600)"
  echo "[dry-run] scp ${BOOTSTRAP_LOCAL} ${ADMIN_USER}@<VM_IP>:~/azure_vm_bootstrap.sh"
  echo "[dry-run] ssh ${ADMIN_USER}@<VM_IP> 'tmux new-session -d -s proc \"bash ~/azure_vm_bootstrap.sh --repo-url ${REPO_URL} --repo-branch ${REPO_BRANCH} ...\"'"
  exit 0
fi

echo "[1/4] Creating resource group '${RG}' in '${LOCATION}'..."
az group create --name "${RG}" --location "${LOCATION}" --output none

echo "[2/4] Provisioning VM '${VM_NAME}' (${SELECTED_SKU})..."
VM_IP="$(az vm create "${VM_CREATE_ARGS[@]}" --query publicIpAddress -o tsv)"
if [[ -z "${VM_IP}" ]]; then
  echo "ERROR: Failed to obtain VM public IP." >&2
  exit 1
fi
echo "  VM Public IP: ${VM_IP}"

echo "[3/4] Waiting for SSH and uploading rclone.conf + bootstrap script..."
for i in $(seq 1 30); do
  if ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=5 "${ADMIN_USER}@${VM_IP}" "true" 2>/dev/null; then
    break
  fi
  sleep 5
done

ssh -o StrictHostKeyChecking=accept-new "${ADMIN_USER}@${VM_IP}" "mkdir -p ~/.config/rclone && chmod 700 ~/.config/rclone"
scp -o StrictHostKeyChecking=accept-new "${RCLONE_CONF}" "${ADMIN_USER}@${VM_IP}:~/.config/rclone/rclone.conf"
ssh -o StrictHostKeyChecking=accept-new "${ADMIN_USER}@${VM_IP}" "chmod 600 ~/.config/rclone/rclone.conf"
scp -o StrictHostKeyChecking=accept-new "${BOOTSTRAP_LOCAL}" "${ADMIN_USER}@${VM_IP}:~/azure_vm_bootstrap.sh"
ssh -o StrictHostKeyChecking=accept-new "${ADMIN_USER}@${VM_IP}" "chmod +x ~/azure_vm_bootstrap.sh"

echo "[4/4] Launching bootstrap in detached tmux session 'proc'..."
BOOTSTRAP_FLAGS="--repo-url '${REPO_URL}' --repo-branch '${REPO_BRANCH}'"
if [[ "${AUTO_POWEROFF}" -eq 1 ]]; then
  BOOTSTRAP_FLAGS="${BOOTSTRAP_FLAGS} --auto-poweroff"
fi

ssh -o StrictHostKeyChecking=accept-new "${ADMIN_USER}@${VM_IP}" \
  "sudo apt-get update -qq && sudo apt-get install -y -qq tmux >/dev/null && tmux new-session -d -s proc \"bash ~/azure_vm_bootstrap.sh ${BOOTSTRAP_FLAGS} 2>&1 | tee -a /tmp/thesis_sm_progress.log\""

echo ""
echo "=== VM Launched & Processing Started ==="
echo "  Attach to session : ssh ${ADMIN_USER}@${VM_IP} \"tmux attach -t proc\""
echo "  Tail progress log : ssh ${ADMIN_USER}@${VM_IP} \"tail -f /tmp/thesis_sm_progress.log\""
echo "  Teardown when done: az group delete --name ${RG} --yes --no-wait"
echo "========================================"
