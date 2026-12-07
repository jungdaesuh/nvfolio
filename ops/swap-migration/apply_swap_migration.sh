#!/usr/bin/env bash
# nvfolio Staged Linux Swap & zswap Migration Script (zram0 -> zswap + Striped NVMe Swap).
# Default mode is --dry-run (100% read-only; zero mutations).
# Pass --execute as root ONLY after reviewing PLAN.md and live pre-flight checks.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd)"
# shellcheck source=lib_swap_migration.sh
source "${SCRIPT_DIR}/lib_swap_migration.sh"

MODE=""
ENABLE_MTHP_64K=0
ALLOW_DEFAULT_COMPACTION=0
STAGE_SWAP="/swapfile.nvfolio-stage"
STAGE_SIZE_GIB=40
FINAL_SWAPFILE="/swapfile"
FINAL_SWAPFILE_GIB=64
MIN_PART_GIB=60
MIN_ROOT_FREE_GIB=110
MIN_MEM_AVAIL_GIB=4
MAX_HOST_PSI_AVG10="20.0"
NVME0_PARTUUID="${NVFOLIO_SWAP_PARTUUID:-}"
NVME0_DEV="" NVME0_SWAP_UNIT="" NVME0_DEV_UNIT="" SWAPFILE_UNIT=""
BACKUP_ROOT="/var/backups/nvfolio-swap"
SYS_BLOCK_ROOT="${SYS_BLOCK_ROOT:-/sys/class/block}"
TS="" BACKUP_DIR=""
APPLY_SUCCEEDED=0 STAGE_SWAP_CREATED=0
CLEANUP_TEMP_FILES=()

usage() {
    cat <<'EOF'
Usage: apply_swap_migration.sh --partuuid UUID [--dry-run | --execute] [options]

Required:
  --partuuid UUID             PARTUUID of the raw NVMe swap partition (or set NVFOLIO_SWAP_PARTUUID).

Options:
  --dry-run                   Read-only live pre-flight audit and print planned commands (default).
  --execute                   Run the staged swap/zswap migration live (requires root).
  --swapfile PATH             Target swapfile path (default: /swapfile).
  --swapfile-gib N            Target expanded swapfile size in GiB (default: 64).
  --stage-size-gib N          Temporary evacuation staging swapfile size in GiB (default: 40).
  --min-part-gib N            Minimum expected raw swap partition size in GiB (default: 60).
  --min-root-free-gib N       Minimum free GiB required on the swapfile filesystem (default: 110).
  --backup-root DIR           Backup root directory (default: /var/backups/nvfolio-swap).
  --enable-mthp-64k           Also set 64 KiB mTHP to 'madvise' (preserving defrag=never).
  --allow-default-compaction  Skip enforcing vm.compaction_proactiveness=0 & thp/defrag=[never].
  -h, --help                  Show this help message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) [[ "$MODE" != "execute" ]] || usage_die "--dry-run and --execute are mutually exclusive."; MODE="dry-run" ;;
        --execute) [[ "$MODE" != "dry-run" ]] || usage_die "--dry-run and --execute are mutually exclusive."; MODE="execute" ;;
        --partuuid) [[ $# -ge 2 ]] || usage_die "--partuuid requires a value."; NVME0_PARTUUID="$2"; shift ;;
        --swapfile) [[ $# -ge 2 ]] || usage_die "--swapfile requires a path."; FINAL_SWAPFILE="$2"; shift ;;
        --swapfile-gib) [[ $# -ge 2 ]] || usage_die "--swapfile-gib requires an integer."; FINAL_SWAPFILE_GIB="$2"; shift ;;
        --stage-size-gib) [[ $# -ge 2 ]] || usage_die "--stage-size-gib requires an integer."; STAGE_SIZE_GIB="$2"; shift ;;
        --min-part-gib) [[ $# -ge 2 ]] || usage_die "--min-part-gib requires an integer."; MIN_PART_GIB="$2"; shift ;;
        --min-root-free-gib) [[ $# -ge 2 ]] || usage_die "--min-root-free-gib requires an integer."; MIN_ROOT_FREE_GIB="$2"; shift ;;
        --backup-root) [[ $# -ge 2 ]] || usage_die "--backup-root requires a path."; BACKUP_ROOT="$2"; shift ;;
        --enable-mthp-64k) ENABLE_MTHP_64K=1 ;;
        --allow-default-compaction) ALLOW_DEFAULT_COMPACTION=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
MODE="${MODE:-dry-run}"

validate_partuuid NVME0_PARTUUID
require_uint "--swapfile-gib" "$FINAL_SWAPFILE_GIB"
require_uint "--stage-size-gib" "$STAGE_SIZE_GIB"
require_uint "--min-part-gib" "$MIN_PART_GIB"
require_uint "--min-root-free-gib" "$MIN_ROOT_FREE_GIB"
canonicalize_swapfile FINAL_SWAPFILE
canonicalize_dir_arg "--backup-root" BACKUP_ROOT
derive_swap_units
STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-stage"
if [[ "$FINAL_SWAPFILE" == "/swapfile" ]]; then STAGE_SWAP="/swapfile.nvfolio-stage"; fi

# Verify evacuation headroom before swapoff: other-device free swap >= used + margin,
# MemAvailable >= MIN_MEM_AVAIL_GIB, and host memory PSI some avg10 < MAX_HOST_PSI_AVG10.
check_evac_headroom() {
    local target_dev="$1" margin_gib="${2:-8}" dry_added_gib="${3:-0}" dry_evac_used_kib="${4:-0}" dry_removed_free_kib="${5:-0}"
    local used_kib other_free_kib need_kib avail_kib psi_val psi_ok=1
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    need_kib=$(( used_kib + margin_gib * 1048576 ))
    avail_kib="$(mem_available_kib)" || { echo "ERROR: failed reading MemAvailable from /proc/meminfo." >&2; return 1; }
    if psi_val="$(read_host_psi_avg10)"; then
        psi_under_cap "$psi_val" "$MAX_HOST_PSI_AVG10" || psi_ok=0
    else
        psi_val="UNAVAILABLE"; psi_ok=0
    fi
    if [[ "$MODE" == "dry-run" ]]; then
        local eff_free_kib=$(( other_free_kib + dry_added_gib * 1048576 - dry_evac_used_kib - dry_removed_free_kib ))
        printf '[DRY-RUN] headroom check (%s): used=%d MiB, other_free_now=%d MiB, net_proj_other_free=%d MiB (need >=%d MiB), MemAvailable=%d MiB (min %d GiB), host_psi_avg10=%s (max <%s)\n' \
            "$target_dev" $(( used_kib / 1024 )) $(( other_free_kib / 1024 )) $(( eff_free_kib / 1024 )) $(( need_kib / 1024 )) $(( avail_kib / 1024 )) "$MIN_MEM_AVAIL_GIB" "$psi_val" "$MAX_HOST_PSI_AVG10"
        if (( dry_added_gib == 0 && other_free_kib < need_kib )); then
            echo "  [DRY-RUN WARN] live other-device free swap below ${margin_gib} GiB safety margin."
        elif (( eff_free_kib < need_kib )); then
            echo "  [DRY-RUN WARN] net projected other-device free swap ($(( eff_free_kib / 1024 )) MiB) below ${margin_gib} GiB safety margin (need $(( need_kib / 1024 )) MiB)."
        fi
        if (( avail_kib < MIN_MEM_AVAIL_GIB * 1048576 )); then echo "  [DRY-RUN WARN] MemAvailable below ${MIN_MEM_AVAIL_GIB} GiB gate."; fi
        if (( psi_ok == 0 )); then echo "  [DRY-RUN WARN] host PSI avg10=${psi_val} exceeds or failed <${MAX_HOST_PSI_AVG10} gate."; fi
        return 0
    fi
    (( other_free_kib >= need_kib )) || { echo "ERROR: other-device free swap (${other_free_kib} KiB) < used(${target_dev}) (${used_kib} KiB) + ${margin_gib} GiB (${need_kib} KiB)." >&2; return 1; }
    (( avail_kib >= MIN_MEM_AVAIL_GIB * 1048576 )) || { echo "ERROR: MemAvailable (${avail_kib} KiB) < ${MIN_MEM_AVAIL_GIB} GiB safety gate before swapoff ${target_dev}." >&2; return 1; }
    (( psi_ok == 1 )) || { echo "ERROR: host memory PSI avg10=${psi_val} failed <${MAX_HOST_PSI_AVG10} gate before swapoff ${target_dev}." >&2; return 1; }
}

cleanup_on_abort() {
    local rc=$?
    cleanup_temp_files
    if [[ "$MODE" == "execute" && "$APPLY_SUCCEEDED" -eq 0 ]]; then
        echo "" >&2
        echo "ERROR: apply_swap_migration.sh aborted unexpectedly (rc=${rc}). Running safe cleanup..." >&2
        cleanup_abort_stage_swap "$STAGE_SWAP_CREATED" "$STAGE_SWAP" check_evac_headroom ""
        local rec_extra=""
        [[ "${FINAL_SWAPFILE:-/swapfile}" == "/swapfile" ]] || rec_extra=" --swapfile ${FINAL_SWAPFILE}"
        echo "Recovery command: sudo bash ${SCRIPT_DIR}/rollback_swap_migration.sh --partuuid ${NVME0_PARTUUID} --execute${rec_extra}" >&2
    fi
    exit "$rc"
}

echo "=== nvfolio Swap & zswap Migration (mode=${MODE}, partuuid=${NVME0_PARTUUID}, mthp_64k=${ENABLE_MTHP_64K}) ==="

# --- Stage 0: Read-only live pre-flight audit ---
echo ""; echo "--- Stage 0: Pre-flight Live Audit ---"
require_tools date mkdir modinfo ln
TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${BACKUP_ROOT}/${TS}"
require_root_for_execute

swapfile_parent="$(dirname "$FINAL_SWAPFILE")"
root_avail_gib=$(( $(df -Pk "$swapfile_parent" | awk 'NR==2 {print $4}') / 1048576 ))
echo "  ${swapfile_parent} available: ${root_avail_gib} GiB (required >= ${MIN_ROOT_FREE_GIB} GiB)"
(( root_avail_gib >= MIN_ROOT_FREE_GIB )) || die "insufficient free space on ${swapfile_parent} (${root_avail_gib} GiB < ${MIN_ROOT_FREE_GIB} GiB)."

_is_block_dev "$NVME0_DEV" || die "target raw partition not found as block device: ${NVME0_DEV}"
nvme0_real="$(readlink -f "$NVME0_DEV")"
verify_raw_partition_safe "$nvme0_real" 0
nvme0_gib=$(( $(cat "${SYS_BLOCK_ROOT}/$(basename "$nvme0_real")/size") * 512 / 1073741824 ))
echo "  NVMe swap partition: ${NVME0_DEV} -> ${nvme0_real} (${nvme0_gib} GiB, unmounted, 0 holders, clean signature; --execute runs blkid -p)"
(( nvme0_gib >= MIN_PART_GIB )) || die "${nvme0_real} smaller than expected (${nvme0_gib} GiB < ${MIN_PART_GIB} GiB)."

compaction="$(sysctl -n vm.compaction_proactiveness)"
thp_defrag="$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
echo "  Compaction/defrag state: vm.compaction_proactiveness=${compaction}, thp/defrag=${thp_defrag}"
if (( ALLOW_DEFAULT_COMPACTION == 0 )); then
    [[ "$compaction" == "0" ]] || die "vm.compaction_proactiveness=${compaction} (expected 0; pass --allow-default-compaction to override)."
    [[ "$thp_defrag" == *"[never]"* ]] || die "transparent_hugepage/defrag is not [never]: ${thp_defrag} (pass --allow-default-compaction to override)."
fi

if ! modinfo zstd >/dev/null 2>&1 && ! grep -q '^name[[:space:]]*:[[:space:]]*zstd$' /proc/crypto; then
    die "kernel crypto zstd module unavailable (CONFIG_CRYPTO_ZSTD)."
fi
echo "  Crypto zstd: available"
echo "  Active swap snapshot:"
swapon --show --bytes | sed 's/^/    /'
verify_zram0_backing_dev "$nvme0_real" "touch zram0"
if [[ -d /sys/block/zram0 ]]; then
    zram_bd="unavailable"; if [[ -r /sys/block/zram0/backing_dev ]]; then zram_bd="$(read_trimmed /sys/block/zram0/backing_dev)"; fi
    zram_ds="unavailable"; if [[ -r /sys/block/zram0/disksize ]]; then zram_ds="$(read_trimmed /sys/block/zram0/disksize)"; fi
    echo "  zram0 backing_dev=${zram_bd} disksize=${zram_ds}"
fi
pre_zram0_existed=0; if [[ -d /sys/block/zram0 ]] || is_swap_active /dev/zram0; then pre_zram0_existed=1; fi
pre_zswap_enabled="$(read_trimmed /sys/module/zswap/parameters/enabled)"
pre_zswap_compressor="$(read_trimmed /sys/module/zswap/parameters/compressor 2>/dev/null || true)"
pre_zswap_zpool="$(read_trimmed /sys/module/zswap/parameters/zpool 2>/dev/null || true)"
pre_zswap_max_pool_pct="$(read_trimmed /sys/module/zswap/parameters/max_pool_percent 2>/dev/null || true)"
pre_zswap_shrinker="$(read_trimmed /sys/module/zswap/parameters/shrinker_enabled 2>/dev/null || true)"
pre_mthp_64k="$(read_bracketed_token /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled 2>/dev/null || echo "never")"
pre_swapfile_unit=0; if is_real_non_null_file "/etc/systemd/system/${SWAPFILE_UNIT}"; then pre_swapfile_unit=1; fi
pre_99_zram_conf=0; if is_real_non_null_file /etc/sysctl.d/99-zram.conf; then pre_99_zram_conf=1; fi
pre_zram_gen_conf=0; if is_real_non_null_file /etc/systemd/zram-generator.conf; then pre_zram_gen_conf=1; fi
pre_zram_wb_timer=0; if systemctl is-active --quiet zram-writeback.timer 2>/dev/null; then pre_zram_wb_timer=1; fi
pre_swapfile_gib=""
if [[ -f "$FINAL_SWAPFILE" && ! -L "$FINAL_SWAPFILE" ]]; then
    pre_sf_bytes="$(stat -c %s "$FINAL_SWAPFILE" 2>/dev/null || echo 0)"
    if (( pre_sf_bytes >= 1073741824 )); then
        pre_swapfile_gib=$(( (pre_sf_bytes + 536870912) / 1073741824 ))
    fi
fi
pre_vm_swappiness="$(sysctl -n vm.swappiness 2>/dev/null || true)"
pre_vm_page_cluster="$(sysctl -n vm.page-cluster 2>/dev/null || true)"
pre_vm_compaction="$compaction"
pre_vm_wm_boost="$(sysctl -n vm.watermark_boost_factor 2>/dev/null || true)"
pre_vm_wm_scale="$(sysctl -n vm.watermark_scale_factor 2>/dev/null || true)"
echo "  zswap params: enabled=${pre_zswap_enabled} compressor=${pre_zswap_compressor:-N/A} zpool=${pre_zswap_zpool:-N/A} max_pool_percent=${pre_zswap_max_pool_pct:-N/A} shrinker=${pre_zswap_shrinker:-N/A} | mthp_64k=${pre_mthp_64k}"
earlyoom_args=""
if [[ -r /etc/default/earlyoom ]]; then earlyoom_args="$(grep -E '^EARLYOOM_ARGS=' /etc/default/earlyoom || true)"; fi
echo "  earlyoom config: ${earlyoom_args:-not configured}"
[[ ! -e "$STAGE_SWAP" && ! -L "$STAGE_SWAP" ]] || die "staging swapfile already exists: ${STAGE_SWAP} (clean up or finish prior run)."
zram0_init_used_kib="$(swap_used_kib /dev/zram0)"
zram0_init_free_kib="$(swap_free_kib /dev/zram0)"
swapfile_init_used_kib="$(swap_used_kib "$FINAL_SWAPFILE")"
swapfile_init_free_kib="$(swap_free_kib "$FINAL_SWAPFILE")"

# Back up original configuration files (dereferencing symlinks via cp -L) + pre-apply sysfs/unit state; preserve immutable `original` symlink.
run_cmd mkdir -p "$BACKUP_DIR"
for cfg in /etc/systemd/zram-generator.conf "/etc/systemd/system/${SWAPFILE_UNIT}" /etc/sysctl.d/99-zram.conf /etc/tmpfiles.d/thp-defrag-never.conf /etc/default/earlyoom; do
    if is_real_non_null_file "$cfg"; then run_cmd cp -L --preserve=mode,timestamps "$cfg" "$BACKUP_DIR/"; fi
done
write_file "${BACKUP_DIR}/state.env" <<EOF
PRE_ZSWAP_ENABLED=${pre_zswap_enabled}
PRE_ZSWAP_COMPRESSOR=${pre_zswap_compressor}
PRE_ZSWAP_ZPOOL=${pre_zswap_zpool}
PRE_ZSWAP_MAX_POOL_PCT=${pre_zswap_max_pool_pct}
PRE_ZSWAP_SHRINKER_ENABLED=${pre_zswap_shrinker}
PRE_MTHP_64K_ENABLED=${pre_mthp_64k}
PRE_SWAPFILE_UNIT_EXISTED=${pre_swapfile_unit}
PRE_ZRAM_WB_TIMER_ACTIVE=${pre_zram_wb_timer}
HAD_99_ZRAM_CONF=${pre_99_zram_conf}
HAD_ZRAM_GENERATOR_CONF=${pre_zram_gen_conf}
PRE_ZRAM0_EXISTED=${pre_zram0_existed}
SWAPFILE_UNIT=${SWAPFILE_UNIT}
SWAPFILE_PATH=${FINAL_SWAPFILE}
ORIG_SWAPFILE_GIB=${pre_swapfile_gib}
PRE_VM_SWAPPINESS=${pre_vm_swappiness}
PRE_VM_PAGE_CLUSTER=${pre_vm_page_cluster}
PRE_VM_COMPACTION_PROACTIVENESS=${pre_vm_compaction}
PRE_VM_WATERMARK_BOOST_FACTOR=${pre_vm_wm_boost}
PRE_VM_WATERMARK_SCALE_FACTOR=${pre_vm_wm_scale}
EOF
if [[ ! -L "${BACKUP_ROOT}/original" && ! -e "${BACKUP_ROOT}/original" ]]; then run_cmd ln -s "$(basename "$BACKUP_DIR")" "${BACKUP_ROOT}/original"; fi
run_cmd ln -sfn "$(basename "$BACKUP_DIR")" "${BACKUP_ROOT}/latest"

install_abort_traps

# --- Stage 1: Add temporary staging swapfile BEFORE touching zram0 ---
echo ""; echo "--- Stage 1: Stage Temporary ${STAGE_SIZE_GIB} GiB NVMe Swap (${STAGE_SWAP}) ---"
if [[ "$MODE" == "execute" ]]; then STAGE_SWAP_CREATED=1; fi
run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"
run_cmd chmod 0600 "$STAGE_SWAP"
run_cmd mkswap -L swap-stage "$STAGE_SWAP"
run_cmd swapon --priority 10 --discard "$STAGE_SWAP"
check_evac_headroom /dev/zram0 8 "$STAGE_SIZE_GIB" 0 0

# --- Stage 2: Load zstd, disable->configure->enable zswap (prevents EBUSY), apply VM sysctls ---
echo ""; echo "--- Stage 2: Load Crypto zstd, Configure/Persist zswap, and Apply VM Sysctls ---"
zswap_disable_verified "before changing compressor"
run_cmd modprobe zstd
write_sysfs /sys/module/zswap/parameters/compressor zstd
write_sysfs /sys/module/zswap/parameters/max_pool_percent 20
zswap_write_param shrinker_enabled Y
write_sysfs /sys/module/zswap/parameters/enabled Y

write_file /etc/modules-load.d/zswap-zstd.conf <<'EOF'
# Load zstd crypto compressor before zswap-configure.service (CONFIG_CRYPTO_ZSTD=m).
zstd
EOF
write_file /etc/systemd/system/zswap-configure.service <<EOF
[Unit]
Description=Configure zswap (zstd + global shrinker) before swap activation
DefaultDependencies=no
After=systemd-modules-load.service
Before=swap.target ${SWAPFILE_UNIT} ${NVME0_SWAP_UNIT}

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -ec 'printf N > /sys/module/zswap/parameters/enabled; [ "\$(cat /sys/module/zswap/parameters/enabled)" = "N" ]; modprobe zstd; printf zstd > /sys/module/zswap/parameters/compressor; printf 20 > /sys/module/zswap/parameters/max_pool_percent; if [ -w /sys/module/zswap/parameters/shrinker_enabled ]; then printf Y > /sys/module/zswap/parameters/shrinker_enabled; fi; printf Y > /sys/module/zswap/parameters/enabled'

[Install]
WantedBy=swap.target
EOF

write_file /etc/sysctl.d/99-nvfolio-swap.conf <<'EOF'
# nvfolio zswap + dual-NVMe striped swap tuning.
# Preserves existing host vm.compaction_proactiveness settings untouched.
vm.swappiness = 100
vm.page-cluster = 3
vm.watermark_boost_factor = 0
vm.watermark_scale_factor = 125
EOF
if [[ -e /etc/sysctl.d/99-zram.conf ]]; then run_cmd rm -f /etc/sysctl.d/99-zram.conf; fi
run_cmd sysctl -p /etc/sysctl.d/99-nvfolio-swap.conf
verify_compaction_preserved

# --- Stage 3: Evacuate and reset /dev/zram0 to release the raw NVMe partition ---
echo ""; echo "--- Stage 3: Evacuate & Reset /dev/zram0 (Release ${nvme0_real}) ---"
for opt_u in zram-writeback.timer zram-writeback.service; do
    if unit_exists "$opt_u"; then run_cmd systemctl stop "$opt_u"; fi
done
if is_swap_active /dev/zram0; then run_cmd swapoff -- /dev/zram0; fi
if [[ "$MODE" == "execute" ]] && is_swap_active /dev/zram0; then die "/dev/zram0 is still active in /proc/swaps after swapoff."; fi
for opt_u in dev-zram0.swap systemd-zram-setup@zram0.service; do
    if unit_exists "$opt_u"; then run_cmd systemctl stop "$opt_u"; fi
done
verify_zram0_backing_dev "$nvme0_real" "touch zram0"
if [[ -d /sys/block/zram0 ]]; then
    if [[ "$MODE" == "dry-run" || "$(cat /sys/block/zram0/disksize 2>/dev/null || echo 0)" != "0" ]]; then
        run_cmd zramctl --reset /dev/zram0
    fi
    if [[ "$MODE" == "execute" ]]; then
        z_ds="$(read_trimmed /sys/block/zram0/disksize 2>/dev/null || echo "unreadable")"
        z_bd="none"; if [[ -e /sys/block/zram0/backing_dev ]]; then z_bd="$(read_trimmed /sys/block/zram0/backing_dev 2>/dev/null || echo "unreadable")"; fi
        [[ "$z_bd" == "none" && "$z_ds" == "0" ]] || die "zram0 did not release backing_dev/disksize cleanly (backing_dev=${z_bd}, disksize=${z_ds})!"
    fi
fi
# Mask vendor /usr/lib/systemd/zram-generator.conf per zram-generator.conf(5).
run_cmd ln -sfn /dev/null /etc/systemd/zram-generator.conf

# --- Stage 4: Re-verify and format raw NVMe partition (Priority=10, discard) ---
echo ""; echo "--- Stage 4: Verify, Format & Activate ${nvme0_real} (${nvme0_gib} GiB, Priority=10) ---"
if [[ "$MODE" == "execute" ]]; then verify_raw_partition_safe "$nvme0_real" 0
else echo "[DRY-RUN] re-verify verify_raw_partition_safe(${nvme0_real}, allow_swap=0) after zram0 reset"
fi
run_cmd mkswap -L swap-nvme0 "$NVME0_DEV"
write_file "/etc/systemd/system/${NVME0_SWAP_UNIT}" <<EOF
[Unit]
Description=Striped NVMe swap partition (${NVME0_PARTUUID})
After=${NVME0_DEV_UNIT} zswap-configure.service
Wants=${NVME0_DEV_UNIT}

[Swap]
What=${NVME0_DEV}
Priority=10
Options=discard
TimeoutSec=900

[Install]
WantedBy=swap.target
EOF
run_cmd systemctl daemon-reload
run_cmd systemctl enable zswap-configure.service
run_cmd systemctl enable --now "$NVME0_SWAP_UNIT"

# --- Stage 5: Expand swapfile (Priority=10, discard) ---
echo ""; echo "--- Stage 5: Rebuild ${FINAL_SWAPFILE} at ${FINAL_SWAPFILE_GIB} GiB (Priority=10) ---"
check_evac_headroom "$FINAL_SWAPFILE" 8 $(( STAGE_SIZE_GIB + nvme0_gib )) "$zram0_init_used_kib" "$zram0_init_free_kib"
safe_swapoff_and_remove "$FINAL_SWAPFILE" "is STILL active in /proc/swaps; refusing to unlink!" "$SWAPFILE_UNIT"
run_cmd fallocate -l "${FINAL_SWAPFILE_GIB}G" "$FINAL_SWAPFILE"
run_cmd chmod 0600 "$FINAL_SWAPFILE"
run_cmd mkswap -L swap-nvme1 "$FINAL_SWAPFILE"
if command -v filefrag >/dev/null 2>&1; then run_cmd filefrag "$FINAL_SWAPFILE"; fi
write_file "/etc/systemd/system/${SWAPFILE_UNIT}" <<EOF
[Unit]
Description=Striped NVMe swapfile (${FINAL_SWAPFILE})
After=zswap-configure.service

[Swap]
What=${FINAL_SWAPFILE}
Priority=10
Options=discard
TimeoutSec=900

[Install]
WantedBy=swap.target
EOF
run_cmd systemctl daemon-reload
run_cmd systemctl enable --now "$SWAPFILE_UNIT"
if [[ "$MODE" == "execute" ]]; then
    swapon_prios="$(swapon --show=NAME,PRIO --noheadings)"
    for dev_p in "$FINAL_SWAPFILE" "$nvme0_real"; do
        prio="$(swap_device_priority "$dev_p" "$swapon_prios" || true)"
        [[ "$prio" == "10" ]] || die "expected Priority=10 on ${dev_p}, got ${prio:-inactive}!"
    done
fi

# --- Stage 6: Remove temporary staging swapfile ---
echo ""; echo "--- Stage 6: Remove Temporary Staging Swap (${STAGE_SWAP}) ---"
check_evac_headroom "$STAGE_SWAP" 8 $(( nvme0_gib + FINAL_SWAPFILE_GIB )) $(( zram0_init_used_kib + swapfile_init_used_kib )) $(( zram0_init_free_kib + swapfile_init_free_kib ))
safe_swapoff_and_remove "$STAGE_SWAP"
STAGE_SWAP_CREATED=0

# --- Stage 7: Optional 64 KiB mTHP, try-restart earlyoom, post-flight checks ---
echo ""; echo "--- Stage 7: Optional 64 KiB mTHP, earlyoom & Post-flight ---"
if [[ "$ENABLE_MTHP_64K" -eq 1 ]]; then
    if [[ "$MODE" == "dry-run" || -w /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled ]]; then
        write_sysfs /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled madvise
        write_file /etc/tmpfiles.d/99-mthp-64k.conf <<'EOF'
# Opt-in 64 KiB mTHP (madvise only; defrag=never remains enforced).
w /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled - - - - madvise
EOF
    else
        echo "WARNING: /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled absent or not writable; skipping --enable-mthp-64k." >&2
    fi
fi

if unit_exists earlyoom.service; then
    if [[ "$earlyoom_args" =~ -S[[:space:]]+([0-9]+) ]]; then
        echo "  earlyoom uses absolute -S ${BASH_REMATCH[1]} KiB; try-restarting to re-anchor against new SwapTotal."
    elif [[ "$earlyoom_args" =~ -s[[:space:]]+([0-9]+) ]]; then
        echo "  earlyoom uses percentage -s ${BASH_REMATCH[1]}%; try-restarting cleanly."
    else
        echo "  earlyoom.service present (no -S/-s override parsed); try-restarting cleanly."
    fi
    run_cmd systemctl try-restart earlyoom.service
fi

APPLY_SUCCEEDED=1

echo ""; echo "--- Post-flight Summary ---"
if [[ "$MODE" == "dry-run" ]]; then
    echo "[DRY-RUN] Complete. Zero host changes were made."
else
    swapon --show --bytes
    grep -H . /sys/module/zswap/parameters/{enabled,compressor,max_pool_percent,shrinker_enabled} 2>/dev/null || true
    sysctl vm.swappiness vm.page-cluster vm.compaction_proactiveness
    cat /sys/kernel/mm/transparent_hugepage/defrag
    if unit_exists earlyoom.service; then systemctl is-active earlyoom.service || true; fi
    echo "[EXEC] nvfolio swap migration completed cleanly. Backups: original=${BACKUP_ROOT}/original, latest=${BACKUP_DIR}."
fi
