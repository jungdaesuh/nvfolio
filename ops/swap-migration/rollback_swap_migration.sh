#!/usr/bin/env bash
# nvfolio State-Driven Lossless Rollback Script: restores exact pre-apply zswap/mTHP/zram0/
# zram-writeback/swapfile state from backup + state.env, with EXIT/INT/TERM abort cleanup and
# retry-safe staging-swap adoption. Default mode is --dry-run (100% read-only; zero mutations).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd)"
# shellcheck source=lib_swap_migration.sh
source "${SCRIPT_DIR}/lib_swap_migration.sh"

MODE=""
ALLOW_DEFAULT_COMPACTION=0
BACKUP_ROOT="/var/backups/nvfolio-swap"
BACKUP_DIR=""
APPLY_STAGE_SWAP="/swapfile.nvfolio-stage"
STAGE_SWAP="/swapfile.nvfolio-rollback-stage"
STAGE_SIZE_GIB=48
FINAL_SWAPFILE="/swapfile"
ORIG_SWAPFILE_GIB=32
ORIG_SWAPFILE_GIB_EXPLICIT=0
MIN_MEM_AVAIL_GIB=4
MAX_HOST_PSI_AVG10="20.0"
NVME0_PARTUUID="${NVFOLIO_SWAP_PARTUUID:-}"
NVME0_DEV="" NVME0_SWAP_UNIT="" NVME0_DEV_UNIT="" SWAPFILE_UNIT=""
SYS_BLOCK_ROOT="${SYS_BLOCK_ROOT:-/sys/class/block}"
ROLLBACK_SUCCEEDED=0 ROLLBACK_STAGE_CREATED=0 stage_swap_active=0 orphan_rollback_stage=0
CLEANUP_TEMP_FILES=()

usage() {
    cat <<'EOF'
Usage: rollback_swap_migration.sh --partuuid UUID [--dry-run | --execute] [options]

Required:
  --partuuid UUID             PARTUUID of the raw NVMe swap partition (or set NVFOLIO_SWAP_PARTUUID).

Options:
  --dry-run                   Read-only preview of state-driven rollback steps (default).
  --execute                   Execute staged rollback to zram0 + original swapfile (requires root).
  --swapfile PATH             Swapfile path to restore (default: /swapfile).
  --orig-swapfile-gib N       Original pre-migration swapfile size in GiB (default: 32).
  --stage-size-gib N          Temporary rollback staging swapfile size in GiB (default: 48).
  --backup-root DIR           Backup root directory (default: /var/backups/nvfolio-swap).
  --backup-dir DIR            Explicit backup snapshot directory (default: <backup-root>/original, fallback latest).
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
        --orig-swapfile-gib) [[ $# -ge 2 ]] || usage_die "--orig-swapfile-gib requires an integer."; ORIG_SWAPFILE_GIB="$2"; ORIG_SWAPFILE_GIB_EXPLICIT=1; shift ;;
        --stage-size-gib) [[ $# -ge 2 ]] || usage_die "--stage-size-gib requires an integer."; STAGE_SIZE_GIB="$2"; shift ;;
        --backup-root) [[ $# -ge 2 ]] || usage_die "--backup-root requires a path."; BACKUP_ROOT="$2"; shift ;;
        --backup-dir) [[ $# -ge 2 ]] || usage_die "--backup-dir requires a path."; BACKUP_DIR="$2"; shift ;;
        --allow-default-compaction) ALLOW_DEFAULT_COMPACTION=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
MODE="${MODE:-dry-run}"

validate_partuuid NVME0_PARTUUID
require_uint "--orig-swapfile-gib" "$ORIG_SWAPFILE_GIB"
require_uint "--stage-size-gib" "$STAGE_SIZE_GIB"
canonicalize_swapfile FINAL_SWAPFILE
canonicalize_dir_arg "--backup-root" BACKUP_ROOT
if [[ -n "$BACKUP_DIR" ]]; then canonicalize_dir_arg "--backup-dir" BACKUP_DIR; fi
derive_swap_units
if [[ "$FINAL_SWAPFILE" != "/swapfile" ]]; then
    APPLY_STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-stage"
    STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-rollback-stage"
fi
if [[ -z "$BACKUP_DIR" ]]; then
    if [[ -d "${BACKUP_ROOT}/original" ]]; then BACKUP_DIR="${BACKUP_ROOT}/original"; else BACKUP_DIR="${BACKUP_ROOT}/latest"; fi
fi

cleanup_on_abort() {
    local rc=$?
    cleanup_temp_files
    if [[ "$MODE" == "execute" && "$ROLLBACK_SUCCEEDED" -eq 0 ]]; then
        echo "" >&2
        echo "ERROR: rollback_swap_migration.sh aborted unexpectedly (rc=${rc}). Running safe cleanup..." >&2
        cleanup_abort_stage_swap "$ROLLBACK_STAGE_CREATED" "$STAGE_SWAP" check_evac_headroom_live " (safe to retry rollback)"
        local retry_extra=""
        [[ "${FINAL_SWAPFILE:-/swapfile}" == "/swapfile" ]] || retry_extra=" --swapfile ${FINAL_SWAPFILE}"
        echo "Retry command: sudo bash ${SCRIPT_DIR}/rollback_swap_migration.sh --partuuid ${NVME0_PARTUUID} --execute --backup-dir ${BACKUP_DIR}${retry_extra}" >&2
    fi
    exit "$rc"
}

ensure_headroom_for() {
    local target_dev="$1" used_kib other_free_kib avail_kib psi_val psi_ok=1 root_avail_kib created_stage_here=0
    local cur_sf_kib=0 cur_sf_bytes=0 apply_stage_kib=0 apply_stage_bytes=0 extra_sf_kib=0 total_need_kib=0
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    avail_kib="$(mem_available_kib)" || die "failed reading MemAvailable."
    if psi_val="$(read_host_psi_avg10)"; then psi_under_cap "$psi_val" "$MAX_HOST_PSI_AVG10" || psi_ok=0
    else psi_val="UNAVAILABLE"; psi_ok=0
    fi
    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] evac check (%s): used=%d MiB, other_free=%d MiB (need >=%d MiB; stages %d GiB %s if short), MemAvailable=%d MiB (min %d GiB), host_psi_avg10=%s (max <%s)\n' \
            "$target_dev" $(( used_kib / 1024 )) $(( other_free_kib / 1024 )) $(( (used_kib + 8 * 1048576) / 1024 )) "$STAGE_SIZE_GIB" "$STAGE_SWAP" $(( avail_kib / 1024 )) "$MIN_MEM_AVAIL_GIB" "$psi_val" "$MAX_HOST_PSI_AVG10"
        return 0
    fi
    (( avail_kib >= MIN_MEM_AVAIL_GIB * 1048576 )) || die "MemAvailable (${avail_kib} KiB) < ${MIN_MEM_AVAIL_GIB} GiB before evacuating ${target_dev}."
    (( psi_ok == 1 )) || die "host memory PSI avg10=${psi_val} failed <${MAX_HOST_PSI_AVG10} gate before evacuating ${target_dev}."

    if (( other_free_kib < used_kib + 8 * 1048576 )); then
        if (( stage_swap_active == 0 )); then
            [[ ! -e "$STAGE_SWAP" && ! -L "$STAGE_SWAP" ]] || die "unexpected rollback staging swapfile exists: ${STAGE_SWAP}"
            root_avail_kib="$(df -Pk "$(dirname "$STAGE_SWAP")" | awk 'NR==2 {print $4}')"
            if [[ -f "$FINAL_SWAPFILE" && ! -L "$FINAL_SWAPFILE" ]]; then
                cur_sf_bytes="$(stat -c %s "$FINAL_SWAPFILE" 2>/dev/null || echo 0)"
                if [[ "$cur_sf_bytes" =~ ^[0-9]+$ ]]; then cur_sf_kib=$(( cur_sf_bytes / 1024 )); fi
            fi
            if [[ -f "$APPLY_STAGE_SWAP" && ! -L "$APPLY_STAGE_SWAP" ]]; then
                apply_stage_bytes="$(stat -c %s "$APPLY_STAGE_SWAP" 2>/dev/null || echo 0)"
                if [[ "$apply_stage_bytes" =~ ^[0-9]+$ ]]; then apply_stage_kib=$(( apply_stage_bytes / 1024 )); fi
            fi
            extra_sf_kib=$(( ORIG_SWAPFILE_GIB * 1048576 - cur_sf_kib - apply_stage_kib ))
            if (( extra_sf_kib < 0 )); then extra_sf_kib=0; fi
            total_need_kib=$(( STAGE_SIZE_GIB * 1048576 + extra_sf_kib ))
            (( root_avail_kib >= total_need_kib )) || die "insufficient free space on $(dirname "$STAGE_SWAP") ($(( root_avail_kib / 1048576 )) GiB; need >= $(( (total_need_kib + 1048575) / 1048576 )) GiB) for rollback staging swap."
            ROLLBACK_STAGE_CREATED=1
            run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"
            run_cmd chmod 0600 "$STAGE_SWAP"
            run_cmd mkswap -L swap-rollback-stage "$STAGE_SWAP"
            run_cmd swapon --priority 10 --discard "$STAGE_SWAP"
            stage_swap_active=1; created_stage_here=1
        fi
        other_free_kib="$(other_swap_free_kib "$target_dev")"
        if (( other_free_kib < used_kib + 8 * 1048576 )); then
            echo "ERROR: other-device free swap (${other_free_kib} KiB) still insufficient to evacuate ${target_dev} (${used_kib} KiB)." >&2
            if (( created_stage_here == 1 )); then
                if swapoff -- "$STAGE_SWAP" && ! is_swap_active "$STAGE_SWAP"; then
                    rm -f "$STAGE_SWAP"; ROLLBACK_STAGE_CREATED=0; stage_swap_active=0
                else
                    echo "WARNING: swapoff ${STAGE_SWAP} failed; leaving file linked on disk." >&2
                fi
            fi
            exit 1
        fi
    fi
}

echo "=== nvfolio State-Driven Rollback (mode=${MODE}, partuuid=${NVME0_PARTUUID}, backup=${BACKUP_DIR}) ==="
echo "--- Step 0: Pre-flight Validation (zero mutations before all checks pass) ---"
require_tools
require_root_for_execute
_is_block_dev "$NVME0_DEV" || die "target raw partition not found as block device: ${NVME0_DEV}"
nvme0_real="$(readlink -f "$NVME0_DEV")"
verify_partition_unmounted_no_holders "$nvme0_real" 1
verify_zram0_backing_dev "$nvme0_real" "rollback"

# Handle pre-existing rollback staging file cleanly (no retry self-lockout).
if [[ -e "$STAGE_SWAP" || -L "$STAGE_SWAP" ]]; then
    if is_swap_active "$STAGE_SWAP"; then
        stage_swap_active=1
        ROLLBACK_STAGE_CREATED=0
        echo "  State: adopting already-active rollback staging swap ${STAGE_SWAP} from prior interrupted rollback."
    elif [[ -f "$STAGE_SWAP" && ! -L "$STAGE_SWAP" ]]; then
        orphan_rollback_stage=1
        echo "  State: found inactive orphan rollback staging file ${STAGE_SWAP} (will remove cleanly before Step 1)."
    else
        echo "ERROR: ${STAGE_SWAP} exists and is not an active swap or regular non-symlink file; refusing." >&2
        exit 1
    fi
fi

compaction="$(sysctl -n vm.compaction_proactiveness)"
thp_defrag="$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
if (( ALLOW_DEFAULT_COMPACTION == 0 )) && [[ "$compaction" != "0" || "$thp_defrag" != *"[never]"* ]]; then
    die "compaction/defrag mismatch (compaction=${compaction}, defrag=${thp_defrag}; pass --allow-default-compaction to override)."
fi

# Parse pre-apply sysfs/unit state strictly via awk (never source untrusted files).
state_env="${BACKUP_DIR}/state.env"
state_swapfile_unit="$(read_state_env_key "$state_env" SWAPFILE_UNIT "")"
if [[ -n "$state_swapfile_unit" ]]; then
    [[ "$state_swapfile_unit" =~ ^[A-Za-z0-9:_\\.-]+\.swap$ && "$state_swapfile_unit" != *..* ]] || die "invalid SWAPFILE_UNIT=${state_swapfile_unit} in ${state_env}"
    [[ "$state_swapfile_unit" == "$SWAPFILE_UNIT" ]] || die "state.env SWAPFILE_UNIT=${state_swapfile_unit} does not match --swapfile ${FINAL_SWAPFILE} (derived ${SWAPFILE_UNIT})."
fi
pre_zswap_enabled="$(read_state_env_key "$state_env" PRE_ZSWAP_ENABLED N)"
pre_zswap_compressor="$(read_state_env_key "$state_env" PRE_ZSWAP_COMPRESSOR "")"
pre_zswap_zpool="$(read_state_env_key "$state_env" PRE_ZSWAP_ZPOOL "")"
pre_zswap_max_pool_pct="$(read_state_env_key "$state_env" PRE_ZSWAP_MAX_POOL_PCT "")"
pre_zswap_shrinker="$(read_state_env_key "$state_env" PRE_ZSWAP_SHRINKER_ENABLED "")"
pre_mthp_64k="$(read_state_env_key "$state_env" PRE_MTHP_64K_ENABLED never)"

_default_backup_present() {
    if [[ -f "${BACKUP_DIR}/$1" && ! -L "${BACKUP_DIR}/$1" ]]; then echo 1
    elif [[ "$MODE" == "dry-run" && ! -d "$BACKUP_DIR" && -e "$2" ]]; then echo 1
    else echo 0
    fi
}
pre_swapfile_unit="$(read_state_env_key "$state_env" PRE_SWAPFILE_UNIT_EXISTED "$(_default_backup_present "$SWAPFILE_UNIT" "/etc/systemd/system/${SWAPFILE_UNIT}")")"
pre_zram_wb_timer="$(read_state_env_key "$state_env" PRE_ZRAM_WB_TIMER_ACTIVE 0)"
had_99_zram_conf="$(read_state_env_key "$state_env" HAD_99_ZRAM_CONF "$(_default_backup_present 99-zram.conf /etc/sysctl.d/99-zram.conf)")"
had_zram_gen_conf="$(read_state_env_key "$state_env" HAD_ZRAM_GENERATOR_CONF "$(_default_backup_present zram-generator.conf /etc/systemd/zram-generator.conf)")"
pre_zram0_existed="$(read_state_env_key "$state_env" PRE_ZRAM0_EXISTED 1)"
state_orig_swapfile_gib="$(read_state_env_key "$state_env" ORIG_SWAPFILE_GIB "")"
pre_vm_swappiness="$(read_state_env_key "$state_env" PRE_VM_SWAPPINESS "")"
pre_vm_page_cluster="$(read_state_env_key "$state_env" PRE_VM_PAGE_CLUSTER "")"
pre_vm_compaction="$(read_state_env_key "$state_env" PRE_VM_COMPACTION_PROACTIVENESS "")"
pre_vm_wm_boost="$(read_state_env_key "$state_env" PRE_VM_WATERMARK_BOOST_FACTOR "")"
pre_vm_wm_scale="$(read_state_env_key "$state_env" PRE_VM_WATERMARK_SCALE_FACTOR "")"
validate_state_env_values "$state_env"
if (( ORIG_SWAPFILE_GIB_EXPLICIT == 0 )) && [[ -n "$state_orig_swapfile_gib" ]]; then
    ORIG_SWAPFILE_GIB="$state_orig_swapfile_gib"
fi

if [[ "$MODE" == "execute" ]]; then
    [[ -d "$BACKUP_DIR" ]] || die "backup directory not found: ${BACKUP_DIR}"
    for pair in "had_zram_gen_conf:zram-generator.conf" "had_99_zram_conf:99-zram.conf" "pre_swapfile_unit:${SWAPFILE_UNIT}"; do
        flag_name="${pair%%:*}"; fname="${pair#*:}"
        if [[ "${!flag_name}" == "1" || -e "${BACKUP_DIR}/${fname}" || -L "${BACKUP_DIR}/${fname}" ]]; then
            validate_backup_file "${BACKUP_DIR}/${fname}"
        fi
    done
fi

cur_zram_bd=""
if [[ -r /sys/block/zram0/backing_dev ]]; then
    cur_zram_bd="$(read_trimmed /sys/block/zram0/backing_dev)"
    if [[ -n "$cur_zram_bd" && "$cur_zram_bd" != "none" ]]; then cur_zram_bd="$(readlink -f "$cur_zram_bd")"; fi
fi
zram_still_attached=0; if [[ "$cur_zram_bd" == "$nvme0_real" ]]; then zram_still_attached=1; fi
echo "  Target partition: ${NVME0_DEV} -> ${nvme0_real} (zram0_attached=${zram_still_attached})"
echo "  Pre-apply target state: zswap=${pre_zswap_enabled} (comp=${pre_zswap_compressor:-unchanged} zpool=${pre_zswap_zpool:-unchanged} max_pool=${pre_zswap_max_pool_pct:-unchanged} shrinker=${pre_zswap_shrinker:-unchanged}) mthp_64k=${pre_mthp_64k} swapfile_unit=${SWAPFILE_UNIT}(existed=${pre_swapfile_unit}) zram_wb_timer=${pre_zram_wb_timer} had_99_zram=${had_99_zram_conf} had_zram_gen=${had_zram_gen_conf}"
echo "  Current swap:"
swapon --show --bytes | sed 's/^/    /'
echo "  Current compaction_proactiveness=${compaction} thp/defrag=${thp_defrag}"

install_abort_traps
if (( orphan_rollback_stage == 1 )); then run_cmd rm -f "$STAGE_SWAP"; fi

# 1. Restore pre-apply 64 KiB mTHP & zswap state (disabling zswap before changing compressor/zpool), remove migration boot units.
echo ""; echo "--- Step 1: Restore mTHP-64k & zswap State, Remove Migration Units ---"
if [[ "$MODE" == "dry-run" || -w /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled ]]; then
    write_sysfs /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled "$pre_mthp_64k"
else
    echo "  Note: /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled absent or not writable; skipping mTHP-64k restore."
fi
run_cmd rm -f /etc/tmpfiles.d/99-mthp-64k.conf
if [[ -n "$pre_zswap_compressor" || -n "$pre_zswap_zpool" || -n "$pre_zswap_max_pool_pct" || -n "$pre_zswap_shrinker" ]]; then
    zswap_disable_verified "before restoring parameters"
    zswap_write_param compressor "$pre_zswap_compressor"
    zswap_write_param zpool "$pre_zswap_zpool"
    zswap_write_param max_pool_percent "$pre_zswap_max_pool_pct"
    zswap_write_param shrinker_enabled "$pre_zswap_shrinker"
fi
zswap_write_param enabled "$pre_zswap_enabled"
if [[ "$MODE" == "dry-run" ]] || unit_exists zswap-configure.service; then run_cmd systemctl disable zswap-configure.service; fi
run_cmd rm -f /etc/systemd/system/zswap-configure.service /etc/modules-load.d/zswap-zstd.conf

# 2. State-driven NVMe partition / zram0 restoration FIRST (restores zram0 headroom before draining leftover apply staging swap).
echo ""; echo "--- Step 2: State-Driven NVMe Partition / zram0 Restoration ---"
if (( zram_still_attached == 1 )); then
    echo "  State: zram0 is STILL attached to ${nvme0_real} (partial apply in Stages 1-3); skipping wipefs and zram reset."
    if [[ "$had_zram_gen_conf" == "1" ]]; then
        if [[ "$MODE" == "dry-run" ]] || ! is_real_non_null_file /etc/systemd/zram-generator.conf; then
            atomic_install_file "${BACKUP_DIR}/zram-generator.conf" /etc/systemd/zram-generator.conf
        fi
    elif [[ "$MODE" == "dry-run" || "$(readlink -f /etc/systemd/zram-generator.conf 2>/dev/null || true)" == "/dev/null" ]]; then
        run_cmd rm -f /etc/systemd/zram-generator.conf
    fi
    if [[ "$MODE" == "dry-run" ]] || unit_exists "$NVME0_SWAP_UNIT"; then
        run_cmd systemctl disable "$NVME0_SWAP_UNIT"
        run_cmd rm -f "/etc/systemd/system/${NVME0_SWAP_UNIT}"
    fi
    run_cmd systemctl daemon-reload
    if ! is_swap_active /dev/zram0 && [[ "$had_zram_gen_conf" == "1" || "$pre_zram0_existed" == "1" ]]; then
        run_cmd systemctl start dev-zram0.swap
    fi
else
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$nvme0_real"; then ensure_headroom_for "$nvme0_real"; fi
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$nvme0_real"; then run_cmd swapoff -- "$nvme0_real"; fi
    if [[ "$MODE" == "dry-run" ]] || unit_exists "$NVME0_SWAP_UNIT"; then run_cmd systemctl disable --now "$NVME0_SWAP_UNIT"; fi
    run_cmd rm -f "/etc/systemd/system/${NVME0_SWAP_UNIT}"
    if [[ "$MODE" == "execute" ]]; then
        if is_swap_active "$nvme0_real"; then die "${nvme0_real} still active in /proc/swaps; refusing wipefs."; fi
        verify_partition_unmounted_no_holders "$nvme0_real" 0
    fi
    run_cmd wipefs -a "$NVME0_DEV"
    if [[ "$had_zram_gen_conf" == "1" ]]; then
        atomic_install_file "${BACKUP_DIR}/zram-generator.conf" /etc/systemd/zram-generator.conf
    elif [[ "$MODE" == "dry-run" || "$(readlink -f /etc/systemd/zram-generator.conf 2>/dev/null || true)" == "/dev/null" ]]; then
        run_cmd rm -f /etc/systemd/zram-generator.conf
    fi
    run_cmd systemctl daemon-reload
    if [[ "$had_zram_gen_conf" == "1" || "$pre_zram0_existed" == "1" ]]; then
        run_cmd systemctl start systemd-zram-setup@zram0.service dev-zram0.swap
    fi
fi
if [[ "$pre_zram_wb_timer" == "1" ]] && unit_exists zram-writeback.timer; then run_cmd systemctl start zram-writeback.timer; fi

# 3. Clean up any leftover apply staging swapfile AFTER zram0 headroom is restored.
echo ""; echo "--- Step 3: Clean Up Leftover Apply Staging Swapfile (if present) ---"
if [[ "$MODE" == "dry-run" ]] || [[ -e "$APPLY_STAGE_SWAP" || -L "$APPLY_STAGE_SWAP" ]] || is_swap_active "$APPLY_STAGE_SWAP"; then
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$APPLY_STAGE_SWAP"; then
        ensure_headroom_for "$APPLY_STAGE_SWAP"
        run_cmd swapoff -- "$APPLY_STAGE_SWAP"
        if [[ "$MODE" == "execute" ]] && is_swap_active "$APPLY_STAGE_SWAP"; then die "${APPLY_STAGE_SWAP} still active in /proc/swaps; refusing rm -f."; fi
    fi
    if [[ "$MODE" == "dry-run" || -e "$APPLY_STAGE_SWAP" || -L "$APPLY_STAGE_SWAP" ]]; then run_cmd rm -f "$APPLY_STAGE_SWAP"; fi
fi

# 4. Restore original swapfile size and restore its systemd .swap unit.
echo ""; echo "--- Step 4: Restore ${ORIG_SWAPFILE_GIB} GiB ${FINAL_SWAPFILE} ---"
cur_sf_bytes=0
if [[ -f "$FINAL_SWAPFILE" && ! -L "$FINAL_SWAPFILE" ]]; then cur_sf_bytes="$(stat -c %s "$FINAL_SWAPFILE" 2>/dev/null || echo 0)"; fi
if [[ "$MODE" == "dry-run" ]] || (( cur_sf_bytes != ORIG_SWAPFILE_GIB * 1073741824 )); then
    ensure_headroom_for "$FINAL_SWAPFILE"
    safe_swapoff_and_remove "$FINAL_SWAPFILE" "still active in /proc/swaps; refusing rm -f." "$SWAPFILE_UNIT"
    run_cmd fallocate -l "${ORIG_SWAPFILE_GIB}G" "$FINAL_SWAPFILE"
    run_cmd chmod 0600 "$FINAL_SWAPFILE"
    run_cmd mkswap "$FINAL_SWAPFILE"
else
    echo "  State: ${FINAL_SWAPFILE} is already ${ORIG_SWAPFILE_GIB} GiB; verifying permissions and swap header."
    if ! is_swap_active "$FINAL_SWAPFILE"; then
        run_cmd chmod 0600 "$FINAL_SWAPFILE"
        sf_sig="$(blkid -o value -s TYPE "$FINAL_SWAPFILE" 2>/dev/null || true)"
        if [[ "$sf_sig" != "swap" ]]; then
            echo "  State: ${FINAL_SWAPFILE} lacks valid swap header (blkid TYPE=${sf_sig:-none}); running mkswap."
            run_cmd mkswap "$FINAL_SWAPFILE"
        fi
    fi
fi
if [[ -f "${BACKUP_DIR}/${SWAPFILE_UNIT}" && ! -L "${BACKUP_DIR}/${SWAPFILE_UNIT}" ]]; then
    atomic_install_file "${BACKUP_DIR}/${SWAPFILE_UNIT}" "/etc/systemd/system/${SWAPFILE_UNIT}"
    run_cmd systemctl daemon-reload
    if [[ "$MODE" == "dry-run" ]] || ! is_swap_active "$FINAL_SWAPFILE"; then run_cmd systemctl start "$SWAPFILE_UNIT"; fi
elif [[ "$pre_swapfile_unit" == "0" ]]; then
    if [[ "$MODE" == "dry-run" || -e "/etc/systemd/system/${SWAPFILE_UNIT}" ]]; then
        if unit_exists "$SWAPFILE_UNIT"; then run_cmd systemctl disable "$SWAPFILE_UNIT" || true; fi
        run_cmd rm -f "/etc/systemd/system/${SWAPFILE_UNIT}"
        run_cmd systemctl daemon-reload
    fi
    if [[ "$MODE" == "dry-run" ]] || ! is_swap_active "$FINAL_SWAPFILE"; then
        if unit_exists "$SWAPFILE_UNIT"; then run_cmd systemctl start "$SWAPFILE_UNIT"
        else run_cmd swapon --priority 10 --discard "$FINAL_SWAPFILE"
        fi
    fi
else
    atomic_install_file "${BACKUP_DIR}/${SWAPFILE_UNIT}" "/etc/systemd/system/${SWAPFILE_UNIT}"
    run_cmd systemctl daemon-reload
    run_cmd systemctl start "$SWAPFILE_UNIT"
fi

if [[ "$MODE" == "dry-run" ]]; then
    echo "[DRY-RUN] If ${STAGE_SWAP} was created or adopted, verify other_swap_free_kib(${STAGE_SWAP}) >= swap_used_kib(${STAGE_SWAP}) + 8 GiB, MemAvailable >= ${MIN_MEM_AVAIL_GIB} GiB, host PSI < ${MAX_HOST_PSI_AVG10}, then: swapoff -- ${STAGE_SWAP} && rm -f ${STAGE_SWAP}"
elif (( stage_swap_active == 1 )); then
    check_evac_headroom_live "$STAGE_SWAP" 8 || die "headroom/MemAvailable/PSI gate failed before swapoff ${STAGE_SWAP}."
    run_cmd swapoff -- "$STAGE_SWAP"
    if ! is_swap_active "$STAGE_SWAP"; then
        run_cmd rm -f "$STAGE_SWAP"; ROLLBACK_STAGE_CREATED=0; stage_swap_active=0
    else
        echo "WARNING: ${STAGE_SWAP} still active in /proc/swaps; leaving linked." >&2
    fi
fi

# 5. Restore 99-zram.conf sysctls (if originally present) & try-restart earlyoom.
echo ""; echo "--- Step 5: Restore 99-zram.conf & earlyoom ---"
run_cmd rm -f /etc/sysctl.d/99-nvfolio-swap.conf
if [[ "$had_99_zram_conf" == "1" ]]; then
    atomic_install_file "${BACKUP_DIR}/99-zram.conf" /etc/sysctl.d/99-zram.conf
    run_cmd sysctl -p /etc/sysctl.d/99-zram.conf
else
    if [[ "$MODE" == "dry-run" || -e /etc/sysctl.d/99-zram.conf ]]; then run_cmd rm -f /etc/sysctl.d/99-zram.conf; fi
    run_cmd sysctl --system
fi
if [[ -n "$pre_vm_swappiness" ]]; then run_cmd sysctl -w "vm.swappiness=${pre_vm_swappiness}"; fi
if [[ -n "$pre_vm_page_cluster" ]]; then run_cmd sysctl -w "vm.page-cluster=${pre_vm_page_cluster}"; fi
if [[ -n "$pre_vm_compaction" ]] && (( ALLOW_DEFAULT_COMPACTION == 1 || 10#$pre_vm_compaction == 0 )); then
    run_cmd sysctl -w "vm.compaction_proactiveness=${pre_vm_compaction}"
fi
if [[ -n "$pre_vm_wm_boost" ]]; then run_cmd sysctl -w "vm.watermark_boost_factor=${pre_vm_wm_boost}"; fi
if [[ -n "$pre_vm_wm_scale" ]]; then run_cmd sysctl -w "vm.watermark_scale_factor=${pre_vm_wm_scale}"; fi
verify_compaction_preserved
if unit_exists earlyoom.service; then run_cmd systemctl try-restart earlyoom.service; fi

ROLLBACK_SUCCEEDED=1

echo ""
if [[ "$MODE" == "dry-run" ]]; then
    echo "[DRY-RUN] Rollback preview complete. Zero host changes were made."
else
    swapon --show --bytes
    sysctl vm.swappiness vm.page-cluster vm.compaction_proactiveness
    if unit_exists earlyoom.service; then systemctl is-active earlyoom.service || true; fi
    echo "[EXEC] nvfolio swap rollback complete."
fi
