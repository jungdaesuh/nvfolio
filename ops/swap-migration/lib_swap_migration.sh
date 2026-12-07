#!/usr/bin/env bash
# Shared fail-closed helpers for nvfolio staged swap/zswap migration and rollback scripts.
# Pure function library (no top-level side effects): CLI validation, /proc/swaps canonical +
# (st_dev, st_ino) device matching, 5-point raw partition guards, atomic writes, and abort cleanup.
# Callers provide MODE (dry-run|execute), CLEANUP_TEMP_FILES, MIN_MEM_AVAIL_GIB, MAX_HOST_PSI_AVG10.

SWAP_COMMON_TOOLS=(
    findmnt lsblk blkid wipefs swapoff swapon mkswap systemctl fallocate
    zramctl modprobe sysctl df awk readlink stat mktemp sync mv tr grep
    sed chmod rm cp cat ls basename dirname
)

die() { echo "ERROR: $*" >&2; exit 1; }
usage_die() { echo "ERROR: $*" >&2; exit 2; }

require_uint() {
    local name="$1" val="$2"
    [[ "$val" =~ ^[0-9]+$ ]] && (( val > 0 )) || usage_die "${name} must be a positive integer, got '${val}'."
}

validate_partuuid() {
    local var_name="$1" val="${!1:-}"
    if [[ -z "$val" ]]; then
        echo "ERROR: --partuuid UUID (or NVFOLIO_SWAP_PARTUUID) is required." >&2
        usage >&2
        exit 2
    fi
    [[ "$val" =~ ^[0-9a-fA-F-]+$ ]] && (( ${#val} >= 8 && ${#val} <= 64 )) || usage_die "invalid --partuuid '${val}' (expected hex/hyphen PARTUUID)."
    printf -v "$var_name" '%s' "${val,,}"
}

canonicalize_swapfile() {
    local var_name="$1" raw="${!1:-}" trimmed canon
    [[ "$raw" == /* ]] || usage_die "--swapfile must be an absolute path, got '${raw}'."
    trimmed="${raw%"${raw##*[!/]}"}"
    [[ -n "$trimmed" ]] || usage_die "--swapfile cannot be root '/': '${raw}'."
    [[ ! -L "$raw" && ! -L "$trimmed" ]] || usage_die "--swapfile must not be a symlink: '${raw}'."
    canon="$(readlink -m -- "$raw")" || usage_die "failed to canonicalize --swapfile '${raw}'."
    [[ "$canon" == /* && "$canon" != "/" ]] || usage_die "--swapfile must resolve to a non-root absolute path, got '${canon}'."
    [[ ! -L "$canon" ]] || usage_die "canonical --swapfile must not be a symlink: '${canon}'."
    [[ ! -d "$canon" ]] || usage_die "--swapfile must not be a directory: '${canon}'."
    printf -v "$var_name" '%s' "$canon"
}

canonicalize_dir_arg() {
    local label="$1" var_name="$2" raw="${!2:-}" canon
    canon="$(readlink -m -- "$raw")" || usage_die "failed to canonicalize ${label} '${raw}'."
    printf -v "$var_name" '%s' "$canon"
}

systemd_escape_swap_unit() {
    local p="$1"
    if command -v systemd-escape >/dev/null 2>&1; then
        systemd-escape --path --suffix=swap -- "$p"
        return $?
    fi
    local trimmed="${p#/}" out="" i ch hex LC_ALL=C
    trimmed="${trimmed%/}"
    for (( i = 0; i < ${#trimmed}; i++ )); do
        ch="${trimmed:i:1}"
        if [[ "$ch" == "/" ]]; then out+="-"
        elif (( i == 0 )) && [[ "$ch" == "." ]]; then out+='\x2e'
        elif [[ "$ch" =~ ^[A-Za-z0-9:_.]$ ]]; then out+="$ch"
        else printf -v hex '%02x' "'$ch"; out+="\\x${hex}"
        fi
    done
    printf '%s.swap\n' "$out"
}

derive_swap_units() {
    local escaped_partuuid="${NVME0_PARTUUID//-/\\x2d}"
    NVME0_DEV="/dev/disk/by-partuuid/${NVME0_PARTUUID}"
    NVME0_SWAP_UNIT="dev-disk-by\\x2dpartuuid-${escaped_partuuid}.swap"
    NVME0_DEV_UNIT="dev-disk-by\\x2dpartuuid-${escaped_partuuid}.device"
    SWAPFILE_UNIT="$(systemd_escape_swap_unit "$FINAL_SWAPFILE")"
}

require_tools() {
    local missing=() t tools=("${SWAP_COMMON_TOOLS[@]}" "$@")
    for t in "${tools[@]}"; do
        command -v "$t" >/dev/null 2>&1 || missing+=("$t")
    done
    (( ${#missing[@]} == 0 )) || { echo "ERROR: missing required system tools: ${missing[*]}" >&2; return 1; }
}

require_root_for_execute() {
    if [[ "$MODE" == "execute" && "$EUID" -ne 0 ]]; then
        die "--execute requires root (use sudo)."
    fi
}

install_abort_traps() {
    trap cleanup_on_abort EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
}

_is_block_dev() {
    [[ -b "$1" ]]
}

is_real_non_null_file() { [[ -e "$1" && "$(readlink -f "$1" 2>/dev/null || true)" != "/dev/null" ]]; }
read_trimmed() { tr -d '[:space:]' < "$1"; }
unit_exists() { systemctl cat "$1" >/dev/null 2>&1 || systemctl list-unit-files --no-legend "$1" 2>/dev/null | grep -q .; }

register_temp_file() { CLEANUP_TEMP_FILES+=("$1"); }
unregister_temp_file() {
    local target="$1" kept=() f
    for f in ${CLEANUP_TEMP_FILES[@]+"${CLEANUP_TEMP_FILES[@]}"}; do
        [[ "$f" == "$target" ]] || kept+=("$f")
    done
    CLEANUP_TEMP_FILES=(${kept[@]+"${kept[@]}"})
}

cleanup_temp_files() {
    local f
    if [[ -n "${CLEANUP_TEMP_FILES+x}" ]]; then
        for f in ${CLEANUP_TEMP_FILES[@]+"${CLEANUP_TEMP_FILES[@]}"}; do
            rm -f "$f" 2>/dev/null || true
        done
    fi
}

fsync_path() {
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os,sys; fd=os.open(sys.argv[1], os.O_RDONLY); os.fsync(fd); os.close(fd)' "$1"
    else
        sync
    fi
}

run_cmd() {
    if [[ "${MODE:-dry-run}" == "dry-run" ]]; then
        printf '[DRY-RUN] %s\n' "$*"
    else
        printf '[EXEC] %s\n' "$*"
        "$@"
    fi
}

_atomic_publish_tmp() {
    local tmp="$1" target="$2" dir="$3"
    fsync_path "$tmp"
    mv -f "$tmp" "$target"
    fsync_path "$dir"
    unregister_temp_file "$tmp"
}

write_file() {
    local target="$1"
    if [[ "${MODE:-dry-run}" == "dry-run" ]]; then
        printf '[DRY-RUN] atomic write (mktemp+fsync+mv) %s <<EOF\n' "$target"
        cat
        printf 'EOF\n'
    else
        printf '[EXEC] atomic write %s\n' "$target"
        local dir tmp
        dir="$(dirname "$target")"
        tmp="$(mktemp "${dir}/.$(basename "$target").nvfolio.XXXXXX")"
        register_temp_file "$tmp"
        cat > "$tmp"
        chmod 0644 "$tmp"
        _atomic_publish_tmp "$tmp" "$target" "$dir"
    fi
}

atomic_install_file() {
    local src="$1" target="$2"
    if [[ "${MODE:-dry-run}" == "dry-run" ]]; then
        printf '[DRY-RUN] atomic install (cp -L + fsync + mv) %s -> %s\n' "$src" "$target"
    else
        printf '[EXEC] atomic install %s -> %s\n' "$src" "$target"
        local dir tmp
        dir="$(dirname "$target")"
        tmp="$(mktemp "${dir}/.$(basename "$target").nvfolio.XXXXXX")"
        register_temp_file "$tmp"
        cp -L --preserve=mode,timestamps "$src" "$tmp"
        _atomic_publish_tmp "$tmp" "$target" "$dir"
    fi
}

write_sysfs() {
    local path="$1" val="$2"
    if [[ "${MODE:-dry-run}" == "dry-run" ]]; then
        printf '[DRY-RUN] printf %%s %q > %s\n' "$val" "$path"
    else
        printf '[EXEC] %s -> %s\n' "$val" "$path"
        printf '%s' "$val" > "$path"
    fi
}

zswap_disable_verified() {
    local reason="$1"
    if [[ "${MODE:-dry-run}" == "dry-run" || -w /sys/module/zswap/parameters/enabled ]]; then
        write_sysfs /sys/module/zswap/parameters/enabled N
        if [[ "${MODE:-dry-run}" == "execute" && -r /sys/module/zswap/parameters/enabled && "$(read_trimmed /sys/module/zswap/parameters/enabled)" != "N" ]]; then
            die "failed to disable zswap ${reason}."
        fi
    fi
}

zswap_write_param() {
    local name="$1" val="$2" path="/sys/module/zswap/parameters/$1"
    if [[ -n "$val" && ( "${MODE:-dry-run}" == "dry-run" || -w "$path" ) ]]; then
        write_sysfs "$path" "$val"
    fi
}

_dev_canon_and_id() {
    local dev="$1" canon_var="$2" id_var="$3" c="" id="" cand=""
    c="$(readlink -m -- "$dev" 2>/dev/null || printf '%s' "$dev")"
    if [[ -e "$dev" ]]; then
        cand="$(stat -Lc '%d:%i' -- "$dev" 2>/dev/null || true)"
        if [[ "$cand" =~ ^[0-9]+:[0-9]+$ ]]; then id="$cand"; fi
    fi
    printf -v "$canon_var" '%s' "$c"
    printf -v "$id_var" '%s' "$id"
}

_entry_matches_dev() {
    local entry_path="$1" target_dev="$2" dev_canon="$3" dev_id="$4" entry_canon entry_id
    [[ "$entry_path" == "$target_dev" || "$entry_path" == "$dev_canon" ]] && return 0
    entry_canon="$(readlink -m -- "$entry_path" 2>/dev/null || printf '%s' "$entry_path")"
    [[ "$entry_canon" == "$dev_canon" ]] && return 0
    if [[ -n "$dev_id" && -e "$entry_path" ]]; then
        entry_id="$(stat -Lc '%d:%i' -- "$entry_path" 2>/dev/null || true)"
        if [[ "$entry_id" =~ ^[0-9]+:[0-9]+$ && "$entry_id" == "$dev_id" ]]; then return 0; fi
    fi
    return 1
}

# Single /proc/swaps scanner backing active, other_free, used, and free queries.
_scan_swaps() {
    local query="$1" dev="$2" swaps_file="${3:-/proc/swaps}" dev_canon="" dev_id="" entry_path entry_type entry_size entry_used acc=0 _rest
    _dev_canon_and_id "$dev" dev_canon dev_id
    {
        read -r _rest || true
        while read -r entry_path entry_type entry_size entry_used _rest; do
            [[ -n "$entry_path" ]] || continue
            if _entry_matches_dev "$entry_path" "$dev" "$dev_canon" "$dev_id"; then
                case "$query" in
                    active) return 0 ;;
                    used) [[ -n "$entry_used" ]] && acc=$(( entry_used + 0 )) ;;
                    free) [[ -n "$entry_size" && -n "$entry_used" ]] && acc=$(( entry_size - entry_used )) ;;
                esac
            elif [[ "$query" == "other_free" && -n "$entry_size" && -n "$entry_used" ]]; then
                acc=$(( acc + entry_size - entry_used ))
            fi
        done
    } < "$swaps_file"
    [[ "$query" == "active" ]] && return 1
    printf '%s\n' "$acc"
}

is_swap_active() {
    _scan_swaps active "$1" "${2:-/proc/swaps}"
}
other_swap_free_kib() { _scan_swaps other_free "$1" "${2:-/proc/swaps}"; }
swap_used_kib() { _scan_swaps used "$1" "${2:-/proc/swaps}"; }
swap_free_kib() { _scan_swaps free "$1" "${2:-/proc/swaps}"; }

swap_device_priority() {
    local dev_p="$1" swapon_prios="$2" dev_p_canon="" dev_p_id="" sw_name sw_prio _rest
    _dev_canon_and_id "$dev_p" dev_p_canon dev_p_id
    while read -r sw_name sw_prio _rest; do
        [[ -n "$sw_name" ]] || continue
        if _entry_matches_dev "$sw_name" "$dev_p" "$dev_p_canon" "$dev_p_id"; then
            printf '%s\n' "$sw_prio"
            return 0
        fi
    done <<< "$swapon_prios"
    return 1
}

safe_swapoff_and_remove() {
    local target="$1" fail_msg="${2:-still active in /proc/swaps; refusing rm -f.}" stop_unit="${3:-}"
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$target"; then
        run_cmd swapoff -- "$target"
    fi
    if [[ -n "$stop_unit" ]] && unit_exists "$stop_unit"; then
        run_cmd systemctl stop "$stop_unit"
    fi
    if [[ "$MODE" == "execute" ]] && is_swap_active "$target"; then
        die "${target} ${fail_msg}"
    fi
    run_cmd rm -f "$target"
}

read_bracketed_token() {
    [[ -r "$1" ]] || return 1
    awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^\[.*\]$/) { gsub(/^\[|\]$/, "", $i); print $i; found = 1; exit } } END { if (!found) exit 1 }' "$1"
}

mem_available_kib() {
    awk '$1 == "MemAvailable:" { print $2 + 0; found = 1; exit } END { if (!found) exit 1 }' "${1:-/proc/meminfo}"
}

read_host_psi_avg10() {
    local psi_file="${1:-/proc/pressure/memory}"
    [[ -r "$psi_file" ]] || return 1
    awk '/^some / { for (i = 1; i <= NF; i++) if ($i ~ /^avg10=/) { sub(/^avg10=/, "", $i); if ($i ~ /^[0-9]+(\.[0-9]+)?$/) { print $i; found = 1; exit } } } END { if (!found) exit 1 }' "$psi_file"
}

psi_under_cap() { awk -v v="$1" -v cap="$2" 'BEGIN { exit((v + 0.0 < cap + 0.0) ? 0 : 1) }'; }

read_state_env_key() {
    local f="$1" key="$2" default_val="$3" val=""
    if [[ ! -f "$f" || -L "$f" || ! -r "$f" ]]; then
        printf '%s' "$default_val"
        return 0
    fi
    val="$(awk -F= -v k="$key" '$1 == k { v = substr($0, index($0, "=") + 1); found = 1 } END { if (found) print v }' "$f")"
    printf '%s' "${val:-$default_val}"
}

validate_backup_file() {
    local f="$1"
    if [[ ! -f "$f" || -L "$f" || ! -r "$f" || ! -s "$f" ]]; then
        echo "ERROR: required backup file missing, symlinked, unreadable, or empty: ${f}" >&2
        return 1
    fi
    if [[ "$(readlink -f "$f" 2>/dev/null || true)" == "/dev/null" ]]; then
        echo "ERROR: backup file resolves to /dev/null: ${f}" >&2
        return 1
    fi
}

validate_state_env_values() {
    local state_env="$1"
    case "$pre_zswap_enabled" in Y|N) ;; *) die "invalid PRE_ZSWAP_ENABLED=${pre_zswap_enabled} in ${state_env}" ;; esac
    [[ -z "$pre_zswap_compressor" || "$pre_zswap_compressor" =~ ^[A-Za-z0-9_-]{1,32}$ ]] || die "invalid PRE_ZSWAP_COMPRESSOR=${pre_zswap_compressor} in ${state_env}"
    [[ -z "$pre_zswap_zpool" || "$pre_zswap_zpool" =~ ^[A-Za-z0-9_-]{1,32}$ ]] || die "invalid PRE_ZSWAP_ZPOOL=${pre_zswap_zpool} in ${state_env}"
    if [[ -n "$pre_zswap_max_pool_pct" ]] && { [[ ! "$pre_zswap_max_pool_pct" =~ ^[0-9]{1,3}$ ]] || (( 10#$pre_zswap_max_pool_pct > 100 )); }; then
        die "invalid PRE_ZSWAP_MAX_POOL_PCT=${pre_zswap_max_pool_pct} in ${state_env}"
    fi
    case "$pre_zswap_shrinker" in ""|Y|N) ;; *) die "invalid PRE_ZSWAP_SHRINKER_ENABLED=${pre_zswap_shrinker} in ${state_env}" ;; esac
    case "$pre_mthp_64k" in always|inherit|madvise|never) ;; *) die "invalid PRE_MTHP_64K_ENABLED=${pre_mthp_64k} in ${state_env}" ;; esac
    case "$pre_swapfile_unit" in 0|1) ;; *) die "invalid PRE_SWAPFILE_UNIT_EXISTED=${pre_swapfile_unit} in ${state_env}" ;; esac
    case "$pre_zram_wb_timer" in 0|1) ;; *) die "invalid PRE_ZRAM_WB_TIMER_ACTIVE=${pre_zram_wb_timer} in ${state_env}" ;; esac
    case "$had_99_zram_conf" in 0|1) ;; *) die "invalid HAD_99_ZRAM_CONF=${had_99_zram_conf} in ${state_env}" ;; esac
    case "$had_zram_gen_conf" in 0|1) ;; *) die "invalid HAD_ZRAM_GENERATOR_CONF=${had_zram_gen_conf} in ${state_env}" ;; esac
    case "$pre_zram0_existed" in 0|1) ;; *) die "invalid PRE_ZRAM0_EXISTED=${pre_zram0_existed} in ${state_env}" ;; esac
    if [[ -n "${state_orig_swapfile_gib:-}" ]] && { [[ ! "$state_orig_swapfile_gib" =~ ^[1-9][0-9]*$ ]] || (( 10#$state_orig_swapfile_gib > 1048576 )); }; then
        die "invalid ORIG_SWAPFILE_GIB=${state_orig_swapfile_gib} in ${state_env}"
    fi
    if [[ -n "${pre_vm_swappiness:-}" ]] && { [[ ! "$pre_vm_swappiness" =~ ^[0-9]{1,3}$ ]] || (( 10#$pre_vm_swappiness > 200 )); }; then
        die "invalid PRE_VM_SWAPPINESS=${pre_vm_swappiness} in ${state_env}"
    fi
    if [[ -n "${pre_vm_page_cluster:-}" ]] && { [[ ! "$pre_vm_page_cluster" =~ ^[0-9]{1,2}$ ]] || (( 10#$pre_vm_page_cluster > 31 )); }; then
        die "invalid PRE_VM_PAGE_CLUSTER=${pre_vm_page_cluster} in ${state_env}"
    fi
    if [[ -n "${pre_vm_compaction:-}" ]] && { [[ ! "$pre_vm_compaction" =~ ^[0-9]{1,3}$ ]] || (( 10#$pre_vm_compaction > 100 )); }; then
        die "invalid PRE_VM_COMPACTION_PROACTIVENESS=${pre_vm_compaction} in ${state_env}"
    fi
    if [[ -n "${pre_vm_wm_boost:-}" ]] && { [[ ! "$pre_vm_wm_boost" =~ ^[0-9]{1,6}$ ]] || (( 10#$pre_vm_wm_boost > 100000 )); }; then
        die "invalid PRE_VM_WATERMARK_BOOST_FACTOR=${pre_vm_wm_boost} in ${state_env}"
    fi
    if [[ -n "${pre_vm_wm_scale:-}" ]] && { [[ ! "$pre_vm_wm_scale" =~ ^[0-9]{1,4}$ ]] || (( 10#$pre_vm_wm_scale < 1 || 10#$pre_vm_wm_scale > 1000 )); }; then
        die "invalid PRE_VM_WATERMARK_SCALE_FACTOR=${pre_vm_wm_scale} in ${state_env}"
    fi
}

verify_zram0_backing_dev() {
    local expected_dev="$1" action="${2:-touch zram0}" disksize="" bd_raw="" bd_real=""
    [[ -d /sys/block/zram0 ]] || return 0
    [[ -r /sys/block/zram0/disksize ]] || { echo "ERROR: /sys/block/zram0/disksize unreadable; failing closed." >&2; return 1; }
    disksize="$(read_trimmed /sys/block/zram0/disksize)"
    [[ "$disksize" != "0" && -e /sys/block/zram0/backing_dev ]] || return 0
    [[ -r /sys/block/zram0/backing_dev ]] || { echo "ERROR: active /dev/zram0 has unreadable backing_dev; refusing to ${action}." >&2; return 1; }
    bd_raw="$(read_trimmed /sys/block/zram0/backing_dev)"
    [[ -n "$bd_raw" && "$bd_raw" != "none" ]] || return 0
    bd_real="$(readlink -f "$bd_raw" 2>/dev/null || true)"
    [[ "$bd_real" == "$expected_dev" ]] || { echo "ERROR: /dev/zram0 backing_dev is '${bd_raw}' (-> '${bd_real}'), expected '${expected_dev}'; refusing to ${action}." >&2; return 1; }
}

# Unified fail-closed 5-point raw partition guard shared by apply (mkswap) and rollback (wipefs).
_check_partition_safety() {
    local dev="$1" require_blk="$2" check_not_active="$3" allow_swap_sig="$4" allow_active_mnt="$5" check_blkid_dryrun="$6" action="$7"
    local mode="${MODE:-dry-run}" sys_root="${SYS_BLOCK_ROOT:-/sys/class/block}"
    local fm_rc=0 kname holders_dir lsblk_line blk_type="" blk_fstype="" blk_mnt="" bk_out="" bk_rc=0
    if (( require_blk == 1 )) && ! _is_block_dev "$dev"; then
        echo "ERROR: ${dev} is not a block device." >&2; return 1
    fi
    if (( check_not_active == 1 )) && is_swap_active "$dev"; then
        echo "ERROR: ${dev} is currently active in /proc/swaps." >&2; return 1
    fi
    findmnt -rn -S "$dev" >/dev/null 2>&1 || fm_rc=$?
    if (( fm_rc == 0 )); then echo "ERROR: ${dev} is mounted (findmnt rc=0); refusing ${action}." >&2; return 1
    elif (( fm_rc != 1 )); then echo "ERROR: findmnt failed (rc=${fm_rc}) checking ${dev}; failing closed." >&2; return 1
    fi
    kname="$(basename "$dev")"
    holders_dir="${sys_root}/${kname}/holders"
    [[ -d "$holders_dir" ]] || { echo "ERROR: missing sysfs holders dir ${holders_dir}; failing closed." >&2; return 1; }
    [[ -z "$(ls -A "$holders_dir")" ]] || { echo "ERROR: ${dev} has active block holders ($(ls -A "$holders_dir" | tr '\n' ' ')); refusing ${action}." >&2; return 1; }
    lsblk_line="$(lsblk -d -P -no TYPE,FSTYPE,MOUNTPOINTS "$dev")"
    [[ -n "$lsblk_line" ]] || { echo "ERROR: lsblk returned empty metadata for ${dev}; failing closed." >&2; return 1; }
    [[ "$lsblk_line" =~ TYPE=\"([^\"]*)\" ]] && blk_type="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ FSTYPE=\"([^\"]*)\" ]] && blk_fstype="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ MOUNTPOINTS=\"([^\"]*)\" ]] && blk_mnt="${BASH_REMATCH[1]}"
    [[ "$blk_type" == "part" ]] || { echo "ERROR: ${dev} lsblk TYPE=${blk_type:-empty} (expected part); refusing ${action}." >&2; return 1; }
    if [[ -n "$blk_mnt" ]] && ! ( (( allow_active_mnt == 1 )) && [[ "$blk_mnt" == "[SWAP]" ]] && is_swap_active "$dev" ); then
        echo "ERROR: ${dev} lsblk MOUNTPOINTS=${blk_mnt} rejected (allow_active_swap=${allow_active_mnt}); refusing ${action}." >&2; return 1
    fi
    if [[ -n "$blk_fstype" && ! ( "$allow_swap_sig" -eq 1 && "$blk_fstype" == "swap" ) ]]; then
        echo "ERROR: ${dev} has existing FSTYPE=${blk_fstype} (lsblk); refusing ${action}." >&2; return 1
    fi
    if [[ "$mode" == "execute" ]]; then
        bk_out="$(blkid -p -o value -s TYPE "$dev" 2>/dev/null)" || bk_rc=$?
        (( bk_rc == 0 || bk_rc == 2 )) || { echo "ERROR: blkid -p failed (rc=${bk_rc}) on ${dev}; failing closed." >&2; return 1; }
    elif (( check_blkid_dryrun == 1 )); then
        bk_out="$(blkid -o value -s TYPE "$dev" 2>/dev/null)" || bk_rc=$?
        (( bk_rc == 0 || bk_rc == 2 )) || { echo "ERROR: blkid failed (rc=${bk_rc}) on ${dev}; failing closed." >&2; return 1; }
    fi
    if [[ "$mode" == "execute" || "$check_blkid_dryrun" -eq 1 ]]; then
        if [[ -n "$bk_out" && ! ( "$allow_swap_sig" -eq 1 && "$bk_out" == "swap" ) ]]; then
            echo "ERROR: blkid detected existing signature TYPE=${bk_out} on ${dev}; refusing ${action}." >&2; return 1
        fi
    fi
}

verify_raw_partition_safe() { _check_partition_safety "$1" 1 1 "${2:-0}" 0 1 "format"; }
verify_partition_unmounted_no_holders() { _check_partition_safety "$1" 0 0 1 "${2:-0}" 0 "rollback"; }

verify_compaction_preserved() {
    if [[ "$MODE" == "execute" && "$ALLOW_DEFAULT_COMPACTION" -eq 0 && "$(sysctl -n vm.compaction_proactiveness)" != "0" ]]; then
        die "vm.compaction_proactiveness drifted from 0!"
    fi
}

check_evac_headroom_live() {
    local target_dev="$1" margin_gib="${2:-4}" used_kib other_free_kib avail_kib psi_val
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    avail_kib="$(mem_available_kib)" || return 1
    psi_val="$(read_host_psi_avg10)" || return 1
    psi_under_cap "$psi_val" "$MAX_HOST_PSI_AVG10" || return 1
    (( avail_kib >= MIN_MEM_AVAIL_GIB * 1048576 )) || return 1
    (( other_free_kib >= used_kib + margin_gib * 1048576 )) || return 1
}

cleanup_abort_stage_swap() {
    local stage_created="$1" stage_path="$2" headroom_fn="$3" leave_note="$4"
    if (( stage_created == 1 )) && [[ -e "$stage_path" ]]; then
        if is_swap_active "$stage_path"; then
            if (( $(swap_used_kib "$stage_path") == 0 )) || "$headroom_fn" "$stage_path" 4; then
                swapoff -- "$stage_path" || true
            else
                echo "WARNING: insufficient headroom to swapoff populated ${stage_path} during abort; leaving active${leave_note}." >&2
            fi
        fi
        if ! is_swap_active "$stage_path"; then
            rm -f "$stage_path" || true
        else
            echo "WARNING: ${stage_path} remains active in /proc/swaps; leaving file linked on disk." >&2
        fi
    fi
}
