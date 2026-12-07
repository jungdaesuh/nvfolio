#!/usr/bin/env bash
# nvfolio State-Driven Lossless Rollback Script: restores exact pre-apply zswap/mTHP/zram0/
# zram-writeback/swapfile state from backup + state.env, with EXIT/INT/TERM abort cleanup and
# retry-safe staging-swap adoption. Default mode is --dry-run (100% read-only; zero mutations).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE=""
ALLOW_DEFAULT_COMPACTION=0
BACKUP_ROOT="/var/backups/nvfolio-swap"
BACKUP_DIR=""
APPLY_STAGE_SWAP="/swapfile.nvfolio-stage"
STAGE_SWAP="/swapfile.nvfolio-rollback-stage"
STAGE_SIZE_GIB=48
FINAL_SWAPFILE="/swapfile"
ORIG_SWAPFILE_GIB=32
MIN_MEM_AVAIL_GIB=4
MAX_HOST_PSI_AVG10="20.0"
NVME0_PARTUUID="${NVFOLIO_SWAP_PARTUUID:-}"
NVME0_DEV=""
NVME0_SWAP_UNIT=""
SWAPFILE_UNIT=""
SYS_BLOCK_ROOT="${SYS_BLOCK_ROOT:-/sys/class/block}"

ROLLBACK_SUCCEEDED=0
ROLLBACK_STAGE_CREATED=0
stage_swap_active=0
orphan_rollback_stage=0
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

require_uint() {
    local name="$1" val="$2"
    if [[ ! "$val" =~ ^[0-9]+$ ]] || (( val <= 0 )); then
        echo "ERROR: ${name} must be a positive integer, got '${val}'." >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)
            [[ "$MODE" != "execute" ]] || { echo "ERROR: --dry-run and --execute are mutually exclusive." >&2; exit 2; }
            MODE="dry-run" ;;
        --execute)
            [[ "$MODE" != "dry-run" ]] || { echo "ERROR: --dry-run and --execute are mutually exclusive." >&2; exit 2; }
            MODE="execute" ;;
        --partuuid)
            [[ $# -ge 2 ]] || { echo "ERROR: --partuuid requires a value." >&2; exit 2; }
            NVME0_PARTUUID="$2"; shift ;;
        --swapfile)
            [[ $# -ge 2 ]] || { echo "ERROR: --swapfile requires a path." >&2; exit 2; }
            FINAL_SWAPFILE="$2"; shift ;;
        --orig-swapfile-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --orig-swapfile-gib requires an integer." >&2; exit 2; }
            ORIG_SWAPFILE_GIB="$2"; shift ;;
        --stage-size-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --stage-size-gib requires an integer." >&2; exit 2; }
            STAGE_SIZE_GIB="$2"; shift ;;
        --backup-root)
            [[ $# -ge 2 ]] || { echo "ERROR: --backup-root requires a path." >&2; exit 2; }
            BACKUP_ROOT="$2"; shift ;;
        --backup-dir)
            [[ $# -ge 2 ]] || { echo "ERROR: --backup-dir requires a path." >&2; exit 2; }
            BACKUP_DIR="$2"; shift ;;
        --allow-default-compaction) ALLOW_DEFAULT_COMPACTION=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
MODE="${MODE:-dry-run}"

if [[ -z "$NVME0_PARTUUID" ]]; then
    echo "ERROR: --partuuid UUID (or NVFOLIO_SWAP_PARTUUID) is required." >&2
    usage >&2
    exit 2
fi
if [[ ! "$NVME0_PARTUUID" =~ ^[0-9a-fA-F-]+$ ]] || (( ${#NVME0_PARTUUID} < 8 || ${#NVME0_PARTUUID} > 64 )); then
    echo "ERROR: invalid --partuuid '${NVME0_PARTUUID}' (expected hex/hyphen PARTUUID)." >&2
    exit 2
fi
NVME0_PARTUUID="${NVME0_PARTUUID,,}"
require_uint "--orig-swapfile-gib" "$ORIG_SWAPFILE_GIB"
require_uint "--stage-size-gib" "$STAGE_SIZE_GIB"
if [[ "$FINAL_SWAPFILE" != /* ]]; then
    echo "ERROR: --swapfile must be an absolute path, got '${FINAL_SWAPFILE}'." >&2
    exit 2
fi
raw_swapfile="$FINAL_SWAPFILE"
trimmed_swapfile="${raw_swapfile%"${raw_swapfile##*[!/]}"}"
if [[ -z "$trimmed_swapfile" ]]; then
    echo "ERROR: --swapfile cannot be root '/': '${raw_swapfile}'." >&2
    exit 2
fi
if [[ -L "$raw_swapfile" || -L "$trimmed_swapfile" ]]; then
    echo "ERROR: --swapfile must not be a symlink: '${raw_swapfile}'." >&2
    exit 2
fi
if ! FINAL_SWAPFILE="$(readlink -m -- "$raw_swapfile")"; then
    echo "ERROR: failed to canonicalize --swapfile '${raw_swapfile}'." >&2
    exit 2
fi
if [[ "$FINAL_SWAPFILE" != /* || "$FINAL_SWAPFILE" == "/" ]]; then
    echo "ERROR: --swapfile must resolve to a non-root absolute path, got '${FINAL_SWAPFILE}'." >&2
    exit 2
fi
if [[ -L "$FINAL_SWAPFILE" ]]; then
    echo "ERROR: canonical --swapfile must not be a symlink: '${FINAL_SWAPFILE}'." >&2
    exit 2
fi
if [[ -d "$FINAL_SWAPFILE" ]]; then
    echo "ERROR: --swapfile must not be a directory: '${FINAL_SWAPFILE}'." >&2
    exit 2
fi
if ! BACKUP_ROOT="$(readlink -m -- "$BACKUP_ROOT")"; then
    echo "ERROR: failed to canonicalize --backup-root '${BACKUP_ROOT}'." >&2
    exit 2
fi
if [[ -n "$BACKUP_DIR" ]]; then
    if ! BACKUP_DIR="$(readlink -m -- "$BACKUP_DIR")"; then
        echo "ERROR: failed to canonicalize --backup-dir '${BACKUP_DIR}'." >&2
        exit 2
    fi
fi

systemd_escape_swap_unit() {
    local p="$1"
    if command -v systemd-escape >/dev/null 2>&1; then
        systemd-escape --path --suffix=swap -- "$p"
        return $?
    fi
    local trimmed="${p#/}"
    trimmed="${trimmed%/}"
    local out="" i ch hex
    local LC_ALL=C
    for (( i = 0; i < ${#trimmed}; i++ )); do
        ch="${trimmed:i:1}"
        if [[ "$ch" == "/" ]]; then
            out+="-"
        elif (( i == 0 )) && [[ "$ch" == "." ]]; then
            out+='\x2e'
        elif [[ "$ch" =~ ^[A-Za-z0-9:_.]$ ]]; then
            out+="$ch"
        else
            printf -v hex '%02x' "'$ch"
            out+="\\x${hex}"
        fi
    done
    printf '%s.swap\n' "$out"
}

escaped_partuuid="${NVME0_PARTUUID//-/\\x2d}"
NVME0_DEV="/dev/disk/by-partuuid/${NVME0_PARTUUID}"
NVME0_SWAP_UNIT="dev-disk-by\\x2dpartuuid-${escaped_partuuid}.swap"
SWAPFILE_UNIT="$(systemd_escape_swap_unit "$FINAL_SWAPFILE")"
if [[ "$FINAL_SWAPFILE" != "/swapfile" ]]; then
    APPLY_STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-stage"
    STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-rollback-stage"
fi

if [[ -z "$BACKUP_DIR" ]]; then
    if [[ -d "${BACKUP_ROOT}/original" ]]; then
        BACKUP_DIR="${BACKUP_ROOT}/original"
    else
        BACKUP_DIR="${BACKUP_ROOT}/latest"
    fi
fi

require_tools() {
    local missing=() t
    for t in findmnt lsblk blkid wipefs swapoff swapon mkswap systemctl fallocate zramctl modprobe sysctl df awk readlink stat mktemp sync mv tr grep sed chmod rm cp cat ls basename dirname; do
        command -v "$t" >/dev/null 2>&1 || missing+=("$t")
    done
    if (( ${#missing[@]} > 0 )); then
        echo "ERROR: missing required system tools: ${missing[*]}" >&2
        return 1
    fi
}

register_temp_file() { CLEANUP_TEMP_FILES+=("$1"); }
unregister_temp_file() {
    local target="$1" kept=() f
    for f in ${CLEANUP_TEMP_FILES[@]+"${CLEANUP_TEMP_FILES[@]}"}; do
        [[ "$f" == "$target" ]] || kept+=("$f")
    done
    CLEANUP_TEMP_FILES=(${kept[@]+"${kept[@]}"})
}

fsync_path() {
    local p="$1"
    if command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os,sys; fd=os.open(sys.argv[1], os.O_RDONLY); os.fsync(fd); os.close(fd)' "$p"
    else
        sync
    fi
}

atomic_install_file() {
    local src="$1" target="$2"
    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] atomic install (cp -L + fsync + mv) %s -> %s\n' "$src" "$target"
    else
        printf '[EXEC] atomic install %s -> %s\n' "$src" "$target"
        local dir tmp
        dir="$(dirname "$target")"
        tmp="$(mktemp "${dir}/.$(basename "$target").nvfolio.XXXXXX")"
        register_temp_file "$tmp"
        cp -L --preserve=mode,timestamps "$src" "$tmp"
        fsync_path "$tmp"
        mv -f "$tmp" "$target"
        fsync_path "$dir"
        unregister_temp_file "$tmp"
    fi
}

_is_block_dev() {
    [[ -b "$1" ]]
}

unit_exists() {
    local u="$1"
    systemctl cat "$u" >/dev/null 2>&1 || systemctl list-unit-files --no-legend "$u" 2>/dev/null | grep -q .
}

run_cmd() {
    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] %s\n' "$*"
    else
        printf '[EXEC] %s\n' "$*"
        "$@"
    fi
}

write_sysfs() {
    local path="$1"
    local val="$2"
    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] printf %%s %q > %s\n' "$val" "$path"
    else
        printf '[EXEC] %s -> %s\n' "$val" "$path"
        printf '%s' "$val" > "$path"
    fi
}

is_swap_active() {
    local dev="$1" swaps_file="${2:-/proc/swaps}"
    local dev_canon dev_id="" cand entry_path entry_type entry_size entry_used entry_canon entry_id _rest
    dev_canon="$(readlink -m -- "$dev" 2>/dev/null || printf '%s' "$dev")"
    if [[ -e "$dev" ]]; then
        cand="$(stat -Lc '%d:%i' -- "$dev" 2>/dev/null || true)"
        [[ "$cand" =~ ^[0-9]+:[0-9]+$ ]] && dev_id="$cand"
    fi
    {
        read -r _rest || true
        while read -r entry_path entry_type entry_size entry_used _rest; do
            [[ -n "$entry_path" ]] || continue
            if [[ "$entry_path" == "$dev" || "$entry_path" == "$dev_canon" ]]; then
                return 0
            fi
            entry_canon="$(readlink -m -- "$entry_path" 2>/dev/null || printf '%s' "$entry_path")"
            if [[ "$entry_canon" == "$dev_canon" ]]; then
                return 0
            fi
            if [[ -n "$dev_id" && -e "$entry_path" ]]; then
                entry_id="$(stat -Lc '%d:%i' -- "$entry_path" 2>/dev/null || true)"
                if [[ "$entry_id" =~ ^[0-9]+:[0-9]+$ && "$entry_id" == "$dev_id" ]]; then
                    return 0
                fi
            fi
        done
    } < "$swaps_file"
    return 1
}

# Sum free KiB across all active swap devices EXCLUDING the device about to be swapoff'd.
other_swap_free_kib() {
    local exclude_dev="$1" swaps_file="${2:-/proc/swaps}"
    local dev_canon dev_id="" cand entry_path entry_type entry_size entry_used entry_canon entry_id matched s=0 _rest
    dev_canon="$(readlink -m -- "$exclude_dev" 2>/dev/null || printf '%s' "$exclude_dev")"
    if [[ -e "$exclude_dev" ]]; then
        cand="$(stat -Lc '%d:%i' -- "$exclude_dev" 2>/dev/null || true)"
        [[ "$cand" =~ ^[0-9]+:[0-9]+$ ]] && dev_id="$cand"
    fi
    {
        read -r _rest || true
        while read -r entry_path entry_type entry_size entry_used _rest; do
            [[ -n "$entry_path" && -n "$entry_size" && -n "$entry_used" ]] || continue
            matched=0
            if [[ "$entry_path" == "$exclude_dev" || "$entry_path" == "$dev_canon" ]]; then
                matched=1
            else
                entry_canon="$(readlink -m -- "$entry_path" 2>/dev/null || printf '%s' "$entry_path")"
                if [[ "$entry_canon" == "$dev_canon" ]]; then
                    matched=1
                elif [[ -n "$dev_id" && -e "$entry_path" ]]; then
                    entry_id="$(stat -Lc '%d:%i' -- "$entry_path" 2>/dev/null || true)"
                    if [[ "$entry_id" =~ ^[0-9]+:[0-9]+$ && "$entry_id" == "$dev_id" ]]; then
                        matched=1
                    fi
                fi
            fi
            if (( matched == 0 )); then
                s=$(( s + entry_size - entry_used ))
            fi
        done
    } < "$swaps_file"
    printf '%s\n' "$s"
}

swap_used_kib() {
    local target_dev="$1" swaps_file="${2:-/proc/swaps}"
    local dev_canon dev_id="" cand entry_path entry_type entry_size entry_used entry_canon entry_id u=0 _rest
    dev_canon="$(readlink -m -- "$target_dev" 2>/dev/null || printf '%s' "$target_dev")"
    if [[ -e "$target_dev" ]]; then
        cand="$(stat -Lc '%d:%i' -- "$target_dev" 2>/dev/null || true)"
        [[ "$cand" =~ ^[0-9]+:[0-9]+$ ]] && dev_id="$cand"
    fi
    {
        read -r _rest || true
        while read -r entry_path entry_type entry_size entry_used _rest; do
            [[ -n "$entry_path" && -n "$entry_used" ]] || continue
            if [[ "$entry_path" == "$target_dev" || "$entry_path" == "$dev_canon" ]]; then
                u=$(( entry_used + 0 ))
                continue
            fi
            entry_canon="$(readlink -m -- "$entry_path" 2>/dev/null || printf '%s' "$entry_path")"
            if [[ "$entry_canon" == "$dev_canon" ]]; then
                u=$(( entry_used + 0 ))
            elif [[ -n "$dev_id" && -e "$entry_path" ]]; then
                entry_id="$(stat -Lc '%d:%i' -- "$entry_path" 2>/dev/null || true)"
                if [[ "$entry_id" =~ ^[0-9]+:[0-9]+$ && "$entry_id" == "$dev_id" ]]; then
                    u=$(( entry_used + 0 ))
                fi
            fi
        done
    } < "$swaps_file"
    printf '%s\n' "$u"
}

mem_available_kib() {
    local meminfo_file="${1:-/proc/meminfo}"
    awk '$1 == "MemAvailable:" { print $2 + 0; found = 1; exit } END { if (!found) exit 1 }' "$meminfo_file"
}

read_host_psi_avg10() {
    local psi_file="${1:-/proc/pressure/memory}"
    [[ -r "$psi_file" ]] || return 1
    awk '/^some / { for (i = 1; i <= NF; i++) if ($i ~ /^avg10=/) { sub(/^avg10=/, "", $i); if ($i ~ /^[0-9]+(\.[0-9]+)?$/) { print $i; found = 1; exit } } } END { if (!found) exit 1 }' "$psi_file"
}

read_state_env_key() {
    local f="$1" key="$2" default_val="$3"
    if [[ ! -f "$f" || -L "$f" || ! -r "$f" ]]; then
        printf '%s' "$default_val"
        return 0
    fi
    local val=""
    val="$(awk -F= -v k="$key" '$1 == k { v = substr($0, index($0, "=") + 1); found = 1 } END { if (found) print v }' "$f")"
    if [[ -n "$val" ]]; then
        printf '%s' "$val"
    else
        printf '%s' "$default_val"
    fi
}

verify_zram0_backing_dev() {
    local expected_dev="$1" disksize="" bd_raw="" bd_real=""
    if [[ ! -d /sys/block/zram0 ]]; then
        return 0
    fi
    if [[ ! -r /sys/block/zram0/disksize ]]; then
        echo "ERROR: /sys/block/zram0/disksize unreadable; failing closed." >&2
        return 1
    fi
    disksize="$(tr -d '[:space:]' < /sys/block/zram0/disksize)"
    if [[ "$disksize" == "0" ]]; then
        return 0
    fi
    if [[ ! -e /sys/block/zram0/backing_dev ]]; then
        return 0
    fi
    if [[ ! -r /sys/block/zram0/backing_dev ]]; then
        echo "ERROR: active /dev/zram0 has unreadable backing_dev; refusing rollback." >&2
        return 1
    fi
    bd_raw="$(tr -d '[:space:]' < /sys/block/zram0/backing_dev)"
    if [[ -z "$bd_raw" || "$bd_raw" == "none" ]]; then
        return 0
    fi
    bd_real="$(readlink -f "$bd_raw" 2>/dev/null || true)"
    if [[ "$bd_real" != "$expected_dev" ]]; then
        echo "ERROR: /dev/zram0 backing_dev is '${bd_raw}' (-> '${bd_real}'), expected '${expected_dev}'; refusing rollback." >&2
        return 1
    fi
}

check_evac_headroom_live() {
    local target_dev="$1"
    local margin_gib="${2:-4}"
    local used_kib other_free_kib avail_kib psi_val
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    avail_kib="$(mem_available_kib)" || return 1
    psi_val="$(read_host_psi_avg10)" || return 1
    awk -v v="$psi_val" -v cap="$MAX_HOST_PSI_AVG10" 'BEGIN { exit((v + 0.0 < cap + 0.0) ? 0 : 1) }' || return 1
    (( avail_kib >= MIN_MEM_AVAIL_GIB * 1048576 )) || return 1
    (( other_free_kib >= used_kib + margin_gib * 1048576 )) || return 1
}

cleanup_on_abort() {
    local rc=$?
    local f
    if [[ -n "${CLEANUP_TEMP_FILES+x}" ]]; then
        for f in ${CLEANUP_TEMP_FILES[@]+"${CLEANUP_TEMP_FILES[@]}"}; do
            rm -f "$f" 2>/dev/null || true
        done
    fi
    if [[ "$MODE" == "execute" && "$ROLLBACK_SUCCEEDED" -eq 0 ]]; then
        echo "" >&2
        echo "ERROR: rollback_swap_migration.sh aborted unexpectedly (rc=${rc}). Running safe cleanup..." >&2
        if (( ROLLBACK_STAGE_CREATED == 1 )) && [[ -e "$STAGE_SWAP" ]]; then
            if is_swap_active "$STAGE_SWAP"; then
                if (( $(swap_used_kib "$STAGE_SWAP") == 0 )) || check_evac_headroom_live "$STAGE_SWAP" 4; then
                    swapoff -- "$STAGE_SWAP" || true
                else
                    echo "WARNING: insufficient headroom to swapoff populated ${STAGE_SWAP} during abort; leaving active (safe to retry rollback)." >&2
                fi
            fi
            if ! is_swap_active "$STAGE_SWAP"; then
                rm -f "$STAGE_SWAP" || true
            else
                echo "WARNING: ${STAGE_SWAP} remains active in /proc/swaps; leaving file linked on disk." >&2
            fi
        fi
        local retry_extra=""
        if [[ "${FINAL_SWAPFILE:-/swapfile}" != "/swapfile" ]]; then
            retry_extra=" --swapfile ${FINAL_SWAPFILE}"
        fi
        echo "Retry command: sudo bash ${SCRIPT_DIR}/rollback_swap_migration.sh --partuuid ${NVME0_PARTUUID} --execute --backup-dir ${BACKUP_DIR}${retry_extra}" >&2
    fi
    exit "$rc"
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

verify_partition_unmounted_no_holders() {
    local dev="$1"
    local allow_active_swap="${2:-0}"
    local fm_rc=0 kname holders_dir lsblk_line blk_type="" blk_fstype="" blk_mnt="" bk_out="" bk_rc=0
    findmnt -rn -S "$dev" >/dev/null 2>&1 || fm_rc=$?
    if (( fm_rc == 0 )); then
        echo "ERROR: ${dev} is mounted; refusing rollback." >&2
        return 1
    elif (( fm_rc != 1 )); then
        echo "ERROR: findmnt failed (rc=${fm_rc}) checking ${dev}; failing closed." >&2
        return 1
    fi
    kname="$(basename "$dev")"
    holders_dir="${SYS_BLOCK_ROOT}/${kname}/holders"
    if [[ ! -d "$holders_dir" || -n "$(ls -A "$holders_dir")" ]]; then
        echo "ERROR: ${dev} missing sysfs holders dir or has active holders; refusing rollback." >&2
        return 1
    fi
    lsblk_line="$(lsblk -d -P -no TYPE,FSTYPE,MOUNTPOINTS "$dev")"
    [[ "$lsblk_line" =~ TYPE=\"([^\"]*)\" ]] && blk_type="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ FSTYPE=\"([^\"]*)\" ]] && blk_fstype="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ MOUNTPOINTS=\"([^\"]*)\" ]] && blk_mnt="${BASH_REMATCH[1]}"
    if [[ "$blk_type" != "part" ]]; then
        echo "ERROR: ${dev} lsblk TYPE=${blk_type:-empty} (expected part); refusing rollback." >&2
        return 1
    fi
    if [[ -n "$blk_mnt" ]]; then
        if ! ( (( allow_active_swap == 1 )) && [[ "$blk_mnt" == "[SWAP]" ]] && is_swap_active "$dev" ); then
            echo "ERROR: ${dev} lsblk MOUNTPOINTS=${blk_mnt} rejected (allow_active_swap=${allow_active_swap}); refusing rollback." >&2
            return 1
        fi
    fi
    if [[ -n "$blk_fstype" && "$blk_fstype" != "swap" ]]; then
        echo "ERROR: ${dev} lsblk FSTYPE=${blk_fstype} (expected empty or swap); refusing rollback." >&2
        return 1
    fi
    if [[ "$MODE" == "execute" ]]; then
        bk_out="$(blkid -p -o value -s TYPE "$dev" 2>/dev/null)" || bk_rc=$?
        if (( bk_rc != 0 && bk_rc != 2 )) || [[ -n "$bk_out" && "$bk_out" != "swap" ]]; then
            echo "ERROR: blkid -p on ${dev} returned rc=${bk_rc} TYPE=${bk_out:-none}; refusing wipefs." >&2
            return 1
        fi
    fi
}

ensure_headroom_for() {
    local target_dev="$1"
    local used_kib other_free_kib avail_kib psi_val psi_ok=1 root_avail_kib root_avail_gib created_stage_here=0
    local stage_need_kib orig_sf_kib cur_sf_kib=0 cur_sf_bytes=0 apply_stage_kib=0 apply_stage_bytes=0 extra_sf_kib=0 total_need_kib=0
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    avail_kib="$(mem_available_kib)" || { echo "ERROR: failed reading MemAvailable." >&2; exit 1; }
    if psi_val="$(read_host_psi_avg10)"; then
        awk -v v="$psi_val" -v cap="$MAX_HOST_PSI_AVG10" 'BEGIN { exit((v + 0.0 < cap + 0.0) ? 0 : 1) }' || psi_ok=0
    else
        psi_val="UNAVAILABLE"
        psi_ok=0
    fi

    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] evac check (%s): used=%d MiB, other_free=%d MiB (need >=%d MiB; stages %d GiB %s if short), MemAvailable=%d MiB (min %d GiB), host_psi_avg10=%s (max <%s)\n' \
            "$target_dev" $(( used_kib / 1024 )) $(( other_free_kib / 1024 )) $(( (used_kib + 8 * 1048576) / 1024 )) "$STAGE_SIZE_GIB" "$STAGE_SWAP" $(( avail_kib / 1024 )) "$MIN_MEM_AVAIL_GIB" "$psi_val" "$MAX_HOST_PSI_AVG10"
        return 0
    fi

    if (( avail_kib < MIN_MEM_AVAIL_GIB * 1048576 )); then
        echo "ERROR: MemAvailable (${avail_kib} KiB) < ${MIN_MEM_AVAIL_GIB} GiB before evacuating ${target_dev}." >&2
        exit 1
    fi
    if (( psi_ok == 0 )); then
        echo "ERROR: host memory PSI avg10=${psi_val} failed <${MAX_HOST_PSI_AVG10} gate before evacuating ${target_dev}." >&2
        exit 1
    fi

    if (( other_free_kib < used_kib + 8 * 1048576 )); then
        if (( stage_swap_active == 0 )); then
            if [[ -e "$STAGE_SWAP" || -L "$STAGE_SWAP" ]]; then
                echo "ERROR: unexpected rollback staging swapfile exists: ${STAGE_SWAP}" >&2
                exit 1
            fi
            root_avail_kib="$(df -Pk "$(dirname "$STAGE_SWAP")" | awk 'NR==2 {print $4}')"
            root_avail_gib=$(( root_avail_kib / 1048576 ))
            stage_need_kib=$(( STAGE_SIZE_GIB * 1048576 ))
            orig_sf_kib=$(( ORIG_SWAPFILE_GIB * 1048576 ))
            if [[ -f "$FINAL_SWAPFILE" && ! -L "$FINAL_SWAPFILE" ]]; then
                cur_sf_bytes="$(stat -c %s "$FINAL_SWAPFILE" 2>/dev/null || echo 0)"
                [[ "$cur_sf_bytes" =~ ^[0-9]+$ ]] && cur_sf_kib=$(( cur_sf_bytes / 1024 ))
            fi
            if [[ -f "$APPLY_STAGE_SWAP" && ! -L "$APPLY_STAGE_SWAP" ]]; then
                apply_stage_bytes="$(stat -c %s "$APPLY_STAGE_SWAP" 2>/dev/null || echo 0)"
                [[ "$apply_stage_bytes" =~ ^[0-9]+$ ]] && apply_stage_kib=$(( apply_stage_bytes / 1024 ))
            fi
            extra_sf_kib=$(( orig_sf_kib - cur_sf_kib - apply_stage_kib ))
            if (( extra_sf_kib < 0 )); then
                extra_sf_kib=0
            fi
            total_need_kib=$(( stage_need_kib + extra_sf_kib ))
            if (( root_avail_kib < total_need_kib )); then
                echo "ERROR: insufficient free space on $(dirname "$STAGE_SWAP") (${root_avail_gib} GiB; need >= $(( (total_need_kib + 1048575) / 1048576 )) GiB) for rollback staging swap." >&2
                exit 1
            fi
            ROLLBACK_STAGE_CREATED=1
            run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"
            run_cmd chmod 0600 "$STAGE_SWAP"
            run_cmd mkswap -L swap-rollback-stage "$STAGE_SWAP"
            run_cmd swapon --priority 10 --discard "$STAGE_SWAP"
            stage_swap_active=1
            created_stage_here=1
        fi
        other_free_kib="$(other_swap_free_kib "$target_dev")"
        if (( other_free_kib < used_kib + 8 * 1048576 )); then
            echo "ERROR: other-device free swap (${other_free_kib} KiB) still insufficient to evacuate ${target_dev} (${used_kib} KiB)." >&2
            if (( created_stage_here == 1 )); then
                if swapoff -- "$STAGE_SWAP" && ! is_swap_active "$STAGE_SWAP"; then
                    rm -f "$STAGE_SWAP"
                    ROLLBACK_STAGE_CREATED=0
                    stage_swap_active=0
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
if [[ "$MODE" == "execute" && "$EUID" -ne 0 ]]; then
    echo "ERROR: --execute requires root (use sudo)." >&2
    exit 1
fi
if ! _is_block_dev "$NVME0_DEV"; then
    echo "ERROR: target raw partition not found as block device: ${NVME0_DEV}" >&2
    exit 1
fi
nvme0_real="$(readlink -f "$NVME0_DEV")"
verify_partition_unmounted_no_holders "$nvme0_real" 1
verify_zram0_backing_dev "$nvme0_real"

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
if (( ALLOW_DEFAULT_COMPACTION == 0 )); then
    if [[ "$compaction" != "0" || "$thp_defrag" != *"[never]"* ]]; then
        echo "ERROR: compaction/defrag mismatch (compaction=${compaction}, defrag=${thp_defrag}; pass --allow-default-compaction to override)." >&2
        exit 1
    fi
fi
# Parse pre-apply sysfs/unit state strictly via awk (never source untrusted files).
state_env="${BACKUP_DIR}/state.env"
state_swapfile_unit="$(read_state_env_key "$state_env" SWAPFILE_UNIT "")"
if [[ -n "$state_swapfile_unit" ]]; then
    if [[ ! "$state_swapfile_unit" =~ ^[A-Za-z0-9:_\\.-]+\.swap$ || "$state_swapfile_unit" == *..* ]]; then
        echo "ERROR: invalid SWAPFILE_UNIT=${state_swapfile_unit} in ${state_env}" >&2
        exit 1
    fi
    if [[ "$state_swapfile_unit" != "$SWAPFILE_UNIT" ]]; then
        echo "ERROR: state.env SWAPFILE_UNIT=${state_swapfile_unit} does not match --swapfile ${FINAL_SWAPFILE} (derived ${SWAPFILE_UNIT})." >&2
        exit 1
    fi
fi
pre_zswap_enabled="$(read_state_env_key "$state_env" PRE_ZSWAP_ENABLED N)"
pre_zswap_compressor="$(read_state_env_key "$state_env" PRE_ZSWAP_COMPRESSOR "")"
pre_zswap_zpool="$(read_state_env_key "$state_env" PRE_ZSWAP_ZPOOL "")"
pre_zswap_max_pool_pct="$(read_state_env_key "$state_env" PRE_ZSWAP_MAX_POOL_PCT "")"
pre_zswap_shrinker="$(read_state_env_key "$state_env" PRE_ZSWAP_SHRINKER_ENABLED "")"
pre_mthp_64k="$(read_state_env_key "$state_env" PRE_MTHP_64K_ENABLED never)"
default_sf_existed=0
if [[ -f "${BACKUP_DIR}/${SWAPFILE_UNIT}" && ! -L "${BACKUP_DIR}/${SWAPFILE_UNIT}" ]]; then
    default_sf_existed=1
elif [[ "$MODE" == "dry-run" && ! -d "$BACKUP_DIR" && -e "/etc/systemd/system/${SWAPFILE_UNIT}" ]]; then
    default_sf_existed=1
fi
pre_swapfile_unit="$(read_state_env_key "$state_env" PRE_SWAPFILE_UNIT_EXISTED "$default_sf_existed")"
pre_zram_wb_timer="$(read_state_env_key "$state_env" PRE_ZRAM_WB_TIMER_ACTIVE 0)"
default_99_zram=0
if [[ -f "${BACKUP_DIR}/99-zram.conf" && ! -L "${BACKUP_DIR}/99-zram.conf" ]]; then
    default_99_zram=1
elif [[ "$MODE" == "dry-run" && ! -d "$BACKUP_DIR" && -e /etc/sysctl.d/99-zram.conf ]]; then
    default_99_zram=1
fi
had_99_zram_conf="$(read_state_env_key "$state_env" HAD_99_ZRAM_CONF "$default_99_zram")"
default_zram_gen=0
if [[ -f "${BACKUP_DIR}/zram-generator.conf" && ! -L "${BACKUP_DIR}/zram-generator.conf" ]]; then
    default_zram_gen=1
elif [[ "$MODE" == "dry-run" && ! -d "$BACKUP_DIR" && -e /etc/systemd/zram-generator.conf ]]; then
    default_zram_gen=1
fi
had_zram_gen_conf="$(read_state_env_key "$state_env" HAD_ZRAM_GENERATOR_CONF "$default_zram_gen")"
pre_zram0_existed="$(read_state_env_key "$state_env" PRE_ZRAM0_EXISTED 1)"

case "$pre_zswap_enabled" in Y|N) ;; *) echo "ERROR: invalid PRE_ZSWAP_ENABLED=${pre_zswap_enabled} in ${state_env}" >&2; exit 1 ;; esac
if [[ -n "$pre_zswap_compressor" && ! "$pre_zswap_compressor" =~ ^[A-Za-z0-9_-]{1,32}$ ]]; then
    echo "ERROR: invalid PRE_ZSWAP_COMPRESSOR=${pre_zswap_compressor} in ${state_env}" >&2; exit 1
fi
if [[ -n "$pre_zswap_zpool" && ! "$pre_zswap_zpool" =~ ^[A-Za-z0-9_-]{1,32}$ ]]; then
    echo "ERROR: invalid PRE_ZSWAP_ZPOOL=${pre_zswap_zpool} in ${state_env}" >&2; exit 1
fi
if [[ -n "$pre_zswap_max_pool_pct" ]] && { [[ ! "$pre_zswap_max_pool_pct" =~ ^[0-9]{1,3}$ ]] || (( 10#$pre_zswap_max_pool_pct > 100 )); }; then
    echo "ERROR: invalid PRE_ZSWAP_MAX_POOL_PCT=${pre_zswap_max_pool_pct} in ${state_env}" >&2; exit 1
fi
case "$pre_zswap_shrinker" in ""|Y|N) ;; *) echo "ERROR: invalid PRE_ZSWAP_SHRINKER_ENABLED=${pre_zswap_shrinker} in ${state_env}" >&2; exit 1 ;; esac
case "$pre_mthp_64k" in always|inherit|madvise|never) ;; *) echo "ERROR: invalid PRE_MTHP_64K_ENABLED=${pre_mthp_64k} in ${state_env}" >&2; exit 1 ;; esac
case "$pre_swapfile_unit" in 0|1) ;; *) echo "ERROR: invalid PRE_SWAPFILE_UNIT_EXISTED=${pre_swapfile_unit} in ${state_env}" >&2; exit 1 ;; esac
case "$pre_zram_wb_timer" in 0|1) ;; *) echo "ERROR: invalid PRE_ZRAM_WB_TIMER_ACTIVE=${pre_zram_wb_timer} in ${state_env}" >&2; exit 1 ;; esac
case "$had_99_zram_conf" in 0|1) ;; *) echo "ERROR: invalid HAD_99_ZRAM_CONF=${had_99_zram_conf} in ${state_env}" >&2; exit 1 ;; esac
case "$had_zram_gen_conf" in 0|1) ;; *) echo "ERROR: invalid HAD_ZRAM_GENERATOR_CONF=${had_zram_gen_conf} in ${state_env}" >&2; exit 1 ;; esac
case "$pre_zram0_existed" in 0|1) ;; *) echo "ERROR: invalid PRE_ZRAM0_EXISTED=${pre_zram0_existed} in ${state_env}" >&2; exit 1 ;; esac

if [[ "$MODE" == "execute" ]]; then
    if [[ ! -d "$BACKUP_DIR" ]]; then
        echo "ERROR: backup directory not found: ${BACKUP_DIR}" >&2
        exit 1
    fi
    if [[ "$had_zram_gen_conf" == "1" || -e "${BACKUP_DIR}/zram-generator.conf" || -L "${BACKUP_DIR}/zram-generator.conf" ]]; then
        validate_backup_file "${BACKUP_DIR}/zram-generator.conf"
    fi
    if [[ "$had_99_zram_conf" == "1" || -e "${BACKUP_DIR}/99-zram.conf" || -L "${BACKUP_DIR}/99-zram.conf" ]]; then
        validate_backup_file "${BACKUP_DIR}/99-zram.conf"
    fi
    if [[ "$pre_swapfile_unit" == "1" || -e "${BACKUP_DIR}/${SWAPFILE_UNIT}" || -L "${BACKUP_DIR}/${SWAPFILE_UNIT}" ]]; then
        validate_backup_file "${BACKUP_DIR}/${SWAPFILE_UNIT}"
    fi
fi

cur_zram_bd=""
if [[ -r /sys/block/zram0/backing_dev ]]; then
    cur_zram_bd="$(tr -d '[:space:]' < /sys/block/zram0/backing_dev)"
    if [[ -n "$cur_zram_bd" && "$cur_zram_bd" != "none" ]]; then
        cur_zram_bd="$(readlink -f "$cur_zram_bd")"
    fi
fi
zram_still_attached=0
if [[ "$cur_zram_bd" == "$nvme0_real" ]]; then
    zram_still_attached=1
fi
echo "  Target partition: ${NVME0_DEV} -> ${nvme0_real} (zram0_attached=${zram_still_attached})"
echo "  Pre-apply target state: zswap=${pre_zswap_enabled} (comp=${pre_zswap_compressor:-unchanged} zpool=${pre_zswap_zpool:-unchanged} max_pool=${pre_zswap_max_pool_pct:-unchanged} shrinker=${pre_zswap_shrinker:-unchanged}) mthp_64k=${pre_mthp_64k} swapfile_unit=${SWAPFILE_UNIT}(existed=${pre_swapfile_unit}) zram_wb_timer=${pre_zram_wb_timer} had_99_zram=${had_99_zram_conf} had_zram_gen=${had_zram_gen_conf}"
echo "  Current swap:"
swapon --show --bytes | sed 's/^/    /'
echo "  Current compaction_proactiveness=${compaction} thp/defrag=${thp_defrag}"

# Install abort trap BEFORE mutating system state.
trap cleanup_on_abort EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if (( orphan_rollback_stage == 1 )); then
    run_cmd rm -f "$STAGE_SWAP"
fi

# 1. Restore pre-apply 64 KiB mTHP & zswap state (disabling zswap before changing compressor/zpool), remove migration boot units.
echo ""
echo "--- Step 1: Restore mTHP-64k & zswap State, Remove Migration Units ---"
if [[ "$MODE" == "dry-run" || -w /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled ]]; then
    write_sysfs /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled "$pre_mthp_64k"
else
    echo "  Note: /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled absent or not writable; skipping mTHP-64k restore."
fi
run_cmd rm -f /etc/tmpfiles.d/99-mthp-64k.conf
if [[ -n "$pre_zswap_compressor" || -n "$pre_zswap_zpool" || -n "$pre_zswap_max_pool_pct" || -n "$pre_zswap_shrinker" ]]; then
    if [[ "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/enabled ]]; then
        write_sysfs /sys/module/zswap/parameters/enabled N
        if [[ "$MODE" == "execute" && -r /sys/module/zswap/parameters/enabled && "$(tr -d '[:space:]' < /sys/module/zswap/parameters/enabled)" != "N" ]]; then
            echo "ERROR: failed to disable zswap before restoring parameters." >&2
            exit 1
        fi
    fi
    if [[ -n "$pre_zswap_compressor" && ( "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/compressor ) ]]; then
        write_sysfs /sys/module/zswap/parameters/compressor "$pre_zswap_compressor"
    fi
    if [[ -n "$pre_zswap_zpool" && ( "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/zpool ) ]]; then
        write_sysfs /sys/module/zswap/parameters/zpool "$pre_zswap_zpool"
    fi
    if [[ -n "$pre_zswap_max_pool_pct" && ( "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/max_pool_percent ) ]]; then
        write_sysfs /sys/module/zswap/parameters/max_pool_percent "$pre_zswap_max_pool_pct"
    fi
    if [[ -n "$pre_zswap_shrinker" && ( "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/shrinker_enabled ) ]]; then
        write_sysfs /sys/module/zswap/parameters/shrinker_enabled "$pre_zswap_shrinker"
    fi
fi
if [[ "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/enabled ]]; then
    write_sysfs /sys/module/zswap/parameters/enabled "$pre_zswap_enabled"
fi
if [[ "$MODE" == "dry-run" ]] || unit_exists zswap-configure.service; then
    run_cmd systemctl disable zswap-configure.service
fi
run_cmd rm -f /etc/systemd/system/zswap-configure.service /etc/modules-load.d/zswap-zstd.conf

# 2. State-driven NVMe partition / zram0 restoration FIRST (restores zram0 headroom before draining leftover apply staging swap).
echo ""
echo "--- Step 2: State-Driven NVMe Partition / zram0 Restoration ---"
if (( zram_still_attached == 1 )); then
    echo "  State: zram0 is STILL attached to ${nvme0_real} (partial apply in Stages 1-3); skipping wipefs and zram reset."
    if [[ "$had_zram_gen_conf" == "1" ]]; then
        if [[ "$MODE" == "dry-run" || "$(readlink -f /etc/systemd/zram-generator.conf 2>/dev/null || true)" == "/dev/null" || ! -e /etc/systemd/zram-generator.conf ]]; then
            atomic_install_file "${BACKUP_DIR}/zram-generator.conf" /etc/systemd/zram-generator.conf
        fi
    else
        if [[ "$MODE" == "dry-run" || "$(readlink -f /etc/systemd/zram-generator.conf 2>/dev/null || true)" == "/dev/null" ]]; then
            run_cmd rm -f /etc/systemd/zram-generator.conf
        fi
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
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$nvme0_real"; then
        ensure_headroom_for "$nvme0_real"
    fi
    if [[ "$MODE" == "dry-run" ]] || unit_exists "$NVME0_SWAP_UNIT"; then
        run_cmd systemctl disable --now "$NVME0_SWAP_UNIT"
    fi
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$nvme0_real"; then
        run_cmd swapoff -- "$nvme0_real"
    fi
    run_cmd rm -f "/etc/systemd/system/${NVME0_SWAP_UNIT}"
    if [[ "$MODE" == "execute" ]]; then
        if is_swap_active "$nvme0_real"; then
            echo "ERROR: ${nvme0_real} still active in /proc/swaps; refusing wipefs." >&2
            exit 1
        fi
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
if [[ "$pre_zram_wb_timer" == "1" ]] && unit_exists zram-writeback.timer; then
    run_cmd systemctl start zram-writeback.timer
fi

# 3. Clean up any leftover apply staging swapfile AFTER zram0 headroom is restored.
echo ""
echo "--- Step 3: Clean Up Leftover Apply Staging Swapfile (if present) ---"
if [[ "$MODE" == "dry-run" ]] || [[ -e "$APPLY_STAGE_SWAP" || -L "$APPLY_STAGE_SWAP" ]] || is_swap_active "$APPLY_STAGE_SWAP"; then
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$APPLY_STAGE_SWAP"; then
        ensure_headroom_for "$APPLY_STAGE_SWAP"
        run_cmd swapoff -- "$APPLY_STAGE_SWAP"
        if [[ "$MODE" == "execute" ]] && is_swap_active "$APPLY_STAGE_SWAP"; then
            echo "ERROR: ${APPLY_STAGE_SWAP} still active in /proc/swaps; refusing rm -f." >&2
            exit 1
        fi
    fi
    if [[ "$MODE" == "dry-run" || -e "$APPLY_STAGE_SWAP" || -L "$APPLY_STAGE_SWAP" ]]; then
        run_cmd rm -f "$APPLY_STAGE_SWAP"
    fi
fi

# 4. Restore original swapfile size and restore its systemd .swap unit.
echo ""
echo "--- Step 4: Restore ${ORIG_SWAPFILE_GIB} GiB ${FINAL_SWAPFILE} ---"
cur_sf_bytes=0
if [[ -f "$FINAL_SWAPFILE" && ! -L "$FINAL_SWAPFILE" ]]; then
    cur_sf_bytes="$(stat -c %s "$FINAL_SWAPFILE" 2>/dev/null || echo 0)"
fi
orig_sf_bytes=$(( ORIG_SWAPFILE_GIB * 1073741824 ))
if [[ "$MODE" == "dry-run" ]] || (( cur_sf_bytes != orig_sf_bytes )); then
    ensure_headroom_for "$FINAL_SWAPFILE"
    if unit_exists "$SWAPFILE_UNIT"; then
        run_cmd systemctl stop "$SWAPFILE_UNIT"
    fi
    if [[ "$MODE" == "dry-run" ]] || is_swap_active "$FINAL_SWAPFILE"; then
        run_cmd swapoff -- "$FINAL_SWAPFILE"
    fi
    if [[ "$MODE" == "execute" ]] && is_swap_active "$FINAL_SWAPFILE"; then
        echo "ERROR: ${FINAL_SWAPFILE} still active in /proc/swaps; refusing rm -f." >&2
        exit 1
    fi
    run_cmd rm -f "$FINAL_SWAPFILE"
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
    if [[ "$MODE" == "dry-run" ]] || ! is_swap_active "$FINAL_SWAPFILE"; then
        run_cmd systemctl start "$SWAPFILE_UNIT"
    fi
elif [[ "$pre_swapfile_unit" == "0" ]]; then
    if [[ "$MODE" == "dry-run" || -e "/etc/systemd/system/${SWAPFILE_UNIT}" ]]; then
        if unit_exists "$SWAPFILE_UNIT"; then
            run_cmd systemctl disable "$SWAPFILE_UNIT" || true
        fi
        run_cmd rm -f "/etc/systemd/system/${SWAPFILE_UNIT}"
        run_cmd systemctl daemon-reload
    fi
    if [[ "$MODE" == "dry-run" ]] || ! is_swap_active "$FINAL_SWAPFILE"; then
        if unit_exists "$SWAPFILE_UNIT"; then
            run_cmd systemctl start "$SWAPFILE_UNIT"
        else
            run_cmd swapon --priority 10 --discard "$FINAL_SWAPFILE"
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
    stage_used_kib="$(swap_used_kib "$STAGE_SWAP")"
    stage_other_free_kib="$(other_swap_free_kib "$STAGE_SWAP")"
    stage_avail_kib="$(mem_available_kib)" || { echo "ERROR: failed reading MemAvailable." >&2; exit 1; }
    stage_psi_val="$(read_host_psi_avg10)" || { echo "ERROR: failed reading host PSI before swapoff ${STAGE_SWAP}." >&2; exit 1; }
    if ! awk -v v="$stage_psi_val" -v cap="$MAX_HOST_PSI_AVG10" 'BEGIN { exit((v + 0.0 < cap + 0.0) ? 0 : 1) }'; then
        echo "ERROR: host memory PSI avg10=${stage_psi_val} failed <${MAX_HOST_PSI_AVG10} gate before swapoff ${STAGE_SWAP}." >&2
        exit 1
    fi
    if (( stage_avail_kib < MIN_MEM_AVAIL_GIB * 1048576 )); then
        echo "ERROR: MemAvailable (${stage_avail_kib} KiB) < ${MIN_MEM_AVAIL_GIB} GiB before swapoff ${STAGE_SWAP}." >&2
        exit 1
    fi
    if (( stage_other_free_kib < stage_used_kib + 8 * 1048576 )); then
        echo "ERROR: other-device free swap (${stage_other_free_kib} KiB) < used(${STAGE_SWAP}) (${stage_used_kib} KiB) + 8 GiB; refusing swapoff ${STAGE_SWAP}." >&2
        exit 1
    fi
    run_cmd swapoff -- "$STAGE_SWAP"
    if ! is_swap_active "$STAGE_SWAP"; then
        run_cmd rm -f "$STAGE_SWAP"
        ROLLBACK_STAGE_CREATED=0
        stage_swap_active=0
    else
        echo "WARNING: ${STAGE_SWAP} still active in /proc/swaps; leaving linked." >&2
    fi
fi

# 5. Restore 99-zram.conf sysctls (if originally present) & try-restart earlyoom.
echo ""
echo "--- Step 5: Restore 99-zram.conf & earlyoom ---"
run_cmd rm -f /etc/sysctl.d/99-nvfolio-swap.conf
if [[ "$had_99_zram_conf" == "1" ]]; then
    atomic_install_file "${BACKUP_DIR}/99-zram.conf" /etc/sysctl.d/99-zram.conf
    run_cmd sysctl -p /etc/sysctl.d/99-zram.conf
else
    if [[ "$MODE" == "dry-run" || -e /etc/sysctl.d/99-zram.conf ]]; then
        run_cmd rm -f /etc/sysctl.d/99-zram.conf
    fi
    run_cmd sysctl --system
fi
if [[ "$MODE" == "execute" && "$ALLOW_DEFAULT_COMPACTION" -eq 0 && "$(sysctl -n vm.compaction_proactiveness)" != "0" ]]; then
    echo "ERROR: vm.compaction_proactiveness drifted from 0!" >&2
    exit 1
fi
if unit_exists earlyoom.service; then
    run_cmd systemctl try-restart earlyoom.service
fi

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
