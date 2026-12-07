#!/usr/bin/env bash
# nvfolio Staged Linux Swap & zswap Migration Script (zram0 -> zswap + Striped NVMe Swap).
# Default mode is --dry-run (100% read-only; zero mutations).
# Pass --execute as root ONLY after reviewing PLAN.md and live pre-flight checks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
NVME0_DEV=""
NVME0_SWAP_UNIT=""
NVME0_DEV_UNIT=""
SWAPFILE_UNIT=""
BACKUP_ROOT="/var/backups/nvfolio-swap"
SYS_BLOCK_ROOT="${SYS_BLOCK_ROOT:-/sys/class/block}"
TS=""
BACKUP_DIR=""

APPLY_SUCCEEDED=0
STAGE_SWAP_CREATED=0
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
        --swapfile-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --swapfile-gib requires an integer." >&2; exit 2; }
            FINAL_SWAPFILE_GIB="$2"; shift ;;
        --stage-size-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --stage-size-gib requires an integer." >&2; exit 2; }
            STAGE_SIZE_GIB="$2"; shift ;;
        --min-part-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --min-part-gib requires an integer." >&2; exit 2; }
            MIN_PART_GIB="$2"; shift ;;
        --min-root-free-gib)
            [[ $# -ge 2 ]] || { echo "ERROR: --min-root-free-gib requires an integer." >&2; exit 2; }
            MIN_ROOT_FREE_GIB="$2"; shift ;;
        --backup-root)
            [[ $# -ge 2 ]] || { echo "ERROR: --backup-root requires a path." >&2; exit 2; }
            BACKUP_ROOT="$2"; shift ;;
        --enable-mthp-64k) ENABLE_MTHP_64K=1 ;;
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
require_uint "--swapfile-gib" "$FINAL_SWAPFILE_GIB"
require_uint "--stage-size-gib" "$STAGE_SIZE_GIB"
require_uint "--min-part-gib" "$MIN_PART_GIB"
require_uint "--min-root-free-gib" "$MIN_ROOT_FREE_GIB"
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
NVME0_DEV_UNIT="dev-disk-by\\x2dpartuuid-${escaped_partuuid}.device"
SWAPFILE_UNIT="$(systemd_escape_swap_unit "$FINAL_SWAPFILE")"
STAGE_SWAP="$(dirname "$FINAL_SWAPFILE")/.$(basename "$FINAL_SWAPFILE").nvfolio-stage"
if [[ "$FINAL_SWAPFILE" == "/swapfile" ]]; then
    STAGE_SWAP="/swapfile.nvfolio-stage"
fi

require_tools() {
    local missing=() t
    for t in findmnt lsblk blkid wipefs swapoff swapon mkswap systemctl fallocate zramctl modprobe modinfo sysctl df date mkdir awk readlink stat mktemp sync tr grep sed chmod rm cp ln mv cat ls basename dirname; do
        command -v "$t" >/dev/null 2>&1 || missing+=("$t")
    done
    if (( ${#missing[@]} > 0 )); then
        echo "ERROR: missing required system tools: ${missing[*]}" >&2
        return 1
    fi
}

_is_block_dev() {
    [[ -b "$1" ]]
}

unit_exists() {
    local u="$1"
    systemctl cat "$u" >/dev/null 2>&1 || systemctl list-unit-files --no-legend "$u" 2>/dev/null | grep -q .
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

swap_free_kib() {
    local target_dev="$1" swaps_file="${2:-/proc/swaps}"
    local dev_canon dev_id="" cand entry_path entry_type entry_size entry_used entry_canon entry_id f=0 _rest
    dev_canon="$(readlink -m -- "$target_dev" 2>/dev/null || printf '%s' "$target_dev")"
    if [[ -e "$target_dev" ]]; then
        cand="$(stat -Lc '%d:%i' -- "$target_dev" 2>/dev/null || true)"
        [[ "$cand" =~ ^[0-9]+:[0-9]+$ ]] && dev_id="$cand"
    fi
    {
        read -r _rest || true
        while read -r entry_path entry_type entry_size entry_used _rest; do
            [[ -n "$entry_path" && -n "$entry_size" && -n "$entry_used" ]] || continue
            if [[ "$entry_path" == "$target_dev" || "$entry_path" == "$dev_canon" ]]; then
                f=$(( entry_size - entry_used ))
                continue
            fi
            entry_canon="$(readlink -m -- "$entry_path" 2>/dev/null || printf '%s' "$entry_path")"
            if [[ "$entry_canon" == "$dev_canon" ]]; then
                f=$(( entry_size - entry_used ))
            elif [[ -n "$dev_id" && -e "$entry_path" ]]; then
                entry_id="$(stat -Lc '%d:%i' -- "$entry_path" 2>/dev/null || true)"
                if [[ "$entry_id" =~ ^[0-9]+:[0-9]+$ && "$entry_id" == "$dev_id" ]]; then
                    f=$(( entry_size - entry_used ))
                fi
            fi
        done
    } < "$swaps_file"
    printf '%s\n' "$f"
}

read_bracketed_token() {
    local p="$1"
    [[ -r "$p" ]] || return 1
    awk '{ for (i = 1; i <= NF; i++) if ($i ~ /^\[.*\]$/) { gsub(/^\[|\]$/, "", $i); print $i; found = 1; exit } } END { if (!found) exit 1 }' "$p"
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
        echo "ERROR: active /dev/zram0 has unreadable backing_dev; refusing to reset." >&2
        return 1
    fi
    bd_raw="$(tr -d '[:space:]' < /sys/block/zram0/backing_dev)"
    if [[ -z "$bd_raw" || "$bd_raw" == "none" ]]; then
        return 0
    fi
    bd_real="$(readlink -f "$bd_raw" 2>/dev/null || true)"
    if [[ "$bd_real" != "$expected_dev" ]]; then
        echo "ERROR: /dev/zram0 backing_dev is '${bd_raw}' (-> '${bd_real}'), expected '${expected_dev}'; refusing to touch zram0." >&2
        return 1
    fi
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

# Verify evacuation headroom before swapoff: other-device free swap >= used + margin,
# MemAvailable >= MIN_MEM_AVAIL_GIB, and host memory PSI some avg10 < MAX_HOST_PSI_AVG10.
check_evac_headroom() {
    local target_dev="$1"
    local margin_gib="${2:-8}"
    local dry_added_gib="${3:-0}"
    local dry_evac_used_kib="${4:-0}"
    local dry_removed_free_kib="${5:-0}"
    local used_kib other_free_kib need_kib avail_kib psi_val psi_ok=1
    used_kib="$(swap_used_kib "$target_dev")"
    other_free_kib="$(other_swap_free_kib "$target_dev")"
    need_kib=$(( used_kib + margin_gib * 1048576 ))
    avail_kib="$(mem_available_kib)" || { echo "ERROR: failed reading MemAvailable from /proc/meminfo." >&2; return 1; }
    if psi_val="$(read_host_psi_avg10)"; then
        awk -v v="$psi_val" -v cap="$MAX_HOST_PSI_AVG10" 'BEGIN { exit((v + 0.0 < cap + 0.0) ? 0 : 1) }' || psi_ok=0
    else
        psi_val="UNAVAILABLE"
        psi_ok=0
    fi

    if [[ "$MODE" == "dry-run" ]]; then
        local raw_proj_kib=$(( other_free_kib + dry_added_gib * 1048576 ))
        local eff_free_kib=$(( raw_proj_kib - dry_evac_used_kib - dry_removed_free_kib ))
        printf '[DRY-RUN] headroom check (%s): used=%d MiB, other_free_now=%d MiB, net_proj_other_free=%d MiB (need >=%d MiB), MemAvailable=%d MiB (min %d GiB), host_psi_avg10=%s (max <%s)\n' \
            "$target_dev" $(( used_kib / 1024 )) $(( other_free_kib / 1024 )) $(( eff_free_kib / 1024 )) $(( need_kib / 1024 )) $(( avail_kib / 1024 )) "$MIN_MEM_AVAIL_GIB" "$psi_val" "$MAX_HOST_PSI_AVG10"
        if (( dry_added_gib == 0 && other_free_kib < need_kib )); then
            echo "  [DRY-RUN WARN] live other-device free swap below ${margin_gib} GiB safety margin."
        elif (( eff_free_kib < need_kib )); then
            echo "  [DRY-RUN WARN] net projected other-device free swap ($(( eff_free_kib / 1024 )) MiB) below ${margin_gib} GiB safety margin (need $(( need_kib / 1024 )) MiB)."
        fi
        if (( avail_kib < MIN_MEM_AVAIL_GIB * 1048576 )); then
            echo "  [DRY-RUN WARN] MemAvailable below ${MIN_MEM_AVAIL_GIB} GiB gate."
        fi
        if (( psi_ok == 0 )); then
            echo "  [DRY-RUN WARN] host PSI avg10=${psi_val} exceeds or failed <${MAX_HOST_PSI_AVG10} gate."
        fi
        return 0
    fi

    if (( other_free_kib < need_kib )); then
        echo "ERROR: other-device free swap (${other_free_kib} KiB) < used(${target_dev}) (${used_kib} KiB) + ${margin_gib} GiB (${need_kib} KiB)." >&2
        return 1
    fi
    if (( avail_kib < MIN_MEM_AVAIL_GIB * 1048576 )); then
        echo "ERROR: MemAvailable (${avail_kib} KiB) < ${MIN_MEM_AVAIL_GIB} GiB safety gate before swapoff ${target_dev}." >&2
        return 1
    fi
    if (( psi_ok == 0 )); then
        echo "ERROR: host memory PSI avg10=${psi_val} failed <${MAX_HOST_PSI_AVG10} gate before swapoff ${target_dev}." >&2
        return 1
    fi
}

# Fail-closed 5-point proof before formatting a raw partition with mkswap.
verify_raw_partition_safe() {
    local dev="$1"
    local allow_swap_sig="${2:-0}"
    local kname holders_dir fm_rc=0 lsblk_line blk_type="" blk_fstype="" blk_mnt="" bk_out="" bk_rc=0
    if ! _is_block_dev "$dev"; then
        echo "ERROR: ${dev} is not a block device." >&2
        return 1
    fi
    if is_swap_active "$dev"; then
        echo "ERROR: ${dev} is currently active in /proc/swaps." >&2
        return 1
    fi
    findmnt -rn -S "$dev" >/dev/null 2>&1 || fm_rc=$?
    if (( fm_rc == 0 )); then
        echo "ERROR: ${dev} is mounted (findmnt rc=0)." >&2
        return 1
    elif (( fm_rc != 1 )); then
        echo "ERROR: findmnt failed (rc=${fm_rc}) checking ${dev}; failing closed." >&2
        return 1
    fi
    kname="$(basename "$dev")"
    holders_dir="${SYS_BLOCK_ROOT}/${kname}/holders"
    if [[ ! -d "$holders_dir" ]]; then
        echo "ERROR: missing sysfs holders dir ${holders_dir}; failing closed." >&2
        return 1
    fi
    if [[ -n "$(ls -A "$holders_dir")" ]]; then
        echo "ERROR: ${dev} has active block holders ($(ls -A "$holders_dir" | tr '\n' ' ')); refusing." >&2
        return 1
    fi
    lsblk_line="$(lsblk -d -P -no TYPE,FSTYPE,MOUNTPOINTS "$dev")"
    if [[ -z "$lsblk_line" ]]; then
        echo "ERROR: lsblk returned empty metadata for ${dev}; failing closed." >&2
        return 1
    fi
    [[ "$lsblk_line" =~ TYPE=\"([^\"]*)\" ]] && blk_type="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ FSTYPE=\"([^\"]*)\" ]] && blk_fstype="${BASH_REMATCH[1]}"
    [[ "$lsblk_line" =~ MOUNTPOINTS=\"([^\"]*)\" ]] && blk_mnt="${BASH_REMATCH[1]}"
    if [[ "$blk_type" != "part" || -n "$blk_mnt" ]]; then
        echo "ERROR: lsblk safety check failed for ${dev} (${lsblk_line})." >&2
        return 1
    fi
    if [[ -n "$blk_fstype" && ! ( "$allow_swap_sig" -eq 1 && "$blk_fstype" == "swap" ) ]]; then
        echo "ERROR: ${dev} has existing FSTYPE=${blk_fstype} (lsblk); refusing to format." >&2
        return 1
    fi
    if [[ "$MODE" == "execute" ]]; then
        bk_out="$(blkid -p -o value -s TYPE "$dev" 2>/dev/null)" || bk_rc=$?
        if (( bk_rc != 0 && bk_rc != 2 )); then
            echo "ERROR: blkid -p failed (rc=${bk_rc}) on ${dev}; failing closed." >&2
            return 1
        fi
    else
        bk_out="$(blkid -o value -s TYPE "$dev" 2>/dev/null)" || bk_rc=$?
        if (( bk_rc != 0 && bk_rc != 2 )); then
            echo "ERROR: blkid failed (rc=${bk_rc}) on ${dev}; failing closed." >&2
            return 1
        fi
    fi
    if [[ -n "$bk_out" && ! ( "$allow_swap_sig" -eq 1 && "$bk_out" == "swap" ) ]]; then
        echo "ERROR: blkid detected existing signature TYPE=${bk_out} on ${dev}; refusing to format." >&2
        return 1
    fi
}

cleanup_on_abort() {
    local rc=$?
    local f
    for f in ${CLEANUP_TEMP_FILES[@]+"${CLEANUP_TEMP_FILES[@]}"}; do
        rm -f "$f" 2>/dev/null || true
    done
    if [[ "$MODE" == "execute" && "$APPLY_SUCCEEDED" -eq 0 ]]; then
        echo "" >&2
        echo "ERROR: apply_swap_migration.sh aborted unexpectedly (rc=${rc}). Running safe cleanup..." >&2
        if (( STAGE_SWAP_CREATED == 1 )) && [[ -e "$STAGE_SWAP" ]]; then
            if is_swap_active "$STAGE_SWAP"; then
                if (( $(swap_used_kib "$STAGE_SWAP") == 0 )) || check_evac_headroom "$STAGE_SWAP" 4; then
                    swapoff -- "$STAGE_SWAP" || true
                else
                    echo "WARNING: insufficient headroom to swapoff populated ${STAGE_SWAP} during abort; leaving active." >&2
                fi
            fi
            if ! is_swap_active "$STAGE_SWAP"; then
                rm -f "$STAGE_SWAP" || true
            else
                echo "WARNING: ${STAGE_SWAP} remains active in /proc/swaps; leaving file linked on disk." >&2
            fi
        fi
        local rec_extra=""
        if [[ "${FINAL_SWAPFILE:-/swapfile}" != "/swapfile" ]]; then
            rec_extra=" --swapfile ${FINAL_SWAPFILE}"
        fi
        echo "Recovery command: sudo bash ${SCRIPT_DIR}/rollback_swap_migration.sh --partuuid ${NVME0_PARTUUID} --execute${rec_extra}" >&2
    fi
    exit "$rc"
}

run_cmd() {
    if [[ "$MODE" == "dry-run" ]]; then
        printf '[DRY-RUN] %s\n' "$*"
    else
        printf '[EXEC] %s\n' "$*"
        "$@"
    fi
}

write_file() {
    local target="$1"
    if [[ "$MODE" == "dry-run" ]]; then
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
        fsync_path "$tmp"
        mv -f "$tmp" "$target"
        fsync_path "$dir"
        unregister_temp_file "$tmp"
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

echo "=== nvfolio Swap & zswap Migration (mode=${MODE}, partuuid=${NVME0_PARTUUID}, mthp_64k=${ENABLE_MTHP_64K}) ==="

# --- Stage 0: Read-only live pre-flight audit ---
echo ""
echo "--- Stage 0: Pre-flight Live Audit ---"
require_tools
TS="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${BACKUP_ROOT}/${TS}"
if [[ "$MODE" == "execute" && "$EUID" -ne 0 ]]; then
    echo "ERROR: --execute requires root (use sudo)." >&2
    exit 1
fi

swapfile_parent="$(dirname "$FINAL_SWAPFILE")"
root_avail_kib="$(df -Pk "$swapfile_parent" | awk 'NR==2 {print $4}')"
root_avail_gib=$(( root_avail_kib / 1048576 ))
echo "  ${swapfile_parent} available: ${root_avail_gib} GiB (required >= ${MIN_ROOT_FREE_GIB} GiB)"
if (( root_avail_gib < MIN_ROOT_FREE_GIB )); then
    echo "ERROR: insufficient free space on ${swapfile_parent} (${root_avail_gib} GiB < ${MIN_ROOT_FREE_GIB} GiB)." >&2
    exit 1
fi

if ! _is_block_dev "$NVME0_DEV"; then
    echo "ERROR: target raw partition not found as block device: ${NVME0_DEV}" >&2
    exit 1
fi
nvme0_real="$(readlink -f "$NVME0_DEV")"
verify_raw_partition_safe "$nvme0_real" 0
nvme0_sectors="$(cat "${SYS_BLOCK_ROOT}/$(basename "$nvme0_real")/size")"
nvme0_gib=$(( nvme0_sectors * 512 / 1073741824 ))
echo "  NVMe swap partition: ${NVME0_DEV} -> ${nvme0_real} (${nvme0_gib} GiB, unmounted, 0 holders, clean signature; --execute runs blkid -p)"
if (( nvme0_gib < MIN_PART_GIB )); then
    echo "ERROR: ${nvme0_real} smaller than expected (${nvme0_gib} GiB < ${MIN_PART_GIB} GiB)." >&2
    exit 1
fi

compaction="$(sysctl -n vm.compaction_proactiveness)"
thp_defrag="$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
echo "  Compaction/defrag state: vm.compaction_proactiveness=${compaction}, thp/defrag=${thp_defrag}"
if (( ALLOW_DEFAULT_COMPACTION == 0 )); then
    if [[ "$compaction" != "0" ]]; then
        echo "ERROR: vm.compaction_proactiveness=${compaction} (expected 0; pass --allow-default-compaction to override)." >&2
        exit 1
    fi
    if [[ "$thp_defrag" != *"[never]"* ]]; then
        echo "ERROR: transparent_hugepage/defrag is not [never]: ${thp_defrag} (pass --allow-default-compaction to override)." >&2
        exit 1
    fi
fi

if ! modinfo zstd >/dev/null 2>&1 && ! grep -q '^name[[:space:]]*:[[:space:]]*zstd$' /proc/crypto; then
    echo "ERROR: kernel crypto zstd module unavailable (CONFIG_CRYPTO_ZSTD)." >&2
    exit 1
fi
echo "  Crypto zstd: available"
echo "  Active swap snapshot:"
swapon --show --bytes | sed 's/^/    /'
verify_zram0_backing_dev "$nvme0_real"
if [[ -d /sys/block/zram0 ]]; then
    zram_bd="unavailable"
    [[ -r /sys/block/zram0/backing_dev ]] && zram_bd="$(tr -d '[:space:]' < /sys/block/zram0/backing_dev)"
    zram_ds="unavailable"
    [[ -r /sys/block/zram0/disksize ]] && zram_ds="$(tr -d '[:space:]' < /sys/block/zram0/disksize)"
    echo "  zram0 backing_dev=${zram_bd} disksize=${zram_ds}"
fi
pre_zram0_existed=0
if [[ -d /sys/block/zram0 ]] || is_swap_active /dev/zram0; then
    pre_zram0_existed=1
fi
pre_zswap_enabled="$(tr -d '[:space:]' < /sys/module/zswap/parameters/enabled)"
pre_zswap_compressor="$(tr -d '[:space:]' < /sys/module/zswap/parameters/compressor 2>/dev/null || true)"
pre_zswap_zpool="$(tr -d '[:space:]' < /sys/module/zswap/parameters/zpool 2>/dev/null || true)"
pre_zswap_max_pool_pct="$(tr -d '[:space:]' < /sys/module/zswap/parameters/max_pool_percent 2>/dev/null || true)"
pre_zswap_shrinker="$(tr -d '[:space:]' < /sys/module/zswap/parameters/shrinker_enabled 2>/dev/null || true)"
pre_mthp_64k="$(read_bracketed_token /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled 2>/dev/null || echo "never")"
pre_swapfile_unit=0
if [[ -e "/etc/systemd/system/${SWAPFILE_UNIT}" && "$(readlink -f "/etc/systemd/system/${SWAPFILE_UNIT}" 2>/dev/null || true)" != "/dev/null" ]]; then
    pre_swapfile_unit=1
fi
pre_99_zram_conf=0
if [[ -e /etc/sysctl.d/99-zram.conf && "$(readlink -f /etc/sysctl.d/99-zram.conf 2>/dev/null || true)" != "/dev/null" ]]; then
    pre_99_zram_conf=1
fi
pre_zram_gen_conf=0
if [[ -e /etc/systemd/zram-generator.conf && "$(readlink -f /etc/systemd/zram-generator.conf 2>/dev/null || true)" != "/dev/null" ]]; then
    pre_zram_gen_conf=1
fi
pre_zram_wb_timer=0
if systemctl is-active --quiet zram-writeback.timer 2>/dev/null; then
    pre_zram_wb_timer=1
fi
echo "  zswap params: enabled=${pre_zswap_enabled} compressor=${pre_zswap_compressor:-N/A} zpool=${pre_zswap_zpool:-N/A} max_pool_percent=${pre_zswap_max_pool_pct:-N/A} shrinker=${pre_zswap_shrinker:-N/A} | mthp_64k=${pre_mthp_64k}"
earlyoom_args=""
if [[ -r /etc/default/earlyoom ]]; then
    earlyoom_args="$(grep -E '^EARLYOOM_ARGS=' /etc/default/earlyoom || true)"
fi
echo "  earlyoom config: ${earlyoom_args:-not configured}"
if [[ -e "$STAGE_SWAP" || -L "$STAGE_SWAP" ]]; then
    echo "ERROR: staging swapfile already exists: ${STAGE_SWAP} (clean up or finish prior run)." >&2
    exit 1
fi
zram0_init_used_kib="$(swap_used_kib /dev/zram0)"
zram0_init_free_kib="$(swap_free_kib /dev/zram0)"
swapfile_init_used_kib="$(swap_used_kib "$FINAL_SWAPFILE")"
swapfile_init_free_kib="$(swap_free_kib "$FINAL_SWAPFILE")"

# Back up original configuration files (dereferencing symlinks via cp -L) + pre-apply sysfs/unit state; preserve immutable `original` symlink.
run_cmd mkdir -p "$BACKUP_DIR"
for cfg in \
    /etc/systemd/zram-generator.conf \
    "/etc/systemd/system/${SWAPFILE_UNIT}" \
    /etc/sysctl.d/99-zram.conf \
    /etc/tmpfiles.d/thp-defrag-never.conf \
    /etc/default/earlyoom; do
    if [[ -e "$cfg" && "$(readlink -f "$cfg" 2>/dev/null || true)" != "/dev/null" ]]; then
        run_cmd cp -L --preserve=mode,timestamps "$cfg" "$BACKUP_DIR/"
    fi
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
EOF
if [[ ! -L "${BACKUP_ROOT}/original" && ! -e "${BACKUP_ROOT}/original" ]]; then
    run_cmd ln -s "$(basename "$BACKUP_DIR")" "${BACKUP_ROOT}/original"
fi
run_cmd ln -sfn "$(basename "$BACKUP_DIR")" "${BACKUP_ROOT}/latest"

# Install abort trap BEFORE mutating swap/system state.
trap cleanup_on_abort EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# --- Stage 1: Add temporary staging swapfile BEFORE touching zram0 ---
echo ""
echo "--- Stage 1: Stage Temporary ${STAGE_SIZE_GIB} GiB NVMe Swap (${STAGE_SWAP}) ---"
if [[ "$MODE" == "execute" ]]; then STAGE_SWAP_CREATED=1; fi
run_cmd fallocate -l "${STAGE_SIZE_GIB}G" "$STAGE_SWAP"
run_cmd chmod 0600 "$STAGE_SWAP"
run_cmd mkswap -L swap-stage "$STAGE_SWAP"
run_cmd swapon --priority 10 --discard "$STAGE_SWAP"
check_evac_headroom /dev/zram0 8 "$STAGE_SIZE_GIB" 0 0

# --- Stage 2: Load zstd, disable->configure->enable zswap (prevents EBUSY), apply VM sysctls ---
echo ""
echo "--- Stage 2: Load Crypto zstd, Configure/Persist zswap, and Apply VM Sysctls ---"
write_sysfs /sys/module/zswap/parameters/enabled N
if [[ "$MODE" == "execute" && "$(cat /sys/module/zswap/parameters/enabled)" != "N" ]]; then
    echo "ERROR: failed to disable zswap before changing compressor." >&2
    exit 1
fi
run_cmd modprobe zstd
write_sysfs /sys/module/zswap/parameters/compressor zstd
write_sysfs /sys/module/zswap/parameters/max_pool_percent 20
if [[ "$MODE" == "dry-run" || -w /sys/module/zswap/parameters/shrinker_enabled ]]; then
    write_sysfs /sys/module/zswap/parameters/shrinker_enabled Y
fi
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
if [[ -e /etc/sysctl.d/99-zram.conf ]]; then
    run_cmd rm -f /etc/sysctl.d/99-zram.conf
fi
run_cmd sysctl -p /etc/sysctl.d/99-nvfolio-swap.conf
if [[ "$MODE" == "execute" && "$ALLOW_DEFAULT_COMPACTION" -eq 0 && "$(sysctl -n vm.compaction_proactiveness)" != "0" ]]; then
    echo "ERROR: vm.compaction_proactiveness drifted from 0!" >&2
    exit 1
fi

# --- Stage 3: Evacuate and reset /dev/zram0 to release the raw NVMe partition ---
echo ""
echo "--- Stage 3: Evacuate & Reset /dev/zram0 (Release ${nvme0_real}) ---"
for opt_u in zram-writeback.timer zram-writeback.service; do
    if unit_exists "$opt_u"; then
        run_cmd systemctl stop "$opt_u"
    fi
done
if is_swap_active /dev/zram0; then
    run_cmd swapoff -- /dev/zram0
fi
if [[ "$MODE" == "execute" ]] && is_swap_active /dev/zram0; then
    echo "ERROR: /dev/zram0 is still active in /proc/swaps after swapoff." >&2
    exit 1
fi
for opt_u in dev-zram0.swap systemd-zram-setup@zram0.service; do
    if unit_exists "$opt_u"; then
        run_cmd systemctl stop "$opt_u"
    fi
done
verify_zram0_backing_dev "$nvme0_real"
if [[ -d /sys/block/zram0 ]]; then
    if [[ "$MODE" == "dry-run" || "$(cat /sys/block/zram0/disksize 2>/dev/null || echo 0)" != "0" ]]; then
        run_cmd zramctl --reset /dev/zram0
    fi
    if [[ "$MODE" == "execute" ]]; then
        z_ds="$(tr -d '[:space:]' < /sys/block/zram0/disksize 2>/dev/null || echo "unreadable")"
        z_bd="none"
        if [[ -e /sys/block/zram0/backing_dev ]]; then
            z_bd="$(tr -d '[:space:]' < /sys/block/zram0/backing_dev 2>/dev/null || echo "unreadable")"
        fi
        if [[ "$z_bd" != "none" || "$z_ds" != "0" ]]; then
            echo "ERROR: zram0 did not release backing_dev/disksize cleanly (backing_dev=${z_bd}, disksize=${z_ds})!" >&2
            exit 1
        fi
    fi
fi
# Mask vendor /usr/lib/systemd/zram-generator.conf per zram-generator.conf(5).
run_cmd ln -sfn /dev/null /etc/systemd/zram-generator.conf

# --- Stage 4: Re-verify and format raw NVMe partition (Priority=10, discard) ---
echo ""
echo "--- Stage 4: Verify, Format & Activate ${nvme0_real} (${nvme0_gib} GiB, Priority=10) ---"
if [[ "$MODE" == "execute" ]]; then
    verify_raw_partition_safe "$nvme0_real" 0
else
    echo "[DRY-RUN] re-verify verify_raw_partition_safe(${nvme0_real}, allow_swap=0) after zram0 reset"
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

[Install]
WantedBy=swap.target
EOF
run_cmd systemctl daemon-reload
run_cmd systemctl enable zswap-configure.service
run_cmd systemctl enable --now "$NVME0_SWAP_UNIT"

# --- Stage 5: Expand swapfile (Priority=10, discard) ---
echo ""
echo "--- Stage 5: Rebuild ${FINAL_SWAPFILE} at ${FINAL_SWAPFILE_GIB} GiB (Priority=10) ---"
check_evac_headroom "$FINAL_SWAPFILE" 8 $(( STAGE_SIZE_GIB + nvme0_gib )) "$zram0_init_used_kib" "$zram0_init_free_kib"
if unit_exists "$SWAPFILE_UNIT"; then
    run_cmd systemctl stop "$SWAPFILE_UNIT"
fi
if [[ "$MODE" == "dry-run" ]] || is_swap_active "$FINAL_SWAPFILE"; then
    run_cmd swapoff -- "$FINAL_SWAPFILE"
fi
if [[ "$MODE" == "execute" ]] && is_swap_active "$FINAL_SWAPFILE"; then
    echo "ERROR: ${FINAL_SWAPFILE} is STILL active in /proc/swaps; refusing to unlink!" >&2
    exit 1
fi
run_cmd rm -f "$FINAL_SWAPFILE"
run_cmd fallocate -l "${FINAL_SWAPFILE_GIB}G" "$FINAL_SWAPFILE"
run_cmd chmod 0600 "$FINAL_SWAPFILE"
run_cmd mkswap -L swap-nvme1 "$FINAL_SWAPFILE"
if command -v filefrag >/dev/null 2>&1; then
    run_cmd filefrag "$FINAL_SWAPFILE"
fi
write_file "/etc/systemd/system/${SWAPFILE_UNIT}" <<EOF
[Unit]
Description=Striped NVMe swapfile (${FINAL_SWAPFILE})
After=zswap-configure.service

[Swap]
What=${FINAL_SWAPFILE}
Priority=10
Options=discard

[Install]
WantedBy=swap.target
EOF
run_cmd systemctl daemon-reload
run_cmd systemctl enable --now "$SWAPFILE_UNIT"
if [[ "$MODE" == "execute" ]]; then
    swapon_prios="$(swapon --show=NAME,PRIO --noheadings)"
    for dev_p in "$FINAL_SWAPFILE" "$nvme0_real"; do
        prio=""
        dev_p_canon="$(readlink -m -- "$dev_p" 2>/dev/null || printf '%s' "$dev_p")"
        dev_p_id=""
        if [[ -e "$dev_p" ]]; then
            cand_id="$(stat -Lc '%d:%i' -- "$dev_p" 2>/dev/null || true)"
            [[ "$cand_id" =~ ^[0-9]+:[0-9]+$ ]] && dev_p_id="$cand_id"
        fi
        while read -r sw_name sw_prio _rest; do
            [[ -n "$sw_name" ]] || continue
            sw_canon="$(readlink -m -- "$sw_name" 2>/dev/null || printf '%s' "$sw_name")"
            if [[ "$sw_name" == "$dev_p" || "$sw_canon" == "$dev_p_canon" ]]; then
                prio="$sw_prio"
                break
            elif [[ -n "$dev_p_id" && -e "$sw_name" ]]; then
                sw_id="$(stat -Lc '%d:%i' -- "$sw_name" 2>/dev/null || true)"
                if [[ "$sw_id" =~ ^[0-9]+:[0-9]+$ && "$sw_id" == "$dev_p_id" ]]; then
                    prio="$sw_prio"
                    break
                fi
            fi
        done <<< "$swapon_prios"
        if [[ "$prio" != "10" ]]; then
            echo "ERROR: expected Priority=10 on ${dev_p}, got ${prio:-inactive}!" >&2
            exit 1
        fi
    done
fi

# --- Stage 6: Remove temporary staging swapfile ---
echo ""
echo "--- Stage 6: Remove Temporary Staging Swap (${STAGE_SWAP}) ---"
check_evac_headroom "$STAGE_SWAP" 8 $(( nvme0_gib + FINAL_SWAPFILE_GIB )) $(( zram0_init_used_kib + swapfile_init_used_kib )) $(( zram0_init_free_kib + swapfile_init_free_kib ))
run_cmd swapoff -- "$STAGE_SWAP"
if [[ "$MODE" == "execute" ]] && is_swap_active "$STAGE_SWAP"; then
    echo "ERROR: ${STAGE_SWAP} still active in /proc/swaps; refusing rm -f." >&2
    exit 1
fi
run_cmd rm -f "$STAGE_SWAP"
STAGE_SWAP_CREATED=0

# --- Stage 7: Optional 64 KiB mTHP, try-restart earlyoom, post-flight checks ---
echo ""
echo "--- Stage 7: Optional 64 KiB mTHP, earlyoom & Post-flight ---"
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

echo ""
echo "--- Post-flight Summary ---"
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
