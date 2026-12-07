# Staged Linux Swap, `zswap` & VM Hygiene Migration Runbook

> **Safety Notice:** Both scripts default to `--dry-run` (100% read-only). Pass `--execute` as `root` **only** after verifying the live `--dry-run` output on the target machine and confirming the exact `--partuuid` of your dedicated raw NVMe swap partition.

---

## 1. Architecture Transition

| Layer | Typical `zram0` + Swapfile Baseline | Post-Migration (`zswap` + Striped NVMe Swap) | Benefit |
|---|---|---|---|
| **L1.5 Compressed RAM** | `/dev/zram0` (high priority, LRU inversion when `zram-writeback` is inactive, incompressible `huge_pages` stay pinned in RAM) | **`zswap`** (`zstd`, `max_pool_percent=20`, `shrinker_enabled=Y`) fronting NVMe swap | True LRU shrinker writeback to NVMe + automatic bypass for incompressible pages. |
| **L2 NVMe Swap** | Single swapfile + underutilized raw `zram0` writeback partition | Equal-priority (`Priority=10`, `discard`) **striped NVMe swap**: raw NVMe partition (`--partuuid`) + expanded `--swapfile` | Dual-device equal-priority striping and higher swap headroom. |
| **VM Readahead** | `vm.page-cluster=0` (4 KiB QD=1 reads on NVMe swap-in) | `vm.swappiness=100`, **`vm.page-cluster=3`** (32 KiB clusters), existing `vm.compaction_proactiveness` & `thp/defrag` preserved | Eliminates single-page NVMe swap-in bottleneck without introducing synchronous compaction risk. |
| **64 KiB mTHP Swap** | `[never]` | Opt-in (`--enable-mthp-64k` sets `madvise`, keeping `defrag=never`) | Measurable via `hugepages-64kB/stats/{swpout,zswpout,swpin,split}`. |

---

## 2. Key Linux Kernel & Systemd Gotchas Handled by These Scripts

1. **`CONFIG_CRYPTO_ZSTD=m` (loadable module):** Putting `zswap.enabled=1 zswap.compressor=zstd` on the kernel cmdline fails during early boot when `zstd` is a module not embedded in initramfs. Instead, `apply_swap_migration.sh` persists `/etc/modules-load.d/zswap-zstd.conf` and `/etc/systemd/system/zswap-configure.service` (`After=systemd-modules-load.service`, `Before=swap.target swapfile.swap <partuuid>.swap`), disabling `zswap` (`N`) before changing `compressor=zstd` to avoid kernel `EBUSY`.
2. **Vendor `zram-generator.conf` fallback:** Simply deleting `/etc/systemd/zram-generator.conf` can re-enable a vendor `/usr/lib/systemd/zram-generator.conf` `[zram0]` on reboot. Per `zram-generator.conf(5)`, `apply_swap_migration.sh` backs up the original config and masks it by symlinking `/etc/systemd/zram-generator.conf -> /dev/null`.
3. **5-point fail-closed raw partition verification:** Before calling `mkswap` (or `wipefs -a` in rollback), the scripts verify the device is not in `/proc/swaps`, not mounted (`findmnt` explicit `rc == 1`), has empty `/sys/class/block/<dev>/holders`, has `lsblk` `TYPE="part"` with clean `FSTYPE`/`MOUNTPOINTS`, and passes `blkid -p` in `--execute` mode.
4. **Active `[SWAP]` mountpoint in `lsblk`:** During rollback Step 0 preflight, `rollback_swap_migration.sh` accepts `MOUNTPOINTS="[SWAP]"` **only** when `/proc/swaps` confirms the partition is currently active swap; immediately before `wipefs -a` in Step 3, it enforces `allow_active_swap=0` after `swapoff` and proves absence from `/proc/swaps`.
5. **Raw NVMe partition vs. `ext4` swapfile for 64 KiB mTHP:** A raw partition provides a single contiguous `swap_extent`, while a swapfile on a nearly full filesystem can have fragmented extents (logged via `filefrag`).
6. **`earlyoom` threshold re-anchoring:** `earlyoom` converts `-S <KiB>` into a percentage of `SwapTotal` at process startup. Both scripts run `systemctl try-restart earlyoom.service` (when installed) after the final swap total settles.

---

## 3. Staged Zero-OOM Migration Sequence (`apply_swap_migration.sh`)

| Stage | Action | Safety Gate |
|---|---|---|
| **0. Pre-flight & Backup** | Validate required tools, free space on swapfile filesystem, 5-point raw partition proof, `zram0/backing_dev` match, compaction/defrag checks, `zstd` availability; snapshot configs + `state.env` under immutable `<backup-root>/original` + `latest`; arm `EXIT`/`INT`/`TERM` abort cleanup trap. | Zero mutations until every pre-flight check passes. |
| **1. Temporary Staging Swap** | Create `--stage-size-gib` temporary swapfile (`0600`, `mkswap`, `swapon -p 10 --discard`) **before** touching `zram0`. | Verifies other-device free swap `>= zram0_used + 8 GiB`, `MemAvailable >= 4 GiB`, host PSI `< 20.0`. |
| **2. Configure `zswap` + Sysctls** | Disable `zswap`, `modprobe zstd`, set `compressor=zstd`, `max_pool_percent=20`, `shrinker_enabled=Y`, `enabled=Y`; atomically write `zswap-zstd.conf`, `zswap-configure.service`, and `99-nvfolio-swap.conf`. | Atomic `mktemp + fsync + mv`; verifies `enabled == N` before switching compressor. |
| **3. Evacuate & Reset `zram0`** | Stop optional `zram-writeback.*`, `swapoff /dev/zram0`, confirm absent from `/proc/swaps`, verify `backing_dev`, `zramctl --reset /dev/zram0`, mask `zram-generator.conf -> /dev/null`. | Releases the raw NVMe partition cleanly without OOM. |
| **4. Format & Activate Partition** | Re-run full 5-point raw partition check post-reset, `mkswap -L swap-nvme0`, write & enable `<partuuid>.swap` (`Priority=10`, `Options=discard`, `TimeoutSec=900`). | Never formats a mounted, held, or non-empty partition. |
| **5. Rebuild Swapfile** | Verify headroom, `swapoff` + stop `swapfile.swap`, prove absent from `/proc/swaps` before `rm -f`, `fallocate` to `--swapfile-gib`, `chmod 0600`, `mkswap`, `filefrag`, write & enable `swapfile.swap` (`Priority=10`, `TimeoutSec=900`), verify both devices have `Priority=10`. | Eliminates active-swapfile unlink risk, avoids systemd 90s swapoff timeout while bounding worst-case shutdown wait to 15 min, and guarantees equal-priority striping. |
| **6. Remove Staging Swap** | Verify headroom, `swapoff` staging file, prove absent from `/proc/swaps`, `rm -f`. | Leaves clean dual-NVMe striped swap. |
| **7. Optional mTHP & `earlyoom`** | Optionally enable 64 KiB `madvise` mTHP (`--enable-mthp-64k`), run `systemctl try-restart earlyoom.service`, print post-flight verification summary. | Re-anchors `earlyoom` and confirms VM invariants. |

---

## 4. Operator Usage & Rollback

```bash
# Find the PARTUUID of your dedicated raw NVMe swap partition:
lsblk -o NAME,SIZE,TYPE,FSTYPE,PARTLABEL,PARTUUID,MOUNTPOINTS

# 1. Inspect live pre-flight checks and exact commands (safe, read-only, default):
bash ops/swap-migration/apply_swap_migration.sh --partuuid <YOUR-PARTUUID> --dry-run

# 2. Execute staged migration (ONLY after reviewing dry-run output):
sudo bash ops/swap-migration/apply_swap_migration.sh --partuuid <YOUR-PARTUUID> --execute

# Optional: opt in to 64 KiB mTHP (madvise, defrag=never preserved) during the INITIAL migration:
# sudo bash ops/swap-migration/apply_swap_migration.sh --partuuid <YOUR-PARTUUID> --execute --enable-mthp-64k

# Optional: enable 64 KiB mTHP standalone AFTER migration has already completed
# (do NOT re-run apply_swap_migration.sh because Stage 0 fails closed once the partition is active swap).
# Remove the leading '#' from every line below before running:
#   sudo sh -ec '
#     [ "$(sysctl -n vm.compaction_proactiveness)" = "0" ]
#     grep -q "\[never\]" /sys/kernel/mm/transparent_hugepage/defrag
#     printf "%s" madvise > /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled
#     printf "%s\n" "w /sys/kernel/mm/transparent_hugepage/hugepages-64kB/enabled - - - - madvise" > /etc/tmpfiles.d/99-mthp-64k.conf
#   '

# 3. Preview or execute state-driven lossless rollback back to zram0 + original swapfile:
bash ops/swap-migration/rollback_swap_migration.sh --partuuid <YOUR-PARTUUID> --dry-run
sudo bash ops/swap-migration/rollback_swap_migration.sh --partuuid <YOUR-PARTUUID> --execute
```
