---
name: nvfolio
description: "Build, tune, audit, and verify Linux NVMe memory-tiering workloads with nvfolio: userspace UFFDIO_MOVE/io_uring/L1.5-zpool/VAES folio arena (tier_arena.h), zero-UFFD eBPF predictive swap daemon (nvfoliod), cgroup v2 proactive cold reclaimer (cold_reclaim.py), staged zswap+NVMe swap migration runbooks, and TLA+/fault-injection verification gates. Use when extending RAM onto NVMe, debugging swap-in stalls or userfaultfd/pagemap/MADV_DONTNEED edge cases, configuring nvfoliod, or reclaiming idle cgroup memory safely."
---

# `nvfolio` — Predictive NVMe Memory Tiering Workflow

Use this skill when working with the `nvfolio` memory-tiering library, `nvfoliod` eBPF swap daemon, `cold_reclaim.py`, or staged Linux `zswap` + striped NVMe swap migrations.

## Component Selection Matrix

Choose the lowest-risk layer that fits the workload:

| Workload Need | Component | Key Entry Point | Privileges Needed |
|---|---|---|---|
| Transparent swap-in acceleration for unmodified binaries | `nvfoliod` | `nvfoliod/nvfoliod` + `nvfoliod_bpf.o` | `CAP_BPF`, `CAP_PERFMON`, `CAP_SYS_PTRACE`, `CAP_SYS_NICE` |
| Explicit large-array / scientific / ML tensor arena larger than RAM | Userspace Arena | `tier_arena.h` (`TIER_ENGINE_AUTO` / `MOVE` / `COPY`) | Unprivileged (`userfaultfd` + `/proc/self/pagemap`) |
| GPU VRAM / LLM KV-cache offloading to NVMe | GPU Sidecar | `nvfolio-cuda/nvfolio_cuda.h` (`PINNED_URING` / `USE_CUFILE=1`) | Unprivileged (CUDA GPU; no CPU `userfaultfd` coupling) |
| Reclaim RAM from idle interactive/tmux user cgroups | Cold Reclaimer | `cold_reclaim.py --dry-run` -> `--apply` | Unprivileged (own `user@<uid>.service/app.slice`) |
| Replace `zram0` with `zswap` + equal-priority striped NVMe swap | Swap Migration Ops | `ops/swap-migration/apply_swap_migration.sh` | `--dry-run` unprivileged; `--execute` requires `root` + operator approval |

---

## 1. Userspace Arena (`tier_arena.h`) Integration & Tuning

- **Backing directory rule:** Never place `O_DIRECT` backing files on `tmpfs` (such as `/tmp`), which rejects `O_DIRECT`. Use `$NVFOLIO_CACHE_DIR`, `$XDG_CACHE_HOME/nvfolio`, or a non-tmpfs NVMe mount.
- **Engine, sharding & portable builds (`v0.2`):**
  - Use `TIER_ENGINE_AUTO` (prefers `UFFDIO_MOVE` on Linux 6.8+, falls back to `UFFDIO_COPY`).
  - `num_shards=0` (`AUTO`) defaults to `K=1` single-VMA with a dynamic shared budget; set explicit `num_shards=2..8` only when multi-manager contiguous shard ranges are needed (2-phase credit-based dynamic lending automatically shifts idle shard DRAM to hot shards without breaching total DRAM budget).
  - For known upcoming pages or restart warm-up, use the split `submit`/`finish` batch API (`tier_arena_prefetch_batch` / `tier_arena_wait_batch` / `tier_arena_release_batch`) or `tier_arena_warm_pages` / `tier_arena_save_hotset` / `tier_arena_warm_from_hotset` (atomic CRC32-verified metadata).
  - `vaes_diff` uses runtime CPUID dispatch (AVX-512 VAES / AES-NI / scalar), so portable `MARCH=x86-64-v3` builds achieve full hardware VAES speed.
  - `io_engine` tags `io_uring` `sqe->ioprio` (`BE(0)` demand reads, `BE(4)` prefetches, `IDLE(0)` writebacks) to protect foreground fault latency from background writeback bursts.
  - Enable `l15_budget_pct` (compressed LZ4 pool with incremental eviction and zero-folio fast path) for compressible scientific/ML tensors; incompressible data automatically bypasses L1.5.
- **Mandatory contracts:**
  - `/proc/self/pagemap` (`CONFIG_PROC_PAGE_MONITOR`) must be readable; `tier_arena_create()` fails closed if unavailable. Linux 6.7+ `PAGEMAP_SCAN` ioctl is used automatically as a fast path with `/proc/self/pagemap` fallback. Never replace pagemap presence checks (`bit 63 || bit 62`) with `mincore()`, because `mincore()` confuses swapped-out subpages with `pte_none` holes.
  - Arena memory is marked `MADV_DONTFORK`; child processes after `fork()` must not touch `tier_arena_base()`.
  - Quiesce all worker threads touching the arena before calling `tier_arena_destroy_checked()`, and check its return value when `unlink_on_close == 0`.
  - When modifying `tier_arena.c` eviction or unmap error paths, never disarm write-protection or drop a snapshot/L1.5 entry after a partial `MADV_DONTNEED` failure; preserve `Q_RESCUE` or `FL_GHOST_MAPPED` with WP armed and refresh `ghost_nonres_pages` inside install budget loops.

---

## 2. `nvfoliod` Transparent eBPF Swap Daemon

1. **Build:**
   ```bash
   make -C nvfoliod all test-unit test-asan
   ```
   `vmlinux.h` is auto-generated from `/sys/kernel/btf/vmlinux` via `bpftool`.
2. **Always scope explicitly to target PIDs:**
   ```bash
   sudo ./nvfoliod/nvfoliod --bpf ./nvfoliod/nvfoliod_bpf.o \
     --folio-kb 64 --depth 32 --stats --pid <TARGET_PID>
   ```
   Never remove the `target_pids` allowlist or auto-restart a bare-PID systemd template (`Restart=no` prevents PID-reuse rebinding). On Linux 6.11+, prefetch VMA checks automatically use `PROCMAP_QUERY` O(log N) lookup while cold demotion retains `/proc/<pid>/smaps` `VmFlags` filtering.
3. **Optional PSI-gated cold demotion:** Enable `--demote-cold-mb <N>` only with explicit dual PSI cap (`--psi-cap 1.0`) and swap floor (`--min-swap-free-gib 3.0`).
4. **Verify clean teardown:** After stopping `nvfoliod` or running `sudo make -C nvfoliod test`, confirm zero lingering BPF programs (`sudo bpftool prog show | grep nvfoliod` returns nothing).

---

## 3. Proactive Idle Cgroup Reclaim (`cold_reclaim.py`)

1. **Always preview first:**
   ```bash
   python3 cold_reclaim.py --dry-run --json --protect my_compute_binary
   ```
2. **Protection list:** Pass workload-specific binaries via repeatable `--protect COMM` or `NVFOLIO_PROTECT_COMMS=comm1,comm2`. Non-glob entries are UTF-8 byte-truncated to Linux's 15-byte `TASK_COMM_LEN - 1` limit so names longer than 15 bytes match `/proc/<pid>/comm`; glob patterns (`*`, `?`, `[`) match `comm` directly (truncating any literal prefix longer than 15 bytes).
3. **Apply only with explicit approval and headroom:**
   ```bash
   python3 cold_reclaim.py --apply --min-swap-free-gib 5.0 --max-psi-avg10 1.0
   ```
   Never pass `--allow-no-psi` unless you explicitly accept operating without Linux PSI protection.

---

## 4. Staged `zswap` + Striped NVMe Swap Migration (`ops/swap-migration/`)

1. **Never execute without inspecting `--dry-run` and obtaining explicit operator approval.**
2. Identify the dedicated raw NVMe swap partition `PARTUUID`:
   ```bash
   lsblk -o NAME,SIZE,TYPE,FSTYPE,PARTLABEL,PARTUUID,MOUNTPOINTS
   ```
3. Preview read-only first:
   ```bash
   bash ops/swap-migration/apply_swap_migration.sh --partuuid <UUID> --dry-run
   bash ops/swap-migration/rollback_swap_migration.sh --partuuid <UUID> --dry-run
   ```
4. Both scripts source shared helpers from `ops/swap-migration/lib_swap_migration.sh`. Preserve the 5-point raw-partition proof (`findmnt`, sysfs `holders/`, `lsblk`, `blkid -p`, `/proc/swaps`), the `allow_active_swap=1` (Step 0) vs `0` (Step 2 pre-`wipefs`) separation for `lsblk`'s `[SWAP]` token, canonicalized `--swapfile` matching by path and `(st_dev, st_ino)` with dynamic `systemd-escape --path --suffix=swap` unit naming, and the `zswap` disable-before-compressor-change ordering (restoring saved `zswap` parameters and optional configs from `state.env` on rollback).

---

## 5. Verification Gates (Run After Any Code Change)

All root targets live in the unified `Makefile` (legacy `Makefile.{fi,wave2,pred}` shims still forward to `Makefile`):

```bash
make clean-all all test
make test-predictor test-predictor-san
make test-wave2-phaseA test-wave2-phaseB
make verify-formal test-fi test-asan test-tsan
make -C nvfoliod clean all test-unit test-asan
# Optional GPU/VRAM sidecar (run via GPU scheduler on shared hosts):
make -C nvfolio-cuda clean all && ./nvfolio-cuda/test_nvfolio_cuda
```

If any C arena state transition changes, update the matching model in `formal/` (e.g., `formal/MemTierWave2_Recovery.tla`, `formal/ArenaBatchPrefetch.tla`), add a targeted `--wrap=` case in `test_memtier_fi.c`, and confirm `verify-formal` (`37/37`) + `test-fi` (`21/21`) + ASan/TSan all pass with zero warnings (`-Werror`).
