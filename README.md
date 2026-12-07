# `nvfolio` — Predictive NVMe Memory Tiering for Linux

`nvfolio` is a four-layer Linux memory-tiering stack designed to extend DRAM (and optionally GPU VRAM) onto fast NVMe storage with low fault latency, strict data-integrity guarantees, and formal + fault-injection verification:

1. **Userspace Predictive Folio Arena (`tier_arena.{h,c}`, `io_engine.{h,c}`, `predictor.{h,c}`, `l15_zpool.{h,c}`, `vaes_diff.{h,c}`):**
   - 64 KiB folio virtual-memory arena backed by `io_uring` `O_DIRECT` (single or 2-file 128 KiB striped) and `userfaultfd` (`UFFDIO_MOVE` bidirectional zero-copy folio transfer with automatic `UFFDIO_COPY` fallback).
   - **Single-VMA / contiguous sharding, dynamic lending & `ioprio` QoS**: `num_shards=0` (`AUTO`) defaults to a `K=1` single-VMA dynamic shared budget for low-overhead single-manager locality, while explicit `K=2..8` shards partition the arena into contiguous per-shard ranges with 2-phase credit-based dynamic DRAM budget lending (`sum(resident) <= total_dram_pages` invariant preserved at every cycle). `io_engine` tags `io_uring` SQEs with unprivileged `sqe->ioprio` (`BE(0)` demand reads, `BE(4)` prefetches, `IDLE(0)` writebacks) and caps background writeback pressure during active foreground fetches.
   - **Explicit app lookahead & cold-start warm-up**: non-blocking split `submit`/`finish` batch prefetch (`tier_arena_prefetch_batch`, `tier_arena_poll_batch`, `tier_arena_wait_batch`, `tier_arena_release_batch`) plus bounded hot-set warm-up and atomic CRC32-verified persistence (`tier_arena_warm_pages`, `tier_arena_save_hotset`, `tier_arena_warm_from_hotset`).
   - **L1.5 compressed RAM pool (`l15_zpool`)**: LZ4-compressed in-memory tier with incremental paced eviction, zero-folio fast path (`csz=0`, zero payload bytes), incompressible-page bypass, and non-destructive writeback drain.
   - **Portable runtime VAES-128 dirty-subpage diffing (`vaes_diff`)**: keyed 2-round Davies-Meyer 4 KiB digest with runtime CPUID dispatch across AVX-512 VAES, AES-NI, and bit-exact scalar AES fallback so portable `MARCH=x86-64-v3` builds run at full hardware speed without `-march=native`.
   - **Per-TID adaptive predictor (`predictor`)**: hybrid stride, DCPT, Markov graph, sentinel feedback, and bandit depth controller that throttles back automatically on random workloads.
   - **Hardened failure & swap semantics**: `MADV_DONTFORK`, Linux 6.7+ `PAGEMAP_SCAN` ioctl fast path with fail-closed `/proc/self/pagemap` hole-vs-swap fallback, `Q_RESCUE` + `FL_GHOST_MAPPED` lossless partial-unmap recovery, and `tier_arena_destroy_checked()`.

2. **Zero-UFFD Transparent eBPF Swap Daemon (`nvfoliod/`):**
   - Attaches CO-RE `fentry/do_swap_page` via eBPF ringbuf strictly filtered to operator-authorized `--pid` targets (no global hook impact on unrelated processes).
   - Uses Linux 6.11+ `PROCMAP_QUERY` O(log N) VMA lookup on the prefetch fast path (with `/proc/<pid>/smaps` `VmFlags` gating retained for M15 cold demotion), feeding `predictor` per thread for VMA-clamped batched `process_madvise(MADV_WILLNEED)` prefetching and optional dual-PSI-gated (`host` + `cgroup`) cold demotion (`MADV_COLD` / `MADV_PAGEOUT`).
   - Ships with a least-privilege systemd template example ([nvfoliod.service.example](nvfoliod/nvfoliod.service.example)).

3. **Cgroup v2 Cold Reclaimer & Host Swap Migration Ops (`cold_reclaim.py`, `ops/swap-migration/`):**
   - [`cold_reclaim.py`](cold_reclaim.py): unprivileged cgroup v2 proactive cold-process offloader (`--dry-run` default, exclusive `flock`, `<= 64 MiB` chunks, persistent `dir_fd` pre-filtering before CPU-sample sleep, live per-chunk CPU/PSI/SwapFree re-checks, symlink-safe `O_NOFOLLOW` traversal, customizable `--protect` / `NVFOLIO_PROTECT_COMMS`).
   - [`ops/swap-migration/`](ops/swap-migration/PLAN.md): parameterized, state-driven `--dry-run`-first migration (`apply_swap_migration.sh`) and lossless rollback (`rollback_swap_migration.sh`) wrappers backed by shared fail-closed helper library [`ops/swap-migration/lib_swap_migration.sh`](ops/swap-migration/lib_swap_migration.sh) transitioning from `zram0` to `zswap` (`zstd` + shrinker) fronting equal-priority striped NVMe swap.

4. **Optional GPU / VRAM NVMe Tiering Sidecar ([`nvfolio-cuda/`](nvfolio-cuda/README.md)):**
   - Self-contained CUDA sidecar (zero CUDA dependency in CPU `nvfolio`) pairing `io_engine` (`io_uring` `O_DIRECT` + `ioprio`) with double-buffered 4 KiB-aligned pinned host staging (`cudaHostAlloc`), dedicated non-blocking H2D/D2H `cudaStream_t`s, split `submit`/`finish` + `cudaStreamWaitEvent` GPU kernel synchronization, an optional managed VRAM LRU folio pool, and static compile-time GPUDirect Storage (`USE_CUFILE=1`) support with automatic fallback.

---

## Requirements

- **Linux kernel** with `userfaultfd` (`UFFDIO_MOVE` recommended; Linux 6.8+ or `COPY` fallback), `io_uring`, and `/proc/self/pagemap` (`CONFIG_PROC_PAGE_MONITOR=y`; Linux 6.7+ `PAGEMAP_SCAN` and Linux 6.11+ `PROCMAP_QUERY` used automatically when available).
- **Build toolchain**: `gcc`, `make`, `liblz4` (`liblz4-dev` or runtime `liblz4.so.1`).
- **For `nvfoliod`**: `clang` (with BPF target), `bpftool`, `libbpf`, kernel BTF (`/sys/kernel/btf/vmlinux`), and `CAP_BPF` + `CAP_PERFMON` + `CAP_SYS_PTRACE` + `CAP_SYS_NICE` at runtime.
- **For formal proofs (`formal/`)**: `java` and `tla2tools.jar` (`TLC_JAR=/path/to/tla2tools.jar`).
- **For optional `nvfolio-cuda/`**: CUDA Toolkit (`nvcc`, `libcudart`; optional `USE_CUFILE=1` for `libcufile`) and a CUDA-capable GPU.

> **Note on `O_DIRECT` backing directories:** Do **not** point tests or benchmarks at `/tmp` when `/tmp` is `tmpfs` (tmpfs rejects `O_DIRECT`). By default binaries use `$NVFOLIO_CACHE_DIR`, `$XDG_CACHE_HOME/nvfolio`, `$HOME/.cache/nvfolio`, or `/var/tmp/nvfolio-<uid>`.

---

## Quick Start

All root build, test, sanitizer, fault-injection, and formal-verification targets now live in the single unified [`Makefile`](Makefile) (legacy `Makefile.fi`, `Makefile.wave2`, and `Makefile.pred` remain as 2-line compatibility shims).

```bash
# Build core arena, tests, and benchmarks (MARCH=x86-64-v3 gets full runtime VAES speed)
make all

# Run Python cold_reclaim + ops tests and core C arena tests
make test

# Run predictor, VAES diff, L1.5 zpool, and Wave 2 arena + sanitizer suites
make test-predictor test-predictor-san
make test-wave2-phaseA test-wave2-phaseB

# Run deterministic fault-injection (--wrap=) and ASan/UBSan/LSan + TSan gates
make test-fi test-asan test-tsan

# Run all 37 TLA+ / TLC safety, liveness, and anti-vacuity counterexample proofs
make verify-formal

# Build and test nvfoliod (unit + ASan unprivileged; live eBPF E2E requires sudo/CAP_BPF)
make -C nvfoliod all test-unit test-asan
sudo make -C nvfoliod test

# Optional: build and test the GPU/VRAM tiering sidecar (add USE_CUFILE=1 for GPUDirect Storage)
make -C nvfolio-cuda all && ./nvfolio-cuda/test_nvfolio_cuda
```

### Safe Operational Usage

```bash
# Preview idle cgroup reclaim plan (read-only by default)
python3 cold_reclaim.py --dry-run --protect my_solver

# Preview staged zram0 -> zswap + striped NVMe swap migration (read-only by default)
bash ops/swap-migration/apply_swap_migration.sh --partuuid <YOUR-SWAP-PARTUUID> --dry-run

# Run nvfoliod against an explicit target PID (requires CAP_BPF/PERFMON/SYS_PTRACE/SYS_NICE)
sudo ./nvfoliod/nvfoliod --bpf ./nvfoliod/nvfoliod_bpf.o --folio-kb 64 --depth 32 --stats --pid <PID>
```

---

## Verification Matrix

| Suite | Command | What It Proves |
|---|---|---|
| **TLA+ / TLC Formal Gate** | `make verify-formal` | 37/37 models (13 positive safety & liveness proofs + 24 negative anti-vacuity counterexample regressions): COPY, bidirectional `UFFDIO_MOVE`, ghost-WP & L1.5 spill persistence, COPY async writeback, double-fault rescue, split batch-prefetch + 2-phase shard budget lending, `nvfoliod` lifecycle, and swap migration crash recovery. |
| **Fault Injection (`--wrap=`)** | `make test-fi` | 21/21 deterministic fault-injection scenarios (`ioctl`, `madvise`, `poll`, `pread`/`pwrite`, `syscall`, `io_engine_*` wrappers) with `-DMEMTIER_DEBUG_INVARIANTS`, including `MADV_PAGEOUT` swap-vs-hole (`FI-19`), partial-unmap ghost/rescue recovery (`FI-20`), and ghost-WP / COPY-hole / K-shard init hardening (`FI-21`). |
| **Sanitizers** | `make test-asan test-tsan` | AddressSanitizer + UBSan + LeakSanitizer and ThreadSanitizer (`-fno-sanitize-recover=all`) across core and Wave 2 arena suites. |
| **Subsystems** | `make test-predictor test-predictor-san test-wave2-phaseA test-wave2-phaseB` | Predictor (including depth-64 dual-branch ASan), 3-way bit-exact VAES AVX-512 / AES-NI / scalar + 2-block forgery immunity, L1.5 zpool paced eviction & zero-folio fast path. |
| **eBPF Swap Daemon** | `make -C nvfoliod test-unit test-asan test` | `PROCMAP_QUERY` + `/proc/<pid>/smaps` VMA allowlist parsing, PSI dual-gate, swap-floor budget clamping, PF TTL tracker, ASan, and live isolated `fentry/do_swap_page` E2E + zero lingering BPF programs. |
| **Cold Reclaim & Ops** | `python3 -m unittest test_cold_reclaim` | Planner property oracle (300 seeds), stateful cgroupfs fuzzer (40 episodes), multiprocessing `flock` race, persistent `dir_fd` fast path, and host-independent swap migration/rollback + `lib_swap_migration.sh` guard verification (also tested under `python3 -O`). |
| **GPU / VRAM Tier Sidecar** | `make -C nvfolio-cuda all` + `test_nvfolio_cuda` | Async NVMe↔VRAM direct `submit`/`finish` + `cudaStreamWaitEvent` ordering, 4x oversubscribed managed VRAM LRU pool, persistence reopen, static `USE_CUFILE=1` fallback/compat, and NVIDIA Compute Sanitizer (`memcheck --leak-check full`, `initcheck`, `synccheck`). |

---

## Companion AI Agent Skill

This repository bundles an agent skill at [`skills/nvfolio/SKILL.md`](skills/nvfolio/SKILL.md). To install it for Claude Code / Antigravity / Codex skill loaders:

```bash
mkdir -p ~/.claude/skills/nvfolio
cp skills/nvfolio/SKILL.md ~/.claude/skills/nvfolio/SKILL.md
```

---

## License

Userspace library, tests, benchmarks, Python reclaimer, scripts, TLA+ models, and documentation are licensed under the [MIT License](LICENSE). The kernel eBPF program [`nvfoliod/nvfoliod_bpf.c`](nvfoliod/nvfoliod_bpf.c) is dual-licensed `GPL-2.0 OR BSD-2-Clause`.
