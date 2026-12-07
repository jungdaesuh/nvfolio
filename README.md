# `nvfolio` — Predictive NVMe Memory Tiering for Linux

`nvfolio` is a three-layer Linux memory-tiering stack designed to extend DRAM onto fast NVMe storage with low fault latency, strict data-integrity guarantees, and formal + fault-injection verification:

1. **Userspace Predictive Folio Arena (`tier_arena.{h,c}`, `io_engine.{h,c}`, `predictor.{h,c}`, `l15_zpool.{h,c}`, `vaes_diff.{h,c}`):**
   - 64 KiB folio virtual-memory arena backed by `io_uring` `O_DIRECT` (single or 2-file 128 KiB striped) and `userfaultfd` (`UFFDIO_MOVE` bidirectional zero-copy folio transfer with automatic `UFFDIO_COPY` fallback).
   - **L1.5 compressed RAM pool (`l15_zpool`)**: LZ4-compressed in-memory tier with incompressible-page bypass and non-destructive writeback drain.
   - **VAES-128 dirty-subpage diffing (`vaes_diff`)**: keyed 2-round Davies-Meyer 4 KiB digest (AVX-512 VAES with bit-exact scalar AES fallback) to skip clean evictions and perform sparse subpage writebacks.
   - **Per-TID adaptive predictor (`predictor`)**: hybrid stride, DCPT, Markov graph, sentinel feedback, and bandit depth controller that throttles back automatically on random workloads.
   - **Hardened failure & swap semantics**: `MADV_DONTFORK`, fail-closed `/proc/self/pagemap` hole-vs-swap detection, `Q_RESCUE` + `FL_GHOST_MAPPED` lossless partial-unmap recovery, and `tier_arena_destroy_checked()`.

2. **Zero-UFFD Transparent eBPF Swap Daemon (`nvfoliod/`):**
   - Attaches CO-RE `fentry/do_swap_page` via eBPF ringbuf strictly filtered to operator-authorized `--pid` targets (no global hook impact on unrelated processes).
   - Feeds `predictor` per thread and issues VMA-clamped batched `process_madvise(MADV_WILLNEED)` prefetching, plus optional dual-PSI-gated (`host` + `cgroup`) cold demotion (`MADV_COLD` / `MADV_PAGEOUT`).
   - Ships with a least-privilege systemd template example ([nvfoliod.service.example](nvfoliod/nvfoliod.service.example)).

3. **Cgroup v2 Cold Reclaimer & Host Swap Migration Ops (`cold_reclaim.py`, `ops/swap-migration/`):**
   - [`cold_reclaim.py`](cold_reclaim.py): unprivileged cgroup v2 proactive cold-process offloader (`--dry-run` default, exclusive `flock`, `<= 64 MiB` chunks, live per-chunk CPU/PSI/SwapFree re-checks, symlink-safe `O_NOFOLLOW` traversal, customizable `--protect` / `NVFOLIO_PROTECT_COMMS`).
   - [`ops/swap-migration/`](ops/swap-migration/PLAN.md): parameterized, state-driven `--dry-run`-first migration and lossless rollback scripts transitioning from `zram0` to `zswap` (`zstd` + shrinker) fronting equal-priority striped NVMe swap.

---

## Requirements

- **Linux kernel** with `userfaultfd` (`UFFDIO_MOVE` recommended; Linux 6.8+ or `COPY` fallback), `io_uring`, and `/proc/self/pagemap` (`CONFIG_PROC_PAGE_MONITOR=y`).
- **Build toolchain**: `gcc`, `make`, `liblz4` (`liblz4-dev` or runtime `liblz4.so.1`).
- **For `nvfoliod`**: `clang` (with BPF target), `bpftool`, `libbpf`, kernel BTF (`/sys/kernel/btf/vmlinux`), and `CAP_BPF` + `CAP_PERFMON` + `CAP_SYS_PTRACE` + `CAP_SYS_NICE` at runtime.
- **For formal proofs (`formal/`)**: `java` and `tla2tools.jar` (`TLC_JAR=/path/to/tla2tools.jar`).

> **Note on `O_DIRECT` backing directories:** Do **not** point tests or benchmarks at `/tmp` when `/tmp` is `tmpfs` (tmpfs rejects `O_DIRECT`). By default binaries use `$NVFOLIO_CACHE_DIR`, `$XDG_CACHE_HOME/nvfolio`, `$HOME/.cache/nvfolio`, or `/var/tmp/nvfolio-<uid>`.

---

## Quick Start

```bash
# Build core arena, tests, and benchmarks (override MARCH=x86-64-v3 or native as needed)
make all

# Run Python cold_reclaim + ops tests and core C arena tests
make test

# Run predictor, VAES diff, L1.5 zpool, and Wave 2 arena + sanitizer suites
make -f Makefile.pred test-predictor test-predictor-san
make -f Makefile.wave2 test-wave2-phaseA test-wave2-phaseB

# Run deterministic fault-injection (--wrap=) and ASan/UBSan/LSan + TSan gates
make -f Makefile.fi test-fi test-asan test-tsan

# Run all 24 TLA+ / TLC safety, liveness, and anti-vacuity counterexample proofs
make -f Makefile.fi verify-formal

# Build and test nvfoliod (unit + ASan unprivileged; live eBPF E2E requires sudo/CAP_BPF)
make -C nvfoliod all test-unit test-asan
sudo make -C nvfoliod test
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
| **TLA+ / TLC Formal Gate** | `make -f Makefile.fi verify-formal` | 24/24 models: positive safety & liveness proofs for COPY, bidirectional `UFFDIO_MOVE`, L1.5 spill re-entrancy, double-fault rescue, and ghost budgets, plus negative counterexample regressions. |
| **Fault Injection (`--wrap=`)** | `make -f Makefile.fi test-fi` | 20/20 deterministic fault-injection scenarios (`ioctl`, `madvise`, `poll`, `pread`/`pwrite`, `syscall`, `io_engine_*` wrappers) with `-DMEMTIER_DEBUG_INVARIANTS`, including `MADV_PAGEOUT` swap-vs-hole (`FI-19b`) and partial-unmap ghost/rescue recovery (`FI-20`). |
| **Sanitizers** | `make -f Makefile.fi test-asan test-tsan` | AddressSanitizer + UBSan + LeakSanitizer and ThreadSanitizer across all core + Wave 2 arena suites (`24/24` tests). |
| **Subsystems** | `Makefile.pred`, `Makefile.wave2` | Predictor (including depth-64 dual-branch ASan), bit-exact VAES AVX-512 vs scalar + 2-block forgery immunity, L1.5 zpool non-destructive drain. |
| **eBPF Swap Daemon** | `make -C nvfoliod test-unit test-asan test` | VMA allowlist parsing, PSI dual-gate, swap-floor budget clamping, PF TTL tracker, ASan, and live isolated `fentry/do_swap_page` E2E + zero lingering BPF programs. |
| **Cold Reclaim & Ops** | `python3 -m unittest test_cold_reclaim` | Planner property oracle (300 seeds), stateful cgroupfs fuzzer (40 episodes), multiprocessing `flock` race, and host-independent swap migration/rollback guard verification (also tested under `python3 -O`). |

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
