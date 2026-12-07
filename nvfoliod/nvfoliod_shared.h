#ifndef NVFOLIO_NVFOLIOD_SHARED_H
#define NVFOLIO_NVFOLIOD_SHARED_H

/*
 * Single source of truth for BPF <-> userspace ABI in nvfoliod (Zero-UFFD Predictive Swap Daemon).
 * Included by both nvfoliod_bpf.c (BPF target, vmlinux.h types) and userspace C/C++.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define NVFOLIOD_DEFAULT_FOLIO_SHIFT 16u
#define NVFOLIOD_MIN_FOLIO_SHIFT     12u
#define NVFOLIOD_MAX_FOLIO_SHIFT     21u
#define NVFOLIOD_MAX_TARGET_PIDS     64u
#define NVFOLIOD_BPF_DEDUP_WINDOW_NS 50000000ULL /* 50 ms per-TID sub-folio coalescing window */

/* Ring buffer event emitted by fentry/do_swap_page for authorized target tasks. */
struct nvfoliod_swap_evt {
    unsigned long long target_id;   /* Unique token from BPF_MAP_TYPE_TASK_STORAGE (never 0) */
    unsigned long long folio_vaddr; /* Folio-aligned faulting virtual address */
    unsigned long long vma_start;   /* Kernel vmf->vma->vm_start at fault time */
    unsigned long long vma_end;     /* Kernel vmf->vma->vm_end at fault time */
    unsigned int pid;               /* Root-ns tgid (telemetry only; dispatch uses target_id) */
    unsigned int tid;               /* Root-ns kernel thread ID (for per-TID prediction) */
    unsigned int fault_flags;       /* Linux enum fault_flag bitmask (bit 0 = WRITE) */
    unsigned int _pad;
};

/* BPF per-CPU stats indices */
enum nvfoliod_bpf_stat_idx {
    NVFOLIOD_STAT_EMITTED = 0,
    NVFOLIOD_STAT_DROPPED = 1,
    NVFOLIOD_STAT_DEDUPED = 2,
    NVFOLIOD_STAT_FILTERED = 3,
    NVFOLIOD_STAT_MAX = 4,
};

/* BPF runtime config (single entry at key 0 in cfg_map) */
struct nvfoliod_bpf_cfg {
    unsigned int folio_shift;   /* Clamped to [12, 21]; default 16 (64 KiB) */
    unsigned int dedup_enable;  /* 1 = coalesce consecutive sub-folio faults per TID */
};

#ifdef __cplusplus
}
#endif

#endif /* NVFOLIO_NVFOLIOD_SHARED_H */
