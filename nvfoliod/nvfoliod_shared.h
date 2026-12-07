#ifndef NVFOLIO_NVFOLIOD_SHARED_H
#define NVFOLIO_NVFOLIOD_SHARED_H

/*
 * Single source of truth for BPF <-> userspace ABI in nvfoliod (Zero-UFFD Predictive Swap Daemon).
 * Included by both nvfoliod_bpf.c (BPF target, vmlinux.h types) and userspace C.
 */

#define NVFOLIOD_DEFAULT_FOLIO_SHIFT 16u
#define NVFOLIOD_MIN_FOLIO_SHIFT     12u
#define NVFOLIOD_MAX_FOLIO_SHIFT     21u
#define NVFOLIOD_MAX_TARGET_PIDS     64u

/* Ring buffer event emitted by fentry/do_swap_page for authorized target PIDs. */
struct nvfoliod_swap_evt {
    unsigned int pid;           /* tgid (process ID) */
    unsigned int tid;           /* kernel thread ID */
    unsigned long long folio_vaddr; /* Folio-aligned faulting virtual address */
    unsigned long long real_vaddr;  /* Unmasked faulting virtual address */
    unsigned int fault_flags;   /* Linux enum fault_flag bitmask (bit 0 = WRITE) */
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

#endif /* NVFOLIO_NVFOLIOD_SHARED_H */
