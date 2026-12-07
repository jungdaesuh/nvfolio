// SPDX-License-Identifier: GPL-2.0 OR BSD-2-Clause
/*
 * Zero-UFFD transparent swap-fault observer for nvfoliod.
 * Attaches via BTF fentry/do_swap_page, filters strictly to authorized target PIDs
 * in target_pids map, optionally deduplicates consecutive sub-folio 4 KiB faults
 * within the same folio per TID, and streams compact events over BPF_MAP_TYPE_RINGBUF.
 */

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-declarations"
#include "vmlinux.h"
#pragma clang diagnostic pop
#include "nvfoliod_shared.h"

#ifndef __always_inline
#define __always_inline inline __attribute__((always_inline))
#endif
#define SEC(name) __attribute__((section(name), used))
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name

/* Standard BPF helper bindings from vmlinux.h enum bpf_func_id */
static void *(*bpf_map_lookup_elem)(void *map, const void *key) =
    (void *)BPF_FUNC_map_lookup_elem;
static long (*bpf_map_update_elem)(void *map, const void *key, const void *value, __u64 flags) =
    (void *)BPF_FUNC_map_update_elem;
static __u64 (*bpf_get_current_pid_tgid)(void) =
    (void *)BPF_FUNC_get_current_pid_tgid;
static void *(*bpf_ringbuf_reserve)(void *ringbuf, __u64 size, __u64 flags) =
    (void *)BPF_FUNC_ringbuf_reserve;
static void (*bpf_ringbuf_submit)(void *data, __u64 flags) =
    (void *)BPF_FUNC_ringbuf_submit;

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, NVFOLIOD_MAX_TARGET_PIDS);
    __type(key, __u32);
    __type(value, __u8);
} target_pids SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct nvfoliod_bpf_cfg);
} cfg_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 4096);
    __type(key, __u32);
    __type(value, __u64);
} tid_last_folio SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, NVFOLIOD_STAT_MAX);
    __type(key, __u32);
    __type(value, __u64);
} stats_map SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 2 * 1024 * 1024);
} events SEC(".maps");

static __always_inline void bump_stat(__u32 idx)
{
    __u64 *cnt = bpf_map_lookup_elem(&stats_map, &idx);
    if (cnt)
        (*cnt)++;
}

static __always_inline int trace_swap_page(struct vm_fault *vmf)
{
    if (!vmf)
        return 0;

    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 pid = (__u32)(pid_tgid >> 32);
    __u32 tid = (__u32)pid_tgid;

    /* Strict target-PID allowlist: unrelated workstation processes exit in 1 lookup. */
    __u8 *enabled = bpf_map_lookup_elem(&target_pids, &pid);
    if (!enabled || !*enabled) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }

    __u32 cfg_key = 0;
    __u32 shift = NVFOLIOD_DEFAULT_FOLIO_SHIFT;
    __u32 dedup = 1;
    struct nvfoliod_bpf_cfg *cfg = bpf_map_lookup_elem(&cfg_map, &cfg_key);
    if (cfg) {
        if (cfg->folio_shift >= NVFOLIOD_MIN_FOLIO_SHIFT &&
            cfg->folio_shift <= NVFOLIOD_MAX_FOLIO_SHIFT) {
            shift = cfg->folio_shift;
        }
        dedup = cfg->dedup_enable;
    }

    __u64 addr = (__u64)vmf->address;
    __u64 real_addr = (__u64)vmf->real_address;
    __u64 mask = ~((1ULL << shift) - 1ULL);
    __u64 folio_vaddr = addr & mask;

    if (dedup) {
        __u64 *prev = bpf_map_lookup_elem(&tid_last_folio, &tid);
        if (prev && *prev == folio_vaddr) {
            bump_stat(NVFOLIOD_STAT_DEDUPED);
            return 0;
        }
        bpf_map_update_elem(&tid_last_folio, &tid, &folio_vaddr, 0);
    }

    struct nvfoliod_swap_evt *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
    if (!evt) {
        bump_stat(NVFOLIOD_STAT_DROPPED);
        return 0;
    }

    evt->pid = pid;
    evt->tid = tid;
    evt->folio_vaddr = folio_vaddr;
    evt->real_vaddr = real_addr;
    evt->fault_flags = (__u32)vmf->flags;
    evt->_pad = 0;

    bpf_ringbuf_submit(evt, 0);
    bump_stat(NVFOLIOD_STAT_EMITTED);
    return 0;
}

SEC("fentry/do_swap_page")
int nvfoliod_do_swap_page(unsigned long long *ctx)
{
    struct vm_fault *vmf = (struct vm_fault *)ctx[0];
    return trace_swap_page(vmf);
}

char LICENSE[] SEC("license") = "GPL";
