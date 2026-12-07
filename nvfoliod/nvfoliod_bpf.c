// SPDX-License-Identifier: GPL-2.0 OR BSD-2-Clause
/*
 * Zero-UFFD transparent swap-fault observer for nvfoliod.
 * Attaches via BTF fentry/do_swap_page, filters strictly to authorized target
 * thread groups via BPF_MAP_TYPE_TASK_STORAGE on current->group_leader (immune
 * to numeric PID reuse and PID-namespace mismatch while covering all worker
 * threads), filters VMA flags/file-backing in kernel and emits [vm_start, vm_end),
 * optionally deduplicates consecutive sub-folio 4 KiB faults per TID within a
 * bounded time window (updated only after ringbuf reserve succeeds), and streams
 * compact events over BPF_MAP_TYPE_RINGBUF.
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

/* Stable Linux vm_flags bit positions (bits 0..31 identical across Linux 6.1 LTS - 7.0). */
#define NVFOLIOD_VM_READ         (1ULL << 0)
#define NVFOLIOD_VM_WRITE        (1ULL << 1)
#define NVFOLIOD_VM_EXEC         (1ULL << 2)
#define NVFOLIOD_VM_SHARED       (1ULL << 3)
#define NVFOLIOD_VM_MAYSHARE     (1ULL << 7)
#define NVFOLIOD_VM_GROWSDOWN    (1ULL << 8)
#define NVFOLIOD_VM_UFFD_MISSING (1ULL << 9)
#define NVFOLIOD_VM_PFNMAP       (1ULL << 10)
#define NVFOLIOD_VM_UFFD_WP      (1ULL << 12)
#define NVFOLIOD_VM_LOCKED       (1ULL << 13)
#define NVFOLIOD_VM_IO           (1ULL << 14)
#define NVFOLIOD_VM_LOCKONFAULT  (1ULL << 19)
#define NVFOLIOD_VM_HUGETLB      (1ULL << 22)
#define NVFOLIOD_VM_MIXEDMAP     (1ULL << 28)

#define NVFOLIOD_VM_REQUIRED_RW  (NVFOLIOD_VM_READ | NVFOLIOD_VM_WRITE)
#define NVFOLIOD_VM_DISALLOWED                                                  \
    (NVFOLIOD_VM_EXEC | NVFOLIOD_VM_SHARED | NVFOLIOD_VM_MAYSHARE |             \
     NVFOLIOD_VM_GROWSDOWN | NVFOLIOD_VM_UFFD_MISSING | NVFOLIOD_VM_PFNMAP |    \
     NVFOLIOD_VM_UFFD_WP | NVFOLIOD_VM_LOCKED | NVFOLIOD_VM_IO |                \
     NVFOLIOD_VM_LOCKONFAULT | NVFOLIOD_VM_HUGETLB | NVFOLIOD_VM_MIXEDMAP)

/* Standard BPF helper bindings from vmlinux.h enum bpf_func_id (Linux 5.11+). */
static void *(*bpf_map_lookup_elem)(void *map, const void *key) =
    (void *)BPF_FUNC_map_lookup_elem;
static long (*bpf_map_update_elem)(void *map, const void *key, const void *value, __u64 flags) =
    (void *)BPF_FUNC_map_update_elem;
static __u64 (*bpf_ktime_get_ns)(void) =
    (void *)BPF_FUNC_ktime_get_ns;
static __u64 (*bpf_get_current_pid_tgid)(void) =
    (void *)BPF_FUNC_get_current_pid_tgid;
static void *(*bpf_ringbuf_reserve)(void *ringbuf, __u64 size, __u64 flags) =
    (void *)BPF_FUNC_ringbuf_reserve;
static void (*bpf_ringbuf_submit)(void *data, __u64 flags) =
    (void *)BPF_FUNC_ringbuf_submit;
static void *(*bpf_task_storage_get)(void *map, struct task_struct *task,
                                     void *value, __u64 flags) =
    (void *)BPF_FUNC_task_storage_get;
static struct task_struct *(*bpf_get_current_task_btf)(void) =
    (void *)BPF_FUNC_get_current_task_btf;

/* Task-identity allowlist: userspace inserts (pidfd -> unique non-zero target_id)
 * onto the thread-group leader; kernel auto-frees storage on task teardown. */
struct {
    __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
    __uint(map_flags, BPF_F_NO_PREALLOC);
    __type(key, int);
    __type(value, __u64);
} target_tasks SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct nvfoliod_bpf_cfg);
} cfg_map SEC(".maps");

struct nvfoliod_tid_dedup {
    __u64 folio_vaddr;
    __u64 last_ns;
};

struct {
    __uint(type, BPF_MAP_TYPE_LRU_HASH);
    __uint(max_entries, 4096);
    __type(key, __u32);
    __type(value, struct nvfoliod_tid_dedup);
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

    /* Look up task-local storage on thread-group leader (BTF_TYPE_SAFE_RCU in
     * non-sleepable fentry) so both main and worker threads of a pidfd-bound
     * target match while unrelated / recycled-PID tasks exit in 1 lookup. */
    struct task_struct *cur = bpf_get_current_task_btf();
    if (!cur) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }
    struct task_struct *leader = cur->group_leader;
    if (!leader) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }
    __u64 *target_id_ptr = bpf_task_storage_get(&target_tasks, leader, (void *)0, 0);
    if (!target_id_ptr || *target_id_ptr == 0) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }
    __u64 target_id = *target_id_ptr;

    /* Validate faulting VMA in kernel: admit only private anonymous rw-p VMAs
     * without shared/device/mlock/userfaultfd/hugetlb/stack flags. */
    struct vm_area_struct *vma = vmf->vma;
    if (!vma || vma->vm_file != (void *)0) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }
    __u64 vm_flags = (__u64)vma->vm_flags;
    if ((vm_flags & NVFOLIOD_VM_REQUIRED_RW) != NVFOLIOD_VM_REQUIRED_RW ||
        (vm_flags & NVFOLIOD_VM_DISALLOWED) != 0) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }
    __u64 vma_start = (__u64)vma->vm_start;
    __u64 vma_end = (__u64)vma->vm_end;
    if (vma_start >= vma_end) {
        bump_stat(NVFOLIOD_STAT_FILTERED);
        return 0;
    }

    __u64 pid_tgid = bpf_get_current_pid_tgid();
    __u32 pid = (__u32)(pid_tgid >> 32);
    __u32 tid = (__u32)pid_tgid;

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
    __u64 mask = ~((1ULL << shift) - 1ULL);
    __u64 folio_vaddr = addr & mask;

    __u64 now_ns = 0;
    if (dedup) {
        now_ns = bpf_ktime_get_ns();
        struct nvfoliod_tid_dedup *prev = bpf_map_lookup_elem(&tid_last_folio, &tid);
        if (prev && prev->folio_vaddr == folio_vaddr &&
            now_ns >= prev->last_ns &&
            (now_ns - prev->last_ns) < NVFOLIOD_BPF_DEDUP_WINDOW_NS) {
            bump_stat(NVFOLIOD_STAT_DEDUPED);
            return 0;
        }
    }

    struct nvfoliod_swap_evt *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
    if (!evt) {
        bump_stat(NVFOLIOD_STAT_DROPPED);
        return 0;
    }

    evt->target_id = target_id;
    evt->folio_vaddr = folio_vaddr;
    evt->vma_start = vma_start;
    evt->vma_end = vma_end;
    evt->pid = pid;
    evt->tid = tid;
    evt->fault_flags = (__u32)vmf->flags;
    evt->_pad = 0;

    bpf_ringbuf_submit(evt, 0);

    /* Update dedup state only after ringbuf reserve+submit succeeds so transient
     * drops never poison subsequent recovery sub-faults in the same folio. */
    if (dedup) {
        struct nvfoliod_tid_dedup cur_dedup = {
            .folio_vaddr = folio_vaddr,
            .last_ns = now_ns,
        };
        bpf_map_update_elem(&tid_last_folio, &tid, &cur_dedup, 0);
    }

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
