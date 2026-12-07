#ifndef NVFOLIO_NVFOLIOD_LIBBPF_H
#define NVFOLIO_NVFOLIOD_LIBBPF_H

/*
 * Minimal static link-time declarations for /usr/lib/x86_64-linux-gnu/libbpf.so.1
 * (libbpf 1.6.x on Ubuntu/Linux 7.0 where libbpf-dev headers are absent).
 * Zero dlopen / runtime loading. All *_opts pointers are passed as NULL to stay
 * ABI-invariant across libbpf 1.x minor releases.
 */

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct bpf_object;
struct bpf_program;
struct bpf_link;
struct ring_buffer;
struct bpf_object_open_opts;
struct ring_buffer_opts;

enum libbpf_print_level {
    LIBBPF_WARN = 0,
    LIBBPF_INFO = 1,
    LIBBPF_DEBUG = 2,
};

typedef int (*libbpf_print_fn_t)(enum libbpf_print_level level, const char *fmt, va_list ap);
typedef int (*ring_buffer_sample_fn)(void *ctx, void *data, size_t size);

libbpf_print_fn_t libbpf_set_print(libbpf_print_fn_t fn);
int libbpf_num_possible_cpus(void);

struct bpf_object *bpf_object__open_file(const char *path, const struct bpf_object_open_opts *opts);
int bpf_object__load(struct bpf_object *obj);
void bpf_object__close(struct bpf_object *obj);

struct bpf_program *bpf_object__find_program_by_name(const struct bpf_object *obj, const char *name);
int bpf_object__find_map_fd_by_name(const struct bpf_object *obj, const char *name);

struct bpf_link *bpf_program__attach(const struct bpf_program *prog);
int bpf_link__destroy(struct bpf_link *link);

int bpf_map_update_elem(int fd, const void *key, const void *value, uint64_t flags);
int bpf_map_lookup_elem(int fd, const void *key, void *value);
int bpf_map_delete_elem(int fd, const void *key);

struct ring_buffer *ring_buffer__new(int map_fd,
                                     ring_buffer_sample_fn sample_cb,
                                     void *ctx,
                                     const struct ring_buffer_opts *opts);
int ring_buffer__poll(struct ring_buffer *rb, int timeout_ms);
void ring_buffer__free(struct ring_buffer *rb);

#ifdef __cplusplus
}
#endif

#endif /* NVFOLIO_NVFOLIOD_LIBBPF_H */
