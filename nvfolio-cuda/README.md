# `nvfolio-cuda` — Asynchronous NVMe <-> GPU VRAM Folio Tiering Sidecar

`nvfolio-cuda` is a self-contained C11/C++17 sidecar module for `nvfolio` that streams 64 KiB (or any 4 KiB-aligned) folios directly between `O_DIRECT` NVMe backing files and CUDA device VRAM. It reuses `../io_engine.{h,c}` without modifying core arena files.

## Architecture

- **Default backend (`NVFOLIO_CUDA_BACKEND_PINNED_URING`):**
  - Single dedicated background worker thread owning an `io_engine` (`IORING_SETUP_SINGLE_ISSUER` + `IORING_SETUP_DEFER_TASKRUN`) across 1..4 128 KiB-striped `O_DIRECT` NVMe files with `ioprio` QoS (`IO_PRIO_DEMAND`, `IO_PRIO_PREFETCH`, `IO_PRIO_WRITEBACK`).
  - Double/multi-buffered 4 KiB-aligned pinned host staging pool (`cudaHostAlloc`) with per-slot `cudaEvent_t` fences so NVMe DMA and PCIe H2D/D2H DMA overlap concurrently without buffer aliasing.
  - Dedicated non-blocking `h2d_stream` and `d2h_stream` plus `cudaEvent_t` completion ordering (`nvfolio_cuda_stream_wait_batch` uses `cudaStreamWaitEvent`, avoiding host stalls before dependent compute kernels).
- **Optional compile-time GPUDirect Storage (`USE_CUFILE=1`):**
  - Statically linked (`-DNVFOLIO_CUDA_USE_CUFILE=1 -lcufile`, zero `dlopen`/`dlsym`).
  - `prefer_cufile = 1` (`NVFOLIO_CUDA_CUFILE_PREFER_GDS`) checks `cuFileDriverGetProperties()` for active `nvidia-fs` / P2PDMA; if unavailable, it closes `cuFile` and falls back honestly to `NVFOLIO_CUDA_BACKEND_PINNED_URING`.
  - `prefer_cufile = 2` (`NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT`) permits `cuFile` POSIX compatibility mode when `nvidia-fs` is absent, honestly reporting `NVFOLIO_CUDA_BACKEND_CUFILE_COMPAT` rather than native GDS.

## Public API Summary ([`nvfolio_cuda.h`](nvfolio_cuda.h))

- **Lifecycle & Stats:** `nvfolio_cuda_create`, `nvfolio_cuda_destroy`, `nvfolio_cuda_get_stats`
- **Direct Split `submit` / `finish` API:**
  - `nvfolio_cuda_submit_load`, `nvfolio_cuda_submit_store`, `nvfolio_cuda_submit_store_on_stream`
  - `nvfolio_cuda_poll_batch`, `nvfolio_cuda_wait_batch`, `nvfolio_cuda_stream_wait_batch`, `nvfolio_cuda_release_batch`
- **Managed VRAM Folio Pool (`vram_pool_pages > 0`):**
  - `nvfolio_cuda_pool_warm`, `nvfolio_cuda_pool_prefetch_async`
  - `nvfolio_cuda_pool_acquire`, `nvfolio_cuda_pool_mark_dirty`, `nvfolio_cuda_pool_release`, `nvfolio_cuda_pool_release_on_stream`, `nvfolio_cuda_pool_flush`
  - **Stream-ordering contract:** `nvfolio_cuda_pool_release` tracks per-slot completion on the legacy default CUDA stream (and ordinary blocking streams). Callers launching kernels on non-blocking streams (`cudaStreamNonBlocking`) or `cudaStreamPerThread` (including `--default-stream per-thread` builds) must either synchronize the stream first or call `nvfolio_cuda_pool_release_on_stream(ctx, page_idx, stream)` so slot reuse and dirty writeback wait on that slot's physical stream (keyed by `cudaStreamGetId`) without stalling unrelated slots. Because `libnvfolio_cuda.a` is built in legacy default-stream mode, `--default-stream per-thread` callers must pass explicit `cudaStreamPerThread` rather than literal `(cudaStream_t)0`.

## Build & Verification

Point `NVFOLIO_CUDA_TEST_DIR` at an `O_DIRECT`-capable filesystem (not `tmpfs`).

```bash
# Default pinned io_uring build + C++17 header check
make -C nvfolio-cuda clean all check-cxx17
NVFOLIO_CUDA_TEST_DIR=/path/to/nvme/tmp ./nvfolio-cuda/test_nvfolio_cuda

# Compute Sanitizer verification
NVFOLIO_CUDA_TEST_DIR=/path/to/nvme/tmp compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./nvfolio-cuda/test_nvfolio_cuda
NVFOLIO_CUDA_TEST_DIR=/path/to/nvme/tmp compute-sanitizer --tool initcheck --error-exitcode 1 ./nvfolio-cuda/test_nvfolio_cuda
NVFOLIO_CUDA_TEST_DIR=/path/to/nvme/tmp compute-sanitizer --tool synccheck --error-exitcode 1 ./nvfolio-cuda/test_nvfolio_cuda

# Optional static cuFile / GPUDirect Storage build
make -C nvfolio-cuda clean all USE_CUFILE=1
NVFOLIO_CUDA_TEST_DIR=/path/to/nvme/tmp ./nvfolio-cuda/test_nvfolio_cuda
```
