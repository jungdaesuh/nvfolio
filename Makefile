# Single-source-of-truth Makefile for nvfolio core arena, predictor, Wave 2,
# deterministic fault-injection (--wrap=), sanitizers, and formal verification.
# Legacy Makefile.{fi,wave2,pred} files remain as 2-line compatibility shims.

.DELETE_ON_ERROR:

CC ?= gcc
FI_CC ?= $(CC)
MARCH ?= native
WARN_FLAGS := -Wall -Wextra -Werror -std=gnu11 -pthread
CFLAGS ?= -O3 -march=$(MARCH) $(WARN_FLAGS) -MMD -MP
PRED_CFLAGS := -O3 -march=$(MARCH) $(WARN_FLAGS)

# Note: -U_FORTIFY_SOURCE avoids GCC 15 emitting aligned vmovdqa64 into 32B-aligned ASan fake stacks.
ASAN_FLAGS := -O1 -g -march=$(MARCH) -U_FORTIFY_SOURCE $(WARN_FLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
TSAN_FLAGS := -O1 -g -march=$(MARCH) $(WARN_FLAGS) -fsanitize=thread -fno-omit-frame-pointer

MULTIARCH := $(shell $(CC) -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)
LZ4_PC_LIBS := $(shell pkg-config --libs liblz4 2>/dev/null)
ifeq ($(strip $(LZ4_PC_LIBS)),)
  ifneq ($(wildcard /usr/lib/$(MULTIARCH)/liblz4.so.1),)
    LZ4_LDFLAGS := /usr/lib/$(MULTIARCH)/liblz4.so.1 -Wl,-rpath,/usr/lib/$(MULTIARCH)
  else
    LZ4_LDFLAGS := -llz4
  endif
else
  LZ4_LDFLAGS := $(LZ4_PC_LIBS)
endif

LDFLAGS := -pthread $(LZ4_LDFLAGS)

SRCS_CORE := io_engine.c predictor.c vaes_diff.c l15_zpool.c tier_arena.c
HDRS_CORE := io_engine.h predictor.h vaes_diff.h l15_zpool.h tier_arena.h test_util.h
OBJS_CORE := $(SRCS_CORE:.c=.o)
OBJS_WAVE2 := vaes_diff.o l15_zpool.o

CACHE_ROOT := $(if $(NVFOLIO_CACHE_DIR),$(NVFOLIO_CACHE_DIR),$(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache))
FI_BENCH_DIR ?=

FI_WRAP_FLAGS := \
	-Wl,--wrap=ioctl \
	-Wl,--wrap=madvise \
	-Wl,--wrap=poll \
	-Wl,--wrap=pread \
	-Wl,--wrap=pwrite \
	-Wl,--wrap=write \
	-Wl,--wrap=syscall \
	-Wl,--wrap=predictor_create \
	-Wl,--wrap=io_engine_submit_write \
	-Wl,--wrap=io_engine_submit_write_ext \
	-Wl,--wrap=io_engine_poll_cqe \
	-Wl,--wrap=io_engine_poll_cqe_ex \
	-Wl,--wrap=io_engine_pwrite_sync

.PHONY: all test test-predictor test-predictor-san \
	wave2-phaseA test-wave2-phaseA test-wave2-phaseB \
	verify-formal test-fi test-asan test-tsan \
	clean clean-pred clean-predictor clean-fi clean-wave2 clean-all

all: test_memtier bench_memtier bench_memtier_v2

%.o: %.c $(HDRS_CORE)
	$(CC) $(CFLAGS) -c $< -o $@

# --- Core arena & benchmarks ---

test_memtier: test_memtier.c $(OBJS_CORE)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bench_memtier: bench_memtier.c $(OBJS_CORE)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bench_memtier_v2: bench_memtier_v2.c $(OBJS_CORE) $(HDRS_CORE)
	$(CC) $(CFLAGS) bench_memtier_v2.c $(OBJS_CORE) -o $@ $(LDFLAGS) -lm

test: test_memtier
	python3 -m unittest -v test_cold_reclaim.py
	python3 -O -m unittest -v test_cold_reclaim.py
	@mkdir -p "$(CACHE_ROOT)"
	@d=$$(mktemp -d "$(CACHE_ROOT)/nvfolio-test-XXXXXX") || exit 1; \
	./test_memtier "$$d"; rc=$$?; \
	if ! rmdir "$$d" 2>/dev/null; then \
		echo "ERROR: leftover backing files in $$d!" >&2; ls -la "$$d" >&2; rc=1; \
	fi; \
	exit $$rc

# --- Predictor unit & sanitizer targets ---

test_predictor: test_predictor.c predictor.c predictor.h
	$(CC) $(PRED_CFLAGS) test_predictor.c predictor.c -o $@ -pthread

test_predictor_san: test_predictor.c predictor.c predictor.h
	$(CC) $(ASAN_FLAGS) test_predictor.c predictor.c -o $@ -pthread

test-predictor: test_predictor
	./test_predictor

test-predictor-san: test_predictor_san
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ASAN_OPTIONS=detect_leaks=1 ./test_predictor_san

# --- Wave 2 modules & arena integration ---

wave2-phaseA: test_vaes_diff test_l15_zpool bench_memtier_v2

test_vaes_diff: test_vaes_diff.c vaes_diff.o vaes_diff.h
	$(CC) $(CFLAGS) test_vaes_diff.c vaes_diff.o -o $@ -pthread

test_l15_zpool: test_l15_zpool.c l15_zpool.o l15_zpool.h
	$(CC) $(CFLAGS) test_l15_zpool.c l15_zpool.o -o $@ $(LDFLAGS) -lm

test_vaes_diff_asan: test_vaes_diff.c vaes_diff.c vaes_diff.h
	$(CC) $(ASAN_FLAGS) test_vaes_diff.c vaes_diff.c -o $@

test_l15_zpool_asan: test_l15_zpool.c l15_zpool.c l15_zpool.h
	$(CC) $(ASAN_FLAGS) test_l15_zpool.c l15_zpool.c -o $@ $(LZ4_LDFLAGS) -lm

test_memtier_w2_asan: test_memtier.c $(SRCS_CORE) $(HDRS_CORE)
	$(CC) $(ASAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_memtier.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS)

test_memtier_w2_tsan: test_memtier.c $(SRCS_CORE) $(HDRS_CORE)
	$(CC) $(TSAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_memtier.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS)

test_wave2_arena: test_wave2_arena.c $(SRCS_CORE) $(HDRS_CORE)
	$(CC) $(CFLAGS) -DMEMTIER_DEBUG_INVARIANTS test_wave2_arena.c $(SRCS_CORE) -o $@ $(LDFLAGS) -lm

test_wave2_arena_asan: test_wave2_arena.c $(SRCS_CORE) $(HDRS_CORE)
	$(CC) $(ASAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_wave2_arena.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

test_wave2_arena_tsan: test_wave2_arena.c $(SRCS_CORE) $(HDRS_CORE)
	$(CC) $(TSAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_wave2_arena.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

test-wave2-phaseA: test_vaes_diff test_l15_zpool test_vaes_diff_asan test_l15_zpool_asan bench_memtier_v2
	./test_vaes_diff
	./test_l15_zpool
	./test_vaes_diff_asan
	./test_l15_zpool_asan

test-wave2-phaseB: test_wave2_arena test_wave2_arena_asan test_wave2_arena_tsan test_memtier_w2_asan test_memtier_w2_tsan
	@mkdir -p "$(CACHE_ROOT)"
	@d=$$(mktemp -d "$(CACHE_ROOT)/nvfolio-w2-XXXXXX") || exit 1; \
	./test_wave2_arena "$$d" && \
	./test_wave2_arena_asan "$$d" && \
	./test_wave2_arena_tsan "$$d" && \
	./test_memtier_w2_asan "$$d" && \
	./test_memtier_w2_tsan "$$d"; \
	rc=$$?; \
	if ! rmdir "$$d" 2>/dev/null; then \
		echo "ERROR: leftover backing files in $$d!" >&2; ls -la "$$d" >&2; rc=1; \
	fi; \
	exit $$rc

# --- Fault-injection (--wrap=), sanitizers & formal verification ---

test_memtier_fi: test_memtier_fi.c $(SRCS_CORE) $(HDRS_CORE)
	$(FI_CC) -O2 -g -march=$(MARCH) $(WARN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0 \
		test_memtier_fi.c $(SRCS_CORE) -o $@ $(FI_WRAP_FLAGS) $(LZ4_LDFLAGS) -lm

test_memtier_asan: test_memtier.c $(SRCS_CORE) $(HDRS_CORE)
	$(FI_CC) $(ASAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_memtier.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

test_wave2_asan: test_wave2_arena.c $(SRCS_CORE) $(HDRS_CORE)
	$(FI_CC) $(ASAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_wave2_arena.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

test_memtier_tsan: test_memtier.c $(SRCS_CORE) $(HDRS_CORE)
	$(FI_CC) $(TSAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_memtier.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

test_wave2_tsan: test_wave2_arena.c $(SRCS_CORE) $(HDRS_CORE)
	$(FI_CC) $(TSAN_FLAGS) -DMEMTIER_DEBUG_INVARIANTS test_wave2_arena.c $(SRCS_CORE) -o $@ $(LZ4_LDFLAGS) -lm

verify-formal:
	./formal/verify_formal.sh

test-fi: test_memtier_fi
	@if [ -n "$(FI_BENCH_DIR)" ]; then \
		./test_memtier_fi "$(FI_BENCH_DIR)"; \
	else \
		mkdir -p "$(CACHE_ROOT)"; \
		d=$$(mktemp -d "$(CACHE_ROOT)/nvfolio-fi-XXXXXX") || exit 1; \
		./test_memtier_fi "$$d"; rc=$$?; \
		if ! rmdir "$$d" 2>/dev/null; then \
			echo "ERROR: leftover backing files in $$d!" >&2; ls -la "$$d" >&2; rc=1; \
		fi; \
		exit $$rc; \
	fi

test-asan: test_memtier_asan test_wave2_asan
	@if [ -n "$(FI_BENCH_DIR)" ]; then \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
			./test_memtier_asan "$(FI_BENCH_DIR)" && \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
			./test_wave2_asan "$(FI_BENCH_DIR)"; \
	else \
		mkdir -p "$(CACHE_ROOT)"; \
		d=$$(mktemp -d "$(CACHE_ROOT)/nvfolio-fi-XXXXXX") || exit 1; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
			./test_memtier_asan "$$d" && \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
			./test_wave2_asan "$$d"; \
		rc=$$?; \
		if ! rmdir "$$d" 2>/dev/null; then \
			echo "ERROR: leftover backing files in $$d!" >&2; ls -la "$$d" >&2; rc=1; \
		fi; \
		exit $$rc; \
	fi

test-tsan: test_memtier_tsan test_wave2_tsan
	@if [ -n "$(FI_BENCH_DIR)" ]; then \
		TSAN_OPTIONS=halt_on_error=1 ./test_memtier_tsan "$(FI_BENCH_DIR)" && \
		TSAN_OPTIONS=halt_on_error=1 ./test_wave2_tsan "$(FI_BENCH_DIR)"; \
	else \
		mkdir -p "$(CACHE_ROOT)"; \
		d=$$(mktemp -d "$(CACHE_ROOT)/nvfolio-fi-XXXXXX") || exit 1; \
		TSAN_OPTIONS=halt_on_error=1 ./test_memtier_tsan "$$d" && \
		TSAN_OPTIONS=halt_on_error=1 ./test_wave2_tsan "$$d"; \
		rc=$$?; \
		if ! rmdir "$$d" 2>/dev/null; then \
			echo "ERROR: leftover backing files in $$d!" >&2; ls -la "$$d" >&2; rc=1; \
		fi; \
		exit $$rc; \
	fi

# --- Clean targets ---

clean:
	rm -f $(OBJS_CORE) $(OBJS_CORE:.o=.d) test_memtier bench_memtier bench_memtier_v2

clean-pred: clean-predictor

clean-predictor:
	rm -f test_predictor test_predictor_san

clean-fi:
	rm -f test_memtier_fi test_memtier_asan test_wave2_asan test_memtier_tsan test_wave2_tsan

clean-wave2:
	rm -f $(OBJS_WAVE2) $(OBJS_WAVE2:.o=.d) test_vaes_diff test_l15_zpool test_vaes_diff_asan test_l15_zpool_asan bench_memtier_v2 \
		test_memtier_w2_asan test_memtier_w2_tsan test_wave2_arena test_wave2_arena_asan test_wave2_arena_tsan *.d

clean-all: clean clean-pred clean-fi clean-wave2

-include $(OBJS_CORE:.o=.d)
