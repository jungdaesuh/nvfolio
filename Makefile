.DELETE_ON_ERROR:

CC ?= gcc
MARCH ?= native
CFLAGS ?= -O3 -march=$(MARCH) -Wall -Wextra -Werror -std=gnu11 -pthread -MMD -MP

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
OBJS_CORE := $(SRCS_CORE:.c=.o)

CACHE_ROOT := $(if $(NVFOLIO_CACHE_DIR),$(NVFOLIO_CACHE_DIR),$(if $(XDG_CACHE_HOME),$(XDG_CACHE_HOME),$(HOME)/.cache))

.PHONY: all clean test

all: test_memtier bench_memtier bench_memtier_v2

%.o: %.c io_engine.h predictor.h vaes_diff.h l15_zpool.h tier_arena.h test_util.h
	$(CC) $(CFLAGS) -c $< -o $@

test_memtier: test_memtier.c $(OBJS_CORE)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

bench_memtier: bench_memtier.c $(OBJS_CORE)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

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

clean:
	rm -f $(OBJS_CORE) $(OBJS_CORE:.o=.d) test_memtier bench_memtier bench_memtier_v2

-include $(OBJS_CORE:.o=.d)
-include Makefile.pred Makefile.fi Makefile.wave2
