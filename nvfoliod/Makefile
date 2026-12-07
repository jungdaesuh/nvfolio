.DELETE_ON_ERROR:

CC ?= gcc
CLANG ?= clang
MARCH ?= native
BPFTOOL ?= $(shell command -v bpftool 2>/dev/null || echo /usr/sbin/bpftool)
BPF_ARCH ?= $(shell uname -m | sed 's/x86_64/x86/;s/aarch64/arm64/')

MULTIARCH := $(shell $(CC) -dumpmachine 2>/dev/null || echo x86_64-linux-gnu)
LIBBPF_PC := $(shell pkg-config --libs libbpf 2>/dev/null)
ifeq ($(strip $(LIBBPF_PC)),)
  ifneq ($(wildcard /usr/lib/$(MULTIARCH)/libbpf.so.1),)
    LIBBPF := /usr/lib/$(MULTIARCH)/libbpf.so.1 -Wl,-rpath,/usr/lib/$(MULTIARCH)
  else
    LIBBPF := -lbpf
  endif
else
  LIBBPF := $(LIBBPF_PC)
endif

CFLAGS ?= -O3 -march=$(MARCH) -Wall -Wextra -Werror -std=gnu11 -pthread
BPF_CFLAGS := -O2 -g -target bpf -D__TARGET_ARCH_$(BPF_ARCH) -Wall -Wextra -Werror
LDFLAGS := -pthread $(LIBBPF) -lm

PRED_OBJ := predictor_nvfoliod.o
PRED_SRC := ../predictor.c
PRED_HDR := ../predictor.h

.PHONY: all clean distclean test test-unit test-asan bench

all: nvfoliod_bpf.o nvfoliod test_nvfoliod bench_nvfoliod

vmlinux.h:
	$(BPFTOOL) btf dump file /sys/kernel/btf/vmlinux format c > $@

nvfoliod_bpf.o: nvfoliod_bpf.c nvfoliod_shared.h vmlinux.h
	$(CLANG) $(BPF_CFLAGS) -c nvfoliod_bpf.c -o $@

$(PRED_OBJ): $(PRED_SRC) $(PRED_HDR)
	$(CC) $(CFLAGS) -c $(PRED_SRC) -o $@

nvfoliod: nvfoliod.c nvfoliod.h nvfoliod_shared.h nvfoliod_libbpf.h $(PRED_HDR) $(PRED_OBJ)
	$(CC) $(CFLAGS) nvfoliod.c $(PRED_OBJ) -o $@ $(LDFLAGS)

test_nvfoliod: test_nvfoliod.c nvfoliod.c nvfoliod.h nvfoliod_shared.h nvfoliod_libbpf.h $(PRED_HDR) $(PRED_OBJ)
	$(CC) $(CFLAGS) -DNVFOLIOD_NO_MAIN test_nvfoliod.c nvfoliod.c $(PRED_OBJ) -o $@ $(LDFLAGS)

bench_nvfoliod: bench_nvfoliod.c nvfoliod_shared.h
	$(CC) $(CFLAGS) bench_nvfoliod.c -o $@ -pthread

test-unit: test_nvfoliod
	./test_nvfoliod --unit-only

test-asan: test_nvfoliod.c nvfoliod.c nvfoliod.h nvfoliod_shared.h nvfoliod_libbpf.h $(PRED_SRC) $(PRED_HDR)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
		-Wall -Wextra -Werror -std=gnu11 -pthread -DNVFOLIOD_NO_MAIN \
		test_nvfoliod.c nvfoliod.c $(PRED_SRC) -o test_nvfoliod_asan $(LDFLAGS)
	./test_nvfoliod_asan --unit-only
	rm -f test_nvfoliod_asan

test: all
	sudo ./test_nvfoliod

bench: all
	sudo ./bench_nvfoliod 64 25000 1

clean:
	rm -f nvfoliod_bpf.o predictor_nvfoliod.o nvfoliod test_nvfoliod test_nvfoliod_asan bench_nvfoliod

distclean: clean
	rm -f vmlinux.h
