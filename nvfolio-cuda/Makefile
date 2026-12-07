# Isolated Makefile for nvfolio-cuda GPU/VRAM NVMe tiering sidecar.
# Default build uses O_DIRECT io_uring + pinned staging + CUDA streams/events.
# Optional compile-time GPUDirect Storage: make USE_CUFILE=1

.DELETE_ON_ERROR:

CUDA_PATH ?= /usr/local/cuda
CC ?= gcc
CXX ?= g++
AR ?= ar
NVCC ?= $(CUDA_PATH)/bin/nvcc
USE_CUFILE ?= 0

WARN_FLAGS := -Wall -Wextra -Werror -std=gnu11 -pthread
CFLAGS ?= -O2 -g $(WARN_FLAGS) -I.. -I$(CUDA_PATH)/include -MMD -MP
NVCC_FLAGS ?= -O2 -lineinfo -Xcompiler -Wall,-Wextra -I.. -I$(CUDA_PATH)/include

ifeq ($(USE_CUFILE),1)
  CUFILE_CFLAGS := -DNVFOLIO_CUDA_USE_CUFILE=1
  CUFILE_NVCC_FLAGS := -DNVFOLIO_CUDA_USE_CUFILE=1
  CUFILE_LDFLAGS := -lcufile -lcuda
else
  CUFILE_CFLAGS :=
  CUFILE_NVCC_FLAGS :=
  CUFILE_LDFLAGS :=
endif

LDFLAGS := -L$(CUDA_PATH)/lib64 -Xlinker -rpath,$(CUDA_PATH)/lib64 -lcudart $(CUFILE_LDFLAGS) -lpthread

IO_ENGINE_SRC := ../io_engine.c
IO_ENGINE_HDR := ../io_engine.h
IO_ENGINE_OBJ := io_engine_cuda.o

.PHONY: all check-cxx17 clean

all: libnvfolio_cuda.a test_nvfolio_cuda

$(IO_ENGINE_OBJ): $(IO_ENGINE_SRC) $(IO_ENGINE_HDR)
	$(CC) $(CFLAGS) -c $(IO_ENGINE_SRC) -o $@

nvfolio_cuda.o: nvfolio_cuda.c nvfolio_cuda.h $(IO_ENGINE_HDR)
	$(CC) $(CFLAGS) $(CUFILE_CFLAGS) -c nvfolio_cuda.c -o $@

nvfolio_cuda_test.o: nvfolio_cuda.c nvfolio_cuda.h $(IO_ENGINE_HDR)
	$(CC) $(CFLAGS) $(CUFILE_CFLAGS) -DNVFOLIO_TEST_HOOKS=1 -c nvfolio_cuda.c -o $@

libnvfolio_cuda.a: nvfolio_cuda.o $(IO_ENGINE_OBJ)
	$(AR) rcs $@ $^

test_nvfolio_cuda: test_nvfolio_cuda.cu nvfolio_cuda.h nvfolio_cuda_test.o $(IO_ENGINE_OBJ)
	$(NVCC) $(NVCC_FLAGS) $(CUFILE_NVCC_FLAGS) -DNVFOLIO_TEST_HOOKS=1 test_nvfolio_cuda.cu nvfolio_cuda_test.o $(IO_ENGINE_OBJ) \
		-o $@ $(LDFLAGS)

check-cxx17: nvfolio_cuda.h $(IO_ENGINE_HDR)
	$(CXX) -std=c++17 -Wall -Wextra -Werror -fsyntax-only -I$(CUDA_PATH)/include -I.. -x c++ nvfolio_cuda.h

clean:
	rm -f $(IO_ENGINE_OBJ) nvfolio_cuda.o nvfolio_cuda_test.o *.d libnvfolio_cuda.a test_nvfolio_cuda

-include $(IO_ENGINE_OBJ:.o=.d) nvfolio_cuda.d nvfolio_cuda_test.d
