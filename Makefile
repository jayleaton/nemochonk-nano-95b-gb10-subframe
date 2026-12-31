ZIG ?= zig
NVCC ?= /usr/local/cuda/bin/nvcc
SM ?= 121
OPTIMIZE ?= ReleaseFast
LIB := libnemochonk_nano_subframe.so

.PHONY: all clean check-abi

all: $(LIB)

$(LIB): build.zig $(wildcard src/*.zig src/kernels/*.cu src/kernels/*.cuh) include/subframe_core.h
	$(ZIG) build -Dsm=$(SM) -Dnvcc=$(NVCC) -Doptimize=$(OPTIMIZE)
	cp zig-out/lib/$(LIB) $(LIB)

check-abi: $(LIB)
	subframe check-abi --manifest subframe.toml --core ./$(LIB) --json

clean:
	rm -rf zig-out .zig-cache $(LIB)
