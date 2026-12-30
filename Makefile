CC := gcc
ROCM_PATH ?= /opt/rocm
HIPCC := $(ROCM_PATH)/bin/hipcc
GPU_ARCH ?= $(shell $(ROCM_PATH)/bin/rocm_agent_enumerator 2>/dev/null | grep -v gfx000 | head -n1)
COMPAT := compat/cuda_runtime.h compat/cub/cub.cuh
# compat/ shadows <cuda_runtime.h> and <cub/cub.cuh>, so it must come first.
# ROCm 10.2 miscompiles loads of struct fields that sit next to byte fields when
# loop strength reduction runs: see scripts/check_smem.py, which guards the build.
MISCOMPILE_FIX ?= -Xoffload-linker -mllvm=-disable-lsr
HIPCC_FLAGS := -x hip -std=c++17 -mavx2 --offload-arch=$(GPU_ARCH) -Icompat -Wno-unused-value $(MISCOMPILE_FIX)

LINKER_OBJS := build/gpu_linker.o build/gpu_linker_prims.o
OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o $(LINKER_OBJS)

all: build/gpucc build/gpucc-client build/gpuld

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh $(COMPAT) src/compiler_api.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh src/num_parse.cuh src/frontend_api.hpp | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh $(COMPAT) src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_init_list.cuh src/gpu_static_eval.cuh src/gpu_func_codegen.cuh src/gpu_fc_wide.cuh src/gpu_fc_builtins.cuh src/gpu_fc_vector.cuh src/gpu_f80.cuh src/gpu_elf.cuh | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh $(COMPAT) src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_init_list.cuh src/gpu_static_eval.cuh src/gpu_func_codegen.cuh src/gpu_fc_wide.cuh src/gpu_fc_builtins.cuh src/gpu_fc_vector.cuh src/gpu_f80.cuh src/gpu_ir.cuh src/gpu_parse_lean.cuh src/gpu_elf.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

build/main.o: src/main.cu src/common.cuh $(COMPAT) src/compiler_api.hpp src/frontend_api.hpp src/host_vfs.hpp src/host_source.hpp src/host_gpu_lock.hpp src/num_parse.cuh src/gpu_linker.hpp | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

build/gpu_linker.o: src/gpu_linker.cu src/gpu_linker.cuh src/gpu_linker.hpp src/gpu_linker_prims.hpp src/host_link_inputs.hpp src/host_inflate.hpp $(COMPAT) | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

build/gpu_linker_prims.o: src/gpu_linker_prims.cu src/gpu_linker_prims.hpp $(COMPAT) | build
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o $@

# The linker alone, for tests: takes the link arguments of cc.
build/gpuld: src/gpu_linker_main.cu src/gpu_linker.hpp src/host_gpu_lock.hpp $(LINKER_OBJS)
	$(HIPCC) -O2 $(HIPCC_FLAGS) -c $< -o build/gpu_linker_main.o
	$(HIPCC) --offload-arch=$(GPU_ARCH) build/gpu_linker_main.o $(LINKER_OBJS) -o $@
	python3 scripts/check_smem.py $@ || { mv $@ $@.miscompiled; exit 1; }

build/gpucc: $(OBJS)
	$(HIPCC) --offload-arch=$(GPU_ARCH) $(OBJS) -o $@
	python3 scripts/check_smem.py $@ || { mv $@ $@.miscompiled; exit 1; }

test: all
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> Running regression programs..."
	./scripts/smoke.sh
	./scripts/regress.sh
	@echo "==> Running preprocessor and lexer tests..."
	./scripts/frontend_test.py
	@echo "==> Running linker tests..."
	./scripts/linker_test.sh build/gpuld
	@echo "==> All test suites passed!"

# Needs scripts/fetch_benchmarks.sh to have downloaded the sources.
test-real: all
	./scripts/real_world.sh build/gpucc


clean:
	rm -f build/*.o build/gpucc build/gpucc-client build/gpuld build/test_*

.PHONY: all test test-real clean
