# Environment variables (optional):
#   MIX_APP_PATH                  Elixir build app path (defaults to .)
#   PRIV_DIR                      output directory (defaults to $(MIX_APP_PATH)/priv)
#   ERTS_INCLUDE_DIR              override Erlang ERTS include path
#   ERL_CFLAGS                    optional Erlang include flags (e.g. Nerves/Buildroot)
#   CROSSCOMPILE                  optional cross-compiler prefix (e.g. aarch64-linux-gnu-)
#   CC_PRECOMPILER_CURRENT_TARGET precompiler target triple when cross-building
#   DFM_METAL4                    native Apple Metal 4 bridge: auto (default), 1, or 0

MIX_APP_PATH ?= .
PRIV_DIR ?= $(MIX_APP_PATH)/priv
NIF_SO = $(PRIV_DIR)/dfm_nif.so
SRC = c_src/dfm_nif.c
NIF_INC_DIR = c_src/nif
NIF_INCS = $(addprefix $(NIF_INC_DIR)/,m4_shim.inc config.inc atoms.inc state.inc term.inc loader.inc gpu_sync.inc gpu_pool.inc gpu_backing.inc gpu_stream.inc lifecycle.inc runtime_lock.inc cpu_affinity.inc gpu_init.inc cpu_exec.inc dlpack_core.inc gpu_exec_invoke.inc gpu_exec_m4.inc gpu_exec_job.inc nif_gpu_buf.inc nif_gpu_file_loader.inc tiered_table.inc tiered_slab.inc tiered_async.inc nif_gpu_invoke.inc nif_gpu_m4.inc nif_gpu_jit.inc nif_pointer.inc nif_dlpack.inc test_teardown.inc)
HEADERS = c_src/dfm_dlpack_abi.h c_src/dfm_standalone_verify.h c_src/dfm_metal4_bridge.h
DFM_METAL4 ?= auto
M4_BUILD_DIR = $(MIX_APP_PATH)/dfm_m4_build
M4_METAL_DIR = c_src/metal4
M4_METAL_HDR = $(M4_METAL_DIR)/dfm_m4_common.h
M4_METAL_SRCS = $(addprefix $(M4_METAL_DIR)/,qmm_gemv.metal qmm_nax.metal mxfp4.metal gemm.metal norm_rope.metal flash_decode.metal flash_prefill.metal elementwise.metal indexing_reduce.metal recurrent.metal moe.metal lm_head_shortlist.metal)
M4_OBJC_SRC = c_src/dfm_metal4_bridge.m
M4_BRIDGE_INC = c_src/metal4_bridge/mtl4_queue.inc c_src/metal4_bridge/readonly_verify.inc
M4_VALIDATE_DIR = c_src/metal4_validate
M4_VALIDATE_INC = c_src/dfm_metal4_plan_validate.inc $(addprefix $(M4_VALIDATE_DIR)/,kernel_names.inc kernel_meta.inc ranges.inc params_gemm_quant.inc params_attention.inc params_kv_qkv.inc params_moe.inc params_norm_recurrence.inc params_elementwise.inc jit_validate.inc)
M4_AIRS = $(patsubst $(M4_METAL_DIR)/%.metal,$(M4_BUILD_DIR)/%.air,$(M4_METAL_SRCS))
M4_DEPS = $(M4_AIRS:.air=.d)
M4_METAL_FLAGS = -std=metal4.0 -O2 -fno-fast-math -I $(M4_METAL_DIR)
M4_METALLIB = $(M4_BUILD_DIR)/dfm_metal4.metallib
M41_METAL_SRCS = $(addprefix $(M4_METAL_DIR)/,matmul2d_v2.metal)
M41_AIRS = $(patsubst $(M4_METAL_DIR)/%.metal,$(M4_BUILD_DIR)/%.air,$(M41_METAL_SRCS))
M41_DEPS = $(M41_AIRS:.air=.d)
M41_METAL_FLAGS = -std=metal4.1 -mmacosx-version-min=27.0 -O2 -fno-fast-math -I $(M4_METAL_DIR)
M41_METALLIB = $(M4_BUILD_DIR)/dfm_metal41.metallib
M4_OBJ = $(M4_BUILD_DIR)/dfm_metal4_bridge.o
M4_CONFIG_STAMP = $(M4_BUILD_DIR)/.build_config

.DEFAULT_GOAL := all

CROSS_PREFIX := $(strip $(CROSSCOMPILE))
NEED_CROSS_CC :=
ifeq ($(origin CC),default)
  NEED_CROSS_CC := 1
else ifeq ($(strip $(CC)),)
  NEED_CROSS_CC := 1
endif
ifneq ($(CROSS_PREFIX),)
  ifdef NEED_CROSS_CC
    ifneq ($(filter %-,$(CROSS_PREFIX)),)
      CC := $(CROSS_PREFIX)gcc
    else
      CC := $(CROSS_PREFIX)-gcc
    endif
  endif
endif

TARGET_TRIPLE := $(shell printf '%s' "$(CC_PRECOMPILER_CURRENT_TARGET)" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')
ifeq ($(TARGET_TRIPLE),)
  TARGET_TRIPLE := $(shell $(CC) -dumpmachine 2>/dev/null | tr '[:upper:]' '[:lower:]')
endif

ifeq ($(strip $(TARGET_OS)),)
  ifneq ($(findstring darwin,$(TARGET_TRIPLE)),)
    TARGET_OS := Darwin
  else ifneq ($(findstring linux,$(TARGET_TRIPLE)),)
    TARGET_OS := Linux
  else ifneq ($(CROSS_PREFIX),)
    TARGET_OS := Linux
  else
    TARGET_OS := $(shell uname -s)
  endif
endif

ifeq ($(strip $(TARGET_ARCH)),)
  ifneq ($(strip $(TARGET_TRIPLE)),)
    TARGET_ARCH := $(TARGET_TRIPLE)
  else
    TARGET_ARCH := $(shell uname -m | tr '[:upper:]' '[:lower:]')
  endif
endif

ERTS_CFLAGS :=
ifneq ($(strip $(ERL_CFLAGS)),)
  ERTS_CFLAGS := $(ERL_CFLAGS)
else ifneq ($(strip $(ERTS_INCLUDE_DIR)),)
  ERTS_CFLAGS := -I"$(ERTS_INCLUDE_DIR)"
else
  ERTS_INCLUDE_DIR = $(shell erl -noshell -eval 'io:format("~ts/erts-~ts/include", [code:root_dir(), erlang:system_info(version)]), halt().')
  ERTS_CFLAGS = -I"$(ERTS_INCLUDE_DIR)"
endif

NIF_CFLAGS = -fPIC -fvisibility=hidden -std=gnu11 -Wall -Wextra -Wno-unused-parameter $(ERTS_CFLAGS)

ifdef DEBUG
  NIF_CFLAGS += -g
else
  NIF_CFLAGS += -O3
endif

DFM_METAL4_ENABLED := 0
M4_DEV_DIR :=
DFM_METAL41_ENABLED := 0
M41_DEV_DIR :=

ifneq ($(filter Darwin darwin,$(TARGET_OS)),)
  NIF_LDFLAGS = -dynamiclib -undefined dynamic_lookup
  NIF_LDLIBS =
  ifneq ($(or $(findstring arm64,$(TARGET_ARCH)),$(findstring aarch64,$(TARGET_ARCH))),)
    ifneq ($(strip $(DFM_METAL4)),0)
      ifneq ($(strip $(MAKECMDGOALS)),clean)
        M4_DEV_DIR := $(shell sh c_src/metal4/probe_toolchain.sh)
        ifneq ($(strip $(M4_DEV_DIR)),)
          DFM_METAL4_ENABLED := 1
          M41_DEV_DIR := $(shell sh c_src/metal4/probe_toolchain.sh --metal41)
          ifneq ($(strip $(M41_DEV_DIR)),)
            DFM_METAL41_ENABLED := 1
          endif
        else ifeq ($(strip $(DFM_METAL4)),1)
          $(error DFM_METAL4=1 requested, but Xcode Metal 4.0 toolchain (-std=metal4.0 + MetalPerformancePrimitives) was not found)
        endif
      endif
    endif
  endif
else
  NIF_LDFLAGS = -shared -pthread
  ifneq ($(filter Linux linux,$(TARGET_OS)),)
    ifneq ($(or $(findstring aarch64,$(TARGET_ARCH)),$(findstring arm64,$(TARGET_ARCH)),$(findstring x86_64,$(TARGET_ARCH)),$(findstring amd64,$(TARGET_ARCH)),$(findstring riscv64,$(TARGET_ARCH))),)
      NIF_LDFLAGS += -Wl,-z,max-page-size=65536
    endif
  endif
  NIF_LDLIBS = -ldl -lpthread
endif

ifeq ($(DFM_METAL4_ENABLED),1)
  NIF_CFLAGS += -DDFM_METAL4_BRIDGE=1
  NIF_LDLIBS += -framework Metal -framework Foundation -framework CoreFoundation -framework IOKit
  M4_OBJC_CFLAGS = -fPIC -fvisibility=hidden -fobjc-arc -Wall -Wextra -Werror -Werror=unguarded-availability-new -Wno-unused-parameter
  ifdef DEBUG
    M4_OBJC_CFLAGS += -g
  else
    M4_OBJC_CFLAGS += -O3
  endif
  ifeq ($(M4_DEV_DIR),DEFAULT)
    M4_XCRUN = env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx
  else
    M4_XCRUN = env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$(M4_DEV_DIR)" xcrun -sdk macosx
  endif
  ifeq ($(DFM_METAL41_ENABLED),1)
    NIF_CFLAGS += -DDFM_METAL41_ENABLED=1
    M4_OBJC_CFLAGS += -DDFM_METAL41_ENABLED=1
    ifeq ($(M41_DEV_DIR),DEFAULT)
      M41_XCRUN = env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx
    else
      M41_XCRUN = env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$(M41_DEV_DIR)" xcrun -sdk macosx
    endif
  endif
endif

ifeq ($(DFM_METAL4_ENABLED),1)
  M4_METAL_VER := $(shell $(M4_XCRUN) metal --version 2>/dev/null | head -n 1 | tr '[:space:]' '_')
else
  M4_METAL_VER := none
endif
ifneq ($(strip $(MAKECMDGOALS)),clean)
  M4_BRIDGE_ABI := $(shell awk '$$1 == "\043define" && $$2 == "DFM_M4_BRIDGE_ABI" {print $$3; exit}' c_src/dfm_metal4_bridge.h 2>/dev/null || echo 0)
else
  M4_BRIDGE_ABI := 0
endif
M4_CONFIG_VAL := enabled=$(DFM_METAL4_ENABLED)|m41=$(DFM_METAL41_ENABLED)|abi=$(M4_BRIDGE_ABI)|os=$(TARGET_OS)|arch=$(TARGET_ARCH)|debug=$(if $(DEBUG),1,0)|dev=$(M4_DEV_DIR)|m41dev=$(M41_DEV_DIR)|metal=$(M4_METAL_VER)|m4srcs=$(M4_METAL_SRCS)|m4flags=$(M4_METAL_FLAGS)|m41srcs=$(M41_METAL_SRCS)|m41flags=$(M41_METAL_FLAGS)|cc=$(CC)|cpp=$(CPPFLAGS)|ncf=$(NIF_CFLAGS)|cf=$(CFLAGS)|m4cf=$(M4_OBJC_CFLAGS)|nld=$(NIF_LDFLAGS)|ld=$(LDFLAGS)|nlib=$(NIF_LDLIBS)|lib=$(LDLIBS)
M4_CONFIG_SAFE := $(strip $(subst ',_,$(subst ",_,$(M4_CONFIG_VAL))))
M4_CONFIG_CUR := $(if $(filter clean,$(MAKECMDGOALS)),,$(shell cat "$(M4_CONFIG_STAMP)" 2>/dev/null || true))
ifneq ($(M4_CONFIG_CUR),$(M4_CONFIG_SAFE))
  M4_CONFIG_FORCE_DEP := .m4_config_force
else
  M4_CONFIG_FORCE_DEP :=
endif

.PHONY: all clean lint-metal4-abi lint-metal4-air test-c-validate test-c-nif-sanitizers .m4_config_force

.m4_config_force:
	@:

$(M4_CONFIG_STAMP): $(M4_CONFIG_FORCE_DEP)
	@ mkdir -p "$(M4_BUILD_DIR)"
	@ tmp="$(M4_CONFIG_STAMP).tmp.$$$$" && printf '%s\n' '$(M4_CONFIG_SAFE)' > "$$tmp" && mv -f "$$tmp" "$(M4_CONFIG_STAMP)"

all: $(NIF_SO)
	@:

ifeq ($(DFM_METAL4_ENABLED),1)
$(M4_AIRS): $(M4_BUILD_DIR)/%.air: $(M4_METAL_DIR)/%.metal $(M4_METAL_HDR) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(M4_BUILD_DIR)"
	$(M4_XCRUN) metal $(M4_METAL_FLAGS) -MMD -MP -MF "$(@:.air=.d)" -c "$<" -o "$@"

$(M4_METALLIB): $(M4_AIRS) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(M4_BUILD_DIR)"
	$(M4_XCRUN) metallib $(foreach f,$(M4_AIRS),"$(f)") -o "$@"

-include $(M4_DEPS)

M41_EMBED_DEP :=
M41_EMBED_LDFLAG :=
ifeq ($(DFM_METAL41_ENABLED),1)
ifneq ($(strip $(M41_METAL_SRCS)),)
M41_EMBED_DEP := $(M41_METALLIB)
M41_EMBED_LDFLAG := -Wl,-sectcreate,__DATA,__dfm_m41lib,"$(M41_METALLIB)"

$(M41_AIRS): $(M4_BUILD_DIR)/%.air: $(M4_METAL_DIR)/%.metal $(M4_METAL_HDR) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(M4_BUILD_DIR)"
	$(M41_XCRUN) metal $(M41_METAL_FLAGS) -MMD -MP -MF "$(@:.air=.d)" -c "$<" -o "$@"

$(M41_METALLIB): $(M41_AIRS) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(M4_BUILD_DIR)"
	$(M41_XCRUN) metallib $(foreach f,$(M41_AIRS),"$(f)") -o "$@"

-include $(M41_DEPS)
endif
endif

$(M4_OBJ): $(M4_OBJC_SRC) $(M4_BRIDGE_INC) $(M4_VALIDATE_INC) c_src/dfm_metal4_bridge.h $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(M4_BUILD_DIR)"
	$(CC) $(CPPFLAGS) $(M4_OBJC_CFLAGS) $(CFLAGS) -c "$(M4_OBJC_SRC)" -o "$(M4_OBJ)"

$(NIF_SO): $(SRC) $(NIF_INCS) $(HEADERS) $(M4_OBJ) $(M4_METALLIB) $(M41_EMBED_DEP) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(PRIV_DIR)"
	$(CC) $(CPPFLAGS) $(NIF_CFLAGS) $(CFLAGS) $(NIF_LDFLAGS) $(LDFLAGS) -Wl,-sectcreate,__DATA,__dfm_m4lib,"$(M4_METALLIB)" $(M41_EMBED_LDFLAG) -o "$(NIF_SO)" "$(SRC)" "$(M4_OBJ)" $(NIF_LDLIBS) $(LDLIBS)
else
$(NIF_SO): $(SRC) $(NIF_INCS) $(HEADERS) $(M4_CONFIG_STAMP) $(M4_CONFIG_FORCE_DEP) Makefile
	@ mkdir -p "$(PRIV_DIR)"
	$(CC) $(CPPFLAGS) $(NIF_CFLAGS) $(CFLAGS) $(NIF_LDFLAGS) $(LDFLAGS) -o "$(NIF_SO)" "$(SRC)" $(NIF_LDLIBS) $(LDLIBS)
endif

HOST_CC ?= $(if $(CROSS_PREFIX),cc,$(CC))

lint-metal4-abi:
	@python3 scripts/check_metal4_abi_sync.py --verbose

lint-metal4-air:
	@python3 scripts/check_metal4_air.py --verbose

test-c-validate: c_src/dfm_metal4_bridge.h $(M4_VALIDATE_INC) c_src/metal4_bridge/readonly_verify.inc test/c_src/dfm_metal4_validate_test.c test/c_src/dfm_metal4_readonly_verify_test.c
	@set -eu; \
	tmp=$$(mktemp -d /tmp/dfm_m4_val.XXXXXX); \
	trap 'rm -rf "$$tmp"' EXIT; \
	san_cc="$(HOST_CC)"; \
	if [ "$$san_cc" = "cc" ] && command -v clang >/dev/null 2>&1; then san_cc="clang"; fi; \
	run_cc() { \
	  case "$$san_cc" in \
	    */*) if [ -x "$$san_cc" ]; then "$$san_cc" "$$@"; else $$san_cc "$$@"; fi ;; \
	    *) $$san_cc "$$@" ;; \
	  esac; \
	}; \
	echo "==> Pure-C11 Metal 4 plan validator & 20K mixed built-in+JIT fuzzer (ASan+UBSan)"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  test/c_src/dfm_metal4_validate_test.c -o "$$tmp/dfm_m4_validate_asan"; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_m4_validate_asan"; \
	echo "==> Pure-C11 Metal 4 read-only input span verifier (ASan+UBSan)"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  test/c_src/dfm_metal4_readonly_verify_test.c -o "$$tmp/dfm_m4_ro_verify_asan"; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_m4_ro_verify_asan"

test-c-nif-sanitizers: $(SRC) $(NIF_INCS) $(HEADERS) $(M4_VALIDATE_INC) c_src/metal4_bridge/readonly_verify.inc test/c_src/dfm_nif_safety_test.c test/c_src/dfm_metal4_validate_test.c test/c_src/dfm_metal4_readonly_verify_test.c test/c_src/erl_nif.h
	@set -eu; \
	tmp=$$(mktemp -d /tmp/dfm_nif_san.XXXXXX); \
	trap 'rm -rf "$$tmp"' EXIT; \
	san_cc="$(HOST_CC)"; \
	if [ "$$san_cc" = "cc" ] && command -v clang >/dev/null 2>&1; then san_cc="clang"; fi; \
	run_cc() { \
	  case "$$san_cc" in \
	    */*) if [ -x "$$san_cc" ]; then "$$san_cc" "$$@"; else $$san_cc "$$@"; fi ;; \
	    *) $$san_cc "$$@" ;; \
	  esac; \
	}; \
	echo "==> [1/5] C11 ASan+UBSan NIF safety harness"; \
	run_cc -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c \
	  -o "$$tmp/dfm_safety_asan" -lpthread -ldl; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_safety_asan"; \
	echo "==> [2/5] C11 TSan NIF safety harness"; \
	run_cc -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=thread \
	  -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c \
	  -o "$$tmp/dfm_safety_tsan" -lpthread -ldl; \
	"$$tmp/dfm_safety_tsan"; \
	echo "==> [3/5] Leak check"; \
	case "$(TARGET_OS)" in \
	  Darwin|darwin) \
	    if command -v leaks >/dev/null 2>&1; then \
	      run_cc -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	        -O1 -g -fno-omit-frame-pointer \
	        -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c \
	        -o "$$tmp/dfm_safety_leaks" -lpthread -ldl; \
	      leaks --atExit -- "$$tmp/dfm_safety_leaks"; \
	    else \
	      echo "  (macOS leaks not found; skipped)"; \
	    fi ;; \
	  *) \
	    echo "  (macOS leaks not applicable; covered by LSan in ASan on Linux)" ;; \
	esac; \
	echo "==> [4/5] Pure-C11 Metal 4 plan validator, readonly verifier & 20K malformed-POD fuzzer (ASan+UBSan)"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  test/c_src/dfm_metal4_validate_test.c -o "$$tmp/dfm_m4_validate_asan"; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_m4_validate_asan"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  test/c_src/dfm_metal4_readonly_verify_test.c -o "$$tmp/dfm_m4_ro_verify_asan"; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_m4_ro_verify_asan"; \
	echo "==> [5/5] Standalone pure-C11 leaf headers (-std=c11 -Wall -Wextra -Werror)"; \
	printf '%s\n' \
	  '#include "c_src/dfm_dlpack_abi.h"' \
	  'int main(void) { return (sizeof(DLManagedTensor) > 0 && sizeof(DLManagedTensorVersioned) > 0) ? 0 : 1; }' \
	  > "$$tmp/dlpack_abi_check.c"; \
	printf '%s\n' \
	  '#include "c_src/dfm_standalone_verify.h"' \
	  'int main(void) { return verify_binary_is_standalone("/nonexistent/dfm_test.so") ? 1 : 0; }' \
	  > "$$tmp/standalone_verify_check.c"; \
	printf '%s\n' \
	  '#include "c_src/dfm_metal4_bridge.h"' \
	  'int main(void) { return (sizeof(DfmM4PlanHdr) == 24 && sizeof(DfmM4Arg) == 24 && sizeof(DfmM4Cmd) == 504 && sizeof(DfmM4JitArgDesc) == 24 && sizeof(DfmM4JitKernelDesc) == 360) ? 0 : 1; }' \
	  > "$$tmp/metal4_bridge_hdr_check.c"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  "$$tmp/dlpack_abi_check.c" -o "$$tmp/dlpack_abi_check_bare"; \
	"$$tmp/dlpack_abi_check_bare"; \
	run_cc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -I. \
	  "$$tmp/dlpack_abi_check.c" -o "$$tmp/dlpack_abi_check_posix"; \
	"$$tmp/dlpack_abi_check_posix"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  "$$tmp/standalone_verify_check.c" -o "$$tmp/standalone_verify_check_bare"; \
	"$$tmp/standalone_verify_check_bare"; \
	run_cc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -I. \
	  "$$tmp/standalone_verify_check.c" -o "$$tmp/standalone_verify_check_posix"; \
	"$$tmp/standalone_verify_check_posix"; \
	run_cc -std=c11 -Wall -Wextra -Werror -I. \
	  "$$tmp/metal4_bridge_hdr_check.c" -o "$$tmp/metal4_bridge_hdr_bare"; \
	"$$tmp/metal4_bridge_hdr_bare"; \
	run_cc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -I. \
	  "$$tmp/metal4_bridge_hdr_check.c" -o "$$tmp/metal4_bridge_hdr_posix"; \
	"$$tmp/metal4_bridge_hdr_posix"; \
	echo "ALL C11 NIF SANITIZER & HEADER CHECKS PASSED"

clean:
	rm -f "$(NIF_SO)"
	rm -rf "$(M4_BUILD_DIR)"
