# Environment variables (optional):
#   MIX_APP_PATH                  Elixir build app path (defaults to .)
#   PRIV_DIR                      output directory (defaults to $(MIX_APP_PATH)/priv)
#   ERTS_INCLUDE_DIR              override Erlang ERTS include path
#   ERL_CFLAGS                    optional Erlang include flags (e.g. Nerves/Buildroot)
#   CROSSCOMPILE                  optional cross-compiler prefix (e.g. aarch64-linux-gnu-)
#   CC_PRECOMPILER_CURRENT_TARGET precompiler target triple when cross-building

MIX_APP_PATH ?= .
PRIV_DIR ?= $(MIX_APP_PATH)/priv
NIF_SO = $(PRIV_DIR)/dfm_nif.so
SRC = c_src/dfm_nif.c
HEADERS = c_src/dfm_dlpack_abi.h c_src/dfm_standalone_verify.h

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

NIF_CFLAGS = -fPIC -std=gnu11 -Wall -Wextra -Wno-unused-parameter $(ERTS_CFLAGS)

ifdef DEBUG
  NIF_CFLAGS += -g
else
  NIF_CFLAGS += -O3
endif

ifneq ($(filter Darwin darwin,$(TARGET_OS)),)
  NIF_LDFLAGS = -dynamiclib -undefined dynamic_lookup
  NIF_LDLIBS =
else
  NIF_LDFLAGS = -shared -pthread
  ifneq ($(filter Linux linux,$(TARGET_OS)),)
    ifneq ($(or $(findstring aarch64,$(TARGET_ARCH)),$(findstring arm64,$(TARGET_ARCH)),$(findstring x86_64,$(TARGET_ARCH)),$(findstring amd64,$(TARGET_ARCH)),$(findstring riscv64,$(TARGET_ARCH))),)
      NIF_LDFLAGS += -Wl,-z,max-page-size=65536
    endif
  endif
  NIF_LDLIBS = -ldl -lpthread
endif

.PHONY: all clean test-c-nif-sanitizers

all: $(NIF_SO)
	@:

$(NIF_SO): $(SRC) $(HEADERS) Makefile
	@ mkdir -p "$(PRIV_DIR)"
	$(CC) $(CPPFLAGS) $(NIF_CFLAGS) $(CFLAGS) $(NIF_LDFLAGS) $(LDFLAGS) -o "$(NIF_SO)" "$(SRC)" $(NIF_LDLIBS) $(LDLIBS)

test-c-nif-sanitizers: $(SRC) $(HEADERS) test/c_src/dfm_nif_safety_test.c test/c_src/erl_nif.h
	@set -eu; \
	tmp=$$(mktemp -d /tmp/dfm_nif_san.XXXXXX); \
	trap 'rm -rf "$$tmp"' EXIT; \
	san_cc="$(CC)"; \
	if [ "$$san_cc" = "cc" ] && command -v clang >/dev/null 2>&1; then san_cc="clang"; fi; \
	run_cc() { \
	  case "$$san_cc" in \
	    */*) if [ -x "$$san_cc" ]; then "$$san_cc" "$$@"; else $$san_cc "$$@"; fi ;; \
	    *) $$san_cc "$$@" ;; \
	  esac; \
	}; \
	echo "==> [1/4] C11 ASan+UBSan NIF safety harness"; \
	run_cc -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	  -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c \
	  -o "$$tmp/dfm_safety_asan" -lpthread -ldl; \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/dfm_safety_asan"; \
	echo "==> [2/4] C11 TSan NIF safety harness"; \
	run_cc -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
	  -O1 -g -fno-omit-frame-pointer -fsanitize=thread \
	  -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c \
	  -o "$$tmp/dfm_safety_tsan" -lpthread -ldl; \
	"$$tmp/dfm_safety_tsan"; \
	echo "==> [3/4] Leak check"; \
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
	echo "==> [4/4] Standalone pure-C11 leaf headers (-std=c11 -Wall -Wextra -Werror)"; \
	printf '%s\n' \
	  '#include "c_src/dfm_dlpack_abi.h"' \
	  'int main(void) { return (sizeof(DLManagedTensor) > 0 && sizeof(DLManagedTensorVersioned) > 0) ? 0 : 1; }' \
	  > "$$tmp/dlpack_abi_check.c"; \
	printf '%s\n' \
	  '#include "c_src/dfm_standalone_verify.h"' \
	  'int main(void) { return verify_binary_is_standalone("/nonexistent/dfm_test.so") ? 1 : 0; }' \
	  > "$$tmp/standalone_verify_check.c"; \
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
	echo "ALL C11 NIF SANITIZER & HEADER CHECKS PASSED"

clean:
	rm -f "$(NIF_SO)"
