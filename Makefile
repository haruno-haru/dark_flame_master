PRIV_DIR := $(MIX_APP_PATH)/priv
NIF_SO := $(PRIV_DIR)/dfm_nif.so

ifeq ($(strip $(CC)),)
CC := cc
endif

ifeq ($(strip $(CFLAGS)),)
CFLAGS := -O3
endif
CFLAGS += -std=gnu11 -fPIC -Wall -Wextra -Wno-unused-parameter -I"$(ERTS_INCLUDE_DIR)"

ifeq ($(strip $(TARGET_OS)),)
  ifneq ($(findstring darwin,$(CC_PRECOMPILER_CURRENT_TARGET)),)
    TARGET_OS := darwin
  else ifneq ($(findstring linux,$(CC_PRECOMPILER_CURRENT_TARGET)),)
    TARGET_OS := linux
  else
    TARGET_OS := $(shell uname -s)
  endif
endif

ifneq ($(filter Darwin darwin,$(TARGET_OS)),)
  ifeq ($(strip $(MACOSX_DEPLOYMENT_TARGET)),)
    CFLAGS += -mmacosx-version-min=12.0
  endif
  LDFLAGS += -dynamiclib -undefined dynamic_lookup -lpthread
else
  LDFLAGS += -shared -ldl -lpthread
endif

.PHONY: all clean

all: $(NIF_SO)
	@:

$(PRIV_DIR):
	mkdir -p $(PRIV_DIR)

$(NIF_SO): c_src/dfm_nif.c | $(PRIV_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f $(NIF_SO)
