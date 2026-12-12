PRIV_DIR := $(MIX_APP_PATH)/priv
NIF_SO := $(PRIV_DIR)/dfm_nif.so

CC ?= cc
CFLAGS := -O3 -fPIC -Wall -Wextra -Wno-unused-parameter -I"$(ERTS_INCLUDE_DIR)"
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
	LDFLAGS := -dynamiclib -undefined dynamic_lookup -lpthread
else
	LDFLAGS := -shared -ldl -lpthread
endif

.PHONY: all clean

all: $(NIF_SO)

$(PRIV_DIR):
	mkdir -p $(PRIV_DIR)

$(NIF_SO): c_src/dfm_nif.c | $(PRIV_DIR)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f $(NIF_SO)
