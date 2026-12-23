#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- Common Term & Allocation Helpers ---------------- */

static size_t dfm_effective_stack_size(size_t requested) {
    size_t sz = requested;
#ifdef PTHREAD_STACK_MIN
    long min_stack = (long)PTHREAD_STACK_MIN;
    if (min_stack > 0 && sz < (size_t)min_stack) {
        sz = (size_t)min_stack;
    }
#endif
#ifdef _SC_THREAD_STACK_MIN
    long dyn_min = sysconf(_SC_THREAD_STACK_MIN);
    if (dyn_min > 0 && sz < (size_t)dyn_min) {
        sz = (size_t)dyn_min;
    }
#endif
    long pg = sysconf(_SC_PAGESIZE);
    if (pg > 0) {
        size_t page = (size_t)pg;
        size_t rem = sz % page;
        if (rem != 0 && sz <= SIZE_MAX - (page - rem)) {
            sz += page - rem;
        }
    }
    return sz;
}

static ERL_NIF_TERM make_bin_len(ErlNifEnv *env, const char *s, size_t len) {
    ERL_NIF_TERM term = 0;
    unsigned char *buf = enif_make_new_binary(env, len, &term);
    if (buf && len > 0) {
        memcpy(buf, s, len);
    }
    return term;
}

static ERL_NIF_TERM make_cstr_binary(ErlNifEnv *env, const char *s) {
    return make_bin_len(env, s ? s : "", s ? strlen(s) : 0);
}

static ERL_NIF_TERM make_error_binary(ErlNifEnv *env, const char *msg) {
    return enif_make_tuple2(env, g_atoms.error, make_cstr_binary(env, msg));
}

static ERL_NIF_TERM make_error_tagged(ErlNifEnv *env, ERL_NIF_TERM tag, ERL_NIF_TERM detail) {
    return enif_make_tuple2(env, g_atoms.error, enif_make_tuple2(env, tag, detail));
}

static ERL_NIF_TERM make_oom_error(ErlNifEnv *env, int hard, int64_t needed) {
    return make_error_tagged(
        env,
        hard ? g_atoms.oom_hard : g_atoms.oom_retry,
        enif_make_int64(env, needed)
    );
}

/* Copies an Erlang binary into a NUL-terminated C string; rejects embedded NUL bytes via *badarg_out. */
static char *bin_to_cstr(const ErlNifBinary *bin, int *badarg_out) {
    if (badarg_out) *badarg_out = 0;
    if (bin->size > 0 && memchr(bin->data, '\0', bin->size) != NULL) {
        if (badarg_out) *badarg_out = 1;
        return NULL;
    }
    char *s = (char *)malloc(bin->size + 1);
    if (!s) {
        return NULL;
    }
    if (bin->size > 0) {
        memcpy(s, bin->data, bin->size);
    }
    s[bin->size] = '\0';
    return s;
}

static int parse_dims_tuple(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    int64_t *stack_buf,
    int stack_cap,
    int extra_slots,
    int64_t **out_ptr,
    int64_t *out_len
) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    if (!enif_get_tuple(env, term, &arity, &elems)) {
        return 0;
    }
    int total_slots = arity + extra_slots;
    if (total_slots == 0) {
        *out_ptr = NULL;
        *out_len = 0;
        return 1;
    }
    int64_t *buf = stack_buf;
    if (total_slots > stack_cap) {
        buf = (int64_t *)malloc((size_t)total_slots * sizeof(int64_t));
        if (!buf) {
            return -1;
        }
    }
    for (int i = 0; i < arity; i++) {
        ErlNifSInt64 v = 0;
        if (!enif_get_int64(env, elems[i], &v)) {
            if (buf != stack_buf) free(buf);
            return 0;
        }
        buf[i] = (int64_t)v;
    }
    for (int i = arity; i < total_slots; i++) {
        buf[i] = 0;
    }
    *out_ptr = buf;
    *out_len = (int64_t)arity;
    return 1;
}

static int parse_cpu_ctx_opt(ErlNifEnv *env, ERL_NIF_TERM term, uint64_t *out_addr) {
    if (enif_is_identical(term, g_atoms.nil)) {
        *out_addr = 0;
        return 1;
    }
    DfmCpuCtx *ctx = NULL;
    if (enif_get_resource(env, term, DFM_CPU_CTX_TYPE, (void **)&ctx) && ctx != NULL && ctx->ctx_addr != 0) {
        *out_addr = ctx->ctx_addr;
        return 1;
    }
    return 0;
}
