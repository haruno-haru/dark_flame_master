#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static int parse_cpu_ids_opt(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    const uint8_t **out_bytes,
    size_t *out_len
) {
    if (enif_is_identical(term, g_atoms.nil)) {
        *out_bytes = NULL;
        *out_len = 0;
        return 1;
    }
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, term, &bin) || (bin.size % 4) != 0 ||
        bin.size > (size_t)65536u * 4u) {
        return 0;
    }
    size_t count = bin.size / 4;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bin.data[i * 4]
            | ((uint32_t)bin.data[i * 4 + 1] << 8)
            | ((uint32_t)bin.data[i * 4 + 2] << 16)
            | ((uint32_t)bin.data[i * 4 + 3] << 24);
        if (id > 65535u) {
            return 0;
        }
    }
    *out_bytes = (bin.size > 0) ? bin.data : NULL;
    *out_len = bin.size;
    return 1;
}

#if defined(__linux__)
typedef struct {
    cpu_set_t stack_orig;
    cpu_set_t *orig_set;
    size_t orig_size;
    int active;
} DfmSavedAffinity;

static int dfm_get_self_affinity(cpu_set_t *stack_buf, cpu_set_t **out_set, size_t *out_size) {
    int rc = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), stack_buf);
    if (rc == 0) {
        *out_set = stack_buf;
        *out_size = sizeof(cpu_set_t);
        return 0;
    }
    if (rc != EINVAL) return -1;
    size_t ncpus = (size_t)CPU_SETSIZE * 2;
    while (ncpus <= 65536) {
        cpu_set_t *dyn = CPU_ALLOC(ncpus);
        if (!dyn) return -1;
        size_t sz = CPU_ALLOC_SIZE(ncpus);
        rc = pthread_getaffinity_np(pthread_self(), sz, dyn);
        if (rc == 0) {
            *out_set = dyn;
            *out_size = sz;
            return 0;
        }
        CPU_FREE(dyn);
        if (rc != EINVAL) return -1;
        ncpus *= 2;
    }
    return -1;
}

static int dfm_build_cpuset_from_ids(
    const uint8_t *bytes,
    size_t len,
    cpu_set_t *stack_buf,
    cpu_set_t **out_set,
    size_t *out_size
) {
    if (!bytes || len == 0 || (len % 4) != 0) return -1;
    size_t count = len / 4;
    uint32_t max_cpu = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bytes[i * 4]
            | ((uint32_t)bytes[i * 4 + 1] << 8)
            | ((uint32_t)bytes[i * 4 + 2] << 16)
            | ((uint32_t)bytes[i * 4 + 3] << 24);
        if (id > 65535u) return -1;
        if (id > max_cpu) max_cpu = id;
    }
    size_t ncpus = (size_t)max_cpu + 1;
    cpu_set_t *set = NULL;
    size_t sz = 0;
    if (ncpus <= (size_t)CPU_SETSIZE) {
        set = stack_buf;
        sz = sizeof(cpu_set_t);
        CPU_ZERO(set);
    } else {
        set = CPU_ALLOC(ncpus);
        if (!set) return -1;
        sz = CPU_ALLOC_SIZE(ncpus);
        CPU_ZERO_S(sz, set);
    }
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bytes[i * 4]
            | ((uint32_t)bytes[i * 4 + 1] << 8)
            | ((uint32_t)bytes[i * 4 + 2] << 16)
            | ((uint32_t)bytes[i * 4 + 3] << 24);
        CPU_SET_S((size_t)id, sz, set);
    }
    *out_set = set;
    *out_size = sz;
    return 0;
}

static void dfm_apply_cpuset_bytes_self(const uint8_t *bytes, size_t len) {
    cpu_set_t stack_target;
    cpu_set_t *target = NULL;
    size_t target_sz = 0;
    if (dfm_build_cpuset_from_ids(bytes, len, &stack_target, &target, &target_sz) == 0) {
        (void)pthread_setaffinity_np(pthread_self(), target_sz, target);
        if (target != &stack_target) CPU_FREE(target);
    }
}

static void dfm_enter_cpu_affinity(const uint8_t *bytes, size_t len, DfmSavedAffinity *saved) {
    saved->orig_set = NULL;
    saved->orig_size = 0;
    saved->active = 0;
    if (!bytes || len == 0) return;

    cpu_set_t stack_target;
    cpu_set_t *target = NULL;
    size_t target_sz = 0;
    if (dfm_build_cpuset_from_ids(bytes, len, &stack_target, &target, &target_sz) != 0) {
        return;
    }

    if (dfm_get_self_affinity(&saved->stack_orig, &saved->orig_set, &saved->orig_size) == 0) {
        if (pthread_setaffinity_np(pthread_self(), target_sz, target) == 0) {
            saved->active = 1;
        } else {
            if (saved->orig_set != &saved->stack_orig) CPU_FREE(saved->orig_set);
            saved->orig_set = NULL;
            saved->orig_size = 0;
        }
    }

    if (target != &stack_target) CPU_FREE(target);
}

static void dfm_leave_cpu_affinity(DfmSavedAffinity *saved) {
    if (saved->active && saved->orig_set != NULL) {
        (void)pthread_setaffinity_np(pthread_self(), saved->orig_size, saved->orig_set);
    }
    if (saved->orig_set != NULL && saved->orig_set != &saved->stack_orig) {
        CPU_FREE(saved->orig_set);
    }
    saved->orig_set = NULL;
    saved->orig_size = 0;
    saved->active = 0;
}
#endif

static ERL_NIF_TERM nif_cpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    const uint8_t *aff_bytes = NULL;
    size_t aff_len = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !parse_cpu_ids_opt(env, argv[1], &aff_bytes, &aff_len)) {
        return enif_make_badarg(env);
    }

#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    dfm_enter_cpu_affinity(aff_bytes, aff_len, &saved_aff);
#else
    (void)aff_bytes;
    (void)aff_len;
#endif
    uint64_t ctx_addr = rt->cpu_ctx_create();
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
    if (ctx_addr == 0) {
        return make_error_binary(env, "failed to create persistent CPU DeviceContext");
    }

    DfmCpuCtx *c = (DfmCpuCtx *)enif_alloc_resource(DFM_CPU_CTX_TYPE, sizeof(DfmCpuCtx));
    if (!c) {
        rt->cpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "out of memory");
    }
    c->ctx_addr = ctx_addr;
    c->ctx_destroy = rt->cpu_ctx_destroy;

    ERL_NIF_TERM term = enif_make_resource(env, c);
    enif_release_resource(c);
    return enif_make_tuple2(env, g_atoms.ok, term);
}
