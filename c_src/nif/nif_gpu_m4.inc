#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static ERL_NIF_TERM nif_gpu_metal4_bridge_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argv;
    if (argc != 0) return enif_make_badarg(env);
    DfmRtState *rt_state = get_rt();
    DfmM4Info info;
    memset(&info, 0, sizeof(info));
    dfm_m4_call_global_info(&rt_state->m4_counters, &info);

    pthread_mutex_lock(&rt_state->lock);
    int ctx_state = rt_state->m4_ctx_state;
    int fast_nax = rt_state->m4_fast_nax_ok;
    int staged_w4 = rt_state->m4_staged_w4_ok;
    int prefill_nax = rt_state->m4_prefill_nax_ok;
    int jit_ok = rt_state->m4_jit_ok;
    uint32_t jit_lang = rt_state->m4_jit_lang;
    uint32_t api_ver = rt_state->m4_api_version;
    int apple11 = rt_state->m4_apple11;
    int metal41_ok = rt_state->m4_metal41_ok;
    uint32_t persistent_tg_128 = rt_state->m4_persistent_tg_128;
    uint32_t gpu_core_count = rt_state->m4_gpu_core_count;
    int shader_val = rt_state->m4_shader_validation;
    uint64_t ctx_reg_id = rt_state->m4_registry_id;
    char ctx_dev_name[128];
    char ctx_gpu_arch[64];
    char ctx_os_build[32];
    char ctx_reason[128];
    snprintf(ctx_dev_name, sizeof(ctx_dev_name), "%s", rt_state->m4_device_name);
    snprintf(ctx_gpu_arch, sizeof(ctx_gpu_arch), "%s", rt_state->m4_gpu_arch);
    snprintf(ctx_os_build, sizeof(ctx_os_build), "%s", rt_state->m4_os_build);
    snprintf(ctx_reason, sizeof(ctx_reason), "%s", rt_state->m4_ctx_reason);
    uint64_t res_bytes = 0u, res_cap = 0u, res_overflow = 0u;
    int have_res_cap = 0;
    for (size_t i = 0; i < rt_state->gpu_ctx_count; i++) {
        DfmGpuDevice *dev = rt_state->gpu_ctxs[i].dev;
        if (dev != NULL && dev->m4_ctx != NULL) {
            uint64_t b = 0u, c = 0u, ov = 0u;
            dfm_m4_call_residency_stats(dev->m4_ctx, &b, &c, &ov);
            res_bytes += b;
            res_overflow += ov;
            if (!have_res_cap) {
                res_cap = c;
                have_res_cap = 1;
            }
        }
    }
    pthread_mutex_unlock(&rt_state->lock);

    info.residency_bytes = res_bytes;
    info.residency_cap_bytes = res_cap;
    info.residency_overflow_count = res_overflow;

    if (ctx_state == 1) {
        info.context_ready = 1;
        info.fast_nax_ok = fast_nax;
        info.staged_w4_ok = staged_w4;
        info.prefill_nax_ok = prefill_nax;
        info.jit_ok = jit_ok;
        info.jit_lang = jit_lang;
        info.api_version = api_ver;
        info.apple11 = apple11;
        info.metal41_ok = metal41_ok;
        info.persistent_tg_128 = persistent_tg_128;
        info.gpu_core_count = gpu_core_count;
        info.shader_validation = (uint8_t)(shader_val ? 1u : 0u);
        if (ctx_reg_id != 0u) info.registry_id = ctx_reg_id;
        if (ctx_dev_name[0] != '\0') {
            snprintf(info.device_name, sizeof(info.device_name), "%s", ctx_dev_name);
        }
        if (ctx_gpu_arch[0] != '\0') {
            snprintf(info.gpu_arch, sizeof(info.gpu_arch), "%s", ctx_gpu_arch);
        }
        if (ctx_os_build[0] != '\0') {
            snprintf(info.os_build, sizeof(info.os_build), "%s", ctx_os_build);
        }
    } else if (ctx_state == -1) {
        info.enabled = 0;
        info.context_ready = 0;
        info.fast_nax_ok = 0;
        info.staged_w4_ok = 0;
        info.prefill_nax_ok = 0;
        info.jit_ok = 0;
        info.jit_lang = 0u;
        info.api_version = 0u;
        info.metal41_ok = 0;
        info.persistent_tg_128 = 0u;
        if (ctx_reason[0] != '\0') {
            snprintf(info.reason, sizeof(info.reason), "%s", ctx_reason);
        }
    }

    ERL_NIF_TERM keys[] = {
        g_atoms.k_compiled,
        g_atoms.k_available,
        g_atoms.k_enabled,
        g_atoms.k_apple10_nax,
        g_atoms.k_apple11,
        g_atoms.k_metal41_ok,
        g_atoms.k_persistent_tg_128,
        g_atoms.k_gpu_core_count,
        g_atoms.k_context_ready,
        g_atoms.k_fast_nax_ok,
        g_atoms.k_staged_w4_ok,
        g_atoms.k_prefill_nax_ok,
        g_atoms.k_jit_ok,
        g_atoms.k_jit_lang,
        g_atoms.k_api_version,
        g_atoms.k_bridge_abi,
        g_atoms.k_kernel_count,
        g_atoms.k_metallib_bytes,
        g_atoms.k_exec_count,
        g_atoms.k_fallback_count,
        g_atoms.k_dispatch_count,
        g_atoms.k_cb_commit_count,
        g_atoms.k_queue_switch_count,
        g_atoms.k_gpu_time_ns,
        g_atoms.k_host_encode_ns,
        g_atoms.k_jit_compile_count,
        g_atoms.k_jit_compile_error,
        g_atoms.k_jit_compile_ns,
        g_atoms.k_jit_archive_hit,
        g_atoms.k_jit_archive_miss,
        g_atoms.k_jit_archive_store_fail,
        g_atoms.k_jit_dispatch_count,
        g_atoms.k_jit_live_kernels,
        g_atoms.k_concurrent_exec_count,
        g_atoms.k_concurrent_barrier_count,
        g_atoms.k_residency_count,
        g_atoms.k_residency_renewals,
        g_atoms.k_residency_bytes,
        g_atoms.k_residency_cap_bytes,
        g_atoms.k_residency_overflow_count,
        g_atoms.k_device_name,
        g_atoms.k_gpu_arch,
        g_atoms.k_os_build,
        g_atoms.k_registry_id,
        g_atoms.k_shader_validation,
        g_atoms.k_reason
    };
    ERL_NIF_TERM vals[] = {
        info.compiled ? g_atoms.true_atom : g_atoms.false_atom,
        info.available ? g_atoms.true_atom : g_atoms.false_atom,
        info.enabled ? g_atoms.true_atom : g_atoms.false_atom,
        info.apple10_nax ? g_atoms.true_atom : g_atoms.false_atom,
        info.apple11 ? g_atoms.true_atom : g_atoms.false_atom,
        info.metal41_ok ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_uint(env, info.persistent_tg_128),
        enif_make_uint(env, info.gpu_core_count),
        info.context_ready ? g_atoms.true_atom : g_atoms.false_atom,
        info.fast_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.staged_w4_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.prefill_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.jit_ok ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_uint(env, info.jit_lang),
        enif_make_uint(env, info.api_version),
        enif_make_uint(env, info.bridge_abi),
        enif_make_uint(env, info.kernel_count),
        enif_make_uint64(env, info.metallib_bytes),
        enif_make_uint64(env, info.exec_count),
        enif_make_uint64(env, info.fallback_count),
        enif_make_uint64(env, info.dispatch_count),
        enif_make_uint64(env, info.cb_commit_count),
        enif_make_uint64(env, info.queue_switch_count),
        enif_make_uint64(env, info.gpu_time_ns),
        enif_make_uint64(env, info.host_encode_ns),
        enif_make_uint64(env, info.jit_compile_count),
        enif_make_uint64(env, info.jit_compile_error),
        enif_make_uint64(env, info.jit_compile_ns),
        enif_make_uint64(env, info.jit_archive_hit),
        enif_make_uint64(env, info.jit_archive_miss),
        enif_make_uint64(env, info.jit_archive_store_fail),
        enif_make_uint64(env, info.jit_dispatch_count),
        enif_make_uint64(env, info.jit_live_kernels),
        enif_make_uint64(env, info.concurrent_exec_count),
        enif_make_uint64(env, info.concurrent_barrier_count),
        enif_make_uint64(env, info.residency_count),
        enif_make_uint64(env, info.residency_renewals),
        enif_make_uint64(env, info.residency_bytes),
        enif_make_uint64(env, info.residency_cap_bytes),
        enif_make_uint64(env, info.residency_overflow_count),
        make_cstr_binary(env, info.device_name),
        make_cstr_binary(env, info.gpu_arch),
        make_cstr_binary(env, info.os_build),
        enif_make_uint64(env, info.registry_id),
        info.shader_validation ? g_atoms.true_atom : g_atoms.false_atom,
        make_cstr_binary(env, info.reason)
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct Metal 4 bridge info map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_set_residency_cap(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifSInt64 cap_bytes = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int64(env, argv[1], &cap_bytes) || cap_bytes < 0) {
        return enif_make_badarg(env);
    }
    atomic_store_explicit(&d->residency_cap_bytes, (int64_t)cap_bytes, memory_order_release);
    if (d->m4_ctx != NULL) {
        dfm_m4_call_residency_set_cap(d->m4_ctx, (uint64_t)cap_bytes);
    }
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_set_scratch_cap_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifSInt64 cap_bytes = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int64(env, argv[1], &cap_bytes) || cap_bytes < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }
    atomic_store_explicit(&d->scratch_cap_bytes, (int64_t)cap_bytes, memory_order_release);
    if (cap_bytes > 0 && d->streams[0] != NULL &&
        atomic_load_explicit(&d->m4_scratch_bytes, memory_order_acquire) > (int64_t)cap_bytes) {
        DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
        if (!job || !jenv) {
            if (jenv) enif_free_env(jenv);
            free(job);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(d);
        job->kind = DFM_JOB_TRIM_POOL;
        job->dev = d;
        job->env = jenv;
        enif_self(env, &job->caller);
        job->ref = enif_make_copy(jenv, argv[2]);
        return dfm_gpu_submit_job(env, d->streams[0], job);
    }
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_reset_metal4_stream_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_RESET_M4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);
}

static int get_list_len_bounded(
    ErlNifEnv *env,
    ERL_NIF_TERM list,
    unsigned int max_len,
    unsigned int *out_len
) {
    unsigned int n = 0;
    ERL_NIF_TERM cur = list, head = 0;
    while (enif_get_list_cell(env, cur, &head, &cur)) {
        n++;
        if (n > max_len) {
            *out_len = n;
            return 1;
        }
    }
    unsigned int tail_len = 0;
    if (!enif_get_list_length(env, cur, &tail_len) || tail_len != 0) {
        return -1;
    }
    *out_len = n;
    return 0;
}

/*
 * Normal-scheduler (< 2 us) async native Metal 4 POD plan execution:
 *   gpu_exec_metal4_async(
 *     gpu_ctx, plan_bin, jit_refs, inputs, out_sizes,
 *     scratch_bytes, mode, donations, stream_idx, ref
 *   )
 */
static ERL_NIF_TERM nif_gpu_exec_metal4_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 10) return enif_make_badarg(env);

    DfmGpuDevice *d = NULL;
    ErlNifBinary plan_bin = {0};
    unsigned int num_jit = 0, in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    int stream_idx = 0;
    DfmGpuInvokeMode mode;

    int jit_len_rc = get_list_len_bounded(env, argv[2], DFM_M4_MAX_JIT_KERNELS, &num_jit);
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_inspect_binary(env, argv[1], &plan_bin) ||
        jit_len_rc < 0 ||
        !enif_get_list_length(env, argv[3], &in_len) ||
        !enif_get_list_length(env, argv[4], &out_len) ||
        !enif_get_int64(env, argv[5], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_list_length(env, argv[7], &don_len) ||
        (don_len != 0 && don_len != out_len) ||
        !enif_get_int(env, argv[8], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[9])) {
        return enif_make_badarg(env);
    }

    if (enif_is_identical(argv[6], g_atoms.device)) {
        mode = DFM_GPU_MODE_DEVICE_SYNC;
    } else if (enif_is_identical(argv[6], g_atoms.device_async)) {
        mode = DFM_GPU_MODE_DEVICE_ASYNC;
    } else if (enif_is_identical(argv[6], g_atoms.host)) {
        mode = DFM_GPU_MODE_HOST;
    } else {
        return enif_make_badarg(env);
    }

    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    if (d->m4_ctx == NULL || !d->supports_host_wrap || !g_dfm_priv.pinned) {
        dfm_m4_call_record_fallback();
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
    }
    if (plan_bin.size < sizeof(DfmM4PlanHdr) || jit_len_rc > 0 || num_jit > DFM_M4_MAX_JIT_KERNELS) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_bounds_error);
    }

    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    size_t off_in_bufs = 0;
    size_t off_pinned = align8_sz(off_in_bufs + in_n * sizeof(DfmGpuBuf *));
    size_t off_bin_terms = align8_sz(off_pinned + in_n * sizeof(DfmGpuBacking *));
    size_t off_in_allocs = align8_sz(off_bin_terms + in_n * sizeof(ERL_NIF_TERM));
    size_t off_out_sizes = align8_sz(off_in_allocs + in_n * sizeof(int64_t));
    size_t off_out_allocs = align8_sz(off_out_sizes + out_n * sizeof(int64_t));
    size_t off_don_slots = align8_sz(off_out_allocs + out_n * sizeof(int64_t));
    size_t off_in_is_bin = align8_sz(off_don_slots + out_n * sizeof(int64_t));
    size_t off_don_est = align8_sz(off_in_is_bin + in_n);
    size_t total_slab = align8_sz(off_don_est + out_n);
    size_t off_jit_res = total_slab;
    size_t off_jit_views = total_slab;
    if (num_jit > 0) {
        off_jit_res = total_slab;
        off_jit_views = align8_sz(off_jit_res + (size_t)num_jit * sizeof(DfmGpuJitKernel *));
        total_slab = align8_sz(off_jit_views + (size_t)num_jit * sizeof(DfmM4JitView));
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    void *slab_mem = job ? calloc(1, total_slab) : NULL;
    ErlNifEnv *jenv = slab_mem ? enif_alloc_env() : NULL;
    if (!job || !slab_mem || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }

    uint8_t *base = (uint8_t *)slab_mem;
    DfmGpuBuf **in_bufs = (DfmGpuBuf **)(base + off_in_bufs);
    DfmGpuBacking **pinned_ins = (DfmGpuBacking **)(base + off_pinned);
    ERL_NIF_TERM *in_bin_terms = (ERL_NIF_TERM *)(base + off_bin_terms);
    int64_t *in_allocs = (int64_t *)(base + off_in_allocs);
    int64_t *out_sizes = (int64_t *)(base + off_out_sizes);
    int64_t *out_allocs = (int64_t *)(base + off_out_allocs);
    int64_t *don_slots = (int64_t *)(base + off_don_slots);
    unsigned char *in_is_bin = (unsigned char *)(base + off_in_is_bin);
    unsigned char *don_est = (unsigned char *)(base + off_don_est);
    DfmGpuJitKernel **jit_res = (num_jit > 0) ? (DfmGpuJitKernel **)(base + off_jit_res) : NULL;
    DfmM4JitView *jit_views = (num_jit > 0) ? (DfmM4JitView *)(base + off_jit_views) : NULL;

    for (unsigned int j = 0; j < out_n; j++) {
        don_slots[j] = -1;
    }

    unsigned char in_don_seen_s[DFM_STACK_IO_CAP];
    unsigned char *in_don_seen = (in_len <= DFM_STACK_IO_CAP)
        ? in_don_seen_s
        : (unsigned char *)calloc(in_n, 1);
    if (!in_don_seen) {
        enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    if (in_don_seen == in_don_seen_s) {
        memset(in_don_seen_s, 0, in_n);
    }

    ERL_NIF_TERM err_result = 0;
    int pinned_any = 0;
    int has_bin_in = 1; /* plan_term always lives in job->env -> use separate msg_env */

    ERL_NIF_TERM cur = argv[2], head = 0;
    if (num_jit > 0) {
        const void *ctx_dev = dfm_m4_call_ctx_device_ptr(d->m4_ctx);
        for (unsigned int k = 0; k < num_jit; k++) {
            if (!enif_get_list_cell(env, cur, &head, &cur)) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            DfmGpuJitKernel *jk = NULL;
            if (!enif_get_resource(env, head, DFM_GPU_JIT_KERNEL_TYPE, (void **)&jk) ||
                !jk || jk->magic != DFM_GPU_JIT_MAGIC) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            if (jk->backend != 1u || jk->handle == NULL ||
                ctx_dev == NULL || jk->device != ctx_dev) {
                dfm_m4_call_record_fallback();
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
                goto fail;
            }
            jit_res[k] = jk;
            jit_views[k].desc = &jk->desc;
            jit_views[k].pso = jk->handle;
            jit_views[k].pso_inplace = jk->handle_inplace;
            jit_views[k].max_tg = jk->max_tg;
            jit_views[k].max_tg_inplace = jk->max_tg_inplace;
        }
    }

    cur = argv[3];
    int has_gpu_buf_in = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &cur)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        DfmGpuBuf *b = NULL;
        ErlNifBinary bin = {0};
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b || b->dev != d) {
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
                goto fail;
            }
            in_bufs[i] = b;
            has_gpu_buf_in = 1;
        } else if (enif_inspect_binary(env, head, &bin)) {
            in_is_bin[i] = 1;
            in_bin_terms[i] = enif_make_copy(jenv, head);
            if (bin.size > 0) {
                in_allocs[i] = quantize_alloc_bytes(d, (int64_t)bin.size);
                if (in_allocs[i] == INT64_MAX) {
                    err_result = make_oom_error(env, 1, in_allocs[i]);
                    goto fail;
                }
            }
        } else {
            int tup_arity = 0;
            const ERL_NIF_TERM *tup_elems = NULL;
            if (enif_get_tuple(env, head, &tup_arity, &tup_elems) && tup_arity == 2 &&
                enif_is_identical(tup_elems[0], g_atoms.scalar)) {
                dfm_m4_call_record_fallback();
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
                goto fail;
            }
            err_result = enif_make_badarg(env);
            goto fail;
        }
    }

    cur = argv[4];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        out_sizes[j] = (int64_t)sz;
        if (sz > 0) {
            out_allocs[j] = quantize_alloc_bytes(d, (int64_t)sz);
            if (out_allocs[j] == INT64_MAX) {
                err_result = make_oom_error(env, 1, out_allocs[j]);
                goto fail;
            }
        }
    }

    int has_donations = 0;
    if (don_len > 0) {
        cur = argv[7];
        for (unsigned int j = 0; j < out_len; j++) {
            ErlNifSInt64 ds = -1;
            if (!enif_get_list_cell(env, cur, &head, &cur) ||
                !enif_get_int64(env, head, &ds) ||
                ds < -1 || ds >= (ErlNifSInt64)in_len) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            if (ds >= 0) {
                if (in_don_seen[ds]) {
                    err_result = enif_make_badarg(env);
                    goto fail;
                }
                in_don_seen[ds] = 1;
                has_donations = 1;
            }
            don_slots[j] = (int64_t)ds;
        }
    }

    uint64_t need_sync_seq[DFM_MAX_STREAMS];
    memset(need_sync_seq, 0, sizeof(need_sync_seq));
    int any_need_sync = 0;

    if (has_gpu_buf_in) {
        int deallocated = 0;
        int foreign_unsupported = 0;
        pthread_mutex_lock(&d->retire_lock);
        ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
        for (unsigned int i = 0; i < in_len; i++) {
            DfmGpuBuf *b = in_bufs[i];
            if (!b) continue;
            if (b->deallocated) {
                deallocated = 1;
                break;
            }
            if (b->nbytes > 0 && b->backing != NULL) {
                if (b->backing->origin != DFM_BACKING_OWNED || b->backing->host_mem == NULL) {
                    foreign_unsupported = 1;
                    break;
                }
                atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
                pinned_ins[i] = b->backing;
                pinned_any = 1;
                if (ns > 1) {
                    int32_t ws = atomic_load_explicit(&b->backing->writer_stream, memory_order_acquire);
                    uint64_t wseq = atomic_load_explicit(&b->backing->writer_seq, memory_order_acquire);
                    if (ws >= 0 && ws < ns && ws != stream_idx &&
                        wseq > atomic_load_explicit(&d->streams[ws]->completed_seq, memory_order_acquire)) {
                        if (wseq > need_sync_seq[ws]) {
                            need_sync_seq[ws] = wseq;
                            any_need_sync = 1;
                        }
                    }
                }
            }
        }
        if (!deallocated && !foreign_unsupported && has_donations && mode != DFM_GPU_MODE_HOST) {
            for (unsigned int j = 0; j < out_len; j++) {
                int64_t ds = don_slots[j];
                if (ds < 0 || out_sizes[j] == 0) continue;
                DfmGpuBuf *b = in_bufs[ds];
                if (b != NULL && !b->deallocated && b->backing != NULL &&
                    b->backing->origin == DFM_BACKING_OWNED &&
                    backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                    atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2) {
                    don_est[j] = 1;
                    if (ns > 1) {
                        for (int t = 0; t < ns; t++) {
                            if (t == stream_idx) continue;
                            uint64_t useq = atomic_load_explicit(&b->backing->used_seq[t], memory_order_acquire);
                            if (useq > atomic_load_explicit(&d->streams[t]->completed_seq, memory_order_acquire)) {
                                if (useq > need_sync_seq[t]) {
                                    need_sync_seq[t] = useq;
                                    any_need_sync = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
        if (deallocated) {
            err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
            goto fail;
        }
        if (foreign_unsupported) {
            dfm_m4_call_record_fallback();
            err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
            goto fail;
        }
        if (any_need_sync) {
            ERL_NIF_TERM sync_list = enif_make_list(env, 0);
            for (int t = ns - 1; t >= 0; t--) {
                if (need_sync_seq[t] > 0) {
                    ERL_NIF_TERM pair = enif_make_tuple2(
                        env, enif_make_int(env, t), enif_make_uint64(env, need_sync_seq[t])
                    );
                    sync_list = enif_make_list_cell(env, pair, sync_list);
                }
            }
            err_result = enif_make_tuple2(env, g_atoms.need_sync, sync_list);
            goto fail;
        }
    }

    int64_t io_needed = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_bin[i] && in_allocs[i] > 0) io_needed = add_sat_i64(io_needed, in_allocs[i]);
    }
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_allocs[j] > 0 && !don_est[j]) io_needed = add_sat_i64(io_needed, out_allocs[j]);
    }
    int64_t q_scratch = (scratch_bytes > 0) ? quantize_alloc_bytes(d, (int64_t)scratch_bytes) : 0;
    int64_t hard_needed = add_sat_i64(io_needed, q_scratch);
    if (q_scratch == INT64_MAX || hard_needed == INT64_MAX) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }
    int64_t cur_scratch = atomic_load_explicit(&d->streams[stream_idx]->scratch_bytes_atomic, memory_order_relaxed);
    int64_t retry_needed = (q_scratch > cur_scratch) ? add_sat_i64(io_needed, q_scratch - cur_scratch) : io_needed;
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && hard_needed > mem_limit) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }

    if (in_don_seen != in_don_seen_s) free(in_don_seen);

    enif_keep_resource(d);
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_keep_resource(in_bufs[i]);
        }
    }
    for (unsigned int k = 0; k < num_jit; k++) {
        enif_keep_resource(jit_res[k]);
    }

    job->kind = DFM_JOB_METAL4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[9]);
    job->has_bin_in = has_bin_in;

    job->u.invoke.kernel = NULL;
    job->u.invoke.plan_term = enif_make_copy(jenv, argv[1]);
    job->u.invoke.mode = mode;
    job->u.invoke.scratch_bytes = (int64_t)scratch_bytes;
    job->u.invoke.q_scratch = q_scratch;
    job->u.invoke.hard_needed = hard_needed;
    job->u.invoke.retry_needed = retry_needed;
    job->u.invoke.in_len = in_len;
    job->u.invoke.out_len = out_len;
    job->u.invoke.num_jit = num_jit;
    job->u.invoke.num_dims = 0;
    job->u.invoke.has_donations = has_donations;
    job->u.invoke.pinned_any = pinned_any;
    job->u.invoke.slab_mem = slab_mem;
    job->u.invoke.in_bufs = in_bufs;
    job->u.invoke.pinned_ins = pinned_ins;
    job->u.invoke.in_bin_terms = in_bin_terms;
    job->u.invoke.in_is_bin = in_is_bin;
    job->u.invoke.in_is_scalar = NULL;
    job->u.invoke.in_scalars = NULL;
    job->u.invoke.in_allocs = in_allocs;
    job->u.invoke.out_sizes = out_sizes;
    job->u.invoke.out_allocs = out_allocs;
    job->u.invoke.don_slots = don_slots;
    job->u.invoke.don_est = don_est;
    job->u.invoke.dims = NULL;
    job->u.invoke.jit_res = jit_res;
    job->u.invoke.jit_views = jit_views;

    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);

fail:
    if (pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }
    if (in_don_seen != in_don_seen_s) free(in_don_seen);
    enif_free_env(jenv);
    free(slab_mem);
    free(job);
    return err_result;
}

static void dfm_gpu_event_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuEvent *ev = (DfmGpuEvent *)obj;
    if (ev->m4_event != NULL) {
        dfm_m4_call_event_destroy(ev->m4_event);
        ev->m4_event = NULL;
    }
    if (ev->sync_init) {
        pthread_cond_destroy(&ev->wait_cv);
        pthread_mutex_destroy(&ev->wait_lock);
        ev->sync_init = 0;
    }
    if (ev->dev != NULL) {
        enif_release_resource(ev->dev);
        ev->dev = NULL;
    }
}

static ERL_NIF_TERM nif_gpu_event_create(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }

    DfmGpuEvent *ev = (DfmGpuEvent *)enif_alloc_resource(DFM_GPU_EVENT_TYPE, sizeof(DfmGpuEvent));
    if (!ev) return make_error_binary(env, "out of memory");
    memset(ev, 0, sizeof(*ev));
    atomic_init(&ev->soft_val, 0u);
    if (pthread_mutex_init(&ev->wait_lock, NULL) != 0) {
        enif_release_resource(ev);
        return make_error_binary(env, "event mutex init failed");
    }
    if (pthread_cond_init(&ev->wait_cv, NULL) != 0) {
        pthread_mutex_destroy(&ev->wait_lock);
        enif_release_resource(ev);
        return make_error_binary(env, "event cond init failed");
    }
    ev->sync_init = 1;
    if (d->m4_ctx != NULL) {
        ev->m4_event = dfm_m4_call_event_create(d->m4_ctx);
    }
    enif_keep_resource(d);
    ev->dev = d;

    ERL_NIF_TERM term = enif_make_resource(env, ev);
    enif_release_resource(ev);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static ERL_NIF_TERM nif_gpu_event_signal(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuEvent *ev = NULL;
    ErlNifUInt64 val = 0u;
    if (!enif_get_resource(env, argv[0], DFM_GPU_EVENT_TYPE, (void **)&ev) || !ev ||
        !enif_get_uint64(env, argv[1], &val)) {
        return enif_make_badarg(env);
    }
    dfm_gpu_event_signal_internal(ev, (uint64_t)val);
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_event_value(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuEvent *ev = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_EVENT_TYPE, (void **)&ev) || !ev) {
        return enif_make_badarg(env);
    }
    return enif_make_uint64(env, dfm_gpu_event_signaled_internal(ev));
}

static ERL_NIF_TERM nif_gpu_stream_wait_event_async(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 5) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    DfmGpuEvent *ev = NULL;
    ErlNifUInt64 val = 0u;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_resource(env, argv[1], DFM_GPU_EVENT_TYPE, (void **)&ev) || !ev ||
        !enif_get_uint64(env, argv[2], &val) ||
        !enif_get_int(env, argv[3], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[4])) {
        return enif_make_badarg(env);
    }
    if (ev->dev != d) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    enif_keep_resource(ev);
    job->kind = DFM_JOB_WAIT_EVENT_M4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[4]);
    job->u.wait_event.event = ev;
    job->u.wait_event.value = (uint64_t)val;
    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);
}

static ERL_NIF_TERM make_prefault_ok_map(
    ErlNifEnv *env,
    uint32_t buffers,
    uint64_t pages,
    uint64_t bytes,
    uint32_t skipped
) {
    ERL_NIF_TERM keys[4] = {
        g_atoms.k_buffers, g_atoms.k_pages, g_atoms.k_bytes, g_atoms.k_skipped
    };
    ERL_NIF_TERM vals[4] = {
        enif_make_uint(env, buffers),
        enif_make_uint64(env, pages),
        enif_make_uint64(env, bytes),
        enif_make_uint(env, skipped)
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, 4, &map)) {
        return make_error_binary(env, "failed to construct prefault result map");
    }
    return enif_make_tuple2(env, g_atoms.ok, map);
}

static ERL_NIF_TERM nif_gpu_prefault_buffers_async(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 4) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    unsigned int list_len = 0;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_list_length(env, argv[1], &list_len) ||
        !enif_get_int(env, argv[2], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[3])) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }
    if (list_len == 0u) {
        return make_prefault_ok_map(env, 0u, 0u, 0u, 0u);
    }

    DfmGpuBuf **all_bufs = (DfmGpuBuf **)calloc(list_len, sizeof(DfmGpuBuf *));
    if (!all_bufs) return make_error_binary(env, "out of memory");

    ERL_NIF_TERM cur = argv[1], head = 0;
    for (unsigned int i = 0u; i < list_len; i++) {
        DfmGpuBuf *b = NULL;
        if (!enif_get_list_cell(env, cur, &head, &cur) ||
            !enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b) || !b) {
            free(all_bufs);
            return enif_make_badarg(env);
        }
        if (b->dev != d) {
            free(all_bufs);
            return enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
        }
        all_bufs[i] = b;
    }

    DfmGpuBuf **kept_bufs = (DfmGpuBuf **)calloc(list_len, sizeof(DfmGpuBuf *));
    DfmGpuBacking **kept_pinned = (DfmGpuBacking **)calloc(list_len, sizeof(DfmGpuBacking *));
    if (!kept_bufs || !kept_pinned) {
        free(all_bufs);
        free(kept_bufs);
        free(kept_pinned);
        return make_error_binary(env, "out of memory");
    }

    int m4_ready = (d->m4_ctx != NULL && d->supports_host_wrap && g_dfm_priv.pinned);
    int deallocated = 0;
    uint32_t kept = 0u;
    uint32_t skipped = 0u;

    pthread_mutex_lock(&d->retire_lock);
    for (unsigned int i = 0u; i < list_len; i++) {
        DfmGpuBuf *b = all_bufs[i];
        if (b->deallocated) {
            deallocated = 1;
            break;
        }
        if (m4_ready && b->nbytes > 0 && b->backing != NULL &&
            b->backing->origin == DFM_BACKING_OWNED && b->backing->host_mem != NULL) {
            atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
            kept_bufs[kept] = b;
            kept_pinned[kept] = b->backing;
            kept++;
        } else {
            skipped++;
        }
    }
    if (deallocated) {
        for (uint32_t i = 0u; i < kept; i++) {
            backing_unref_locked(d, kept_pinned[i]);
        }
    }
    pthread_mutex_unlock(&d->retire_lock);
    free(all_bufs);

    if (deallocated) {
        free(kept_bufs);
        free(kept_pinned);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }
    if (kept == 0u) {
        free(kept_bufs);
        free(kept_pinned);
        return make_prefault_ok_map(env, 0u, 0u, 0u, skipped);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        pthread_mutex_lock(&d->retire_lock);
        for (uint32_t i = 0u; i < kept; i++) {
            backing_unref_locked(d, kept_pinned[i]);
        }
        pthread_mutex_unlock(&d->retire_lock);
        if (jenv) enif_free_env(jenv);
        free(job);
        free(kept_bufs);
        free(kept_pinned);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    for (uint32_t i = 0u; i < kept; i++) {
        enif_keep_resource(kept_bufs[i]);
    }
    job->kind = DFM_JOB_PREFAULT_M4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[3]);
    job->u.prefault.bufs = kept_bufs;
    job->u.prefault.pinned = kept_pinned;
    job->u.prefault.count = kept;
    job->u.prefault.skipped_init = skipped;
    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);
}
