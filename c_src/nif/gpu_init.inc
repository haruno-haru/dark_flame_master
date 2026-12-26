#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static ERL_NIF_TERM nif_gpu_device_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt) {
        return enif_make_badarg(env);
    }
    int32_t count = rt->gpu_device_count();
    if (count < 0) count = 0;
    return enif_make_tuple2(env, g_atoms.ok, enif_make_int(env, count));
}

static DfmGpuDevice *find_pinned_gpu_dev_locked(DfmRtState *rt_state, int32_t device_id) {
    for (size_t i = 0; i < rt_state->gpu_ctx_count; i++) {
        if (rt_state->gpu_ctxs[i].device_id == device_id) {
            return rt_state->gpu_ctxs[i].dev;
        }
    }
    return NULL;
}

static ERL_NIF_TERM build_device_info_reply(
    ErlNifEnv *env,
    int32_t reported_id,
    const char *dev_name,
    const char *dev_api,
    int unified,
    int host_wrap,
    int64_t dev_free,
    int64_t dev_total,
    int is_existing
) {
    ERL_NIF_TERM keys[] = {
        g_atoms.k_device_id,
        g_atoms.k_device_name,
        g_atoms.k_device_api,
        g_atoms.k_unified_memory,
        g_atoms.k_host_wrap,
        g_atoms.k_device_free,
        g_atoms.k_device_total,
        g_atoms.existing
    };
    ERL_NIF_TERM vals[] = {
        enif_make_int(env, reported_id),
        make_cstr_binary(env, dev_name),
        make_cstr_binary(env, dev_api),
        unified ? g_atoms.true_atom : g_atoms.false_atom,
        host_wrap ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_int64(env, dev_free),
        enif_make_int64(env, dev_total),
        is_existing ? g_atoms.true_atom : g_atoms.false_atom
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct GPU device info map");
    }
    return enif_make_tuple2(env, g_atoms.ok, map);
}

static ERL_NIF_TERM nif_gpu_device_info_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    int device_id = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    DfmRtState *rt_state = get_rt();
    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *existing = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (existing != NULL) {
        enif_keep_resource(existing);
    }
    pthread_mutex_unlock(&rt_state->lock);

    if (existing != NULL) {
        DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
        if (!job || !jenv) {
            if (jenv) enif_free_env(jenv);
            free(job);
            enif_release_resource(existing);
            return make_error_binary(env, "out of memory");
        }
        job->kind = DFM_JOB_DEVICE_INFO;
        job->dev = existing;
        job->env = jenv;
        enif_self(env, &job->caller);
        job->ref = enif_make_copy(jenv, argv[2]);
        return dfm_gpu_submit_job(env, existing->streams[0], job);
    }

    char dev_name[128] = {0};
    char dev_api[32] = {0};
    int32_t reported_id = (int32_t)device_id;
    int unified = 0;
    int64_t dev_free = 0, dev_total = 0;

    uint64_t tmp_ctx = rt->gpu_ctx_create((int32_t)device_id);
    if (tmp_ctx == 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "failed to query GPU device_id=%d", device_id);
        return make_error_binary(env, msg);
    }
    if (rt->gpu_ctx_info(tmp_ctx, dev_name, (int64_t)sizeof(dev_name),
                         dev_api, (int64_t)sizeof(dev_api), &reported_id) == 0) {
        dev_name[sizeof(dev_name) - 1] = '\0';
        dev_api[sizeof(dev_api) - 1] = '\0';
        if (reported_id < 0) reported_id = (int32_t)device_id;
    }
    unified = (strcmp(dev_api, "metal") == 0);
    /*
     * Never wrap/destroy a Metal host buffer on an uncoordinated temporary
     * context after releasing rt_state->lock: another thread may initialize
     * and execute on the live Metal context concurrently, racing on the shared
     * pointer -> MTLBuffer map. Report cold capability from the resolved
     * symbol; live devices probe once during initialization.
     */
    int host_wrap = (unified && rt->gpu_buf_wrap_host != NULL);
    int64_t f = 0, t = 0;
    if (rt->gpu_mem_info(tmp_ctx, &f, &t) == 0 && t > 0) {
        dev_free = f;
        dev_total = t;
    }
    rt->gpu_ctx_destroy(tmp_ctx);

    return build_device_info_reply(env, reported_id, dev_name, dev_api, unified, host_wrap, dev_free, dev_total, 0);
}

static int gpu_mode_conflicts(DfmGpuDevice *existing, int requested_mode) {
    if (requested_mode == DFM_MEM_MODE_DISCRETE && existing->supports_host_wrap != 0) return 1;
    if (requested_mode == DFM_MEM_MODE_UNIFIED && existing->supports_host_wrap == 0) return 1;
    return 0;
}

static ERL_NIF_TERM nif_gpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    int device_id = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0) {
        return enif_make_badarg(env);
    }

    int mem_mode = DFM_MEM_MODE_AUTO;
    if (enif_is_identical(argv[2], g_atoms.auto_atom)) {
        mem_mode = DFM_MEM_MODE_AUTO;
    } else if (enif_is_identical(argv[2], g_atoms.auto_unified)) {
        mem_mode = DFM_MEM_MODE_AUTO_UNIFIED;
    } else if (enif_is_identical(argv[2], g_atoms.discrete)) {
        mem_mode = DFM_MEM_MODE_DISCRETE;
    } else if (enif_is_identical(argv[2], g_atoms.unified)) {
        mem_mode = DFM_MEM_MODE_UNIFIED;
    } else {
        return enif_make_badarg(env);
    }

    DfmRtState *rt_state = get_rt();
    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *existing = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (existing != NULL) {
        int conflict = gpu_mode_conflicts(existing, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, existing);
        pthread_mutex_unlock(&rt_state->lock);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, existing->supports_host_wrap ? "unified" : "discrete");
            return make_error_binary(env, msg);
        }
        return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.existing);
    }
    pthread_mutex_unlock(&rt_state->lock);

    uint64_t ctx_addr = rt->gpu_ctx_create((int32_t)device_id);
    if (ctx_addr == 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "failed to create GPU DeviceContext for device_id=%d", device_id);
        return make_error_binary(env, msg);
    }

    uint64_t empty_buf = rt->gpu_buf_alloc(ctx_addr, DFM_DISCRETE_MIN_ALIGN);
    if (empty_buf == 0) {
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to allocate sentinel GPU buffer");
    }

    DfmGpuDevice *d = (DfmGpuDevice *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuDevice));
    if (!d) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "out of memory");
    }

    memset(d, 0, sizeof(DfmGpuDevice));
    if (pthread_mutex_init(&d->pool_lock, NULL) != 0) {
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU pool mutex");
    }
    if (pthread_mutex_init(&d->retire_lock, NULL) != 0) {
        pthread_mutex_destroy(&d->pool_lock);
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU retire mutex");
    }
    if (pthread_mutex_init(&d->stream_init_lock, NULL) != 0) {
        pthread_mutex_destroy(&d->retire_lock);
        pthread_mutex_destroy(&d->pool_lock);
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU stream mutex");
    }
    d->locks_initialized = 1;
    d->empty_buf_addr = empty_buf;
    d->device_id = (int32_t)device_id;

    d->ctx_create = rt->gpu_ctx_create;
    d->ctx_destroy = rt->gpu_ctx_destroy;
    d->ctx_sync = rt->gpu_ctx_sync;
    d->mem_info = rt->gpu_mem_info;
    d->buf_alloc = rt->gpu_buf_alloc;
    d->buf_wrap_host = rt->gpu_buf_wrap_host;
    d->buf_subview = rt->gpu_buf_subview;
    d->buf_upload = rt->gpu_buf_upload;
    d->buf_to_host = rt->gpu_buf_to_host;
    d->buf_destroy = rt->gpu_buf_destroy;
    d->buf_device_ptr = rt->gpu_buf_device_ptr;
    d->buf_wrap_device = rt->gpu_buf_wrap_device;
    d->host_buf_alloc = rt->gpu_host_buf_alloc;
    d->host_buf_destroy = rt->gpu_host_buf_destroy;
    d->buf_upload_offset = rt->gpu_buf_upload_offset;
    d->buf_to_host_offset = rt->gpu_buf_to_host_offset;

    int32_t reported_id = (int32_t)device_id;
    if (rt->gpu_ctx_info(ctx_addr, d->device_name, (int64_t)sizeof(d->device_name),
                         d->device_api, (int64_t)sizeof(d->device_api), &reported_id) == 0) {
        d->device_name[sizeof(d->device_name) - 1] = '\0';
        d->device_api[sizeof(d->device_api) - 1] = '\0';
        if (reported_id >= 0) d->device_id = reported_id;
    }
    d->is_hip = (strcmp(d->device_api, "hip") == 0);

    /*
     * Multi-stream (> 1) requires a verified per-backend hardware multi-DeviceContext probe.
     * Apple Metal's shared raw-pointer -> MTLBuffer map in libAsyncRTMojoBindings is not
     * thread-safe under concurrent alloc/free + launch across multiple DeviceContexts, and
     * HIP remains pinned to 1 stream in production until hardware-probed. CUDA passed the
     * multi-DeviceContext concurrency, cross-context buffer/function sharing, cuBLAS, and
     * compute-sanitizer memcheck/racecheck probes.
     */
#ifdef DFM_NIF_TEST_HARNESS
    d->max_streams = (strcmp(d->device_api, "metal") == 0) ? 1 : DFM_MAX_STREAMS;
#else
    d->max_streams = (strcmp(d->device_api, "cuda") == 0) ? DFM_MAX_STREAMS : 1;
#endif

    long ps = sysconf(_SC_PAGESIZE);
    d->page_size = (ps > 0) ? (int64_t)ps : 4096;

    int is_metal = (strcmp(d->device_api, "metal") == 0);
    int want_wrap_probe = is_metal && (mem_mode == DFM_MEM_MODE_UNIFIED ||
                                       mem_mode == DFM_MEM_MODE_AUTO_UNIFIED ||
                                       mem_mode == DFM_MEM_MODE_AUTO);
    if (want_wrap_probe && rt->gpu_buf_wrap_host != NULL) {
        void *probe_mem = NULL;
        if (posix_memalign(&probe_mem, (size_t)d->page_size, (size_t)d->page_size) == 0 && probe_mem != NULL) {
            uint64_t probe_buf = rt->gpu_buf_wrap_host(ctx_addr, (uint64_t)(uintptr_t)probe_mem, d->page_size);
            if (probe_buf != 0) {
                rt->gpu_buf_destroy(probe_buf);
                d->supports_host_wrap = 1;
            }
            free(probe_mem);
        }
    }
    d->unified_mem = d->supports_host_wrap ||
                     (!is_metal && mem_mode == DFM_MEM_MODE_AUTO_UNIFIED);
    if (mem_mode == DFM_MEM_MODE_UNIFIED && !d->supports_host_wrap) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "host-memory wrapping is not supported on this GPU for :unified mode");
    }

    int64_t dev_free = 0, dev_total = 0;
    if (rt->gpu_mem_info(ctx_addr, &dev_free, &dev_total) == 0 && dev_total > 0) {
        d->total_vram = dev_total;
    } else {
        d->total_vram = 0;
    }

    if (d->supports_host_wrap && is_metal && d->buf_subview != NULL) {
        d->use_metal_slabs = 1;
        if (d->total_vram >= (int64_t)24 * 1024 * 1024 * 1024) {
            d->slab_max_bytes = (int64_t)1024 * 1024 * 1024;
        } else if (d->total_vram >= (int64_t)8 * 1024 * 1024 * 1024) {
            d->slab_max_bytes = (int64_t)512 * 1024 * 1024;
        } else {
            d->slab_max_bytes = (int64_t)256 * 1024 * 1024;
        }
    }

    char m4_init_reason[128] = {0};
    int m4_attempted = 0;
    int m4_fast_nax = 0;
    int m4_staged_w4 = 0;
    int m4_prefill_nax = 0;
    int m4_jit_ok = 0;
    uint32_t m4_jit_lang = 0;
    uint32_t m4_api_version = 0;
    int m4_apple11 = 0;
    int m4_metal41_ok = 0;
    uint32_t m4_persistent_tg_128 = 0;
    uint32_t m4_gpu_core_count = 0;
    int m4_shader_val = 0;
    uint64_t m4_reg_id = 0;
    char m4_dev_name[128] = {0};
    char m4_gpu_arch[64] = {0};
    char m4_os_build[32] = {0};
    if (g_dfm_priv.pinned && d->supports_host_wrap && d->device_id == 0 && is_metal) {
        m4_attempted = 1;
        d->m4_ctx = dfm_m4_call_ctx_create(
            d->device_name, &rt_state->m4_counters, m4_init_reason, sizeof(m4_init_reason)
        );
        if (d->m4_ctx != NULL) {
            m4_staged_w4 = dfm_m4_call_ctx_staged_w4_ok(d->m4_ctx);
            m4_prefill_nax = dfm_m4_call_ctx_prefill_nax_ok(d->m4_ctx);
            m4_fast_nax = dfm_m4_call_ctx_fast_nax_ok(d->m4_ctx);
            m4_jit_ok = dfm_m4_call_ctx_jit_ok(d->m4_ctx);
            m4_jit_lang = dfm_m4_call_ctx_jit_lang(d->m4_ctx);
            m4_api_version = dfm_m4_call_ctx_api_version(d->m4_ctx);
            m4_apple11 = dfm_m4_call_ctx_apple11(d->m4_ctx);
            m4_metal41_ok = dfm_m4_call_ctx_metal41_ok(d->m4_ctx);
            m4_persistent_tg_128 = dfm_m4_call_ctx_persistent_tg_128(d->m4_ctx);
            m4_gpu_core_count = dfm_m4_call_ctx_gpu_core_count(d->m4_ctx);
            m4_shader_val = dfm_m4_call_ctx_shader_validation(d->m4_ctx);
            dfm_m4_call_ctx_identity(
                d->m4_ctx, &m4_reg_id,
                m4_dev_name, sizeof(m4_dev_name),
                m4_gpu_arch, sizeof(m4_gpu_arch),
                m4_os_build, sizeof(m4_os_build)
            );
        }
    }

    DfmGpuStream *s0 = dfm_gpu_stream_alloc(d, 0, ctx_addr);
    if (!s0) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "out of memory");
    }
    d->streams[0] = s0;
    atomic_init(&d->num_streams, 1);
    atomic_init(&d->pool_needs_trim, 0);
    atomic_init(&d->memory_limit, 0);
    atomic_init(&d->cache_limit, 0);
    atomic_init(&d->pinned_staging_threshold, DFM_PINNED_STAGING_DEFAULT_THRESHOLD);
    atomic_init(&d->pinned_staging_chunk_bytes, DFM_PINNED_STAGING_DEFAULT_CHUNK);
    atomic_init(&d->total_tracked_bytes, 0);
    atomic_init(&d->live_bytes, 0);
    atomic_init(&d->inflight_upload_bytes, 0);
    atomic_init(&d->retired_bytes, 0);
    atomic_init(&d->pending_retire_bytes, 0);
    atomic_init(&d->scratch_bytes, 0);
    atomic_init(&d->quarantined_bytes, 0);
    atomic_init(&d->quarantined_buf_count, 0);
    atomic_init(&d->peak_bytes, 0);
    atomic_init(&d->alloc_seq, 0);
    atomic_init(&d->retired_count, 0);
    atomic_init(&d->retired_kernels_count, 0);
    atomic_init(&d->pending_retire_kernels_count, 0);
    atomic_init(&d->destroyed_kernels_count, 0);
    atomic_init(&d->io_bounce_buf, NULL);
    {
        size_t ps = (d->page_size > 0 && (d->page_size & (d->page_size - 1)) == 0)
            ? (size_t)d->page_size
            : 4096u;
        size_t bcap = (size_t)DFM_FILE_LOAD_CHUNK_BYTES;
        if (bcap < ps) bcap = ps;
        d->io_bounce_cap = (bcap / ps) * ps;
    }

    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *winner = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (winner != NULL) {
        int conflict = gpu_mode_conflicts(winner, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, winner);
        pthread_mutex_unlock(&rt_state->lock);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, winner->supports_host_wrap ? "unified" : "discrete");
            return make_error_binary(env, msg);
        }
        return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.existing);
    }

    if (rt_state->gpu_ctx_count == rt_state->gpu_ctx_cap) {
        size_t new_cap = (rt_state->gpu_ctx_cap > 0) ? (rt_state->gpu_ctx_cap * 2) : 4;
        DfmPinnedGpuEntry *grown = (DfmPinnedGpuEntry *)realloc(
            rt_state->gpu_ctxs, new_cap * sizeof(DfmPinnedGpuEntry)
        );
        if (!grown) {
            pthread_mutex_unlock(&rt_state->lock);
            rt->gpu_buf_destroy(empty_buf);
            rt->gpu_ctx_destroy(ctx_addr);
            d->empty_buf_addr = 0;
            enif_release_resource(d);
            return make_error_binary(env, "out of memory");
        }
        rt_state->gpu_ctxs = grown;
        rt_state->gpu_ctx_cap = new_cap;
    }

    if (dfm_gpu_stream_start(s0) != 0) {
        pthread_mutex_unlock(&rt_state->lock);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "failed to start GPU worker thread");
    }

    enif_keep_resource(d);
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].device_id = (int32_t)device_id;
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].dev = d;
    rt_state->gpu_ctx_count++;
    if (m4_attempted) {
        rt_state->m4_ctx_state = (d->m4_ctx != NULL) ? 1 : -1;
        rt_state->m4_fast_nax_ok = m4_fast_nax;
        rt_state->m4_staged_w4_ok = m4_staged_w4;
        rt_state->m4_prefill_nax_ok = m4_prefill_nax;
        rt_state->m4_jit_ok = m4_jit_ok;
        rt_state->m4_jit_lang = m4_jit_lang;
        rt_state->m4_api_version = m4_api_version;
        rt_state->m4_apple11 = m4_apple11;
        rt_state->m4_metal41_ok = m4_metal41_ok;
        rt_state->m4_persistent_tg_128 = m4_persistent_tg_128;
        rt_state->m4_gpu_core_count = m4_gpu_core_count;
        rt_state->m4_shader_validation = m4_shader_val;
        rt_state->m4_registry_id = m4_reg_id;
        snprintf(rt_state->m4_device_name, sizeof(rt_state->m4_device_name), "%s", m4_dev_name);
        snprintf(rt_state->m4_gpu_arch, sizeof(rt_state->m4_gpu_arch), "%s", m4_gpu_arch);
        snprintf(rt_state->m4_os_build, sizeof(rt_state->m4_os_build), "%s", m4_os_build);
        snprintf(rt_state->m4_ctx_reason, sizeof(rt_state->m4_ctx_reason), "%s", m4_init_reason);
    }
    ERL_NIF_TERM term = enif_make_resource(env, d);
    pthread_mutex_unlock(&rt_state->lock);

    enif_release_resource(d);
    return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.created);
}
