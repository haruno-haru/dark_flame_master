#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- GPU Kernel Loading, Streams & Unified Invocation ---------------- */

static ERL_NIF_TERM nif_gpu_load_kernel_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifBinary path_bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_inspect_binary(env, argv[1], &path_bin) || path_bin.size == 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    int bad_path = 0;
    char *path = bin_to_cstr(&path_bin, &bad_path);
    if (!path) return bad_path ? enif_make_badarg(env) : make_error_binary(env, "out of memory");

    void *handle = NULL;
    ERL_NIF_TERM err_term;
    int ok = dlopen_checked(env, path, &handle, &err_term);
    free(path);
    if (!ok) return err_term;

    dfm_gpu_init_fn init_fn = (dfm_gpu_init_fn)dlsym(handle, "dfm_gpu_init");
    dfm_gpu_exec_fn exec_fn = (dfm_gpu_exec_fn)dlsym(handle, "dfm_gpu_exec");
    dfm_gpu_destroy_fn destroy_fn = (dfm_gpu_destroy_fn)dlsym(handle, "dfm_gpu_destroy");
    if (!init_fn || !exec_fn || !destroy_fn) {
        return make_error_binary(env, "missing dfm_gpu_init/dfm_gpu_exec/dfm_gpu_destroy symbols");
    }

    DfmRetiredKernel *retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));
    DfmGpuJob *job = retire_node ? (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob)) : NULL;
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!retire_node || !job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        free(retire_node);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_LOAD_KERNEL_INIT;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->u.load_kernel.init_fn = init_fn;
    job->u.load_kernel.exec_fn = exec_fn;
    job->u.load_kernel.destroy_fn = destroy_fn;
    job->u.load_kernel.retire_node = retire_node;

    return dfm_gpu_submit_job(env, d->streams[0], job);
}

static ERL_NIF_TERM nif_gpu_stream_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    DfmGpuKernel *k = NULL;
    if (enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) && d != NULL) {
        /* direct device handle */
    } else if (enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) && k != NULL && k->dev != NULL) {
        d = k->dev;
    } else {
        return enif_make_badarg(env);
    }
    return enif_make_int(env, atomic_load_explicit(&d->num_streams, memory_order_acquire));
}

static ERL_NIF_TERM nif_gpu_max_streams(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    return enif_make_int(env, d->max_streams);
}

static ERL_NIF_TERM nif_gpu_get_stream(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }
    DfmGpuStreamHandle *sh = (DfmGpuStreamHandle *)enif_alloc_resource(DFM_GPU_STREAM_TYPE, sizeof(DfmGpuStreamHandle));
    if (!sh) return make_error_binary(env, "out of memory");
    enif_keep_resource(d);
    sh->dev = d;
    sh->stream_id = (int32_t)stream_idx;
    ERL_NIF_TERM term = enif_make_resource(env, sh);
    enif_release_resource(sh);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static ERL_NIF_TERM nif_gpu_create_stream(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    if (d->max_streams <= 1) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.single_stream_backend);
    }

    /* Allocate BEAM handle BEFORE publishing stream / incrementing num_streams. */
    DfmGpuStreamHandle *sh = (DfmGpuStreamHandle *)enif_alloc_resource(
        DFM_GPU_STREAM_TYPE, sizeof(DfmGpuStreamHandle)
    );
    if (!sh) return make_error_binary(env, "out of memory");
    sh->dev = NULL;
    sh->stream_id = -1;

    pthread_mutex_lock(&d->stream_init_lock);
    int cur_ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (cur_ns >= d->max_streams || cur_ns >= DFM_MAX_STREAMS) {
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    uint64_t new_ctx = d->ctx_create(d->device_id);
    if (new_ctx == 0) {
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "failed to create GPU stream DeviceContext");
    }
    DfmGpuStream *s = dfm_gpu_stream_alloc(d, (int32_t)cur_ns, new_ctx);
    if (!s) {
        d->ctx_destroy(new_ctx);
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "out of memory");
    }
    if (dfm_gpu_stream_start(s) != 0) {
        dfm_gpu_stream_free_unstarted(s);
        d->ctx_destroy(new_ctx);
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "failed to start GPU stream worker thread");
    }
    d->streams[cur_ns] = s;
    atomic_store_explicit(&d->num_streams, cur_ns + 1, memory_order_release);
    pthread_mutex_unlock(&d->stream_init_lock);

    enif_keep_resource(d);
    sh->dev = d;
    sh->stream_id = (int32_t)cur_ns;
    ERL_NIF_TERM term = enif_make_resource(env, sh);
    enif_release_resource(sh);
    return enif_make_tuple3(env, g_atoms.ok, term, enif_make_int(env, cur_ns));
}

static ERL_NIF_TERM nif_gpu_sync_stream_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuStreamHandle *sh = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_STREAM_TYPE, (void **)&sh) || !sh || !sh->dev ||
        !enif_is_ref(env, argv[1])) {
        return enif_make_badarg(env);
    }
    DfmGpuDevice *d = sh->dev;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (sh->stream_id < 0 || sh->stream_id >= ns || !d->streams[sh->stream_id]) {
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
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[1]);
    job->u.sync.target_seq = 0;
    return dfm_gpu_submit_job(env, d->streams[sh->stream_id], job);
}

static size_t align8_sz(size_t n) {
    return (n + 7u) & ~(size_t)7u;
}

/*
 * Normal-scheduler (< 2 us) async GPU kernel invocation:
 *   gpu_invoke_async(gpu_kernel, inputs, out_sizes, scratch_bytes, dims_tuple, mode, donations, stream_idx, ref)
 *
 * - Accepts mixed [DfmGpuBuf | binary | {:scalar, u64}] in ALL modes (:device, :device_async, :host).
 * - Enforces deadlock-free cross-stream causal barrier by returning {:need_sync, [{stream_idx, seq}, ...]}
 *   when num_streams > 1 and an input has unsynced writes/reads on another stream.
 * - Single contiguous allocation for job payload arrays; zero DirtyIo threads consumed.
 */
static ERL_NIF_TERM nif_gpu_invoke_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 9) return enif_make_badarg(env);

    DfmGpuKernel *k = NULL;
    unsigned int in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    int stream_idx = 0;
    DfmGpuInvokeMode mode;

    if (!enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->dev || !k->state_addr ||
        !enif_get_list_length(env, argv[1], &in_len) ||
        !enif_get_list_length(env, argv[2], &out_len) ||
        !enif_get_int64(env, argv[3], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_list_length(env, argv[6], &don_len) ||
        (don_len != 0 && don_len != out_len) ||
        !enif_get_int(env, argv[7], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[8])) {
        return enif_make_badarg(env);
    }

    if (enif_is_identical(argv[5], g_atoms.device)) {
        mode = DFM_GPU_MODE_DEVICE_SYNC;
    } else if (enif_is_identical(argv[5], g_atoms.device_async)) {
        mode = DFM_GPU_MODE_DEVICE_ASYNC;
    } else if (enif_is_identical(argv[5], g_atoms.host)) {
        mode = DFM_GPU_MODE_HOST;
    } else {
        return enif_make_badarg(env);
    }

    DfmGpuDevice *d = k->dev;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    int dims_arity = 0;
    const ERL_NIF_TERM *dims_elems = NULL;
    if (!enif_get_tuple(env, argv[4], &dims_arity, &dims_elems)) {
        return enif_make_badarg(env);
    }

    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;
    unsigned int dims_n = (dims_arity > 0) ? (unsigned int)dims_arity : 1;

    size_t off_in_bufs = 0;
    size_t off_pinned = align8_sz(off_in_bufs + in_n * sizeof(DfmGpuBuf *));
    size_t off_bin_terms = align8_sz(off_pinned + in_n * sizeof(DfmGpuBacking *));
    size_t off_scalars = align8_sz(off_bin_terms + in_n * sizeof(ERL_NIF_TERM));
    size_t off_in_allocs = align8_sz(off_scalars + in_n * sizeof(uint64_t));
    size_t off_out_sizes = align8_sz(off_in_allocs + in_n * sizeof(int64_t));
    size_t off_out_allocs = align8_sz(off_out_sizes + out_n * sizeof(int64_t));
    size_t off_don_slots = align8_sz(off_out_allocs + out_n * sizeof(int64_t));
    size_t off_dims = align8_sz(off_don_slots + out_n * sizeof(int64_t));
    size_t off_in_is_bin = align8_sz(off_dims + dims_n * sizeof(int64_t));
    size_t off_in_is_scalar = align8_sz(off_in_is_bin + in_n);
    size_t off_don_est = align8_sz(off_in_is_scalar + in_n);
    size_t total_slab = align8_sz(off_don_est + out_n);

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
    uint64_t *in_scalars = (uint64_t *)(base + off_scalars);
    int64_t *in_allocs = (int64_t *)(base + off_in_allocs);
    int64_t *out_sizes = (int64_t *)(base + off_out_sizes);
    int64_t *out_allocs = (int64_t *)(base + off_out_allocs);
    int64_t *don_slots = (int64_t *)(base + off_don_slots);
    int64_t *dims_arr = (int64_t *)(base + off_dims);
    unsigned char *in_is_bin = (unsigned char *)(base + off_in_is_bin);
    unsigned char *in_is_scalar = (unsigned char *)(base + off_in_is_scalar);
    unsigned char *don_est = (unsigned char *)(base + off_don_est);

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
    int has_bin_in = 0;

    for (int i = 0; i < dims_arity; i++) {
        ErlNifSInt64 v = 0;
        if (!enif_get_int64(env, dims_elems[i], &v)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        dims_arr[i] = (int64_t)v;
    }

    /* 1. Parse inputs, outputs, and donations outside retire_lock. */
    ERL_NIF_TERM cur = argv[1], head = 0;
    int has_gpu_buf_in = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &cur)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        DfmGpuBuf *b = NULL;
        ErlNifBinary bin = {0};
        int tup_arity = 0;
        const ERL_NIF_TERM *tup_elems = NULL;
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b || b->dev != d) {
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
                goto fail;
            }
            in_bufs[i] = b;
            has_gpu_buf_in = 1;
        } else if (enif_inspect_binary(env, head, &bin)) {
            in_is_bin[i] = 1;
            has_bin_in = 1;
            in_bin_terms[i] = enif_make_copy(jenv, head);
            if (bin.size > 0) {
                in_allocs[i] = quantize_alloc_bytes(d, (int64_t)bin.size);
                if (in_allocs[i] == INT64_MAX) {
                    err_result = make_oom_error(env, 1, in_allocs[i]);
                    goto fail;
                }
            }
        } else if (enif_get_tuple(env, head, &tup_arity, &tup_elems) && tup_arity == 2 &&
                   enif_is_identical(tup_elems[0], g_atoms.scalar)) {
            ErlNifUInt64 uval = 0;
            if (!enif_get_uint64(env, tup_elems[1], &uval)) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            in_is_scalar[i] = 1;
            in_scalars[i] = (uint64_t)uval;
        } else {
            err_result = enif_make_badarg(env);
            goto fail;
        }
    }

    cur = argv[2];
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
        cur = argv[6];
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

    /* 2. Pin GPU buffer inputs in < 50 ns under retire_lock & check cross-stream causal barrier. */
    uint64_t need_sync_seq[DFM_MAX_STREAMS];
    memset(need_sync_seq, 0, sizeof(need_sync_seq));
    int any_need_sync = 0;

    if (has_gpu_buf_in) {
        int deallocated = 0;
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
        if (!deallocated && has_donations && mode != DFM_GPU_MODE_HOST) {
            for (unsigned int j = 0; j < out_len; j++) {
                int64_t ds = don_slots[j];
                if (ds < 0 || out_sizes[j] == 0) continue;
                DfmGpuBuf *b = in_bufs[ds];
                if (b != NULL && !b->deallocated && b->backing != NULL &&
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

    /* 3. Fast hard-OOM preflight using pre-quantized sizes. */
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

    /* 4. Pin ERTS resources for worker lifetime OUTSIDE all mutexes and enqueue job. */
    enif_keep_resource(d);
    enif_keep_resource(k);
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_keep_resource(in_bufs[i]);
        }
    }

    job->kind = DFM_JOB_INVOKE;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[8]);
    job->has_bin_in = has_bin_in;

    job->u.invoke.kernel = k;
    job->u.invoke.mode = mode;
    job->u.invoke.scratch_bytes = (int64_t)scratch_bytes;
    job->u.invoke.q_scratch = q_scratch;
    job->u.invoke.hard_needed = hard_needed;
    job->u.invoke.retry_needed = retry_needed;
    job->u.invoke.in_len = in_len;
    job->u.invoke.out_len = out_len;
    job->u.invoke.num_dims = (int64_t)dims_arity;
    job->u.invoke.has_donations = has_donations;
    job->u.invoke.pinned_any = pinned_any;
    job->u.invoke.slab_mem = slab_mem;
    job->u.invoke.in_bufs = in_bufs;
    job->u.invoke.pinned_ins = pinned_ins;
    job->u.invoke.in_bin_terms = in_bin_terms;
    job->u.invoke.in_is_bin = in_is_bin;
    job->u.invoke.in_is_scalar = in_is_scalar;
    job->u.invoke.in_scalars = in_scalars;
    job->u.invoke.in_allocs = in_allocs;
    job->u.invoke.out_sizes = out_sizes;
    job->u.invoke.out_allocs = out_allocs;
    job->u.invoke.don_slots = don_slots;
    job->u.invoke.don_est = don_est;
    job->u.invoke.dims = (dims_arity > 0) ? dims_arr : NULL;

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
