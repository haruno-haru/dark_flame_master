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
    char ctx_reason[128];
    snprintf(ctx_reason, sizeof(ctx_reason), "%s", rt_state->m4_ctx_reason);
    pthread_mutex_unlock(&rt_state->lock);

    if (ctx_state == 1) {
        info.context_ready = 1;
        info.fast_nax_ok = fast_nax;
        info.staged_w4_ok = staged_w4;
        info.prefill_nax_ok = prefill_nax;
    } else if (ctx_state == -1) {
        info.enabled = 0;
        info.context_ready = 0;
        info.fast_nax_ok = 0;
        info.staged_w4_ok = 0;
        info.prefill_nax_ok = 0;
        if (ctx_reason[0] != '\0') {
            snprintf(info.reason, sizeof(info.reason), "%s", ctx_reason);
        }
    }

    ERL_NIF_TERM keys[] = {
        g_atoms.k_compiled,
        g_atoms.k_available,
        g_atoms.k_enabled,
        g_atoms.k_apple10_nax,
        g_atoms.k_context_ready,
        g_atoms.k_fast_nax_ok,
        g_atoms.k_staged_w4_ok,
        g_atoms.k_prefill_nax_ok,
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
        g_atoms.k_device_name,
        g_atoms.k_reason
    };
    ERL_NIF_TERM vals[] = {
        info.compiled ? g_atoms.true_atom : g_atoms.false_atom,
        info.available ? g_atoms.true_atom : g_atoms.false_atom,
        info.enabled ? g_atoms.true_atom : g_atoms.false_atom,
        info.apple10_nax ? g_atoms.true_atom : g_atoms.false_atom,
        info.context_ready ? g_atoms.true_atom : g_atoms.false_atom,
        info.fast_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.staged_w4_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.prefill_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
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
        make_cstr_binary(env, info.device_name),
        make_cstr_binary(env, info.reason)
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct Metal 4 bridge info map");
    }
    return map;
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

/*
 * Normal-scheduler (< 2 us) async native Metal 4 POD plan execution:
 *   gpu_exec_metal4_async(gpu_ctx, plan_bin, inputs, out_sizes, scratch_bytes, mode, donations, stream_idx, ref)
 */
static ERL_NIF_TERM nif_gpu_exec_metal4_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 9) return enif_make_badarg(env);

    DfmGpuDevice *d = NULL;
    ErlNifBinary plan_bin = {0};
    unsigned int in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    int stream_idx = 0;
    DfmGpuInvokeMode mode;

    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_inspect_binary(env, argv[1], &plan_bin) ||
        !enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len) ||
        !enif_get_int64(env, argv[4], &scratch_bytes) || scratch_bytes < 0 ||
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

    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    if (d->m4_ctx == NULL || !d->supports_host_wrap || !g_dfm_priv.pinned) {
        dfm_m4_call_record_fallback();
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
    }
    if (plan_bin.size < sizeof(DfmM4PlanHdr)) {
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

    cur = argv[3];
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

    job->kind = DFM_JOB_METAL4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[8]);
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
