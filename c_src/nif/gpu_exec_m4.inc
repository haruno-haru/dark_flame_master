#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static void retire_or_quarantine_inflight_buf_m4(
    DfmGpuStream *s,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t ab,
    uint64_t seq,
    void *m4_buf
) {
    DfmGpuBacking *prev_head = s->pending_retire;
    retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, seq);
    if (m4_buf != NULL && m4_buf != DFM_M4_NOWRAP) {
        if (s->pending_retire != prev_head && s->pending_retire != NULL) {
            s->pending_retire->m4_buf = m4_buf;
        }
    }
}

static int dfm_m4_bind_owned_region_ex(
    DfmGpuDevice *d,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    int64_t host_cap_override,
    int64_t logical_len,
    int is_persistent,
    void **io_m4_buf,
    int *io_m4_resident,
    DfmM4BufBinding *out_bind
) {
    memset(out_bind, 0, sizeof(*out_bind));
    if (logical_len == 0) {
        out_bind->supported = 1u;
        return 1;
    }
    if (host_mem == NULL || d->m4_ctx == NULL) {
        return 0;
    }
    if (slab != NULL) {
        if (slab->m4_buf == NULL) {
            void *wrapped = dfm_m4_call_wrap_host(d->m4_ctx, slab->base_host, (size_t)slab->capacity);
            slab->m4_buf = wrapped ? wrapped : DFM_M4_NOWRAP;
        }
        if (slab->m4_buf == DFM_M4_NOWRAP) {
            return 0;
        }
        uintptr_t base_u = (uintptr_t)slab->base_host;
        uintptr_t ptr_u = (uintptr_t)host_mem;
        if (ptr_u < base_u) {
            return 0;
        }
        uint64_t off = (uint64_t)(ptr_u - base_u);
        uint64_t cap = (uint64_t)slab->capacity;
        if (off > cap || (uint64_t)logical_len > cap - off) {
            return 0;
        }
        out_bind->mtl_buf = slab->m4_buf;
        out_bind->base_offset = off;
        out_bind->logical_len = (uint64_t)logical_len;
        out_bind->mtl_cap = cap;
        out_bind->supported = 1u;
        return 1;
    }
    int64_t cap_i = (host_cap_override > 0) ? host_cap_override : align_up_i64(alloc_bytes, d->page_size);
    if (cap_i <= 0 || cap_i == INT64_MAX || logical_len > cap_i) {
        return 0;
    }
    if (*io_m4_buf == NULL) {
        void *wrapped = dfm_m4_call_wrap_host(d->m4_ctx, host_mem, (size_t)cap_i);
        if (wrapped != NULL) {
            *io_m4_buf = wrapped;
            if (is_persistent) {
                int resident = dfm_m4_call_residency_add(d->m4_ctx, wrapped);
                if (io_m4_resident != NULL) *io_m4_resident = resident;
            }
        } else {
            *io_m4_buf = DFM_M4_NOWRAP;
            if (io_m4_resident != NULL) *io_m4_resident = 0;
        }
    }
    if (*io_m4_buf == DFM_M4_NOWRAP) {
        return 0;
    }
    out_bind->mtl_buf = *io_m4_buf;
    out_bind->base_offset = 0;
    out_bind->logical_len = (uint64_t)logical_len;
    out_bind->mtl_cap = (uint64_t)cap_i;
    out_bind->supported = 1u;
    out_bind->persistent = (is_persistent && io_m4_resident != NULL && *io_m4_resident != 0) ? 1u : 0u;
    return 1;
}

static int dfm_m4_bind_owned_region(
    DfmGpuDevice *d,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    int64_t host_cap_override,
    int64_t logical_len,
    void **io_m4_buf,
    DfmM4BufBinding *out_bind
) {
    return dfm_m4_bind_owned_region_ex(
        d, host_mem, slab, alloc_bytes, host_cap_override, logical_len, 0, io_m4_buf, NULL, out_bind
    );
}

static uint64_t acquire_buf_or_shrink_m4_scratch(
    DfmGpuStream *s,
    int64_t alloc_bytes,
    int allow_free_scr,
    int64_t raw_scratch_bytes,
    int64_t q_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    void **out_m4_buf,
    int *out_oom_hard,
    int32_t *out_sync_err,
    DfmDlpackDeferList *defer_dlpack
) {
    if (out_sync_err) *out_sync_err = 0;
    uint64_t addr = pool_acquire_buf_m4(
        s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
    );
    if (addr != 0) return addr;
    if ((out_oom_hard && *out_oom_hard) || raw_scratch_bytes <= 0) return 0;
    if (s->scratch_addr != 0) {
        int32_t ms = free_mojo_scratch_stream(s);
        if (ms != 0) {
            if (out_sync_err) *out_sync_err = ms;
            return 0;
        }
        addr = pool_acquire_buf_m4(
            s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
        );
        if (addr != 0) return addr;
        if (out_oom_hard && *out_oom_hard) return 0;
    }
    if (s->m4_scratch_bytes <= q_scratch) return 0;
    int32_t m4s = free_m4_scratch_stream(s);
    if (m4s != 0) {
        if (out_sync_err) *out_sync_err = m4s;
        return 0;
    }
    return pool_acquire_buf_m4(
        s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
    );
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_m4_post_donate_hook)(DfmGpuBuf *b) = NULL;
#endif

static void dfm_gpu_exec_metal4_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    DfmGpuDevice *d = s->dev;
    DfmGpuInvokeMode mode = job->u.invoke.mode;
    int do_sync = (mode != DFM_GPU_MODE_DEVICE_ASYNC) ? 1 : 0;
    unsigned int in_len = job->u.invoke.in_len;
    unsigned int out_len = job->u.invoke.out_len;
    int64_t scratch_bytes = job->u.invoke.scratch_bytes;
    int64_t q_scratch = job->u.invoke.q_scratch;
    int64_t hard_needed = job->u.invoke.hard_needed;
    int64_t retry_needed = job->u.invoke.retry_needed;
    int has_donations = job->u.invoke.has_donations;

    DfmGpuBuf **in_bufs = job->u.invoke.in_bufs;
    DfmGpuBacking **pinned_ins = job->u.invoke.pinned_ins;
    ERL_NIF_TERM *in_bin_terms = job->u.invoke.in_bin_terms;
    unsigned char *in_is_bin = job->u.invoke.in_is_bin;
    int64_t *in_allocs = job->u.invoke.in_allocs;
    int64_t *out_sizes = job->u.invoke.out_sizes;
    int64_t *out_allocs = job->u.invoke.out_allocs;
    int64_t *don_slots = job->u.invoke.don_slots;
    unsigned char *don_est = job->u.invoke.don_est;

    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);

    uint64_t in_addrs_s[DFM_STACK_IO_CAP];
    void *in_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *in_slabs_s[DFM_STACK_IO_CAP];
    void *in_temp_m4_s[DFM_STACK_IO_CAP];
    ErlNifBinary in_bins_s[DFM_STACK_IO_CAP];
    DfmM4BufBinding in_binds_s[DFM_STACK_IO_CAP];

    uint64_t out_addrs_s[DFM_STACK_IO_CAP];
    void *out_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *out_slabs_s[DFM_STACK_IO_CAP];
    void *out_fresh_m4_s[DFM_STACK_IO_CAP];
    ERL_NIF_TERM out_terms_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *out_bks_s[DFM_STACK_IO_CAP];
    DfmGpuBuf *out_res_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *donated_bks_s[DFM_STACK_IO_CAP];
    DfmM4BufBinding out_binds_s[DFM_STACK_IO_CAP];

    int heap_in = (in_len > DFM_STACK_IO_CAP);
    int heap_out = (out_len > DFM_STACK_IO_CAP);
    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    uint64_t *in_addrs = heap_in ? (uint64_t *)calloc(in_n, sizeof(*in_addrs)) : in_addrs_s;
    void **in_hosts = heap_in ? (void **)calloc(in_n, sizeof(*in_hosts)) : in_hosts_s;
    DfmMetalSlab **in_slabs = heap_in ? (DfmMetalSlab **)calloc(in_n, sizeof(*in_slabs)) : in_slabs_s;
    void **in_temp_m4 = heap_in ? (void **)calloc(in_n, sizeof(*in_temp_m4)) : in_temp_m4_s;
    ErlNifBinary *in_bins = heap_in ? (ErlNifBinary *)calloc(in_n, sizeof(*in_bins)) : in_bins_s;
    DfmM4BufBinding *in_binds = heap_in ? (DfmM4BufBinding *)calloc(in_n, sizeof(*in_binds)) : in_binds_s;

    uint64_t *out_addrs = heap_out ? (uint64_t *)calloc(out_n, sizeof(*out_addrs)) : out_addrs_s;
    void **out_hosts = heap_out ? (void **)calloc(out_n, sizeof(*out_hosts)) : out_hosts_s;
    DfmMetalSlab **out_slabs = heap_out ? (DfmMetalSlab **)calloc(out_n, sizeof(*out_slabs)) : out_slabs_s;
    void **out_fresh_m4 = heap_out ? (void **)calloc(out_n, sizeof(*out_fresh_m4)) : out_fresh_m4_s;
    ERL_NIF_TERM *out_terms = heap_out ? (ERL_NIF_TERM *)calloc(out_n, sizeof(*out_terms)) : out_terms_s;
    DfmGpuBacking **out_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*out_bks)) : out_bks_s;
    DfmGpuBuf **out_res = heap_out ? (DfmGpuBuf **)calloc(out_n, sizeof(*out_res)) : out_res_s;
    DfmGpuBacking **donated_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*donated_bks)) : donated_bks_s;
    DfmM4BufBinding *out_binds = heap_out ? (DfmM4BufBinding *)calloc(out_n, sizeof(*out_binds)) : out_binds_s;

    if (!heap_in) {
        memset(in_addrs_s, 0, in_n * sizeof(*in_addrs_s));
        memset(in_hosts_s, 0, in_n * sizeof(*in_hosts_s));
        memset(in_slabs_s, 0, in_n * sizeof(*in_slabs_s));
        memset(in_temp_m4_s, 0, in_n * sizeof(*in_temp_m4_s));
        memset(in_bins_s, 0, in_n * sizeof(*in_bins_s));
        memset(in_binds_s, 0, in_n * sizeof(*in_binds_s));
    }
    if (!heap_out) {
        memset(out_addrs_s, 0, out_n * sizeof(*out_addrs_s));
        memset(out_hosts_s, 0, out_n * sizeof(*out_hosts_s));
        memset(out_slabs_s, 0, out_n * sizeof(*out_slabs_s));
        memset(out_fresh_m4_s, 0, out_n * sizeof(*out_fresh_m4_s));
        memset(out_bks_s, 0, out_n * sizeof(*out_bks_s));
        memset(out_res_s, 0, out_n * sizeof(*out_res_s));
        memset(donated_bks_s, 0, out_n * sizeof(*donated_bks_s));
        memset(out_binds_s, 0, out_n * sizeof(*out_binds_s));
    }

    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;
    int stream_quiescent = 1;
    uint64_t ticket = 0;

    if (!in_addrs || !in_hosts || !in_slabs || !in_temp_m4 || !in_bins || !in_binds ||
        !out_addrs || !out_hosts || !out_slabs || !out_fresh_m4 || !out_terms ||
        !out_bks || !out_res || !donated_bks || !out_binds) {
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    /* Native Metal 4 bridge is disabled on unpinned inline fallback or when context is absent. */
    if (inline_env != NULL || d->m4_ctx == NULL || !d->supports_host_wrap) {
        dfm_m4_call_record_fallback();
        reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
        goto finish;
    }

    if (s->m4_stream == NULL) {
        s->m4_stream = dfm_m4_call_stream_create(d->m4_ctx);
        if (s->m4_stream == NULL) {
            dfm_m4_call_record_fallback();
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
            goto finish;
        }
    }

    ErlNifBinary plan_bin = {0};
    if (!enif_inspect_binary(job->env, job->u.invoke.plan_term, &plan_bin) ||
        plan_bin.size < sizeof(DfmM4PlanHdr)) {
        reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_bounds_error);
        goto finish;
    }

    /* Pre-check all existing GPU inputs BEFORE touching donations or allocating buffers. */
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_bin[i]) {
            enif_inspect_binary(job->env, in_bin_terms[i], &in_bins[i]);
        } else if (pinned_ins[i] != NULL) {
            if (dfm_backing_is_faulted(d, pinned_ins[i])) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
                goto finish;
            }
            if (pinned_ins[i]->origin != DFM_BACKING_OWNED || pinned_ins[i]->host_mem == NULL) {
                dfm_m4_call_record_fallback();
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
                goto finish;
            }
            in_addrs[i] = pinned_ins[i]->buf_addr;
        } else {
            in_addrs[i] = d->empty_buf_addr;
        }
    }

    drain_retired_stream_ex(s, 0, defer_dlpack);

    int alloc_ok = 1;
    int oom_hard = 0;
    int pre_encode_err = DFM_M4_OK;
    int32_t m4_rc = DFM_M4_OK;
    int32_t enter_rc = 0;
    int32_t scratch_sync_err = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;
    int claimed_any_donation = 0;
    int encoded_any = 0;

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) continue;
        if (in_bins[i].size == 0) {
            in_addrs[i] = d->empty_buf_addr;
            in_binds[i].supported = 1u;
            continue;
        }
        in_addrs[i] = acquire_buf_or_shrink_m4_scratch(
            s, in_allocs[i], allow_free_scr, scratch_bytes, q_scratch,
            &in_hosts[i], &in_slabs[i], &in_temp_m4[i], &oom_hard, &scratch_sync_err, defer_dlpack
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        if (in_hosts[i] == NULL) {
            pre_encode_err = DFM_M4_E_UNSUPPORTED;
            alloc_ok = 0;
            break;
        }
        memcpy(in_hosts[i], in_bins[i].data, in_bins[i].size);
        if (!dfm_m4_bind_owned_region(
                d, in_hosts[i], in_slabs[i], in_allocs[i], 0,
                (int64_t)in_bins[i].size, &in_temp_m4[i], &in_binds[i])) {
            pre_encode_err = DFM_M4_E_UNSUPPORTED;
            alloc_ok = 0;
            break;
        }
    }

    if (alloc_ok) {
        for (unsigned int i = 0; i < in_len; i++) {
            if (in_is_bin[i]) continue;
            if (pinned_ins[i] == NULL) {
                in_binds[i].supported = 1u;
                continue;
            }
            if (!dfm_m4_bind_owned_region_ex(
                    d, pinned_ins[i]->host_mem, pinned_ins[i]->slab,
                    pinned_ins[i]->alloc_bytes, pinned_ins[i]->host_cap,
                    in_bufs[i]->nbytes,
                    (pinned_ins[i]->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u,
                    &pinned_ins[i]->m4_buf, &pinned_ins[i]->m4_resident, &in_binds[i])) {
                pre_encode_err = DFM_M4_E_UNSUPPORTED;
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_addrs[j] = d->empty_buf_addr;
                out_binds[j].supported = 1u;
                continue;
            }
            if (don_est[j]) {
                continue;
            }
            out_addrs[j] = acquire_buf_or_shrink_m4_scratch(
                s, out_allocs[j], allow_free_scr, scratch_bytes, q_scratch,
                &out_hosts[j], &out_slabs[j], &out_fresh_m4[j], &oom_hard, &scratch_sync_err, defer_dlpack
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
            if (!dfm_m4_bind_owned_region(
                    d, out_hosts[j], out_slabs[j], out_allocs[j], 0,
                    out_sizes[j], &out_fresh_m4[j], &out_binds[j])) {
                pre_encode_err = DFM_M4_E_UNSUPPORTED;
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok && has_donations && mode != DFM_GPU_MODE_HOST) {
        while (alloc_ok) {
            int need_fallback = 0;
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                int64_t ds = don_slots[j];
                DfmGpuBuf *b = in_bufs[ds];
                if (!(b != NULL && !b->deallocated && b->donation_pending == 0 && b->backing != NULL &&
                      b->backing->origin == DFM_BACKING_OWNED &&
                      backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                      atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2 &&
                      all_other_streams_completed(d, s->stream_id, b->backing))) {
                    don_est[j] = 0;
                    need_fallback = 1;
                }
            }
            if (!need_fallback) {
                for (unsigned int j = 0; j < out_len; j++) {
                    if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                    int64_t ds = don_slots[j];
                    DfmGpuBuf *b = in_bufs[ds];
                    DfmGpuBacking *bk = b->backing;
                    b->backing = NULL;
                    b->deallocated = 1;
                    b->donation_pending = 1;
                    donated_bks[j] = bk;
                    out_addrs[j] = bk->buf_addr;
                    out_hosts[j] = bk->host_mem;
                    out_slabs[j] = bk->slab;
                    out_binds[j] = in_binds[ds];
                    claimed_any_donation = 1;
                }
                pthread_mutex_unlock(&d->retire_lock);
#ifdef DFM_NIF_TEST_HOOKS
                if (g_dfm_test_m4_post_donate_hook != NULL) {
                    for (unsigned int j = 0; j < out_len; j++) {
                        if (donated_bks[j] != NULL) {
                            g_dfm_test_m4_post_donate_hook(in_bufs[don_slots[j]]);
                        }
                    }
                }
#endif
                break;
            }
            pthread_mutex_unlock(&d->retire_lock);

            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                hard_needed = add_sat_i64(hard_needed, out_allocs[j]);
                retry_needed = add_sat_i64(retry_needed, out_allocs[j]);
            }
            int64_t cur_mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
            if (cur_mem_limit > 0 && hard_needed > cur_mem_limit) {
                oom_hard = 1;
                alloc_ok = 0;
                break;
            }
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                out_addrs[j] = acquire_buf_or_shrink_m4_scratch(
                    s, out_allocs[j], allow_free_scr, scratch_bytes, q_scratch,
                    &out_hosts[j], &out_slabs[j], &out_fresh_m4[j], &oom_hard, &scratch_sync_err, defer_dlpack
                );
                if (out_addrs[j] == 0) {
                    alloc_ok = 0;
                    break;
                }
                if (!dfm_m4_bind_owned_region(
                        d, out_hosts[j], out_slabs[j], out_allocs[j], 0,
                        out_sizes[j], &out_fresh_m4[j], &out_binds[j])) {
                    pre_encode_err = DFM_M4_E_UNSUPPORTED;
                    alloc_ok = 0;
                    break;
                }
            }
        }
    }

    /*
     * Ensure and bind stream scratch strictly AFTER all acquire_buf_or_shrink_m4_scratch
     * loops (including donation fallback) so s->m4_scratch cannot be freed while bound.
     */
    DfmM4BufBinding scr_bind;
    memset(&scr_bind, 0, sizeof(scr_bind));
    scr_bind.supported = 1u;
    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_m4_scratch_stream(s, scratch_bytes, 0, &oom_hard, &scratch_sync_err, defer_dlpack) != 0 ||
            s->m4_scratch == NULL || s->m4_scratch_bytes < scratch_bytes) {
            alloc_ok = 0;
        } else {
            scr_bind.mtl_buf = s->m4_scratch;
            scr_bind.base_offset = 0;
            scr_bind.logical_len = (uint64_t)scratch_bytes;
            scr_bind.mtl_cap = (uint64_t)s->m4_scratch_bytes;
            scr_bind.supported = 1u;
        }
    }

    if (alloc_ok) {
        /* Validate plan against bound buffers BEFORE draining an active Mojo queue. */
        if (s->inflight_q == DFM_Q_MOJO) {
            int32_t vrc = dfm_m4_call_validate_plan(
                d->m4_ctx, plan_bin.data, plan_bin.size,
                in_binds, in_len, out_binds, out_len, &scr_bind,
                job->u.invoke.jit_views, job->u.invoke.num_jit
            );
            if (vrc != DFM_M4_OK) {
                if (vrc == DFM_M4_E_UNSUPPORTED || vrc == DFM_M4_E_BOUNDS) {
                    pre_encode_err = vrc;
                } else {
                    m4_rc = vrc;
                }
            }
        }
        if (pre_encode_err == DFM_M4_OK && m4_rc == DFM_M4_OK) {
            enter_rc = dfm_stream_enter_queue(s, DFM_Q_M4);
        }
        if (pre_encode_err == DFM_M4_OK && m4_rc == DFM_M4_OK && enter_rc == 0) {
            uint64_t next_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) + 1;
            int did_encode = 0;
            uint64_t m4_comp_seq = 0;
            m4_rc = dfm_m4_call_stream_exec(
                s->m4_stream, plan_bin.data, plan_bin.size,
                in_binds, in_len, out_binds, out_len, &scr_bind,
                job->u.invoke.jit_views, job->u.invoke.num_jit,
                next_seq, do_sync, &did_encode, &m4_comp_seq
            );
            if (m4_rc == DFM_M4_E_UNSUPPORTED || m4_rc == DFM_M4_E_BOUNDS) {
                pre_encode_err = m4_rc;
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else if (!did_encode) {
                /* Pre-dispatch failure (e.g. CB creation nil or prior stream fault): zero GPU work encoded. */
                if (m4_rc == DFM_M4_E_GPU) {
                    dfm_stream_mark_m4_failed(s, m4_comp_seq + 1u);
                }
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else {
                encoded_any = 1;
                /* Publish submitted_seq BEFORE advancing completed_seq/retired_seq. */
                ticket = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
                if (claimed_any_donation) {
                    pthread_mutex_lock(&d->retire_lock);
                    for (unsigned int j = 0; j < out_len; j++) {
                        if (donated_bks[j] != NULL) {
                            in_bufs[don_slots[j]]->donation_pending = 0;
                        }
                    }
                    pthread_mutex_unlock(&d->retire_lock);
                }
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                for (unsigned int i = 0; i < in_len; i++) {
                    if (pinned_ins[i] != NULL) {
                        atomic_store_explicit(&pinned_ins[i]->used_seq[s->stream_id], ticket, memory_order_release);
                    }
                }
                for (unsigned int j = 0; j < out_len; j++) {
                    if (donated_bks[j] != NULL) {
                        atomic_store_explicit(&donated_bks[j]->used_seq[s->stream_id], ticket, memory_order_release);
                        atomic_store_explicit(&donated_bks[j]->writer_stream, s->stream_id, memory_order_release);
                        atomic_store_explicit(&donated_bks[j]->writer_seq, ticket, memory_order_release);
                    }
                }
                if (m4_rc == DFM_M4_OK) {
                    if (do_sync) {
                        if (s->m4_failed_seq == 0) {
                            s->inflight_q = DFM_Q_IDLE;
                            dfm_stream_set_completed_and_retired(s, ticket);
                            maybe_trim_m4_scratch_stream(s);
                        }
                    } else {
                        s->inflight_q = DFM_Q_M4;
                        stream_quiescent = 0;
                    }
                } else {
                    if (m4_rc == DFM_M4_E_GPU) {
                        dfm_stream_mark_m4_failed(s, m4_comp_seq + 1u);
                    }
                    s->inflight_q = DFM_Q_M4;
                    stream_quiescent = (gpu_sync_stream(s) == 0);
                }
            }
        }
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i] || in_addrs[i] == 0 || in_addrs[i] == d->empty_buf_addr) continue;
        if (alloc_ok && encoded_any && m4_rc == DFM_M4_OK && !do_sync) {
            DfmGpuBacking *tbk = make_backing(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], s->stream_id, ticket);
            if (tbk) {
                tbk->m4_buf = in_temp_m4[i];
                in_temp_m4[i] = NULL;
                tbk->next = s->pending_retire;
                s->pending_retire = tbk;
                s->pending_retire_bytes += in_allocs[i];
                atomic_fetch_add_explicit(&d->pending_retire_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (stream_quiescent) {
                pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
                in_temp_m4[i] = NULL;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (gpu_sync_stream(s) == 0) {
                stream_quiescent = 1;
                pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
                in_temp_m4[i] = NULL;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else {
                /* Recovery sync observed a GPU fault: never return {:ok, outputs}. */
                m4_rc = DFM_M4_E_GPU;
                alloc_ok = 0;
                in_temp_m4[i] = NULL;
                atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&d->quarantined_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            }
        } else if (stream_quiescent) {
            pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
            in_temp_m4[i] = NULL;
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
        } else {
            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (qseq < ticket) qseq = ticket;
            retire_or_quarantine_inflight_buf_m4(
                s, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], qseq, in_temp_m4[i]
            );
            in_temp_m4[i] = NULL;
        }
        in_addrs[i] = 0;
        in_hosts[i] = NULL;
        in_slabs[i] = NULL;
    }

    if (!alloc_ok || enter_rc != 0 || pre_encode_err != DFM_M4_OK || m4_rc != DFM_M4_OK) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (stream_quiescent) {
                    pool_push_idle_m4(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], out_fresh_m4[j]);
                    out_fresh_m4[j] = NULL;
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf_m4(
                        s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq, out_fresh_m4[j]
                    );
                    out_fresh_m4[j] = NULL;
                }
                out_addrs[j] = 0;
                out_hosts[j] = NULL;
                out_slabs[j] = NULL;
            }
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    DfmGpuBuf *b = in_bufs[don_slots[j]];
                    if (!encoded_any) {
                        if (b->donation_pending == 2) {
                            /* Concurrent nif_gpu_deallocate arrived during reservation. */
                            b->donation_pending = 0;
                            backing_unref_locked(d, donated_bks[j]);
                        } else {
                            /* Lossless rollback: zero GPU work was encoded, restore donated buffer intact. */
                            b->backing = donated_bks[j];
                            b->deallocated = 0;
                            b->donation_pending = 0;
                        }
                    } else {
                        b->donation_pending = 0;
                        backing_unref_locked(d, donated_bks[j]);
                    }
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        if (pre_encode_err == DFM_M4_E_UNSUPPORTED) {
            dfm_m4_call_record_fallback();
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
        } else if (pre_encode_err == DFM_M4_E_BOUNDS) {
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_bounds_error);
        } else if (enter_rc != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, enter_rc));
        } else if (scratch_sync_err != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, scratch_sync_err));
        } else if (m4_rc == DFM_M4_E_READONLY_MUTATED) {
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.readonly_input_mutated);
        } else if (m4_rc != DFM_M4_OK) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -m4_rc));
        } else {
            reply_val = make_oom_error(reply_env, oom_hard, oom_hard ? hard_needed : retry_needed);
        }
        goto finish;
    }

    int64_t total_out_alloc = 0;
    uint64_t nonempty_outs = 0;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] > 0 && donated_bks[j] == NULL) {
            total_out_alloc = add_sat_i64(total_out_alloc, out_allocs[j]);
            nonempty_outs++;
        }
    }
    if (total_out_alloc > 0) {
        int64_t now_live = atomic_fetch_add_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed) + total_out_alloc;
        update_peak_bytes(d, now_live);
        atomic_fetch_add_explicit(&d->alloc_seq, nonempty_outs, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, total_out_alloc, memory_order_relaxed);
    }

    int wrap_ok = 1;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode != DFM_GPU_MODE_HOST) {
                DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
                if (!b) { wrap_ok = 0; break; }
                b->dev = NULL;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 1;
                out_res[j] = b;
            }
            continue;
        }
        DfmGpuBacking *bk = (donated_bks[j] != NULL)
            ? donated_bks[j]
            : make_backing(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket);
        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
        if (!bk || !b) {
            if (donated_bks[j] == NULL) free(bk);
            wrap_ok = 0;
            break;
        }
        if (donated_bks[j] == NULL && out_fresh_m4[j] != NULL) {
            bk->m4_buf = out_fresh_m4[j];
            out_fresh_m4[j] = NULL;
        }
        b->dev = NULL;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 1;
        out_bks[j] = bk;
        out_res[j] = b;
    }

    if (!wrap_ok) {
        int out_quiescent = (do_sync || stream_quiescent) ? 1 : (gpu_sync_stream(s) == 0);
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_res[j] != NULL) {
                enif_release_resource(out_res[j]);
                out_res[j] = NULL;
            }
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (out_quiescent) {
                    if (out_bks[j] != NULL && out_bks[j]->m4_buf != NULL) {
                        dfm_m4_call_unwrap_buf(out_bks[j]->m4_buf);
                        out_bks[j]->m4_buf = NULL;
                    }
                    if (out_fresh_m4[j] != NULL) {
                        dfm_m4_call_unwrap_buf(out_fresh_m4[j]);
                        out_fresh_m4[j] = NULL;
                    }
                    free(out_bks[j]);
                    out_bks[j] = NULL;
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                } else {
                    DfmGpuBacking *qbk = out_bks[j];
                    out_bks[j] = NULL;
                    if (qbk == NULL) {
                        qbk = make_backing(
                            d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket
                        );
                        if (qbk != NULL) {
                            qbk->m4_buf = out_fresh_m4[j];
                            out_fresh_m4[j] = NULL;
                        }
                    }
                    if (qbk != NULL) {
                        qbk->next = s->pending_retire;
                        s->pending_retire = qbk;
                        s->pending_retire_bytes += out_allocs[j];
                        atomic_fetch_add_explicit(&d->pending_retire_bytes, out_allocs[j], memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&d->quarantined_bytes, out_allocs[j], memory_order_relaxed);
                    }
                }
            } else if (donated_bks[j] == NULL) {
                free(out_bks[j]);
                out_bks[j] = NULL;
            }
        }
        if (total_out_alloc > 0) {
            atomic_fetch_sub_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed);
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(d, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode == DFM_GPU_MODE_HOST) {
                out_terms[j] = make_bin_len(reply_env, "", 0);
            } else {
                DfmGpuBuf *b = out_res[j];
                enif_keep_resource(d);
                b->dev = d;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 0;
                out_terms[j] = enif_make_resource(reply_env, b);
                enif_release_resource(b);
            }
            continue;
        }
        DfmGpuBuf *b = out_res[j];
        enif_keep_resource(d);
        b->dev = d;
        b->backing = out_bks[j];
        b->nbytes = out_sizes[j];
        b->deallocated = 0;
        if (mode == DFM_GPU_MODE_HOST && out_hosts[j] != NULL) {
            out_terms[j] = enif_make_resource_binary(reply_env, b, out_hosts[j], (size_t)out_sizes[j]);
        } else {
            out_terms[j] = enif_make_resource(reply_env, b);
        }
        enif_release_resource(b);
    }

    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, enif_make_list_from_array(reply_env, out_terms, out_len));

finish:
    if (stream_quiescent && s->inflight_q == DFM_Q_IDLE) {
        maybe_trim_m4_scratch_stream(s);
    }

    if (job->u.invoke.pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    if (inline_env != NULL) {
        if (inline_reply) *inline_reply = reply_val;
        pthread_mutex_unlock(&s->inline_lock);
        dfm_gpu_inline_finish_dlpack_deleters(s, &inline_deferred_dlpack, NULL, 0);
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_release_resource(in_bufs[i]);
        }
    }
    for (unsigned int k = 0; k < job->u.invoke.num_jit; k++) {
        if (job->u.invoke.jit_res != NULL && job->u.invoke.jit_res[k] != NULL) {
            enif_release_resource(job->u.invoke.jit_res[k]);
        }
    }

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);

    enif_release_resource(d);

    if (heap_in) {
        free(in_addrs); free(in_hosts); free(in_slabs); free(in_temp_m4); free(in_bins); free(in_binds);
    }
    if (heap_out) {
        free(out_addrs); free(out_hosts); free(out_slabs); free(out_fresh_m4);
        free(out_terms); free(out_bks); free(out_res); free(donated_bks); free(out_binds);
    }
    free(job->u.invoke.slab_mem);
    free(job);
}
