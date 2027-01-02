#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- GPU Worker Job Executor ---------------- */

static void dfm_job_begin_reply_env(
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ErlNifEnv **out_env,
    int *out_separate,
    ERL_NIF_TERM *out_ref
) {
    if (inline_env != NULL) {
        *out_env = inline_env;
        *out_separate = 0;
        *out_ref = 0;
    } else if (job->has_bin_in) {
        ErlNifEnv *m = enif_alloc_env();
        if (m != NULL) {
            *out_env = m;
            *out_separate = 1;
            *out_ref = enif_make_copy(m, job->ref);
        } else {
            *out_env = job->env;
            *out_separate = 0;
            *out_ref = job->ref;
        }
    } else {
        *out_env = job->env;
        *out_separate = 0;
        *out_ref = job->ref;
    }
}

/* Must ALWAYS be called OUTSIDE all mutexes. */
static void dfm_job_deliver_and_free_envs(
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply,
    ErlNifEnv *reply_env,
    int separate_env,
    ERL_NIF_TERM reply_ref,
    ERL_NIF_TERM reply_val
) {
    if (inline_env != NULL) {
        if (inline_reply) *inline_reply = reply_val;
        if (job->env != NULL) {
            enif_free_env(job->env);
            job->env = NULL;
        }
    } else {
        ERL_NIF_TERM msg = enif_make_tuple2(reply_env, reply_ref, reply_val);
        (void)enif_send(NULL, &job->caller, reply_env, msg);
        /*
         * Always free reply_env outside all mutexes: if enif_send returned 0 (dead caller),
         * ERTS runs all DfmGpuBuf / DfmGpuKernel / resource-binary dtors cleanly (0 B leak).
         */
        enif_free_env(reply_env);
        if (separate_env && job->env != NULL) {
            enif_free_env(job->env);
        }
        job->env = NULL;
    }
}

static void dfm_job_drop_dead_caller(DfmGpuJob *job) {
    DfmGpuDevice *d = job->dev;
    if (job->env != NULL) {
        enif_free_env(job->env);
        job->env = NULL;
    }
    switch (job->kind) {
        case DFM_JOB_LOAD_KERNEL_INIT:
            free(job->u.load_kernel.retire_node);
            break;
        case DFM_JOB_FROM_BINARY:
            if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST ||
                job->u.from_bin.submode == DFM_FROM_BIN_NEW_SLAB) {
                free(job->u.from_bin.host_mem);
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                slab_release_slice_unlocked(d, job->u.from_bin.slab,
                                            job->u.from_bin.host_mem, job->u.from_bin.ab);
            }
            if (job->u.from_bin.inflight_accounted) {
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, job->u.from_bin.ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, job->u.from_bin.ab, memory_order_release);
            }
            break;
        case DFM_JOB_FROM_FILE_RANGES:
            dfm_free_file_ranges_payload(
                job->u.from_file_ranges.fds,
                job->u.from_file_ranges.num_files,
                job->u.from_file_ranges.ranges
            );
            job->u.from_file_ranges.fds = NULL;
            job->u.from_file_ranges.ranges = NULL;
            break;
        case DFM_JOB_WAIT_EVENT_M4:
            if (job->u.wait_event.event != NULL) {
                enif_release_resource(job->u.wait_event.event);
                job->u.wait_event.event = NULL;
            }
            break;
        case DFM_JOB_PREFAULT_M4:
            if (job->u.prefault.pinned != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                for (uint32_t i = 0; i < job->u.prefault.count; i++) {
                    if (job->u.prefault.pinned[i] != NULL) {
                        backing_unref_locked(d, job->u.prefault.pinned[i]);
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            if (job->u.prefault.bufs != NULL) {
                for (uint32_t i = 0; i < job->u.prefault.count; i++) {
                    if (job->u.prefault.bufs[i] != NULL) {
                        enif_release_resource(job->u.prefault.bufs[i]);
                    }
                }
            }
            free(job->u.prefault.bufs);
            free(job->u.prefault.pinned);
            job->u.prefault.bufs = NULL;
            job->u.prefault.pinned = NULL;
            break;
        case DFM_JOB_TO_BINARY:
            if (job->u.to_bin.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_bin.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_TO_POINTER:
            if (job->u.to_ptr.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_ptr.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_TO_DLPACK:
            if (job->u.to_dlpack.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_dlpack.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_FROM_DLPACK:
            if (job->u.from_dlpack.cap != NULL) {
                atomic_store_explicit(&job->u.from_dlpack.cap->state, 0u, memory_order_release);
                enif_release_resource(job->u.from_dlpack.cap);
                job->u.from_dlpack.cap = NULL;
            }
            break;
        case DFM_JOB_INVOKE:
        case DFM_JOB_METAL4:
            if (job->u.invoke.pinned_any) {
                pthread_mutex_lock(&d->retire_lock);
                for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                    if (job->u.invoke.pinned_ins[i] != NULL) {
                        backing_unref_locked(d, job->u.invoke.pinned_ins[i]);
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                if (job->u.invoke.in_bufs[i] != NULL) {
                    enif_release_resource(job->u.invoke.in_bufs[i]);
                }
            }
            for (unsigned int k = 0; k < job->u.invoke.num_jit; k++) {
                if (job->u.invoke.jit_res != NULL && job->u.invoke.jit_res[k] != NULL) {
                    enif_release_resource(job->u.invoke.jit_res[k]);
                }
            }
            if (job->u.invoke.kernel != NULL) {
                enif_release_resource(job->u.invoke.kernel);
            }
            free(job->u.invoke.slab_mem);
            break;
        default:
            break;
    }
    if (d != NULL) {
        enif_release_resource(d);
    }
    free(job);
}

static void dfm_gpu_exec_invoke_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    DfmGpuDevice *d = s->dev;
    DfmGpuKernel *k = job->u.invoke.kernel;
    DfmGpuInvokeMode mode = job->u.invoke.mode;
    int do_sync = (mode != DFM_GPU_MODE_DEVICE_ASYNC) ? 1 : 0;
    unsigned int in_len = job->u.invoke.in_len;
    unsigned int out_len = job->u.invoke.out_len;
    int64_t num_dims = job->u.invoke.num_dims;
    int64_t scratch_bytes = job->u.invoke.scratch_bytes;
    int64_t q_scratch = job->u.invoke.q_scratch;
    int64_t hard_needed = job->u.invoke.hard_needed;
    int64_t retry_needed = job->u.invoke.retry_needed;
    int has_donations = job->u.invoke.has_donations;

    DfmGpuBuf **in_bufs = job->u.invoke.in_bufs;
    DfmGpuBacking **pinned_ins = job->u.invoke.pinned_ins;
    ERL_NIF_TERM *in_bin_terms = job->u.invoke.in_bin_terms;
    unsigned char *in_is_bin = job->u.invoke.in_is_bin;
    unsigned char *in_is_scalar = job->u.invoke.in_is_scalar;
    uint64_t *in_scalars = job->u.invoke.in_scalars;
    int64_t *in_allocs = job->u.invoke.in_allocs;
    int64_t *out_sizes = job->u.invoke.out_sizes;
    int64_t *out_allocs = job->u.invoke.out_allocs;
    int64_t *don_slots = job->u.invoke.don_slots;
    unsigned char *don_est = job->u.invoke.don_est;
    int64_t *dims_ptr = job->u.invoke.dims;

    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);

    uint64_t in_addrs_s[DFM_STACK_IO_CAP];
    void *in_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *in_slabs_s[DFM_STACK_IO_CAP];
    ErlNifBinary in_bins_s[DFM_STACK_IO_CAP];

    uint64_t out_addrs_s[DFM_STACK_IO_CAP];
    void *out_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *out_slabs_s[DFM_STACK_IO_CAP];
    ERL_NIF_TERM out_terms_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *out_bks_s[DFM_STACK_IO_CAP];
    DfmGpuBuf *out_res_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *donated_bks_s[DFM_STACK_IO_CAP];

    int heap_in = (in_len > DFM_STACK_IO_CAP);
    int heap_out = (out_len > DFM_STACK_IO_CAP);
    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    uint64_t *in_addrs = heap_in ? (uint64_t *)calloc(in_n, sizeof(*in_addrs)) : in_addrs_s;
    void **in_hosts = heap_in ? (void **)calloc(in_n, sizeof(*in_hosts)) : in_hosts_s;
    DfmMetalSlab **in_slabs = heap_in ? (DfmMetalSlab **)calloc(in_n, sizeof(*in_slabs)) : in_slabs_s;
    ErlNifBinary *in_bins = heap_in ? (ErlNifBinary *)calloc(in_n, sizeof(*in_bins)) : in_bins_s;

    uint64_t *out_addrs = heap_out ? (uint64_t *)calloc(out_n, sizeof(*out_addrs)) : out_addrs_s;
    void **out_hosts = heap_out ? (void **)calloc(out_n, sizeof(*out_hosts)) : out_hosts_s;
    DfmMetalSlab **out_slabs = heap_out ? (DfmMetalSlab **)calloc(out_n, sizeof(*out_slabs)) : out_slabs_s;
    ERL_NIF_TERM *out_terms = heap_out ? (ERL_NIF_TERM *)calloc(out_n, sizeof(*out_terms)) : out_terms_s;
    DfmGpuBacking **out_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*out_bks)) : out_bks_s;
    DfmGpuBuf **out_res = heap_out ? (DfmGpuBuf **)calloc(out_n, sizeof(*out_res)) : out_res_s;
    DfmGpuBacking **donated_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*donated_bks)) : donated_bks_s;

    if (!heap_in) {
        memset(in_addrs_s, 0, in_n * sizeof(*in_addrs_s));
        memset(in_hosts_s, 0, in_n * sizeof(*in_hosts_s));
        memset(in_slabs_s, 0, in_n * sizeof(*in_slabs_s));
        memset(in_bins_s, 0, in_n * sizeof(*in_bins_s));
    }
    if (!heap_out) {
        memset(out_addrs_s, 0, out_n * sizeof(*out_addrs_s));
        memset(out_hosts_s, 0, out_n * sizeof(*out_hosts_s));
        memset(out_slabs_s, 0, out_n * sizeof(*out_slabs_s));
        memset(out_bks_s, 0, out_n * sizeof(*out_bks_s));
        memset(out_res_s, 0, out_n * sizeof(*out_res_s));
        memset(donated_bks_s, 0, out_n * sizeof(*donated_bks_s));
    }

    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;
    int stream_quiescent = 1;
    int used_direct_upload = 0;
    uint64_t ticket = 0;

    if (!in_addrs || !in_hosts || !in_slabs || !in_bins ||
        !out_addrs || !out_hosts || !out_slabs || !out_terms ||
        !out_bks || !out_res || !donated_bks) {
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_scalar[i]) {
            in_addrs[i] = 0;
        } else if (in_is_bin[i]) {
            enif_inspect_binary(job->env, in_bin_terms[i], &in_bins[i]);
        } else if (pinned_ins[i] != NULL) {
            if (dfm_backing_is_faulted(d, pinned_ins[i])) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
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
    int host_oom = 0;
    int32_t rc = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;
    int did_discrete_upload = 0;
    int claimed_any_donation = 0;

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) continue;
        if (in_bins[i].size == 0) {
            in_addrs[i] = d->empty_buf_addr;
            continue;
        }
        in_addrs[i] = acquire_buf_or_shrink_scratch(
            s, in_allocs[i], 0, allow_free_scr,
            scratch_bytes, q_scratch, 0, &in_hosts[i], &in_slabs[i], &oom_hard, defer_dlpack
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        if (in_hosts[i] != NULL) {
            memcpy(in_hosts[i], in_bins[i].data, in_bins[i].size);
        } else {
            int chunk_async = 0;
            int chunk_direct = 0;
            int chunk_oom = 0;
            int must_bounce = (!separate_env && inline_env == NULL) ? 1 : 0;
            rc = gpu_upload_staged(
                s, in_addrs[i], in_bins[i].data, (int64_t)in_bins[i].size,
                d->is_hip ? 1 : 0, must_bounce, &chunk_async, &chunk_direct, &chunk_oom
            );
            if (chunk_direct && (chunk_async || rc != 0)) {
                used_direct_upload = 1;
            }
            if (chunk_oom) {
                host_oom = 1;
                alloc_ok = 0;
                rc = 0;
                break;
            }
            if (rc != 0) {
                alloc_ok = 0;
                break;
            }
            if (chunk_async) {
                did_discrete_upload = 1;
            }
        }
    }

    if (alloc_ok && did_discrete_upload && !do_sync && !d->is_hip) {
        rc = gpu_sync_stream(s);
        if (rc != 0) {
            alloc_ok = 0;
        } else {
            used_direct_upload = 0;
        }
    }

    if (alloc_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_addrs[j] = d->empty_buf_addr;
                continue;
            }
            if (don_est[j]) {
                continue;
            }
            out_addrs[j] = acquire_buf_or_shrink_scratch(
                s, out_allocs[j], 0, allow_free_scr,
                scratch_bytes, q_scratch, 0, &out_hosts[j], &out_slabs[j], &oom_hard, defer_dlpack
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_scratch_stream(s, scratch_bytes, 0, &oom_hard, defer_dlpack) != 0) {
            alloc_ok = 0;
        }
    }

    int32_t enter_rc = 0;
    if (alloc_ok) {
        /* Drain any active Metal 4 queue BEFORE claiming donations or consuming a seq ticket. */
        enter_rc = dfm_stream_enter_queue(s, DFM_Q_MOJO);
        if (enter_rc != 0) {
            rc = enter_rc;
        }
    }

    if (alloc_ok && rc == 0 && has_donations && mode != DFM_GPU_MODE_HOST) {
        while (alloc_ok) {
            int need_fallback = 0;
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                int64_t ds = don_slots[j];
                DfmGpuBuf *b = in_bufs[ds];
                if (!(b != NULL && !b->deallocated && b->donation_pending == 0 && b->backing != NULL &&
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
                    donated_bks[j] = bk;
                    out_addrs[j] = bk->buf_addr;
                    out_hosts[j] = bk->host_mem;
                    out_slabs[j] = bk->slab;
                    claimed_any_donation = 1;
                }
                pthread_mutex_unlock(&d->retire_lock);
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
                out_addrs[j] = acquire_buf_or_shrink_scratch(
                    s, out_allocs[j], 0, allow_free_scr,
                    scratch_bytes, q_scratch, 1, &out_hosts[j], &out_slabs[j], &oom_hard, defer_dlpack
                );
                if (out_addrs[j] == 0) {
                    alloc_ok = 0;
                    break;
                }
            }
        }
    }

    uint64_t dummy_scalar = 0;
    int64_t dummy_dim = 0;
    const uint64_t *scalars_arg = (in_len > 0 && in_scalars != NULL) ? in_scalars : &dummy_scalar;
    const int64_t *dims_arg = (num_dims > 0 && dims_ptr != NULL) ? dims_ptr : &dummy_dim;
    if (alloc_ok && rc == 0) {
        ticket = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        atomic_store_explicit(&k->used_seq[s->stream_id], ticket, memory_order_release);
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
        uint64_t exec_scratch = (s->scratch_addr != 0) ? s->scratch_addr : d->empty_buf_addr;
        rc = k->exec_fn(s->ctx_addr, k->state_addr, exec_scratch, in_addrs, out_addrs, scalars_arg, dims_arg, num_dims, do_sync);
        if (rc == 0) {
            if (do_sync) {
                s->inflight_q = DFM_Q_IDLE;
                dfm_stream_set_completed_and_retired(s, ticket);
            } else {
                s->inflight_q = DFM_Q_MOJO;
                stream_quiescent = 0;
            }
        } else {
            s->inflight_q = DFM_Q_MOJO;
            stream_quiescent = (gpu_sync_stream(s) == 0);
        }
    }

    if (!alloc_ok && (did_discrete_upload || used_direct_upload || (rc != 0 && !d->supports_host_wrap))) {
        stream_quiescent = (gpu_sync_stream(s) == 0);
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i] || in_addrs[i] == 0 || in_addrs[i] == d->empty_buf_addr) continue;
        if (alloc_ok && rc == 0 && !do_sync) {
            DfmGpuBacking *tbk = make_backing(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], s->stream_id, ticket);
            if (tbk) {
                tbk->next = s->pending_retire;
                s->pending_retire = tbk;
                s->pending_retire_bytes += in_allocs[i];
                atomic_fetch_add_explicit(&d->pending_retire_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (stream_quiescent || gpu_sync_stream(s) == 0) {
                stream_quiescent = 1;
                pool_push_idle(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else {
                /* Both make_backing and gpu_sync_stream failed: quarantine in-flight input buffer. */
                atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&d->quarantined_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            }
        } else if (stream_quiescent) {
            pool_push_idle(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
        } else {
            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (qseq < ticket) qseq = ticket;
            retire_or_quarantine_inflight_buf(s, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], qseq);
        }
        in_addrs[i] = 0;
        in_hosts[i] = NULL;
        in_slabs[i] = NULL;
    }

    if (!alloc_ok || rc != 0) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (stream_quiescent || enter_rc != 0) {
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf(s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq);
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
                    backing_unref_locked(d, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        reply_val = host_oom
            ? make_error_binary(reply_env, "out of memory")
            : ((rc != 0)
                ? make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc))
                : make_oom_error(reply_env, oom_hard, oom_hard ? hard_needed : retry_needed));
        goto finish;
    }

    if (mode == DFM_GPU_MODE_HOST && !d->supports_host_wrap) {
        int dl_host_oom = 0;
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_terms[j] = make_bin_len(reply_env, "", 0);
                continue;
            }
            unsigned char *dst = enif_make_new_binary(reply_env, (size_t)out_sizes[j], &out_terms[j]);
            if (!dst) {
                dl_host_oom = 1;
                break;
            }
            int chunk_oom = 0;
            rc = gpu_download_staged(s, out_addrs[j], dst, out_sizes[j], &chunk_oom);
            if (chunk_oom) {
                dl_host_oom = 1;
                rc = 0;
                break;
            }
            if (rc != 0) break;
        }
        int dl_quiescent = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                            atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                           ? 1
                           : (gpu_sync_stream(s) == 0);
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (dl_quiescent) {
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf(s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq);
                }
            }
        }
        if (dl_host_oom) {
            reply_val = make_error_binary(reply_env, "out of memory");
        } else if (rc != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
        } else {
            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, enif_make_list_from_array(reply_env, out_terms, out_len));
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
                    free(out_bks[j]);
                    out_bks[j] = NULL;
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                } else {
                    /* Stream sync failed: keep potentially in-flight outputs out of d->pool. */
                    DfmGpuBacking *qbk = out_bks[j];
                    out_bks[j] = NULL;
                    if (qbk == NULL) {
                        qbk = make_backing(
                            d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket
                        );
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
    /*
     * Release input backing pins BEFORE waking the caller so back-to-back pipelined donated
     * invocations immediately observe refcount == 1 without racing against worker teardown.
     */
    if (job->u.invoke.pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }

    /* Retain job->env on stream s if an unconfirmed direct host->GPU upload may still read it. */
    if (!stream_quiescent && used_direct_upload && job->env != NULL) {
        uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        if (qseq < ticket) qseq = ticket;
        stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_ENV, job->env, qseq);
        job->env = NULL;
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    /* Unlock inline_lock before any enif_release_resource / enif_free_env / deleter calls. */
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

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);

    enif_release_resource(k);
    enif_release_resource(d);

    if (heap_in) {
        free(in_addrs); free(in_hosts); free(in_slabs); free(in_bins);
    }
    if (heap_out) {
        free(out_addrs); free(out_hosts); free(out_slabs);
        free(out_terms); free(out_bks); free(out_res); free(donated_bks);
    }
    free(job->u.invoke.slab_mem);
    free(job);
}
