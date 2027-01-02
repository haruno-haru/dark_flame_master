#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static void dfm_gpu_exec_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    if (inline_env == NULL && !enif_is_process_alive(job->env, &job->caller)) {
        dfm_job_drop_dead_caller(job);
        return;
    }

    if (job->kind == DFM_JOB_INVOKE) {
        dfm_gpu_exec_invoke_job(s, job, inline_env, inline_reply);
        return;
    }
    if (job->kind == DFM_JOB_METAL4) {
        dfm_gpu_exec_metal4_job(s, job, inline_env, inline_reply);
        return;
    }

    DfmGpuDevice *d = s->dev;
    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);
    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackCapsule *post_unlock_release_cap = NULL;
    void *post_unlock_deleter_ptr = NULL;
    int post_unlock_deleter_ver = 0;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;

    switch (job->kind) {
        case DFM_JOB_LOAD_KERNEL_INIT: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            int32_t sync_rc = dfm_stream_enter_queue(s, DFM_Q_MOJO);
            uint64_t state_addr = 0;
            uint64_t init_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (sync_rc == 0 && d->is_hip &&
                init_seq != atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                sync_rc = gpu_sync_stream(s);
            }
            if (sync_rc == 0) {
                state_addr = job->u.load_kernel.init_fn(s->ctx_addr);
                if (state_addr != 0) {
                    sync_rc = gpu_sync_stream(s);
                    if (sync_rc != 0) {
                        job->u.load_kernel.destroy_fn(state_addr);
                        state_addr = 0;
                    } else {
                        init_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    }
                }
            }
            if (sync_rc != 0) {
                free(job->u.load_kernel.retire_node);
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else if (state_addr == 0) {
                free(job->u.load_kernel.retire_node);
                reply_val = make_error_binary(reply_env, "dfm_gpu_init failed");
            } else {
                DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
                if (!k) {
                    free(job->u.load_kernel.retire_node);
                    job->u.load_kernel.destroy_fn(state_addr);
                    reply_val = make_error_binary(reply_env, "out of memory");
                } else {
                    enif_keep_resource(d);
                    k->dev = d;
                    k->state_addr = state_addr;
                    k->exec_fn = job->u.load_kernel.exec_fn;
                    k->destroy_fn = job->u.load_kernel.destroy_fn;
                    k->retire_node = job->u.load_kernel.retire_node;
                    for (int i = 0; i < DFM_MAX_STREAMS; i++) {
                        atomic_init(&k->used_seq[i], (i == s->stream_id) ? init_seq : 0);
                    }
                    ERL_NIF_TERM term = enif_make_resource(reply_env, k);
                    enif_release_resource(k);
                    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                }
            }
            break;
        }

        case DFM_JOB_FROM_BINARY: {
            int64_t nbytes = job->u.from_bin.nbytes;
            int64_t ab = job->u.from_bin.ab;
            uint32_t alloc_flags = job->u.from_bin.alloc_flags;
            int is_persistent = ((alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
            int accounted = job->u.from_bin.inflight_accounted;
            int64_t extra_budget = accounted ? 0 : ab;
            void *host_mem = NULL;
            DfmMetalSlab *slab = NULL;
            uint64_t buf_addr = 0;
            int oom_hard = 0;
            int host_oom = 0;
            int32_t rc = 0;
            int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);

            (void)drain_retired_stream_ex(s, 0, defer_dlpack);

            if (job->u.from_bin.submode == DFM_FROM_BIN_COPY) {
                ErlNifBinary bin = {0};
                if (!enif_inspect_binary(job->env, job->u.from_bin.bin_term, &bin)) {
                    rc = -1;
                } else if (is_persistent) {
                    buf_addr = acquire_persistent_buf(s, ab, &host_mem, &oom_hard, defer_dlpack);
                    if (buf_addr != 0) accounted = 1;
                } else {
                    buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr != 0) accounted = 1;
                }
                if (buf_addr != 0) {
                    if (host_mem != NULL) {
                        memcpy(host_mem, bin.data, bin.size);
                        if (is_persistent && ab > (int64_t)bin.size) {
                            memset((uint8_t *)host_mem + bin.size, 0, (size_t)(ab - (int64_t)bin.size));
                        }
                    } else {
                        int used_direct = 0;
                        int must_bounce = (!separate_env && inline_env == NULL) ? 1 : 0;
                        rc = gpu_upload_staged(
                            s, buf_addr, bin.data, (int64_t)bin.size, 1,
                            must_bounce, NULL, &used_direct, &host_oom
                        );
                        if (host_oom) {
                            if (is_persistent) {
                                destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                            } else {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            }
                            buf_addr = 0;
                            rc = 0;
                        } else if (rc != 0) {
                            int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                           atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                          ? 1
                                          : (gpu_sync_stream(s) == 0);
                            if (sync_ok) {
                                if (is_persistent) {
                                    destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                                } else {
                                    pool_push_idle(d, buf_addr, host_mem, slab, ab);
                                }
                            } else {
                                uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                                DfmGpuBacking *prev_head = s->pending_retire;
                                retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                                if (is_persistent && s->pending_retire != prev_head && s->pending_retire != NULL) {
                                    s->pending_retire->alloc_flags = alloc_flags;
                                    s->pending_retire->writable = 0;
                                }
                                accounted = 0;
                                if (used_direct && job->env != NULL) {
                                    stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_ENV, job->env, qseq);
                                    job->env = NULL;
                                }
                            }
                            buf_addr = 0;
                        }
                    }
                }
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST) {
                void *pre_mem = job->u.from_bin.host_mem;
                int64_t wrap_sz = job->u.from_bin.host_cap;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        buf_addr = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)pre_mem, wrap_sz);
                        if (buf_addr != 0) {
                            host_mem = pre_mem;
                            pre_mem = NULL;
                            break;
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                }
                free(pre_mem);
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                DfmMetalSlab *sl = job->u.from_bin.slab;
                void *hmem = job->u.from_bin.host_mem;
                int64_t off = job->u.from_bin.slab_offset;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        buf_addr = d->buf_subview(s->ctx_addr, sl->slab_buf_addr, off, ab);
                        if (buf_addr != 0) {
                            host_mem = hmem;
                            slab = sl;
                            break;
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                }
                if (buf_addr == 0) {
                    slab_release_slice_unlocked(d, sl, hmem, ab);
                }
            } else { /* DFM_FROM_BIN_NEW_SLAB */
                void *base = job->u.from_bin.host_mem;
                int64_t cap = job->u.from_bin.host_cap;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        uint64_t slab_buf = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)base, cap);
                        if (slab_buf != 0) {
                            DfmMetalSlab *new_sl = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
                            DfmSlabSpan *rem = (cap > ab) ? (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan)) : NULL;
                            uint64_t view = (new_sl && (cap == ab || rem))
                                ? d->buf_subview(s->ctx_addr, slab_buf, 0, ab)
                                : 0;
                            if (view != 0) {
                                new_sl->base_host = base;
                                new_sl->slab_buf_addr = slab_buf;
                                new_sl->capacity = cap;
                                new_sl->alloc_count = 1;
                                if (rem != NULL) {
                                    rem->offset = ab;
                                    rem->len = cap - ab;
                                    rem->next = NULL;
                                    new_sl->free_list = rem;
                                }
                                pthread_mutex_lock(&d->pool_lock);
                                new_sl->next = d->slabs;
                                d->slabs = new_sl;
                                d->slab_count++;
                                d->slab_total_bytes += cap;
                                pthread_mutex_unlock(&d->pool_lock);
                                buf_addr = view;
                                host_mem = base;
                                slab = new_sl;
                                base = NULL;
                                break;
                            } else {
                                free(rem);
                                free(new_sl);
                                d->buf_destroy(slab_buf);
                            }
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                    /* Single-buffer wrap fallback if slab allocation/subview failed. */
                    if (buf_addr == 0 && base != NULL) {
                        int64_t wrap_sz = align_up_i64(ab, d->page_size);
                        if (wrap_sz > 0 && wrap_sz <= cap) {
                            uint64_t single = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)base, wrap_sz);
                            if (single != 0) {
                                buf_addr = single;
                                host_mem = base;
                                slab = NULL;
                                base = NULL;
                            }
                        }
                    }
                }
                free(base);
            }

            if (host_oom) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                }
                reply_val = make_error_binary(reply_env, "out of memory");
            } else if (rc != 0) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                }
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
            } else if (buf_addr == 0) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                }
                reply_val = make_oom_error(reply_env, oom_hard, ab);
            } else {
                uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                if (!accounted && !try_reserve_tracked_bytes(d, ab)) {
                    destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                    reply_val = make_oom_error(reply_env, 1, ab);
                } else {
                    commit_backing_telemetry(d, ab);
                    if (accounted) {
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    }
                    DfmGpuBacking *bk = make_backing_ex(
                        d, buf_addr, host_mem, slab, ab,
                        DFM_BACKING_OWNED, is_persistent ? 0 : 1,
                        NULL, 0, s->stream_id, seq
                    );
                    if (bk != NULL) {
                        bk->alloc_flags = alloc_flags;
                    }
                    DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                    if (!bk || !b) {
                        free(bk);
                        if (is_persistent) {
                            destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                        } else {
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                        }
                        atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        if (is_persistent) {
                            dfm_persistent_backing_attach_m4(d, bk);
                        }
                        enif_keep_resource(d);
                        b->dev = d;
                        b->backing = bk;
                        b->nbytes = nbytes;
                        b->deallocated = 0;
                        ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                        enif_release_resource(b);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                    }
                }
            }
            break;
        }

        case DFM_JOB_FROM_FILE_RANGES: {
            int64_t total_bytes = job->u.from_file_ranges.total_bytes;
            int64_t ab = job->u.from_file_ranges.ab;
            uint32_t alloc_flags = job->u.from_file_ranges.alloc_flags;
            int is_persistent = ((alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
            int fully_covered = job->u.from_file_ranges.fully_covered;
            int *fds = job->u.from_file_ranges.fds;
            uint32_t num_files = job->u.from_file_ranges.num_files;
            DfmFileRange *ranges = job->u.from_file_ranges.ranges;
            uint32_t num_ranges = job->u.from_file_ranges.num_ranges;

            void *host_mem = NULL;
            DfmMetalSlab *slab = NULL;
            uint64_t buf_addr = 0;
            int oom_hard = 0;
            int host_oom = 0;
            int io_errno = 0;
            int io_eof = 0;
            int32_t rc = 0;

            (void)drain_retired_stream_ex(s, 0, defer_dlpack);

            if (is_persistent) {
                buf_addr = acquire_persistent_buf(s, ab, &host_mem, &oom_hard, defer_dlpack);
            } else {
                buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
            }

            if (buf_addr != 0) {
                if (host_mem != NULL) {
                    if (!fully_covered && total_bytes > 0) {
                        memset(host_mem, 0, (size_t)total_bytes);
                    }
                    if (!dfm_pread_ranges_to_mem(d, fds, ranges, num_ranges, (uint8_t *)host_mem, &io_errno, &io_eof)) {
                        if (is_persistent) {
                            destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                        } else {
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                        }
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        buf_addr = 0;
                    } else if (ab > total_bytes) {
                        memset((uint8_t *)host_mem + total_bytes, 0, (size_t)(ab - total_bytes));
                    }
                } else if (d->buf_upload_offset != NULL) {
                    int64_t chunk_cap = (total_bytes < DFM_FILE_LOAD_CHUNK_BYTES)
                        ? total_bytes
                        : (int64_t)DFM_FILE_LOAD_CHUNK_BYTES;
                    if (chunk_cap <= 0) chunk_cap = 1;
                    size_t io_page = dfm_device_page_size(d);
                    int64_t alloc_chunk = align_up_i64(chunk_cap, (int64_t)io_page);
                    void *chunk_mem = NULL;
                    uint8_t *chunk = NULL;
                    if (alloc_chunk > 0 && alloc_chunk != INT64_MAX &&
                        posix_memalign(&chunk_mem, io_page, (size_t)alloc_chunk) == 0 &&
                        chunk_mem != NULL) {
                        chunk = (uint8_t *)chunk_mem;
                    }
                    int chunk_deferred = 0;
                    if (!chunk) {
                        host_oom = 1;
                    } else {
                        if (!fully_covered && total_bytes > 0) {
                            memset(chunk, 0, (size_t)chunk_cap);
                            int64_t off = 0;
                            while (off < total_bytes && rc == 0) {
                                int64_t rem = total_bytes - off;
                                int64_t n = (rem < chunk_cap) ? rem : chunk_cap;
                                uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
                                rc = d->buf_upload_offset(
                                    s->ctx_addr, buf_addr, off, (uint64_t)(uintptr_t)chunk, n, 1
                                );
                                if (rc == 0) {
                                    dfm_stream_set_completed_and_retired(s, seq);
                                }
                                off += n;
                            }
                        }
                        uint8_t *io_bounce = NULL;
                        size_t io_bounce_cap = 0u;
                        for (uint32_t i = 0; i < num_ranges && rc == 0 && io_errno == 0 && !io_eof; i++) {
                            const DfmFileRange *r = &ranges[i];
                            if (r->row_bytes == 0 || r->row_count == 0) continue;
                            int fd = fds[r->file_idx];
                            if (r->row_count == 1 || r->row_bytes == r->dst_stride) {
                                uint64_t rem_total = r->row_bytes * r->row_count;
                                uint64_t cur_src = r->file_offset;
                                uint64_t cur_dst = r->dst_offset;
                                while (rem_total > 0 && rc == 0) {
                                    uint64_t n = (rem_total < (uint64_t)chunk_cap) ? rem_total : (uint64_t)chunk_cap;
                                    if (!dfm_pread_exact_ex(
                                            d, fd, chunk, n, cur_src,
                                            &io_bounce, &io_bounce_cap, &io_errno, &io_eof)) {
                                        break;
                                    }
                                    uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
                                    rc = d->buf_upload_offset(
                                        s->ctx_addr, buf_addr, (int64_t)cur_dst,
                                        (uint64_t)(uintptr_t)chunk, (int64_t)n, 1
                                    );
                                    if (rc == 0) {
                                        dfm_stream_set_completed_and_retired(s, seq);
                                    }
                                    cur_src += n;
                                    cur_dst += n;
                                    rem_total -= n;
                                }
                            } else {
                                for (uint64_t row = 0; row < r->row_count && rc == 0 && io_errno == 0 && !io_eof; row++) {
                                    uint64_t rem_row = r->row_bytes;
                                    uint64_t cur_src = r->file_offset + row * r->row_bytes;
                                    uint64_t cur_dst = r->dst_offset + row * r->dst_stride;
                                    while (rem_row > 0 && rc == 0) {
                                        uint64_t n = (rem_row < (uint64_t)chunk_cap) ? rem_row : (uint64_t)chunk_cap;
                                        if (!dfm_pread_exact_ex(
                                                d, fd, chunk, n, cur_src,
                                                &io_bounce, &io_bounce_cap, &io_errno, &io_eof)) {
                                            break;
                                        }
                                        uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
                                        rc = d->buf_upload_offset(
                                            s->ctx_addr, buf_addr, (int64_t)cur_dst,
                                            (uint64_t)(uintptr_t)chunk, (int64_t)n, 1
                                        );
                                        if (rc == 0) {
                                            dfm_stream_set_completed_and_retired(s, seq);
                                        }
                                        cur_src += n;
                                        cur_dst += n;
                                        rem_row -= n;
                                    }
                                }
                            }
                        }
                        dfm_io_bounce_release(d, io_bounce);
                    }
                    if (host_oom || io_errno != 0 || io_eof || rc != 0) {
                        int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                       atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                      ? 1
                                      : (gpu_sync_stream(s) == 0);
                        if (sync_ok) {
                            if (is_persistent) {
                                destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                            } else {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            }
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        } else {
                            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                            DfmGpuBacking *prev_head = s->pending_retire;
                            retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                            if (is_persistent && s->pending_retire != prev_head && s->pending_retire != NULL) {
                                s->pending_retire->alloc_flags = alloc_flags;
                                s->pending_retire->writable = 0;
                            }
                            if (chunk != NULL) {
                                stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_MALLOC, chunk, qseq);
                                chunk_deferred = 1;
                            }
                        }
                        buf_addr = 0;
                    }
                    if (!chunk_deferred) {
                        free(chunk);
                    }
                } else {
                    uint8_t *stage = (uint8_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1));
                    if (!stage) {
                        host_oom = 1;
                    } else {
                        if (!fully_covered && total_bytes > 0) {
                            memset(stage, 0, (size_t)total_bytes);
                        }
                        if (dfm_pread_ranges_to_mem(d, fds, ranges, num_ranges, stage, &io_errno, &io_eof)) {
                            int ul_oom = 0;
                            rc = gpu_upload_staged(s, buf_addr, stage, total_bytes, 1, 1, NULL, NULL, &ul_oom);
                            if (ul_oom) {
                                host_oom = 1;
                                rc = 0;
                            }
                        }
                        free(stage);
                    }
                    if (host_oom || io_errno != 0 || io_eof || rc != 0) {
                        int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                       atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                      ? 1
                                      : (gpu_sync_stream(s) == 0);
                        if (sync_ok) {
                            if (is_persistent) {
                                destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                            } else {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            }
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        } else {
                            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                            DfmGpuBacking *prev_head = s->pending_retire;
                            retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                            if (is_persistent && s->pending_retire != prev_head && s->pending_retire != NULL) {
                                s->pending_retire->alloc_flags = alloc_flags;
                                s->pending_retire->writable = 0;
                            }
                        }
                        buf_addr = 0;
                    }
                }
            }

            dfm_free_file_ranges_payload(fds, num_files, ranges);
            job->u.from_file_ranges.fds = NULL;
            job->u.from_file_ranges.ranges = NULL;

            if (host_oom) {
                reply_val = make_error_binary(reply_env, "out of memory");
            } else if (io_eof) {
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.unexpected_eof);
            } else if (io_errno != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.errno_atom, enif_make_int(reply_env, io_errno));
            } else if (rc != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
            } else if (buf_addr == 0) {
                reply_val = make_oom_error(reply_env, oom_hard, ab);
            } else {
                uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                commit_backing_telemetry(d, ab);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                DfmGpuBacking *bk = make_backing_ex(
                    d, buf_addr, host_mem, slab, ab,
                    DFM_BACKING_OWNED, is_persistent ? 0 : 1,
                    NULL, 0, s->stream_id, seq
                );
                if (bk != NULL) {
                    bk->alloc_flags = alloc_flags;
                }
                DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                if (!bk || !b) {
                    free(bk);
                    if (is_persistent) {
                        destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                    } else {
                        pool_push_idle(d, buf_addr, host_mem, slab, ab);
                    }
                    atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                    reply_val = make_error_binary(reply_env, "out of memory");
                } else {
                    if (is_persistent) {
                        dfm_persistent_backing_attach_m4(d, bk);
                    }
                    enif_keep_resource(d);
                    b->dev = d;
                    b->backing = bk;
                    b->nbytes = total_bytes;
                    b->deallocated = 0;
                    ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                    enif_release_resource(b);
                    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                }
            }
            break;
        }

        case DFM_JOB_TO_BINARY: {
            DfmGpuBacking *bk = job->u.to_bin.backing;
            int64_t nbytes = job->u.to_bin.nbytes;
            int64_t copy_len = job->u.to_bin.copy_len;
            int unref_bk = 1;

            if (bk->host_mem != NULL) {
                int32_t sync_rc = 0;
                uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                } else if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
                if (sync_rc != 0) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
                } else if (copy_len < nbytes || bk->origin == DFM_BACKING_BORROWED) {
                    /* Always copy for partial reads OR unowned borrowed pointers (prevent UAF). */
                    ERL_NIF_TERM bin_term;
                    unsigned char *dst = enif_make_new_binary(reply_env, (size_t)copy_len, &bin_term);
                    if (!dst) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        memcpy(dst, bk->host_mem, (size_t)copy_len);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                    }
                } else {
                    DfmGpuBuf *pin = dfm_alloc_gpu_buf_res();
                    if (!pin) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        enif_keep_resource(d);
                        pin->dev = d;
                        pin->backing = bk;
                        pin->nbytes = nbytes;
                        pin->deallocated = 0;
                        ERL_NIF_TERM bin_term = enif_make_resource_binary(reply_env, pin, bk->host_mem, (size_t)nbytes);
                        enif_release_resource(pin);
                        unref_bk = 0; /* ownership transferred to pin resource */
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                    }
                }
            } else {
                uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
                } else {
                    ERL_NIF_TERM bin_term;
                    unsigned char *dst = enif_make_new_binary(reply_env, (size_t)copy_len, &bin_term);
                    if (!dst) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        int dl_oom = 0;
                        int32_t rc = gpu_download_staged(s, bk->buf_addr, dst, copy_len, &dl_oom);
                        if (rc == 0) {
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                        } else if (dl_oom) {
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            uint64_t useq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                            if (useq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                                atomic_store_explicit(&bk->used_seq[s->stream_id], useq, memory_order_release);
                            }
                            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
                        }
                    }
                }
            }

            if (unref_bk) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        }

        case DFM_JOB_SYNC: {
            uint64_t target = job->u.sync.target_seq;
            int32_t rc = 0;
            if (target == 0) {
                rc = gpu_sync_stream(s);
                if (rc == 0) {
                    drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else if (dfm_stream_seq_is_faulted(d, s, target)) {
                rc = -DFM_M4_E_GPU;
            } else if (atomic_load_explicit(&s->completed_seq, memory_order_relaxed) < target) {
                rc = gpu_sync_stream_to_seq(s, target);
            }
            if (rc == 0 && s->inflight_q == DFM_Q_IDLE) {
                maybe_trim_m4_scratch_stream(s);
            }
            reply_val = (rc == 0)
                ? g_atoms.ok
                : make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
            break;
        }

        case DFM_JOB_PREFAULT_M4: {
            DfmGpuBuf **pbufs = job->u.prefault.bufs;
            DfmGpuBacking **ppinned = job->u.prefault.pinned;
            uint32_t count = job->u.prefault.count;
            uint32_t skipped = job->u.prefault.skipped_init;
            uint32_t touched = 0u;
            uint64_t pages = 0u;
            uint64_t bytes = 0u;
            int32_t prc = DFM_M4_OK;

            if (inline_env == NULL && d->m4_ctx != NULL && d->supports_host_wrap && count > 0u) {
                if (s->m4_stream == NULL) {
                    s->m4_stream = dfm_m4_call_stream_create(d->m4_ctx);
                }
                if (s->m4_stream != NULL) {
                    if (s->inflight_q == DFM_Q_MOJO) {
                        int32_t mrc = gpu_sync_stream(s);
                        if (mrc != 0) {
                            prc = -mrc;
                        }
                    }
                    if (prc == DFM_M4_OK) {
                        DfmM4BufBinding *binds =
                            (DfmM4BufBinding *)calloc(count, sizeof(DfmM4BufBinding));
                        if (!binds) {
                            prc = DFM_M4_E_ENCODE;
                        } else {
                            uint32_t n_valid = 0u;
                            for (uint32_t i = 0u; i < count; i++) {
                                DfmGpuBuf *b = pbufs[i];
                                DfmGpuBacking *bk = ppinned[i];
                                if (b != NULL && bk != NULL &&
                                    dfm_m4_bind_owned_region_ex(
                                        d, bk->host_mem, bk->slab, bk->alloc_bytes, bk->host_cap,
                                        b->nbytes,
                                        (bk->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u,
                                        &bk->m4_buf, &bk->m4_resident, &binds[n_valid])) {
                                    n_valid++;
                                } else {
                                    skipped++;
                                }
                            }
                            if (n_valid > 0u) {
                                uint64_t m4_comp = 0u;
                                prc = dfm_m4_call_prefault_buffers(
                                    s->m4_stream, binds, n_valid, &pages, &bytes, &m4_comp
                                );
                                (void)dfm_stream_advance_m4_completed(s, m4_comp);
                                if (prc == DFM_M4_OK) {
                                    touched = n_valid;
                                } else if (prc == DFM_M4_E_GPU) {
                                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                                }
                            }
                            free(binds);
                        }
                    }
                } else {
                    skipped += count;
                }
            } else {
                skipped += count;
            }

            if (ppinned != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                for (uint32_t i = 0u; i < count; i++) {
                    if (ppinned[i] != NULL) {
                        backing_unref_locked(d, ppinned[i]);
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            if (pbufs != NULL) {
                for (uint32_t i = 0u; i < count; i++) {
                    if (pbufs[i] != NULL) {
                        enif_release_resource(pbufs[i]);
                    }
                }
            }
            free(pbufs);
            free(ppinned);
            job->u.prefault.bufs = NULL;
            job->u.prefault.pinned = NULL;

            if (prc != DFM_M4_OK) {
                reply_val = make_error_tagged(
                    reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -prc)
                );
            } else {
                ERL_NIF_TERM keys[4] = {
                    g_atoms.k_buffers, g_atoms.k_pages, g_atoms.k_bytes, g_atoms.k_skipped
                };
                ERL_NIF_TERM vals[4] = {
                    enif_make_uint(reply_env, touched),
                    enif_make_uint64(reply_env, pages),
                    enif_make_uint64(reply_env, bytes),
                    enif_make_uint(reply_env, skipped)
                };
                ERL_NIF_TERM map;
                if (enif_make_map_from_arrays(reply_env, keys, vals, 4, &map)) {
                    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, map);
                } else {
                    reply_val = make_error_binary(reply_env, "failed to construct prefault result map");
                }
            }
            break;
        }

        case DFM_JOB_WAIT_EVENT_M4: {
            DfmGpuEvent *ev = job->u.wait_event.event;
            uint64_t val = job->u.wait_event.value;
            if (!ev) {
                reply_val = make_error_binary(reply_env, "invalid event");
                break;
            }
            if (inline_env == NULL && d->m4_ctx != NULL && ev->m4_event != NULL) {
                if (s->m4_stream == NULL) {
                    s->m4_stream = dfm_m4_call_stream_create(d->m4_ctx);
                }
                if (s->m4_stream != NULL) {
                    if (s->inflight_q == DFM_Q_MOJO) {
                        int32_t mrc = gpu_sync_stream(s);
                        if (mrc != 0) {
                            reply_val = make_error_tagged(
                                reply_env, g_atoms.kernel_error, enif_make_int(reply_env, mrc)
                            );
                            enif_release_resource(ev);
                            job->u.wait_event.event = NULL;
                            break;
                        }
                    }
                    uint64_t m4_comp = 0u;
                    int32_t wrc = dfm_m4_call_stream_wait_event(
                        s->m4_stream, ev->m4_event, val, &m4_comp
                    );
                    (void)dfm_stream_advance_m4_completed(s, m4_comp);
                    if (wrc != DFM_M4_OK) {
                        if (wrc == DFM_M4_E_GPU) {
                            dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                        }
                        reply_val = make_error_tagged(
                            reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -wrc)
                        );
                    } else {
                        s->inflight_q = DFM_Q_M4;
                        reply_val = g_atoms.ok;
                    }
                    enif_release_resource(ev);
                    job->u.wait_event.event = NULL;
                    break;
                }
            }
            /* Software fallback when Metal 4 shared event is unavailable: block worker until signaled. */
            if (ev->sync_init) {
                pthread_mutex_lock(&ev->wait_lock);
                while (atomic_load_explicit(&ev->soft_val, memory_order_acquire) < val &&
                       !atomic_load_explicit(&s->shutdown_atomic, memory_order_acquire)) {
                    pthread_cond_wait(&ev->wait_cv, &ev->wait_lock);
                }
                pthread_mutex_unlock(&ev->wait_lock);
            }
            enif_release_resource(ev);
            job->u.wait_event.event = NULL;
            reply_val = g_atoms.ok;
            break;
        }

        case DFM_JOB_RESET_M4: {
            if (s->m4_stream == NULL) {
                reply_val = g_atoms.ok;
                break;
            }
            if (s->inflight_q == DFM_Q_MOJO) {
                int32_t mojo_rc = gpu_sync_stream(s);
                if (mojo_rc != 0) {
                    reply_val = make_error_tagged(
                        reply_env, g_atoms.kernel_error, enif_make_int(reply_env, mojo_rc)
                    );
                    break;
                }
            }
            uint64_t m4_comp = 0;
            int32_t sync_rc = dfm_m4_call_stream_sync(s->m4_stream, &m4_comp);
            (void)dfm_stream_advance_m4_completed(s, m4_comp);
            if (sync_rc != DFM_M4_OK) {
                dfm_stream_mark_m4_failed(s, m4_comp + 1u);
            }
            uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            int has_fault = (s->m4_failed_seq != 0) ? 1 : 0;
            uint64_t lo = has_fault ? s->m4_failed_seq : 0u;
            uint64_t hi = (has_fault && sub >= lo) ? sub : lo;
            uint64_t sub_after = has_fault ? (hi + 1u) : sub;
            int oom_err = 0;
            if (has_fault) {
                pthread_mutex_lock(&d->retire_lock);
                if (s->fault_range_count == s->fault_range_cap) {
                    size_t new_cap = (s->fault_range_cap > 0) ? (s->fault_range_cap * 2u) : 8u;
                    DfmSeqRange *grown = (DfmSeqRange *)realloc(
                        s->fault_ranges, new_cap * sizeof(DfmSeqRange)
                    );
                    if (grown == NULL) {
                        oom_err = 1;
                    } else {
                        s->fault_ranges = grown;
                        s->fault_range_cap = new_cap;
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            if (oom_err) {
                reply_val = make_error_binary(reply_env, "out of memory");
            } else {
                int32_t rrc = dfm_m4_call_stream_reset(s->m4_stream, sub_after);
                if (rrc != DFM_M4_OK) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -rrc));
                } else {
                    if (has_fault) {
                        pthread_mutex_lock(&d->retire_lock);
                        if (s->fault_range_count > 0 &&
                            lo <= s->fault_ranges[s->fault_range_count - 1].hi + 1u) {
                            if (hi > s->fault_ranges[s->fault_range_count - 1].hi) {
                                s->fault_ranges[s->fault_range_count - 1].hi = hi;
                            }
                            if (lo < s->fault_ranges[s->fault_range_count - 1].lo) {
                                s->fault_ranges[s->fault_range_count - 1].lo = lo;
                            }
                        } else {
                            s->fault_ranges[s->fault_range_count].lo = lo;
                            s->fault_ranges[s->fault_range_count].hi = hi;
                            s->fault_range_count++;
                        }
                        pthread_mutex_unlock(&d->retire_lock);
                        atomic_store_explicit(&s->has_fault_ranges, 1, memory_order_release);
                        s->m4_failed_seq = 0;
                        atomic_store_explicit(&s->m4_failed_seq_atomic, 0, memory_order_release);
                        atomic_store_explicit(&s->submitted_seq, sub_after, memory_order_relaxed);
                    }
                    s->inflight_q = DFM_Q_IDLE;
                    dfm_stream_set_completed_and_retired(s, sub_after);
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                    reply_val = g_atoms.ok;
                }
            }
            break;
        }

        case DFM_JOB_CLEAR_CACHE: {
            int32_t sync_rc = 0;
            if (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
                atomic_load_explicit(&s->completed_seq, memory_order_relaxed) ||
                s->inflight_q != DFM_Q_IDLE) {
                sync_rc = gpu_sync_stream(s);
            }
            int32_t reclaim_rc = reclaim_stream(s, 1, defer_dlpack);
            if (sync_rc == 0) sync_rc = reclaim_rc;
            reply_val = (sync_rc == 0)
                ? g_atoms.ok
                : make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            break;
        }

        case DFM_JOB_TRIM_POOL: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            trim_pool_to_limit(d);
            maybe_trim_m4_scratch_stream(s);
            reply_val = g_atoms.ok;
            break;
        }

        case DFM_JOB_MEM_INFO: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            int64_t dev_free = 0, dev_total = d->total_vram;
            int64_t f = 0, t = 0;
            if (d->mem_info(s->ctx_addr, &f, &t) == 0 && t > 0) {
                dev_free = f;
                dev_total = t;
            }
            pthread_mutex_lock(&d->pool_lock);
            int64_t pool_bytes = d->pool_bytes;
            pthread_mutex_unlock(&d->pool_lock);

            int64_t pending_retire_bytes = atomic_load_explicit(&d->pending_retire_bytes, memory_order_relaxed);
            uint64_t pending_retire_kernels = atomic_load_explicit(&d->pending_retire_kernels_count, memory_order_relaxed);
            uint64_t res_bytes = 0u, res_cap_m4 = 0u, res_overflow = 0u;
            if (d->m4_ctx != NULL) {
                dfm_m4_call_residency_stats(d->m4_ctx, &res_bytes, &res_cap_m4, &res_overflow);
            }
            (void)res_cap_m4;

            ERL_NIF_TERM keys[] = {
                g_atoms.k_device_id,
                g_atoms.k_device_name,
                g_atoms.k_device_api,
                g_atoms.k_live_bytes,
                g_atoms.k_retired_bytes,
                g_atoms.k_pending_retire_bytes,
                g_atoms.k_pooled_bytes,
                g_atoms.k_scratch_bytes,
                g_atoms.k_m4_scratch_bytes,
                g_atoms.k_scratch_cap_bytes,
                g_atoms.k_residency_bytes,
                g_atoms.k_residency_cap_bytes,
                g_atoms.k_residency_overflow_count,
                g_atoms.k_peak_bytes,
                g_atoms.k_memory_limit,
                g_atoms.k_cache_limit,
                g_atoms.k_device_free,
                g_atoms.k_device_total,
                g_atoms.k_unified_memory,
                g_atoms.k_host_wrap,
                g_atoms.k_alloc_seq,
                g_atoms.k_retired_kernels,
                g_atoms.k_pending_retire_kernels,
                g_atoms.k_destroyed_kernels,
                g_atoms.k_pinned_staging_threshold,
                g_atoms.k_pinned_staging_chunk_bytes
            };
            ERL_NIF_TERM vals[] = {
                enif_make_int(reply_env, d->device_id),
                make_cstr_binary(reply_env, d->device_name),
                make_cstr_binary(reply_env, d->device_api),
                enif_make_int64(reply_env, atomic_load_explicit(&d->live_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->retired_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, pending_retire_bytes),
                enif_make_int64(reply_env, pool_bytes),
                enif_make_int64(reply_env, atomic_load_explicit(&d->scratch_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->m4_scratch_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->scratch_cap_bytes, memory_order_relaxed)),
                enif_make_uint64(reply_env, res_bytes),
                enif_make_int64(reply_env, atomic_load_explicit(&d->residency_cap_bytes, memory_order_relaxed)),
                enif_make_uint64(reply_env, res_overflow),
                enif_make_int64(reply_env, atomic_load_explicit(&d->peak_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->memory_limit, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->cache_limit, memory_order_relaxed)),
                enif_make_int64(reply_env, dev_free),
                enif_make_int64(reply_env, dev_total),
                d->unified_mem ? g_atoms.true_atom : g_atoms.false_atom,
                d->supports_host_wrap ? g_atoms.true_atom : g_atoms.false_atom,
                enif_make_uint64(reply_env, atomic_load_explicit(&d->alloc_seq, memory_order_relaxed)),
                enif_make_uint64(reply_env, atomic_load_explicit(&d->retired_kernels_count, memory_order_relaxed)),
                enif_make_uint64(reply_env, pending_retire_kernels),
                enif_make_uint64(reply_env, atomic_load_explicit(&d->destroyed_kernels_count, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->pinned_staging_threshold, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->pinned_staging_chunk_bytes, memory_order_relaxed))
            };
            ERL_NIF_TERM map;
            if (!enif_make_map_from_arrays(reply_env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
                reply_val = make_error_binary(reply_env, "failed to construct memory info map");
            } else {
                reply_val = map;
            }
            break;
        }

        case DFM_JOB_DEVICE_INFO: {
            int64_t dev_free = 0, dev_total = d->total_vram;
            int64_t f = 0, t = 0;
            if (d->mem_info(s->ctx_addr, &f, &t) == 0 && t > 0) {
                dev_free = f;
                dev_total = t;
            }
            reply_val = build_device_info_reply(
                reply_env, d->device_id, d->device_name, d->device_api,
                d->unified_mem, d->supports_host_wrap, dev_free, dev_total, 1
            );
            break;
        }

        case DFM_JOB_TO_POINTER: {
            DfmGpuBacking *bk = job->u.to_ptr.backing;
            int64_t nbytes = job->u.to_ptr.nbytes;
            int do_sync = job->u.to_ptr.do_sync;
            int32_t sync_rc = 0;
            uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
            if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                sync_rc = -DFM_M4_E_GPU;
            } else if (do_sync) {
                if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
            } else if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                }
            }
            if (sync_rc != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else if (bk->host_mem != NULL) {
                reply_val = enif_make_tuple3(
                    reply_env,
                    g_atoms.ok,
                    enif_make_uint64(reply_env, (uint64_t)(uintptr_t)bk->host_mem),
                    enif_make_uint64(reply_env, (uint64_t)nbytes)
                );
            } else if (strcmp(d->device_api, "metal") == 0) {
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
            } else if (d->buf_device_ptr == NULL) {
                reply_val = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
            } else {
                uint64_t dptr = d->buf_device_ptr(bk->buf_addr);
                if (dptr == 0) {
                    reply_val = make_error_binary(reply_env, "failed to query GPU device pointer");
                } else {
                    reply_val = enif_make_tuple3(
                        reply_env,
                        g_atoms.ok,
                        enif_make_uint64(reply_env, dptr),
                        enif_make_uint64(reply_env, (uint64_t)nbytes)
                    );
                }
            }
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
            break;
        }

        case DFM_JOB_FROM_POINTER: {
            uint64_t addr = job->u.from_ptr.addr;
            int64_t nbytes = job->u.from_ptr.nbytes;
            int writable = job->u.from_ptr.writable;
            int copy_if_unaligned = job->u.from_ptr.copy_if_unaligned;
            drain_retired_stream_ex(s, 0, defer_dlpack);

            if (d->supports_host_wrap) {
                int aligned = (d->page_size <= 1) || ((addr % (uint64_t)d->page_size) == 0);
                if (aligned) {
                    int64_t wrap_sz = align_up_i64(nbytes, d->page_size);
                    if (wrap_sz <= 0 || wrap_sz == INT64_MAX || addr > UINT64_MAX - (uint64_t)wrap_sz) {
                        reply_val = make_error_binary(reply_env, "pointer address/size overflow");
                    } else {
                        uint64_t buf_addr = d->buf_wrap_host(s->ctx_addr, addr, wrap_sz);
                        if (buf_addr == 0) {
                            reply_val = make_error_binary(reply_env, "failed to wrap aligned host pointer for unified GPU");
                        } else {
                            DfmGpuBacking *bk = make_backing_ex(
                                d, buf_addr, (void *)(uintptr_t)addr, NULL, nbytes,
                                DFM_BACKING_BORROWED, writable ? 1 : 0, NULL, 0, -1, 0
                            );
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                d->buf_destroy(buf_addr);
                                reply_val = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                                enif_release_resource(b);
                                reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                            }
                        }
                    }
                } else if (!copy_if_unaligned) {
                    reply_val = make_error_tagged(
                        reply_env, g_atoms.unaligned_pointer, enif_make_int64(reply_env, d->page_size)
                    );
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        reply_val = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        memcpy(host_mem, (const void *)(uintptr_t)addr, (size_t)nbytes);
                        uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                        commit_backing_telemetry(d, ab);
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                            enif_release_resource(b);
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                        }
                    }
                }
            } else if (strcmp(d->device_api, "metal") == 0) {
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
            } else if (d->buf_wrap_device == NULL) {
                reply_val = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_wrap_device");
            } else {
                uint64_t buf_addr = d->buf_wrap_device(s->ctx_addr, addr, nbytes);
                if (buf_addr == 0) {
                    reply_val = make_error_binary(reply_env, "failed to wrap external GPU device pointer");
                } else {
                    DfmGpuBacking *bk = make_backing_ex(
                        d, buf_addr, NULL, NULL, nbytes,
                        DFM_BACKING_BORROWED, writable ? 1 : 0, NULL, 0, -1, 0
                    );
                    DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                    if (!bk || !b) {
                        free(bk);
                        d->buf_destroy(buf_addr);
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        enif_keep_resource(d);
                        b->dev = d;
                        b->backing = bk;
                        b->nbytes = nbytes;
                        b->deallocated = 0;
                        ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                        enif_release_resource(b);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                    }
                }
            }
            break;
        }

        case DFM_JOB_TO_DLPACK: {
            DfmGpuBacking *bk = job->u.to_dlpack.backing;
            int64_t nbytes = job->u.to_dlpack.nbytes;
            int do_sync = job->u.to_dlpack.do_sync;
            int ver = job->u.to_dlpack.versioned;
            int unref_bk = 1;
            int32_t sync_rc = 0;
            uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
            if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                sync_rc = -DFM_M4_E_GPU;
            } else if (do_sync) {
                if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
            } else if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                }
            }
            if (sync_rc != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else {
                void *data_ptr = NULL;
                int32_t dl_dev_type = 0;
                int32_t dl_dev_id = 0;
                ERL_NIF_TERM err_term = 0;

                if (bk->host_mem != NULL) {
                    /* Honest unified memory export: kDLCPU with physical unified VA (never kDLMetal). */
                    data_ptr = bk->host_mem;
                    dl_dev_type = kDLCPU;
                    dl_dev_id = 0;
                } else if (strcmp(d->device_api, "cuda") == 0) {
                    if (d->buf_device_ptr == NULL) {
                        err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
                    } else {
                        uint64_t dp = d->buf_device_ptr(bk->buf_addr);
                        if (dp == 0) {
                            err_term = make_error_binary(reply_env, "failed to query CUDA device pointer");
                        } else {
                            data_ptr = (void *)(uintptr_t)dp;
                            dl_dev_type = kDLCUDA;
                            dl_dev_id = d->device_id;
                        }
                    }
                } else if (strcmp(d->device_api, "hip") == 0) {
                    if (d->buf_device_ptr == NULL) {
                        err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
                    } else {
                        uint64_t dp = d->buf_device_ptr(bk->buf_addr);
                        if (dp == 0) {
                            err_term = make_error_binary(reply_env, "failed to query ROCm device pointer");
                        } else {
                            data_ptr = (void *)(uintptr_t)dp;
                            dl_dev_type = kDLROCM;
                            dl_dev_id = d->device_id;
                        }
                    }
                } else if (strcmp(d->device_api, "metal") == 0) {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_dlpack_unsupported);
                } else {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.unsupported_device);
                }

                if (err_term != 0) {
                    reply_val = err_term;
                } else {
                    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
                        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
                    );
                    if (!cap) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        /* Immutable Elixir tensors always export read-only in DLPack v1.0. */
                        uint64_t v1_flags = DLPACK_FLAG_BITMASK_READ_ONLY;
                        void *ex = dfm_dl_alloc_export(
                            ver, DFM_DL_EXPORT_GPU, NULL, d, bk, data_ptr,
                            dl_dev_type, dl_dev_id,
                            job->u.to_dlpack.ndim, job->u.to_dlpack.shape,
                            job->u.to_dlpack.type_code, job->u.to_dlpack.bits,
                            nbytes, v1_flags
                        );
                        if (!ex) {
                            atomic_init(&cap->state, DFM_CAP_CONSUMED);
                            cap->versioned = ver;
                            cap->ptr = NULL;
                            post_unlock_release_cap = cap;
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            unref_bk = 0; /* ownership of bk refcount + d refcount moved to DLPack export */
                            atomic_init(&cap->state, 0u);
                            cap->versioned = ver;
                            cap->ptr = ex;
                            ERL_NIF_TERM term = enif_make_resource(reply_env, cap);
                            post_unlock_release_cap = cap;
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                        }
                    }
                }
            }
            if (unref_bk) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        }

        case DFM_JOB_FROM_DLPACK: {
            DfmDlpackCapsule *cap = job->u.from_dlpack.cap;
            void *dlm = job->u.from_dlpack.dlm;
            int ver = job->u.from_dlpack.versioned;
            uint64_t eff_addr = job->u.from_dlpack.eff_addr;
            int64_t nbytes = job->u.from_dlpack.nbytes;
            int32_t dl_dev_type = job->u.from_dlpack.dl_device_type;
            int copy_if_unaligned = job->u.from_dlpack.copy_if_unaligned;
            int copy_if_host = job->u.from_dlpack.copy_if_host;

            drain_retired_stream_ex(s, 0, defer_dlpack);

            int consumed_zero_copy = 0;
            int consumed_by_copy = 0;
            int defer_cap_dma = 0;
            uint64_t defer_cap_seq = 0;
            DfmGpuBuf *out_buf = NULL;
            ERL_NIF_TERM err_term = 0;

            if (dl_dev_type == kDLCUDA || dl_dev_type == kDLROCM) {
                if (d->buf_wrap_device == NULL) {
                    err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_wrap_device");
                } else {
                    uint64_t buf_addr = d->buf_wrap_device(s->ctx_addr, eff_addr, nbytes);
                    if (buf_addr == 0) {
                        err_term = make_error_binary(reply_env, "failed to wrap DLPack device buffer");
                    } else {
                        DfmGpuBacking *bk = make_backing_ex(
                            d, buf_addr, NULL, NULL, nbytes,
                            DFM_BACKING_DLPACK, 0, dlm, ver, -1, 0
                        );
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            d->buf_destroy(buf_addr);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            out_buf = b;
                            consumed_zero_copy = 1;
                        }
                    }
                }
            } else if (dl_dev_type == kDLCPU && d->supports_host_wrap) {
                int aligned = (d->page_size <= 1) || ((eff_addr % (uint64_t)d->page_size) == 0);
                if (aligned) {
                    int64_t wrap_sz = align_up_i64(nbytes, d->page_size);
                    if (wrap_sz <= 0 || wrap_sz == INT64_MAX || eff_addr > UINT64_MAX - (uint64_t)wrap_sz) {
                        err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.invalid_dlpack);
                    } else {
                        uint64_t buf_addr = d->buf_wrap_host(s->ctx_addr, eff_addr, wrap_sz);
                        if (buf_addr == 0) {
                            err_term = make_error_binary(reply_env, "failed to wrap aligned DLPack host buffer");
                        } else {
                            DfmGpuBacking *bk = make_backing_ex(
                                d, buf_addr, (void *)(uintptr_t)eff_addr, NULL, nbytes,
                                DFM_BACKING_DLPACK, 0, dlm, ver, -1, 0
                            );
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                d->buf_destroy(buf_addr);
                                err_term = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                out_buf = b;
                                consumed_zero_copy = 1;
                            }
                        }
                    }
                } else if (!copy_if_unaligned) {
                    err_term = make_error_tagged(
                        reply_env, g_atoms.unaligned_pointer, enif_make_int64(reply_env, d->page_size)
                    );
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        err_term = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        memcpy(host_mem, (const void *)(uintptr_t)eff_addr, (size_t)nbytes);
                        uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                        commit_backing_telemetry(d, ab);
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            out_buf = b;
                            consumed_by_copy = 1;
                        }
                    }
                }
            } else if (dl_dev_type == kDLCPU && !d->supports_host_wrap) {
                if (!copy_if_host) {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.host_to_discrete_copy_required);
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        err_term = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        int used_direct = 0;
                        int dl_host_oom = 0;
                        int must_bounce = (cap == NULL) ? 1 : 0;
                        int32_t rc = gpu_upload_staged(
                            s, buf_addr, (const void *)(uintptr_t)eff_addr, nbytes, 1,
                            must_bounce, NULL, &used_direct, &dl_host_oom
                        );
                        if (dl_host_oom) {
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else if (rc != 0) {
                            int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                           atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                          ? 1
                                          : (gpu_sync_stream(s) == 0);
                            if (sync_ok) {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            } else {
                                uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                                retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                                if (used_direct && cap != NULL) {
                                    defer_cap_dma = 1;
                                    defer_cap_seq = qseq;
                                }
                            }
                            err_term = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
                        } else {
                            uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                            commit_backing_telemetry(d, ab);
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                                err_term = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                out_buf = b;
                                consumed_by_copy = 1;
                            }
                        }
                    }
                }
            } else {
                err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.unsupported_device);
            }

            if (out_buf != NULL) {
                ERL_NIF_TERM buf_term = enif_make_resource(reply_env, out_buf);
                enif_release_resource(out_buf);
                ERL_NIF_TERM shape_term = make_shape_tuple(
                    reply_env, job->u.from_dlpack.shape, job->u.from_dlpack.ndim
                );
                reply_val = enif_make_tuple5(
                    reply_env,
                    g_atoms.ok,
                    buf_term,
                    shape_term,
                    enif_make_uint(reply_env, job->u.from_dlpack.type_code),
                    enif_make_uint(reply_env, job->u.from_dlpack.bits)
                );
                if (cap != NULL) {
                    cap->ptr = NULL;
                    atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
                    post_unlock_release_cap = cap;
                }
                if (consumed_by_copy && !consumed_zero_copy) {
                    post_unlock_deleter_ptr = dlm;
                    post_unlock_deleter_ver = ver;
                }
            } else {
                reply_val = err_term;
                if (cap != NULL) {
                    if (defer_cap_dma) {
                        /* Keep cap in DFM_CAP_CLAIMING until stream sync confirms DMA finished. */
                        stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_DLPACK_CAP, cap, defer_cap_seq);
                    } else {
                        /* Revert CLAIMING -> UNCONSUMED so caller may retry or GC cleans up cleanly. */
                        atomic_store_explicit(&cap->state, 0u, memory_order_release);
                        post_unlock_release_cap = cap;
                    }
                }
            }
            break;
        }

        default:
            break;
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    /* Unlock inline_lock before any enif_free_env / enif_release_resource / deleter calls. */
    if (inline_env != NULL) {
        int had_deferred = (inline_deferred_dlpack.head != NULL ||
                            inline_deferred_dlpack.host_head != NULL ||
                            post_unlock_deleter_ptr != NULL);
        if (inline_reply) *inline_reply = reply_val;
        pthread_mutex_unlock(&s->inline_lock);
        dfm_gpu_inline_finish_dlpack_deleters(
            s, &inline_deferred_dlpack, post_unlock_deleter_ptr, post_unlock_deleter_ver
        );
        if (job->kind == DFM_JOB_CLEAR_CACHE && had_deferred) {
            pthread_mutex_lock(&s->inline_lock);
            flush_pool(d);
            pthread_mutex_unlock(&s->inline_lock);
        }
    } else if (post_unlock_deleter_ptr != NULL) {
        dfm_dlpack_call_deleter(post_unlock_deleter_ptr, post_unlock_deleter_ver);
    }
    if (post_unlock_release_cap != NULL) {
        enif_release_resource(post_unlock_release_cap);
    }

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);
    enif_release_resource(d);
    free(job);
}
