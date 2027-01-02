#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* Forward declarations for GPU stream worker & lifecycle. */
static void dfm_gpu_exec_job(DfmGpuStream *s, DfmGpuJob *job, ErlNifEnv *inline_env, ERL_NIF_TERM *inline_reply);
static void dfm_gpu_stream_request_stop_ex(DfmGpuStream *s, int atexit_mode);
static void dfm_gpu_stream_request_stop(DfmGpuStream *s);
static int dfm_gpu_stream_wait_stop_ms(DfmGpuStream *s, int timeout_ms);
static void dfm_free_file_ranges_payload(int *fds, uint32_t num_files, DfmFileRange *ranges);
static size_t dfm_device_page_size(const DfmGpuDevice *d);
static void dfm_io_bounce_release(DfmGpuDevice *d, uint8_t *buf);
static int dfm_pread_exact_ex(
    DfmGpuDevice *d,
    int fd,
    uint8_t *dst,
    uint64_t len,
    uint64_t off,
    uint8_t **io_bounce,
    size_t *io_bounce_cap,
    int *out_errno,
    int *out_eof
);
#ifdef DFM_NIF_TEST_HARNESS
static int dfm_pread_exact(
    DfmGpuDevice *d,
    int fd,
    uint8_t *dst,
    uint64_t len,
    uint64_t off,
    int *out_errno,
    int *out_eof
);
#endif
static int dfm_pread_ranges_to_mem(
    DfmGpuDevice *d,
    const int *fds,
    const DfmFileRange *ranges,
    uint32_t num_ranges,
    uint8_t *dst,
    int *out_errno,
    int *out_eof
);

static void *dfm_gpu_stream_worker(void *arg) {
    DfmGpuStream *s = (DfmGpuStream *)arg;
    int atexit_stop = 0;
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    for (;;) {
        if (atomic_load_explicit(&s->queued_count, memory_order_acquire) == 0 &&
            atomic_load_explicit(&s->shutdown_atomic, memory_order_acquire) == 0) {
            int64_t t0 = dfm_monotonic_ns();
            for (;;) {
                for (int k = 0; k < 64; k++) {
                    dfm_cpu_pause();
                    if (atomic_load_explicit(&s->queued_count, memory_order_acquire) != 0 ||
                        atomic_load_explicit(&s->shutdown_atomic, memory_order_acquire) != 0) {
                        goto pop_next;
                    }
                }
                if (dfm_monotonic_ns() - t0 >= DFM_GPU_SPIN_NS) {
                    break;
                }
            }
            /* Flush any open persistent Metal 4 serial encoder before sleeping on queue_cond. */
            if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && dfm_stream_has_pending_retire(s)) {
                    (void)drain_retired_stream_ex(s, 0, NULL);
                }
            }
        }

pop_next:
        pthread_mutex_lock(&s->queue_lock);
        while (s->head == NULL && !s->shutdown) {
            s->worker_sleeping = 1;
            pthread_cond_wait(&s->queue_cond, &s->queue_lock);
            s->worker_sleeping = 0;
        }
        if (s->shutdown_atexit || (s->head == NULL && s->shutdown)) {
            atexit_stop = s->shutdown_atexit;
            pthread_mutex_unlock(&s->queue_lock);
            break;
        }
        DfmGpuJob *job = s->head;
        s->head = job->next;
        if (s->head == NULL) {
            s->tail = NULL;
        }
        job->next = NULL;
        atomic_fetch_sub_explicit(&s->queued_count, 1, memory_order_release);
        pthread_mutex_unlock(&s->queue_lock);

        dfm_gpu_exec_job(s, job, NULL, NULL);
    }

    if (s->m4_stream != NULL) {
        uint64_t m4_comp = 0;
        int32_t src = dfm_m4_call_stream_sync(s->m4_stream, &m4_comp);
        (void)dfm_stream_advance_m4_completed(s, m4_comp);
        if (src != DFM_M4_OK) {
            dfm_stream_mark_m4_failed(s, m4_comp + 1u);
        } else if (s->m4_failed_seq == 0 && s->inflight_q == DFM_Q_M4) {
            s->inflight_q = DFM_Q_IDLE;
        }
    }
    /*
     * During atexit() (System.halt/0), skip foreign DLPack deleters, Mojo driver
     * calls, and enif_free_env since foreign runtimes and ERTS may already be
     * tearing down. Normal stream shutdown syncs DFM_Q_MOJO and drains cleanly.
     */
    if (!atexit_stop) {
        if (s->inflight_q == DFM_Q_MOJO && s->dev->ctx_sync != NULL) {
            int32_t mrc = s->dev->ctx_sync(s->ctx_addr);
            if (mrc == 0) {
                s->inflight_q = DFM_Q_IDLE;
                uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                dfm_stream_set_completed_and_retired(s, sub);
            }
        }
        if (dfm_stream_has_pending_retire(s)) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    atomic_store_explicit(&s->worker_exited, 1, memory_order_release);
    return NULL;
}

/*
 * Stops and drains all registered GPU stream workers in fixed 16-slot stack batches
 * (zero heap allocation, OOM-safe for >16 devices) under one shared monotonic deadline.
 */
static void dfm_gpu_atexit_drain_with_budget_ms(int budget_ms) {
    DfmRtState *rt_state = get_rt();
    size_t offset = 0;
    /* Broadcast shutdown across all streams first so workers drain concurrently. */
    for (;;) {
        DfmGpuDevice *batch[16];
        size_t n = 0;
        pthread_mutex_lock(&rt_state->lock);
        size_t total = rt_state->gpu_ctx_count;
        while (offset < total && n < 16) {
            batch[n++] = rt_state->gpu_ctxs[offset++].dev;
        }
        pthread_mutex_unlock(&rt_state->lock);
        if (n == 0) break;
        for (size_t i = 0; i < n; i++) {
            DfmGpuDevice *d = batch[i];
            if (!d) continue;
            int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
            for (int k = 0; k < ns; k++) {
                if (d->streams[k] != NULL) {
                    dfm_gpu_stream_request_stop_ex(d->streams[k], 1);
                }
            }
        }
    }

    int64_t deadline_ns = dfm_monotonic_ns() + (int64_t)budget_ms * 1000000LL;
    offset = 0;
    for (;;) {
        DfmGpuDevice *batch[16];
        size_t n = 0;
        pthread_mutex_lock(&rt_state->lock);
        size_t total = rt_state->gpu_ctx_count;
        while (offset < total && n < 16) {
            batch[n++] = rt_state->gpu_ctxs[offset++].dev;
        }
        pthread_mutex_unlock(&rt_state->lock);
        if (n == 0) break;
        for (size_t i = 0; i < n; i++) {
            DfmGpuDevice *d = batch[i];
            if (!d) continue;
            int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
            for (int k = 0; k < ns; k++) {
                if (d->streams[k] != NULL) {
                    int64_t rem_ns = deadline_ns - dfm_monotonic_ns();
                    int rem_ms = (rem_ns > 0) ? (int)((rem_ns + 999999LL) / 1000000LL) : 0;
                    (void)dfm_gpu_stream_wait_stop_ms(d->streams[k], rem_ms);
                }
            }
        }
    }
}

static void dfm_gpu_atexit_drain(void) {
    dfm_gpu_atexit_drain_with_budget_ms(1000);
}

/*
 * Lock-free 3-state atexit registration stored in shared DfmRtState so ABI-compatible
 * hot-upgraded NIF images never register duplicate handlers and failed atexit() calls
 * are never falsely marked as registered.
 */
static void dfm_ensure_gpu_atexit_registered(void) {
    DfmRtState *rt = get_rt();
    for (;;) {
        int state = atomic_load_explicit(&rt->gpu_atexit_registered, memory_order_acquire);
        if (state == 2) {
            return;
        }
        if (state == 0) {
            int expected = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &rt->gpu_atexit_registered, &expected, 1,
                    memory_order_acq_rel, memory_order_acquire)) {
                int rc = atexit(dfm_gpu_atexit_drain);
                atomic_store_explicit(
                    &rt->gpu_atexit_registered, (rc == 0) ? 2 : 0, memory_order_release
                );
                return;
            }
            continue;
        }
        dfm_cpu_pause();
    }
}

static DfmGpuStream *dfm_gpu_stream_alloc(DfmGpuDevice *d, int32_t stream_id, uint64_t ctx_addr) {
    DfmGpuStream *s = (DfmGpuStream *)calloc(1, sizeof(DfmGpuStream));
    if (!s) return NULL;
    if (pthread_mutex_init(&s->queue_lock, NULL) != 0) {
        free(s);
        return NULL;
    }
    if (pthread_cond_init(&s->queue_cond, NULL) != 0) {
        pthread_mutex_destroy(&s->queue_lock);
        free(s);
        return NULL;
    }
    if (pthread_mutex_init(&s->inline_lock, NULL) != 0) {
        pthread_cond_destroy(&s->queue_cond);
        pthread_mutex_destroy(&s->queue_lock);
        free(s);
        return NULL;
    }
    s->dev = d;
    s->stream_id = stream_id;
    s->ctx_addr = ctx_addr;
    atomic_init(&s->scratch_bytes_atomic, 0);
    atomic_init(&s->has_fault_ranges, 0);
    atomic_init(&s->m4_failed_seq_atomic, 0);
    atomic_init(&s->queued_count, 0);
    atomic_init(&s->shutdown_atomic, 0);
    atomic_init(&s->worker_exited, 0);
    atomic_init(&s->submitted_seq, 0);
    atomic_init(&s->completed_seq, 0);
    atomic_init(&s->retired_seq, 0);
    return s;
}

static int dfm_gpu_stream_start(DfmGpuStream *s) {
    if (!g_dfm_priv.pinned) {
        s->worker_started = 0;
        return 0;
    }
    dfm_ensure_gpu_atexit_registered();
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return -1;
    }
    if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) != 0 ||
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    int rc = pthread_create(&s->worker_tid, &attr, dfm_gpu_stream_worker, s);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        return -1;
    }
    s->worker_started = 1;
    return 0;
}

static void dfm_gpu_stream_request_stop_ex(DfmGpuStream *s, int atexit_mode) {
    if (!s || !s->worker_started) return;
    pthread_mutex_lock(&s->queue_lock);
    s->shutdown = 1;
    if (atexit_mode) s->shutdown_atexit = 1;
    atomic_store_explicit(&s->shutdown_atomic, 1, memory_order_release);
    pthread_cond_broadcast(&s->queue_cond);
    pthread_mutex_unlock(&s->queue_lock);
}

static void dfm_gpu_stream_request_stop(DfmGpuStream *s) {
    dfm_gpu_stream_request_stop_ex(s, 0);
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_wait_stop_hook)(DfmGpuStream *s) = NULL;
#endif

static int dfm_gpu_stream_wait_stop_ms(DfmGpuStream *s, int timeout_ms) {
    if (!s || !s->worker_started) return 1;
    if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
        return 1;
    }
    int64_t deadline_ns = (timeout_ms > 0)
        ? (dfm_monotonic_ns() + (int64_t)timeout_ms * 1000000LL)
        : 0;
    for (;;) {
#ifdef DFM_NIF_TEST_HOOKS
        if (g_dfm_test_wait_stop_hook != NULL) {
            g_dfm_test_wait_stop_hook(s);
        }
#endif
        if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
            return 1;
        }
        if (timeout_ms >= 0 && dfm_monotonic_ns() >= deadline_ns) {
            return 0;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        nanosleep(&ts, NULL);
    }
}

static void dfm_gpu_stream_free_unstarted(DfmGpuStream *s) {
    if (!s) return;
    free(s->fault_ranges);
    s->fault_ranges = NULL;
    s->fault_range_count = 0;
    s->fault_range_cap = 0;
    pthread_mutex_destroy(&s->inline_lock);
    pthread_cond_destroy(&s->queue_cond);
    pthread_mutex_destroy(&s->queue_lock);
    free(s);
}

static ERL_NIF_TERM dfm_gpu_submit_job(ErlNifEnv *caller_env, DfmGpuStream *s, DfmGpuJob *job) {
    if (s->worker_started) {
        pthread_mutex_lock(&s->queue_lock);
        if (s->shutdown) {
            pthread_mutex_unlock(&s->queue_lock);
            /* Rare exit race: run inline cleanup / error. */
            ERL_NIF_TERM err = make_error_binary(caller_env, "GPU worker stream is shutting down");
            /* Clean up job resources as if caller died. */
            ErlNifEnv *drop_env = job->env;
            job->env = NULL;
            if (drop_env) enif_free_env(drop_env);
            if (job->kind == DFM_JOB_LOAD_KERNEL_INIT) {
                free(job->u.load_kernel.retire_node);
            } else if (job->kind == DFM_JOB_FROM_BINARY) {
                if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST ||
                    job->u.from_bin.submode == DFM_FROM_BIN_NEW_SLAB) {
                    free(job->u.from_bin.host_mem);
                } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                    slab_release_slice_deferred(job->dev, job->u.from_bin.slab,
                                                job->u.from_bin.host_mem, job->u.from_bin.ab);
                }
                if (job->u.from_bin.inflight_accounted) {
                    atomic_fetch_sub_explicit(&job->dev->inflight_upload_bytes,
                                              job->u.from_bin.ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&job->dev->total_tracked_bytes,
                                              job->u.from_bin.ab, memory_order_release);
                }
            } else if (job->kind == DFM_JOB_FROM_FILE_RANGES) {
                dfm_free_file_ranges_payload(
                    job->u.from_file_ranges.fds,
                    job->u.from_file_ranges.num_files,
                    job->u.from_file_ranges.ranges
                );
                job->u.from_file_ranges.fds = NULL;
                job->u.from_file_ranges.ranges = NULL;
            } else if (job->kind == DFM_JOB_TO_BINARY && job->u.to_bin.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_bin.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_TO_POINTER && job->u.to_ptr.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_ptr.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_TO_DLPACK && job->u.to_dlpack.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_dlpack.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_FROM_DLPACK) {
                if (job->u.from_dlpack.cap != NULL) {
                    atomic_store_explicit(&job->u.from_dlpack.cap->state, 0u, memory_order_release);
                    enif_release_resource(job->u.from_dlpack.cap);
                    job->u.from_dlpack.cap = NULL;
                }
            } else if (job->kind == DFM_JOB_INVOKE || job->kind == DFM_JOB_METAL4) {
                if (job->u.invoke.pinned_any) {
                    pthread_mutex_lock(&job->dev->retire_lock);
                    for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                        if (job->u.invoke.pinned_ins[i] != NULL) {
                            backing_unref_locked(job->dev, job->u.invoke.pinned_ins[i]);
                        }
                    }
                    pthread_mutex_unlock(&job->dev->retire_lock);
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
                if (job->u.invoke.kernel) enif_release_resource(job->u.invoke.kernel);
                free(job->u.invoke.slab_mem);
            } else if (job->kind == DFM_JOB_WAIT_EVENT_M4) {
                if (job->u.wait_event.event) {
                    enif_release_resource(job->u.wait_event.event);
                    job->u.wait_event.event = NULL;
                }
            } else if (job->kind == DFM_JOB_PREFAULT_M4) {
                if (job->u.prefault.pinned != NULL && job->dev != NULL) {
                    pthread_mutex_lock(&job->dev->retire_lock);
                    for (uint32_t i = 0; i < job->u.prefault.count; i++) {
                        if (job->u.prefault.pinned[i] != NULL) {
                            backing_unref_locked(job->dev, job->u.prefault.pinned[i]);
                        }
                    }
                    pthread_mutex_unlock(&job->dev->retire_lock);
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
            }
            if (job->dev) enif_release_resource(job->dev);
            free(job);
            return err;
        }
        job->next = NULL;
        if (s->tail != NULL) {
            s->tail->next = job;
            s->tail = job;
        } else {
            s->head = job;
            s->tail = job;
        }
        atomic_fetch_add_explicit(&s->queued_count, 1, memory_order_release);
        if (s->worker_sleeping) {
            pthread_cond_signal(&s->queue_cond);
        }
        pthread_mutex_unlock(&s->queue_lock);
        return g_atoms.pending;
    }

    ERL_NIF_TERM reply = g_atoms.ok;
    /*
     * Unpinned inline fallback under memory_limit: flush retired DLPack-wrapped owned
     * backings outside inline_lock BEFORE entering an allocating job. Only pass
     * force_sync = 1 when tracked_total_bytes + est_alloc > memory_limit so well-below-limit
     * jobs drain already-completed backings without forcing an unnecessary GPU sync stall.
     */
    int64_t mem_limit = atomic_load_explicit(&s->dev->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 &&
        (job->kind == DFM_JOB_FROM_BINARY || job->kind == DFM_JOB_FROM_FILE_RANGES ||
         job->kind == DFM_JOB_INVOKE || job->kind == DFM_JOB_METAL4 ||
         job->kind == DFM_JOB_FROM_POINTER || job->kind == DFM_JOB_FROM_DLPACK)) {
        int64_t est_alloc = 0;
        if (job->kind == DFM_JOB_FROM_BINARY) {
            est_alloc = job->u.from_bin.inflight_accounted ? 0 : job->u.from_bin.ab;
        } else if (job->kind == DFM_JOB_FROM_FILE_RANGES) {
            est_alloc = job->u.from_file_ranges.ab;
        } else if (job->kind == DFM_JOB_INVOKE || job->kind == DFM_JOB_METAL4) {
            est_alloc = job->u.invoke.retry_needed;
        } else if (job->kind == DFM_JOB_FROM_POINTER) {
            DfmGpuDevice *d = s->dev;
            int aligned = (d->page_size <= 1) || ((job->u.from_ptr.addr % (uint64_t)d->page_size) == 0);
            if (d->supports_host_wrap && !aligned && job->u.from_ptr.copy_if_unaligned && job->u.from_ptr.nbytes > 0) {
                est_alloc = quantize_alloc_bytes(d, job->u.from_ptr.nbytes);
            }
        } else if (job->kind == DFM_JOB_FROM_DLPACK) {
            DfmGpuDevice *d = s->dev;
            int32_t dl_dev = job->u.from_dlpack.dl_device_type;
            if (dl_dev == kDLCPU && job->u.from_dlpack.nbytes > 0) {
                if (d->supports_host_wrap) {
                    int aligned = (d->page_size <= 1) ||
                                  ((job->u.from_dlpack.eff_addr % (uint64_t)d->page_size) == 0);
                    if (!aligned && job->u.from_dlpack.copy_if_unaligned) {
                        est_alloc = quantize_alloc_bytes(d, job->u.from_dlpack.nbytes);
                    }
                } else if (job->u.from_dlpack.copy_if_host) {
                    est_alloc = quantize_alloc_bytes(d, job->u.from_dlpack.nbytes);
                }
            }
        }
        int need_sync = (add_sat_i64(tracked_total_bytes(s->dev), est_alloc) > mem_limit) ? 1 : 0;
        DfmDlpackDeferList pre_defer = {NULL, NULL, NULL, NULL};
        pthread_mutex_lock(&s->inline_lock);
        int has_pending = dfm_stream_has_pending_retire(s);
        if (!has_pending) {
            pthread_mutex_lock(&s->dev->retire_lock);
            has_pending = (s->dev->retired != NULL || s->dev->retired_kernels != NULL);
            pthread_mutex_unlock(&s->dev->retire_lock);
        }
        if (has_pending) {
            (void)drain_retired_stream_ex(s, need_sync, &pre_defer);
        }
        pthread_mutex_unlock(&s->inline_lock);
        if (pre_defer.head != NULL || pre_defer.host_head != NULL) {
            dfm_gpu_inline_finish_dlpack_deleters(s, &pre_defer, NULL, 0);
        }
    }
    pthread_mutex_lock(&s->inline_lock);
    /* dfm_gpu_exec_job releases s->inline_lock before any env/resource cleanup. */
    dfm_gpu_exec_job(s, job, caller_env, &reply);
    return reply;
}
