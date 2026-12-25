#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

#ifdef DFM_NIF_TEST_HARNESS
/* Full teardown helper used exclusively by standalone C sanitizer/LSan stress tests. */
static int dfm_gpu_test_teardown_device_timeout(DfmGpuDevice *d, int timeout_ms) {
    if (!d) return 0;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    for (int i = 0; i < ns; i++) {
        if (d->streams[i] != NULL) {
            dfm_gpu_stream_request_stop(d->streams[i]);
        }
    }
    int all_stopped = 1;
    int64_t deadline_ns = (timeout_ms > 0)
        ? (dfm_monotonic_ns() + (int64_t)timeout_ms * 1000000LL)
        : 0;
    for (int i = 0; i < ns; i++) {
        if (d->streams[i] != NULL) {
            int rem_ms = timeout_ms;
            if (timeout_ms > 0) {
                int64_t rem_ns = deadline_ns - dfm_monotonic_ns();
                rem_ms = (rem_ns > 0) ? (int)((rem_ns + 999999LL) / 1000000LL) : 0;
            }
            if (!dfm_gpu_stream_wait_stop_ms(d->streams[i], rem_ms)) {
                all_stopped = 0;
            }
        }
    }
    if (!all_stopped) {
        /* Refuse to touch or free stream/device memory while any worker thread is still alive. */
        return -1;
    }
    /* Pass 1: drop queued jobs and synchronize ALL streams first (device-wide quiescence). */
    for (int i = 0; i < ns; i++) {
        DfmGpuStream *s = d->streams[i];
        if (!s) continue;
        while (s->head != NULL) {
            DfmGpuJob *j = s->head;
            s->head = j->next;
            dfm_job_drop_dead_caller(j);
        }
        s->tail = NULL;
        if (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
            atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
            if (gpu_sync_stream(s) != 0) {
                /* Stream sync failed: refuse to destroy potentially in-flight buffers/contexts. */
                return -1;
            }
        }
    }

    /* Pass 2: drain retired backings/kernels across all streams to a bounded fixed point. */
    int drained_all = 0;
    for (int iter = 0; iter < 64; iter++) {
        for (int i = 0; i < ns; i++) {
            if (d->streams[i] != NULL) {
                drain_retired_stream_ex(d->streams[i], 0, NULL);
            }
        }
        drain_deferred_destroys(d);
        int remaining = 0;
        pthread_mutex_lock(&d->retire_lock);
        if (d->retired != NULL || d->retired_kernels != NULL ||
            d->deferred_dead_slabs != NULL || d->deferred_bufs != NULL ||
            d->deferred_inline_count > 0) {
            remaining = 1;
        }
        pthread_mutex_unlock(&d->retire_lock);
        if (!remaining) {
            for (int i = 0; i < ns; i++) {
                DfmGpuStream *s = d->streams[i];
                if (s != NULL &&
                    (s->pending_retire != NULL || s->pending_retire_kernels != NULL ||
                     s->pending_host_owners != NULL)) {
                    remaining = 1;
                    break;
                }
            }
        }
        if (!remaining) {
            drained_all = 1;
            break;
        }
    }
    if (!drained_all ||
        atomic_load_explicit(&d->quarantined_buf_count, memory_order_acquire) != 0) {
        /* Remaining retired/host-owner entries or quarantined allocations: refuse leaky teardown. */
        return -1;
    }

    /* Pass 3: free scratch, pinned staging, pool, sentinel buffer, and stream contexts. */
    for (int i = 0; i < ns; i++) {
        DfmGpuStream *s = d->streams[i];
        if (!s) continue;
        if (free_scratch_stream(s) != 0 || free_pinned_staging_stream(s) != 0) {
            return -1;
        }
    }
    drain_deferred_destroys(d);
    flush_pool(d);
    if (d->empty_buf_addr != 0) {
        d->buf_destroy(d->empty_buf_addr);
        d->empty_buf_addr = 0;
    }
    for (int i = 0; i < ns; i++) {
        DfmGpuStream *s = d->streams[i];
        if (!s) continue;
        if (s->m4_stream != NULL) {
            dfm_m4_call_stream_destroy(s->m4_stream);
            s->m4_stream = NULL;
        }
        if (s->ctx_addr != 0 && d->ctx_destroy != NULL) {
            d->ctx_destroy(s->ctx_addr);
            s->ctx_addr = 0;
        }
        dfm_gpu_stream_free_unstarted(s);
        d->streams[i] = NULL;
    }
    if (d->m4_ctx != NULL) {
        dfm_m4_call_ctx_destroy(d->m4_ctx);
        d->m4_ctx = NULL;
    }
    void *io_bounce = atomic_exchange_explicit(&d->io_bounce_buf, NULL, memory_order_acq_rel);
    free(io_bounce);
    atomic_store_explicit(&d->num_streams, 0, memory_order_release);
    return 0;
}

static int dfm_gpu_test_teardown_device(DfmGpuDevice *d) {
    return dfm_gpu_test_teardown_device_timeout(d, 5000);
}
#endif
