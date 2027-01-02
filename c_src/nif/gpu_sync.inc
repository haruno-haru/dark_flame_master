#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- GPU Memory Governance & Stream Helpers ---------------- */

static void maybe_trim_m4_scratch_stream(DfmGpuStream *s);

static inline int64_t dfm_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void update_peak_bytes(DfmGpuDevice *d, int64_t current) {
    int64_t prev = atomic_load_explicit(&d->peak_bytes, memory_order_relaxed);
    while (current > prev) {
        if (atomic_compare_exchange_weak_explicit(
                &d->peak_bytes, &prev, current, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static int64_t add_sat_i64(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    if (b < 0 && a < INT64_MIN - b) return INT64_MIN;
    return a + b;
}

static int try_reserve_tracked_bytes(DfmGpuDevice *d, int64_t delta) {
    if (delta < 0) return 0;
    if (delta == 0) return 1;
    int64_t cur = atomic_load_explicit(&d->total_tracked_bytes, memory_order_acquire);
    for (;;) {
        if (cur < 0 || delta > INT64_MAX - cur) {
            return 0;
        }
        if (atomic_compare_exchange_weak_explicit(
                &d->total_tracked_bytes, &cur, cur + delta,
                memory_order_acq_rel, memory_order_acquire)) {
            return 1;
        }
    }
}

/* Quantize allocation sizes into 1/8 power-of-2 size classes (<= 12.5% waste) for exact reuse. */
static int64_t quantize_alloc_bytes(DfmGpuDevice *d, int64_t nbytes) {
    int64_t min_unit = (d->supports_host_wrap && !d->use_metal_slabs && d->page_size > 0)
        ? d->page_size
        : DFM_DISCRETE_MIN_ALIGN;
    if (nbytes <= min_unit) {
        return min_unit;
    }
    if (nbytes <= min_unit * 8) {
        return ((nbytes + min_unit - 1) / min_unit) * min_unit;
    }
    uint64_t u = (uint64_t)nbytes;
    int msb = 63 - __builtin_clzll(u);
    int shift = msb - 3;
    if (shift < 0) shift = 0;
    uint64_t step = (uint64_t)1 << shift;
    if (step < (uint64_t)min_unit) step = (uint64_t)min_unit;
    uint64_t rounded = ((u + step - 1) / step) * step;
    if (rounded > (uint64_t)INT64_MAX) return INT64_MAX;
    return (int64_t)rounded;
}

static int64_t align_up_i64(int64_t val, int64_t align) {
    if (align <= 1) return val;
    if (val <= 0) return align;
    int64_t rem = val % align;
    if (rem == 0) return val;
    return add_sat_i64(val, align - rem);
}

/* Exact OS page-aligned allocation size for immutable persistent weight buffers. */
static int64_t persistent_weight_alloc_bytes(DfmGpuDevice *d, int64_t nbytes) {
    if (nbytes <= 0) return 0;
    int64_t page = (d->page_size > 0) ? d->page_size : 4096;
    if (!d->supports_host_wrap && page < 4096) {
        page = 4096;
    }
    int64_t ab = align_up_i64(nbytes, page);
    if (ab <= 0 || ab == INT64_MAX) return INT64_MAX;
    return ab;
}

static inline DfmGpuBuf *dfm_alloc_gpu_buf_res(void) {
    DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
    if (b != NULL) {
        memset(b, 0, sizeof(*b));
    }
    return b;
}

static inline void dfm_stream_set_retired_seq(DfmGpuStream *s, uint64_t seq) {
    if (seq == 0) return;
    uint64_t prev = atomic_load_explicit(&s->retired_seq, memory_order_relaxed);
    if (seq > prev) {
        atomic_store_explicit(&s->retired_seq, seq, memory_order_release);
    }
}

static inline void dfm_stream_set_completed_and_retired(DfmGpuStream *s, uint64_t seq) {
    if (seq == 0) return;
    uint64_t prev_c = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
    if (seq > prev_c) {
        atomic_store_explicit(&s->completed_seq, seq, memory_order_release);
    }
    dfm_stream_set_retired_seq(s, seq);
}

static inline int dfm_stream_has_pending_retire(const DfmGpuStream *s) {
    return s->pending_retire != NULL ||
           s->pending_retire_kernels != NULL ||
           s->pending_host_owners != NULL ||
           atomic_load_explicit(&s->dev->retired_count, memory_order_acquire) != 0 ||
           atomic_load_explicit(&s->dev->retired_kernels_count, memory_order_acquire) != 0;
}

static int dfm_stream_seq_is_faulted(DfmGpuDevice *d, DfmGpuStream *s, uint64_t seq) {
    if (!s || seq == 0) return 0;
    uint64_t fseq = atomic_load_explicit(&s->m4_failed_seq_atomic, memory_order_acquire);
    if (fseq != 0 && seq >= fseq) {
        return 1;
    }
    if (atomic_load_explicit(&s->has_fault_ranges, memory_order_acquire) != 0) {
        int hit = 0;
        pthread_mutex_lock(&d->retire_lock);
        for (size_t i = 0; i < s->fault_range_count; i++) {
            if (seq >= s->fault_ranges[i].lo && seq <= s->fault_ranges[i].hi) {
                hit = 1;
                break;
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
        return hit;
    }
    return 0;
}

static int dfm_backing_is_faulted(DfmGpuDevice *d, const DfmGpuBacking *bk) {
    if (!d || !bk) return 0;
    int32_t ws = atomic_load_explicit(&bk->writer_stream, memory_order_acquire);
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (ws >= 0 && ws < ns && d->streams[ws] != NULL) {
        uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
        if (dfm_stream_seq_is_faulted(d, d->streams[ws], wseq)) {
            return 1;
        }
    }
    return 0;
}

static void dfm_stream_mark_m4_failed(DfmGpuStream *s, uint64_t seq_hint) {
    uint64_t comp = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
    uint64_t fseq = (seq_hint > comp) ? seq_hint : (comp + 1u);
    if (s->m4_failed_seq == 0 || fseq < s->m4_failed_seq) {
        s->m4_failed_seq = fseq;
        atomic_store_explicit(&s->m4_failed_seq_atomic, fseq, memory_order_release);
    }
    s->inflight_q = DFM_Q_M4;
}

static int dfm_stream_advance_m4_completed(DfmGpuStream *s, uint64_t m4_comp_seq) {
    int advanced = 0;
    uint64_t ret_seq = m4_comp_seq;
    if (s->m4_stream != NULL) {
        uint64_t bridge_ret = dfm_m4_call_stream_retired_seq(s->m4_stream);
        if (bridge_ret > ret_seq) {
            ret_seq = bridge_ret;
        }
    }
    uint64_t prev_ret = atomic_load_explicit(&s->retired_seq, memory_order_relaxed);
    if (ret_seq > prev_ret) {
        atomic_store_explicit(&s->retired_seq, ret_seq, memory_order_release);
        advanced = 1;
    }
    if (m4_comp_seq == 0) {
        return advanced;
    }
    if (s->m4_failed_seq != 0 && m4_comp_seq >= s->m4_failed_seq) {
        m4_comp_seq = s->m4_failed_seq - 1u;
    }
    uint64_t comp = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
    if (m4_comp_seq > comp) {
        atomic_store_explicit(&s->completed_seq, m4_comp_seq, memory_order_release);
        advanced = 1;
    }
    return advanced;
}

static int32_t dfm_stream_wait_active_q(DfmGpuStream *s) {
    if (s->inflight_q == DFM_Q_M4 || s->m4_failed_seq != 0) {
        uint64_t m4_comp = 0;
        int32_t rc = (s->m4_stream != NULL) ? dfm_m4_call_stream_sync(s->m4_stream, &m4_comp) : 0;
        (void)dfm_stream_advance_m4_completed(s, m4_comp);
        if (rc != 0) {
            dfm_stream_mark_m4_failed(s, m4_comp + 1u);
            return (rc > 0) ? -rc : rc;
        }
        if (s->m4_failed_seq != 0) {
            return -DFM_M4_E_GPU;
        }
        s->inflight_q = DFM_Q_IDLE;
        uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        dfm_stream_set_completed_and_retired(s, sub);
        maybe_trim_m4_scratch_stream(s);
        return 0;
    } else if (s->inflight_q == DFM_Q_MOJO) {
        int32_t rc = s->dev->ctx_sync(s->ctx_addr);
        if (rc == 0) {
            s->inflight_q = DFM_Q_IDLE;
            uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            dfm_stream_set_completed_and_retired(s, sub);
        }
        return rc;
    }
    return 0;
}

static int32_t dfm_stream_enter_queue(DfmGpuStream *s, int target_q) {
    if (s->inflight_q != DFM_Q_IDLE && s->inflight_q != target_q) {
        dfm_m4_call_record_queue_switch();
        return dfm_stream_wait_active_q(s);
    }
    return 0;
}

static int32_t gpu_sync_stream(DfmGpuStream *s) {
    if (s->inflight_q == DFM_Q_M4 || s->m4_failed_seq != 0) {
        uint64_t m4_comp = 0;
        int32_t rc = (s->m4_stream != NULL) ? dfm_m4_call_stream_sync(s->m4_stream, &m4_comp) : 0;
        (void)dfm_stream_advance_m4_completed(s, m4_comp);
        if (rc != 0) {
            dfm_stream_mark_m4_failed(s, m4_comp + 1u);
            return (rc > 0) ? -rc : rc;
        }
        if (s->m4_failed_seq != 0) {
            return -DFM_M4_E_GPU;
        }
        s->inflight_q = DFM_Q_IDLE;
        uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        dfm_stream_set_completed_and_retired(s, sub);
        maybe_trim_m4_scratch_stream(s);
        return 0;
    }
    int32_t rc = s->dev->ctx_sync(s->ctx_addr);
    if (rc == 0) {
        s->inflight_q = DFM_Q_IDLE;
        uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        dfm_stream_set_completed_and_retired(s, sub);
    }
    return rc;
}

static int32_t gpu_sync_stream_to_seq(DfmGpuStream *s, uint64_t target_seq) {
    if (target_seq == 0) {
        return gpu_sync_stream(s);
    }
    if (dfm_stream_seq_is_faulted(s->dev, s, target_seq)) {
        if (s->m4_failed_seq != 0 && s->m4_stream != NULL) {
            uint64_t m4_comp = 0;
            (void)dfm_m4_call_stream_sync(s->m4_stream, &m4_comp);
            (void)dfm_stream_advance_m4_completed(s, m4_comp);
        }
        return -DFM_M4_E_GPU;
    }
    if (s->inflight_q != DFM_Q_M4 || s->m4_stream == NULL) {
        return gpu_sync_stream(s);
    }
    uint64_t comp = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
    if (comp >= target_seq) {
        return 0;
    }
    uint64_t m4_comp = 0;
    int all_idle = 0;
    int32_t rc = dfm_m4_call_stream_wait_seq(s->m4_stream, target_seq, &m4_comp, &all_idle);
    (void)dfm_stream_advance_m4_completed(s, m4_comp);
    if (rc != 0) {
        dfm_stream_mark_m4_failed(s, m4_comp + 1u);
        return (rc > 0) ? -rc : rc;
    }
    if (s->m4_failed_seq != 0 && target_seq >= s->m4_failed_seq) {
        return -DFM_M4_E_GPU;
    }
    if (all_idle && s->m4_failed_seq == 0) {
        s->inflight_q = DFM_Q_IDLE;
        uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        if (sub > m4_comp) m4_comp = sub;
        dfm_stream_set_completed_and_retired(s, m4_comp);
        maybe_trim_m4_scratch_stream(s);
    }
    comp = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
    if (comp < target_seq) {
        return gpu_sync_stream(s);
    }
    return 0;
}

static int all_streams_completed_backing(DfmGpuDevice *d, const DfmGpuBacking *bk) {
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (ns <= 1) {
        uint64_t u = atomic_load_explicit(&bk->used_seq[0], memory_order_acquire);
        uint64_t c = atomic_load_explicit(&d->streams[0]->retired_seq, memory_order_acquire);
        return c >= u;
    }
    for (int i = 0; i < ns; i++) {
        uint64_t u = atomic_load_explicit(&bk->used_seq[i], memory_order_acquire);
        if (u > 0) {
            uint64_t c = atomic_load_explicit(&d->streams[i]->retired_seq, memory_order_acquire);
            if (c < u) return 0;
        }
    }
    return 1;
}

static int all_streams_completed_seq_arr(DfmGpuDevice *d, const uint64_t used_seq[DFM_MAX_STREAMS]) {
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (ns <= 1) {
        uint64_t c = atomic_load_explicit(&d->streams[0]->retired_seq, memory_order_acquire);
        return c >= used_seq[0];
    }
    for (int i = 0; i < ns; i++) {
        if (used_seq[i] > 0) {
            uint64_t c = atomic_load_explicit(&d->streams[i]->retired_seq, memory_order_acquire);
            if (c < used_seq[i]) return 0;
        }
    }
    return 1;
}

static int all_other_streams_completed(DfmGpuDevice *d, int32_t self_stream, const DfmGpuBacking *bk) {
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (ns <= 1) return 1;
    for (int t = 0; t < ns; t++) {
        if (t == self_stream) continue;
        uint64_t u = atomic_load_explicit(&bk->used_seq[t], memory_order_acquire);
        if (u > 0) {
            uint64_t c = atomic_load_explicit(&d->streams[t]->retired_seq, memory_order_acquire);
            if (c < u) return 0;
        }
    }
    return 1;
}

static int all_other_streams_completed_seq_arr(
    DfmGpuDevice *d,
    int32_t self_stream,
    const uint64_t used_seq[DFM_MAX_STREAMS]
) {
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (ns <= 1) return 1;
    for (int t = 0; t < ns; t++) {
        if (t == self_stream) continue;
        if (used_seq[t] > 0) {
            uint64_t c = atomic_load_explicit(&d->streams[t]->retired_seq, memory_order_acquire);
            if (c < used_seq[t]) return 0;
        }
    }
    return 1;
}
