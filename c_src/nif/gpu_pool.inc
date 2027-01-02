#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static void free_slab_spans(DfmSlabSpan *sp) {
    while (sp != NULL) {
        DfmSlabSpan *next = sp->next;
        free(sp);
        sp = next;
    }
}

/*
 * Releases a slab slice under pool_lock; if slab->alloc_count reaches 0, unlinks the slab
 * under pool_lock and returns it to the caller so driver destruction can either execute
 * immediately on a worker thread or be deferred from non-worker threads.
 */
static DfmMetalSlab *slab_release_slice_unlink(
    DfmGpuDevice *d,
    DfmMetalSlab *slab,
    void *host_mem,
    int64_t alloc_bytes
) {
    if (!slab) return NULL;
    DfmMetalSlab *dead_slab = NULL;

    pthread_mutex_lock(&d->pool_lock);
    slab->alloc_count--;
    if (slab->alloc_count <= 0) {
        DfmMetalSlab **pp = &d->slabs;
        while (*pp != NULL) {
            if (*pp == slab) {
                *pp = slab->next;
                d->slab_count--;
                d->slab_total_bytes -= slab->capacity;
                break;
            }
            pp = &(*pp)->next;
        }
        slab->next = NULL;
        dead_slab = slab;
    } else {
        int64_t off = (int64_t)((uint8_t *)host_mem - (uint8_t *)slab->base_host);
        DfmSlabSpan *prev = NULL;
        DfmSlabSpan *cur = slab->free_list;
        while (cur != NULL && cur->offset < off) {
            prev = cur;
            cur = cur->next;
        }
        int merge_prev = (prev != NULL && prev->offset + prev->len == off);
        int merge_next = (cur != NULL && off + alloc_bytes == cur->offset);
        if (merge_prev && merge_next) {
            prev->len += alloc_bytes + cur->len;
            prev->next = cur->next;
            free(cur);
        } else if (merge_prev) {
            prev->len += alloc_bytes;
        } else if (merge_next) {
            cur->offset = off;
            cur->len += alloc_bytes;
        } else {
            DfmSlabSpan *node = (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan));
            if (node != NULL) {
                node->offset = off;
                node->len = alloc_bytes;
                node->next = cur;
                if (prev != NULL) {
                    prev->next = node;
                } else {
                    slab->free_list = node;
                }
            }
        }
    }
    pthread_mutex_unlock(&d->pool_lock);
    return dead_slab;
}

/* Worker-only: destroys any emptied slab immediately outside pool_lock. */
static void slab_release_slice_unlocked(DfmGpuDevice *d, DfmMetalSlab *slab, void *host_mem, int64_t alloc_bytes) {
    DfmMetalSlab *dead_slab = slab_release_slice_unlink(d, slab, host_mem, alloc_bytes);
    if (dead_slab != NULL) {
        free_slab_spans(dead_slab->free_list);
        if (dead_slab->m4_buf != NULL) {
            dfm_m4_call_unwrap_buf(dead_slab->m4_buf);
            dead_slab->m4_buf = NULL;
        }
        if (dead_slab->slab_buf_addr != 0) {
            d->buf_destroy(dead_slab->slab_buf_addr);
        }
        free(dead_slab->base_host);
        free(dead_slab);
    }
}

/*
 * Non-worker-safe slab slice release: NEVER invokes d->buf_destroy() on caller/DirtyCpu threads.
 * Any emptied slab is pushed onto d->deferred_dead_slabs for worker-thread destruction.
 */
static void slab_release_slice_deferred(DfmGpuDevice *d, DfmMetalSlab *slab, void *host_mem, int64_t alloc_bytes) {
    DfmMetalSlab *dead_slab = slab_release_slice_unlink(d, slab, host_mem, alloc_bytes);
    if (dead_slab != NULL) {
        free_slab_spans(dead_slab->free_list);
        dead_slab->free_list = NULL;
        pthread_mutex_lock(&d->retire_lock);
        dead_slab->next = d->deferred_dead_slabs;
        d->deferred_dead_slabs = dead_slab;
        pthread_mutex_unlock(&d->retire_lock);
    }
}

/* Destroys an already-quiescent GPU buffer completely outside pool_lock. */
static void destroy_raw_buf_unlocked_m4(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    void *m4_buf
) {
    if (m4_buf != NULL) {
        dfm_m4_call_unwrap_buf(m4_buf);
    }
    if (buf_addr != 0) {
        d->buf_destroy(buf_addr);
    }
    if (slab != NULL) {
        slab_release_slice_unlocked(d, slab, host_mem, alloc_bytes);
    } else {
        free(host_mem);
    }
}

static void destroy_raw_buf_unlocked(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes
) {
    destroy_raw_buf_unlocked_m4(d, buf_addr, host_mem, slab, alloc_bytes, NULL);
}

/* Must be called with d->pool_lock held. */
static int slab_reserve_span_locked(
    DfmGpuDevice *d,
    int64_t ab,
    DfmMetalSlab **out_slab,
    int64_t *out_off,
    void **out_host_mem
) {
    int need_page_align = (d->page_size > 1 && ab >= d->page_size);
    DfmMetalSlab *best_slab = NULL;
    DfmSlabSpan *best_prev = NULL;
    DfmSlabSpan *best_span = NULL;
    int64_t best_off = 0;
    int64_t best_pad = 0;
    int64_t best_waste = INT64_MAX;
    for (DfmMetalSlab *sl = d->slabs; sl != NULL; sl = sl->next) {
        DfmSlabSpan *prev = NULL;
        for (DfmSlabSpan *sp = sl->free_list; sp != NULL; prev = sp, sp = sp->next) {
            int64_t aligned_off = (need_page_align && sp->offset > 0)
                ? align_up_i64(sp->offset, d->page_size)
                : sp->offset;
            if (aligned_off < sp->offset || aligned_off == INT64_MAX) continue;
            int64_t pad = aligned_off - sp->offset;
            if (sp->len < pad || sp->len - pad < ab) continue;
            int64_t waste = sp->len - ab;
            if (best_span == NULL || waste < best_waste || (waste == best_waste && pad < best_pad)) {
                best_slab = sl;
                best_prev = prev;
                best_span = sp;
                best_off = aligned_off;
                best_pad = pad;
                best_waste = waste;
                if (waste == 0 && pad == 0) break;
            }
        }
        if (best_span != NULL && best_waste == 0 && best_pad == 0) break;
    }
    if (!best_span) {
        return 0;
    }
    int64_t tail_len = best_span->len - best_pad - ab;
    if (best_pad == 0 && tail_len == 0) {
        if (best_prev != NULL) {
            best_prev->next = best_span->next;
        } else {
            best_slab->free_list = best_span->next;
        }
        free(best_span);
    } else if (best_pad == 0) {
        best_span->offset += ab;
        best_span->len = tail_len;
    } else if (tail_len == 0) {
        best_span->len = best_pad;
    } else {
        DfmSlabSpan *tail = (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan));
        if (!tail) {
            return 0;
        }
        tail->offset = best_off + ab;
        tail->len = tail_len;
        tail->next = best_span->next;
        best_span->len = best_pad;
        best_span->next = tail;
    }
    best_slab->alloc_count++;
    *out_slab = best_slab;
    *out_off = best_off;
    *out_host_mem = (uint8_t *)best_slab->base_host + best_off;
    return 1;
}

/* Must be called with d->pool_lock held. */
static int64_t compute_next_slab_cap_locked(DfmGpuDevice *d, int64_t ab, int64_t mem_limit) {
    int64_t geom;
    if (d->slab_count == 0) {
        geom = (int64_t)16 * 1024 * 1024;
    } else if (d->slab_count == 1) {
        geom = (int64_t)64 * 1024 * 1024;
    } else if (d->slab_count == 2) {
        geom = (int64_t)256 * 1024 * 1024;
    } else if (d->slab_count == 3) {
        geom = (int64_t)512 * 1024 * 1024;
    } else {
        geom = d->slab_max_bytes;
    }
    if (geom > d->slab_max_bytes) geom = d->slab_max_bytes;
    int64_t cap;
    if (mem_limit > 0) {
        int64_t remaining = (mem_limit > d->slab_total_bytes) ? (mem_limit - d->slab_total_bytes) : 0;
        if (geom > remaining) geom = remaining;
        if (geom < ab) geom = ab;
        if (geom > ab && remaining >= ab) {
            cap = (geom / d->page_size) * d->page_size;
            if (cap < ab) cap = align_up_i64(ab, d->page_size);
        } else {
            cap = align_up_i64(geom, d->page_size);
        }
    } else {
        if (geom < ab) geom = ab;
        cap = align_up_i64(geom, d->page_size);
    }
    if (cap <= 0 || cap == INT64_MAX) return 0;
    return cap;
}

static uint64_t slab_alloc_for_stream(
    DfmGpuStream *s,
    int64_t ab,
    int64_t mem_limit,
    void **out_host_mem,
    DfmMetalSlab **out_slab
) {
    DfmGpuDevice *d = s->dev;
    *out_host_mem = NULL;
    *out_slab = NULL;
    if (!d->use_metal_slabs || ab <= 0 || ab > d->slab_max_bytes) {
        return 0;
    }

    DfmMetalSlab *best_slab = NULL;
    int64_t off = 0;
    void *hmem = NULL;
    uint64_t slab_buf_addr = 0;
    int64_t cap = 0;

    pthread_mutex_lock(&d->pool_lock);
    int hit = slab_reserve_span_locked(d, ab, &best_slab, &off, &hmem);
    if (hit) {
        slab_buf_addr = best_slab->slab_buf_addr;
    } else {
        cap = compute_next_slab_cap_locked(d, ab, mem_limit);
    }
    pthread_mutex_unlock(&d->pool_lock);

    if (hit) {
        uint64_t view = d->buf_subview(s->ctx_addr, slab_buf_addr, off, ab);
        if (view == 0) {
            slab_release_slice_unlocked(d, best_slab, hmem, ab);
            return 0;
        }
        *out_host_mem = hmem;
        *out_slab = best_slab;
        return view;
    }

    if (cap <= 0) return 0;
    void *base = NULL;
    if (posix_memalign(&base, (size_t)d->page_size, (size_t)cap) != 0 || base == NULL) {
        return 0;
    }
    uint64_t slab_buf = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)base, cap);
    if (slab_buf == 0) {
        free(base);
        return 0;
    }
    DfmMetalSlab *slab = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
    DfmSlabSpan *rem = (cap > ab) ? (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan)) : NULL;
    if (!slab || (cap > ab && !rem)) {
        free(rem);
        free(slab);
        d->buf_destroy(slab_buf);
        free(base);
        return 0;
    }
    uint64_t view = d->buf_subview(s->ctx_addr, slab_buf, 0, ab);
    if (view == 0) {
        free(rem);
        free(slab);
        d->buf_destroy(slab_buf);
        free(base);
        return 0;
    }
    slab->base_host = base;
    slab->slab_buf_addr = slab_buf;
    slab->capacity = cap;
    slab->alloc_count = 1;
    if (rem != NULL) {
        rem->offset = ab;
        rem->len = cap - ab;
        rem->next = NULL;
        slab->free_list = rem;
    }

    pthread_mutex_lock(&d->pool_lock);
    slab->next = d->slabs;
    d->slabs = slab;
    d->slab_count++;
    d->slab_total_bytes += cap;
    pthread_mutex_unlock(&d->pool_lock);

    *out_host_mem = base;
    *out_slab = slab;
    return view;
}

static void pool_push_idle_m4(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    void *m4_buf
) {
    if (slab != NULL && m4_buf != NULL) {
        dfm_m4_call_unwrap_buf(m4_buf);
        m4_buf = NULL;
    }
    if (buf_addr == 0) {
        if (m4_buf != NULL) {
            dfm_m4_call_unwrap_buf(m4_buf);
        }
        if (slab != NULL) {
            slab_release_slice_unlocked(d, slab, host_mem, alloc_bytes);
        } else {
            free(host_mem);
        }
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, alloc_bytes, memory_order_release);
        return;
    }
    int64_t cap = atomic_load_explicit(&d->cache_limit, memory_order_acquire);
    if (cap <= 0 || alloc_bytes > cap) {
        destroy_raw_buf_unlocked_m4(d, buf_addr, host_mem, slab, alloc_bytes, m4_buf);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, alloc_bytes, memory_order_release);
        return;
    }

    PooledGpuBuf evict_stack[32];
    PooledGpuBuf *evicted = evict_stack;
    int evict_count = 0;
    int evict_cap = 32;
    int push_failed = 0;

    pthread_mutex_lock(&d->pool_lock);
    cap = atomic_load_explicit(&d->cache_limit, memory_order_acquire);
    if (cap <= 0 || alloc_bytes > cap) {
        push_failed = 1;
    }
    while (!push_failed && d->pool_count > 0 && add_sat_i64(d->pool_bytes, alloc_bytes) > cap) {
        if (evict_count == evict_cap) {
            int ncap = evict_cap * 2;
            PooledGpuBuf *grown = (evicted == evict_stack)
                ? (PooledGpuBuf *)malloc((size_t)ncap * sizeof(PooledGpuBuf))
                : (PooledGpuBuf *)realloc(evicted, (size_t)ncap * sizeof(PooledGpuBuf));
            if (grown) {
                if (evicted == evict_stack) {
                    memcpy(grown, evict_stack, (size_t)evict_count * sizeof(PooledGpuBuf));
                }
                evicted = grown;
                evict_cap = ncap;
            } else {
                /* Cannot batch more under lock: unlock, destroy current batch, retry. */
                pthread_mutex_unlock(&d->pool_lock);
                for (int e = 0; e < evict_count; e++) {
                    int64_t ev_ab = evicted[e].alloc_bytes;
                    destroy_raw_buf_unlocked_m4(d, evicted[e].buf_addr, evicted[e].host_mem,
                                                evicted[e].slab, ev_ab, evicted[e].m4_buf);
                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
                }
                evict_count = 0;
                pthread_mutex_lock(&d->pool_lock);
                cap = atomic_load_explicit(&d->cache_limit, memory_order_acquire);
                if (cap <= 0 || alloc_bytes > cap) {
                    push_failed = 1;
                    break;
                }
                continue;
            }
        }
        int64_t ev_ab = d->pool[0].alloc_bytes;
        evicted[evict_count++] = d->pool[0];
        d->pool_bytes -= ev_ab;
        d->pool_count--;
        if (d->pool_count > 0) {
            memmove(&d->pool[0], &d->pool[1], (size_t)d->pool_count * sizeof(PooledGpuBuf));
        }
    }
    if (!push_failed && d->pool_count == d->pool_cap) {
        int new_cap = (d->pool_cap > 0) ? (d->pool_cap * 2) : 16;
        PooledGpuBuf *grown = (PooledGpuBuf *)realloc(d->pool, (size_t)new_cap * sizeof(PooledGpuBuf));
        if (!grown) {
            push_failed = 1;
        } else {
            d->pool = grown;
            d->pool_cap = new_cap;
        }
    }
    if (!push_failed) {
        d->pool[d->pool_count].buf_addr = buf_addr;
        d->pool[d->pool_count].host_mem = host_mem;
        d->pool[d->pool_count].slab = slab;
        d->pool[d->pool_count].alloc_bytes = alloc_bytes;
        d->pool[d->pool_count].m4_buf = m4_buf;
        d->pool_count++;
        d->pool_bytes += alloc_bytes;
    }
    pthread_mutex_unlock(&d->pool_lock);

    for (int e = 0; e < evict_count; e++) {
        int64_t ev_ab = evicted[e].alloc_bytes;
        destroy_raw_buf_unlocked_m4(d, evicted[e].buf_addr, evicted[e].host_mem,
                                    evicted[e].slab, ev_ab, evicted[e].m4_buf);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
    }
    if (evicted != evict_stack) free(evicted);
    if (push_failed) {
        destroy_raw_buf_unlocked_m4(d, buf_addr, host_mem, slab, alloc_bytes, m4_buf);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, alloc_bytes, memory_order_release);
    }
}

static void pool_push_idle(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes
) {
    pool_push_idle_m4(d, buf_addr, host_mem, slab, alloc_bytes, NULL);
}

static void trim_pool_to_limit(DfmGpuDevice *d) {
    for (;;) {
        PooledGpuBuf evict_stack[32];
        int evict_count = 0;
        int more = 0;

        pthread_mutex_lock(&d->pool_lock);
        int64_t cap = atomic_load_explicit(&d->cache_limit, memory_order_acquire);
        if (cap <= 0) {
            while (d->pool_count > 0 && evict_count < 32) {
                int64_t ev_ab = d->pool[d->pool_count - 1].alloc_bytes;
                evict_stack[evict_count++] = d->pool[d->pool_count - 1];
                d->pool_bytes -= ev_ab;
                d->pool_count--;
            }
            if (d->pool_count == 0) d->pool_bytes = 0;
            more = (d->pool_count > 0);
        } else {
            while (d->pool_count > 0 && d->pool_bytes > cap && evict_count < 32) {
                int64_t ev_ab = d->pool[0].alloc_bytes;
                evict_stack[evict_count++] = d->pool[0];
                d->pool_bytes -= ev_ab;
                d->pool_count--;
                if (d->pool_count > 0) {
                    memmove(&d->pool[0], &d->pool[1], (size_t)d->pool_count * sizeof(PooledGpuBuf));
                }
            }
            more = (d->pool_count > 0 && d->pool_bytes > cap);
        }
        pthread_mutex_unlock(&d->pool_lock);

        for (int e = 0; e < evict_count; e++) {
            int64_t ev_ab = evict_stack[e].alloc_bytes;
            destroy_raw_buf_unlocked_m4(d, evict_stack[e].buf_addr, evict_stack[e].host_mem,
                                        evict_stack[e].slab, ev_ab, evict_stack[e].m4_buf);
            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
        }
        if (!more) break;
    }
}

static void flush_pool(DfmGpuDevice *d) {
    for (;;) {
        PooledGpuBuf evict_stack[32];
        int evict_count = 0;
        int more = 0;

        pthread_mutex_lock(&d->pool_lock);
        while (d->pool_count > 0 && evict_count < 32) {
            int64_t ev_ab = d->pool[d->pool_count - 1].alloc_bytes;
            evict_stack[evict_count++] = d->pool[d->pool_count - 1];
            d->pool_bytes -= ev_ab;
            d->pool_count--;
        }
        if (d->pool_count == 0) d->pool_bytes = 0;
        more = (d->pool_count > 0);
        pthread_mutex_unlock(&d->pool_lock);

        for (int e = 0; e < evict_count; e++) {
            int64_t ev_ab = evict_stack[e].alloc_bytes;
            destroy_raw_buf_unlocked_m4(d, evict_stack[e].buf_addr, evict_stack[e].host_mem,
                                        evict_stack[e].slab, ev_ab, evict_stack[e].m4_buf);
            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
        }
        if (!more) break;
    }
}

static int32_t free_mojo_scratch_stream(DfmGpuStream *s) {
    if (s->scratch_addr != 0) {
        if (s->inflight_q == DFM_Q_MOJO ||
            (s->inflight_q != DFM_Q_M4 &&
             atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
             atomic_load_explicit(&s->completed_seq, memory_order_relaxed))) {
            int32_t sync_rc = gpu_sync_stream(s);
            if (sync_rc != 0) {
                return sync_rc;
            }
        }
        s->dev->buf_destroy(s->scratch_addr);
        s->scratch_addr = 0;
        if (s->scratch_bytes > 0) {
            int64_t sb = s->scratch_bytes;
            atomic_fetch_sub_explicit(&s->dev->scratch_bytes, sb, memory_order_relaxed);
            atomic_fetch_sub_explicit(&s->dev->total_tracked_bytes, sb, memory_order_release);
            s->scratch_bytes = 0;
        }
        atomic_store_explicit(
            &s->scratch_bytes_atomic,
            add_sat_i64(s->scratch_bytes, s->m4_scratch_bytes),
            memory_order_relaxed
        );
    }
    return 0;
}

static int32_t free_m4_scratch_stream(DfmGpuStream *s) {
    if (s->m4_scratch != NULL) {
        if (s->inflight_q == DFM_Q_M4 || s->m4_failed_seq != 0) {
            int32_t sync_rc = gpu_sync_stream(s);
            if (sync_rc != 0) {
                return sync_rc;
            }
        }
        dfm_m4_call_unwrap_buf(s->m4_scratch);
        s->m4_scratch = NULL;
        if (s->m4_scratch_bytes > 0) {
            int64_t mb = s->m4_scratch_bytes;
            atomic_fetch_sub_explicit(&s->dev->m4_scratch_bytes, mb, memory_order_relaxed);
            atomic_fetch_sub_explicit(&s->dev->scratch_bytes, mb, memory_order_relaxed);
            atomic_fetch_sub_explicit(&s->dev->total_tracked_bytes, mb, memory_order_release);
            s->m4_scratch_bytes = 0;
        }
        atomic_store_explicit(
            &s->scratch_bytes_atomic,
            add_sat_i64(s->scratch_bytes, s->m4_scratch_bytes),
            memory_order_relaxed
        );
    }
    return 0;
}

/*
 * Worker-only: releases an oversized transient Metal 4 scratch buffer back to
 * the OS once the stream is quiescent and scratch_cap_bytes > 0 is configured.
 * Zero overhead (single atomic load) when scratch_cap_bytes == 0 (unlimited).
 */
static void maybe_trim_m4_scratch_stream(DfmGpuStream *s) {
    if (!s || s->m4_scratch == NULL) return;
    int64_t cap = atomic_load_explicit(&s->dev->scratch_cap_bytes, memory_order_acquire);
    if (cap <= 0 || s->m4_scratch_bytes <= cap) return;
    if (s->inflight_q != DFM_Q_IDLE || s->m4_failed_seq != 0) return;
    (void)free_m4_scratch_stream(s);
}

static int32_t free_scratch_stream(DfmGpuStream *s) {
    int32_t rc1 = free_mojo_scratch_stream(s);
    int32_t rc2 = free_m4_scratch_stream(s);
    return (rc1 != 0) ? rc1 : rc2;
}

/*
 * Retains a host-side DMA source/destination owner (ErlNifEnv*, DfmDlpackCapsule*, or
 * malloc'd bounce buffer) on stream s until a future gpu_sync_stream(s) confirms completion.
 * On double fault (sync failure + host OOM), intentionally leaks the host owner rather than
 * freeing memory under active DMA, and increments d->quarantined_buf_count.
 */
static void stream_attach_host_owner(
    DfmGpuStream *s,
    DfmPendingHostOwner *node,
    DfmHostOwnerKind kind,
    void *ptr,
    uint64_t seq
) {
    uint64_t ret = atomic_load_explicit(&s->retired_seq, memory_order_relaxed);
    if (seq <= ret) {
        seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
    }
    node->kind = kind;
    node->ptr = ptr;
    node->seq = seq;
    node->next = s->pending_host_owners;
    s->pending_host_owners = node;
}

static void stream_defer_or_quarantine_host_owner(
    DfmGpuStream *s,
    DfmHostOwnerKind kind,
    void *ptr,
    uint64_t seq
) {
    if (!ptr) return;
    DfmGpuDevice *d = s->dev;
    DfmPendingHostOwner *node = (DfmPendingHostOwner *)malloc(sizeof(DfmPendingHostOwner));
    if (node != NULL) {
        stream_attach_host_owner(s, node, kind, ptr, seq);
    } else {
        atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
    }
}

/* Worker-only (or post-join teardown): frees per-stream discrete pinned staging buffers. */
static int32_t free_pinned_staging_stream(DfmGpuStream *s) {
    if (!s) return 0;
    if (s->stage_bufs[0] == 0 && s->stage_bufs[1] == 0) {
        s->stage_cap = 0;
        return 0;
    }
    if (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
        atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
        int32_t sync_rc = gpu_sync_stream(s);
        if (sync_rc != 0) {
            /* Stream sync failed: retain potentially in-flight pinned staging buffers. */
            return sync_rc;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (s->stage_bufs[i] != 0) {
            if (s->dev->host_buf_destroy != NULL) {
                s->dev->host_buf_destroy(s->stage_bufs[i]);
            }
            s->stage_bufs[i] = 0;
            s->stage_ptrs[i] = NULL;
        }
    }
    s->stage_cap = 0;
    return 0;
}

/*
 * Worker-only: lazily allocates 2 x chunk_bytes pinned host staging slots on discrete GPUs.
 * Returns:
 *   1  : staging slots ready and stream quiescent (safe to memcpy into stage_ptrs)
 *   0  : staging disabled/unsupported or host_buf_alloc OOM (safe to fall back to direct transfer)
 *  -1  : stream sync failed while prior work may still be using stage_ptrs (do NOT reuse/enqueue)
 */
static int ensure_pinned_staging_stream(DfmGpuStream *s, int64_t chunk_bytes) {
    DfmGpuDevice *d = s->dev;
    if (d->supports_host_wrap ||
        !d->host_buf_alloc || !d->host_buf_destroy ||
        !d->buf_upload_offset || !d->buf_to_host_offset ||
        chunk_bytes < DFM_PINNED_STAGING_MIN_CHUNK ||
        chunk_bytes > DFM_PINNED_STAGING_MAX_CHUNK) {
        return 0;
    }
    if (s->stage_cap == chunk_bytes && s->stage_bufs[0] != 0 && s->stage_bufs[1] != 0) {
        if (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
            atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
            if (gpu_sync_stream(s) != 0) {
                return -1;
            }
        }
        return 1;
    }
    if (s->stage_cap != 0) {
        if (free_pinned_staging_stream(s) != 0) {
            return -1;
        }
    }
    uint64_t p0 = 0, p1 = 0;
    uint64_t h0 = d->host_buf_alloc(s->ctx_addr, chunk_bytes, &p0);
    if (h0 == 0 || p0 == 0) {
        if (h0 != 0) d->host_buf_destroy(h0);
        return 0;
    }
    uint64_t h1 = d->host_buf_alloc(s->ctx_addr, chunk_bytes, &p1);
    if (h1 == 0 || p1 == 0) {
        if (h1 != 0) d->host_buf_destroy(h1);
        d->host_buf_destroy(h0);
        return 0;
    }
    /* host_buf_alloc synchronizes the stream internally. */
    uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
    dfm_stream_set_completed_and_retired(s, sub);

    s->stage_bufs[0] = h0;
    s->stage_bufs[1] = h1;
    s->stage_ptrs[0] = (void *)(uintptr_t)p0;
    s->stage_ptrs[1] = (void *)(uintptr_t)p1;
    s->stage_cap = chunk_bytes;
    return 1;
}

/*
 * Worker-only discrete H2D transfer: uses double-buffered 2 x C pinned host staging when
 * nbytes >= pinned_staging_threshold on discrete GPUs (overlapping chunk k memcpy with
 * chunk k-1 PCIe DMA), falling back cleanly to direct buf_upload for small buffers or OOM.
 * Advances s->submitted_seq before every DMA call so sync failure never loses sequence tracking.
 * When must_bounce_direct != 0, direct fallback copies into a stream-owned bounce buffer so
 * caller memory is never read by unconfirmed DMA.
 */
static int32_t gpu_upload_staged(
    DfmGpuStream *s,
    uint64_t buf_addr,
    const void *src,
    int64_t nbytes,
    int do_sync,
    int must_bounce_direct,
    int *did_async_unstaged,
    int *did_direct_src_dma,
    int *out_host_oom
) {
    if (did_async_unstaged) *did_async_unstaged = 0;
    if (did_direct_src_dma) *did_direct_src_dma = 0;
    if (out_host_oom) *out_host_oom = 0;
    if (nbytes <= 0) return 0;
    DfmGpuDevice *d = s->dev;
    int64_t thresh = atomic_load_explicit(&d->pinned_staging_threshold, memory_order_relaxed);
    int64_t chunk = atomic_load_explicit(&d->pinned_staging_chunk_bytes, memory_order_relaxed);

    int stage_rc = 0;
    if (!d->supports_host_wrap && thresh > 0 && nbytes >= thresh) {
        stage_rc = ensure_pinned_staging_stream(s, chunk);
        if (stage_rc < 0) {
            return -1;
        }
    }

    if (stage_rc == 0) {
        if (must_bounce_direct) {
            void *bounce = malloc((size_t)nbytes);
            if (!bounce) {
                if (out_host_oom) *out_host_oom = 1;
                return -1;
            }
            /*
             * Pre-allocate the pending host-owner node BEFORE launching DMA so post-DMA OOM
             * cannot force permanent quarantine of bounce. If node allocation fails, fall back
             * to a synchronous upload so bounce can be freed immediately on success.
             */
            DfmPendingHostOwner *owner_node = (DfmPendingHostOwner *)malloc(sizeof(DfmPendingHostOwner));
            int eff_sync = (do_sync || owner_node == NULL) ? 1 : 0;
            memcpy(bounce, src, (size_t)nbytes);
            uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
            int32_t rc = d->buf_upload(s->ctx_addr, buf_addr, (uint64_t)(uintptr_t)bounce, nbytes, eff_sync);
            if (rc == 0) {
                if (eff_sync) {
                    dfm_stream_set_completed_and_retired(s, seq);
                    free(owner_node);
                    free(bounce);
                } else {
                    stream_attach_host_owner(s, owner_node, DFM_HOST_OWNER_MALLOC, bounce, seq);
                    if (did_async_unstaged) *did_async_unstaged = 1;
                }
            } else {
                if (gpu_sync_stream(s) == 0) {
                    free(owner_node);
                    free(bounce);
                } else if (owner_node != NULL) {
                    stream_attach_host_owner(s, owner_node, DFM_HOST_OWNER_MALLOC, bounce, seq);
                } else {
                    stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_MALLOC, bounce, seq);
                }
            }
            return rc;
        }
        if (did_direct_src_dma) *did_direct_src_dma = 1;
        uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        int32_t rc = d->buf_upload(s->ctx_addr, buf_addr, (uint64_t)(uintptr_t)src, nbytes, do_sync);
        if (rc == 0) {
            if (do_sync) {
                dfm_stream_set_completed_and_retired(s, seq);
            } else if (did_async_unstaged) {
                *did_async_unstaged = 1;
            }
        }
        return rc;
    }

    const uint8_t *src_b = (const uint8_t *)src;
    int64_t offset = 0;
    int slot = 0;
    int inflight = 0;
    while (offset < nbytes) {
        int64_t len = nbytes - offset;
        if (len > chunk) len = chunk;
        /* Overlaps host DRAM copy of current slot with in-flight PCIe DMA of previous slot. */
        memcpy(s->stage_ptrs[slot], src_b + offset, (size_t)len);
        if (inflight) {
            int32_t sync_rc = gpu_sync_stream(s);
            if (sync_rc != 0) return sync_rc;
            inflight = 0;
        }
        int is_last = (offset + len >= nbytes);
        int chunk_sync = is_last ? 1 : 0;
        uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        int32_t rc = d->buf_upload_offset(
            s->ctx_addr,
            buf_addr,
            offset,
            (uint64_t)(uintptr_t)s->stage_ptrs[slot],
            len,
            chunk_sync
        );
        if (rc != 0) {
            (void)gpu_sync_stream(s);
            return rc;
        }
        if (chunk_sync) {
            dfm_stream_set_completed_and_retired(s, seq);
            inflight = 0;
        } else {
            inflight = 1;
        }
        offset += len;
        slot ^= 1;
    }
    return 0;
}

/*
 * Worker-only discrete D2H transfer: uses double-buffered 2 x C pinned host staging when
 * nbytes >= pinned_staging_threshold on discrete GPUs (overlapping chunk k host memcpy with
 * chunk k+1 PCIe DMA), falling back cleanly to a stream-owned bounce buffer for small buffers
 * or OOM so reply_env/caller_env memory is never targeted by unconfirmed D2H DMA.
 */
static int32_t gpu_download_staged(
    DfmGpuStream *s,
    uint64_t buf_addr,
    void *dst,
    int64_t nbytes,
    int *out_host_oom
) {
    if (out_host_oom) *out_host_oom = 0;
    if (nbytes <= 0) return 0;
    DfmGpuDevice *d = s->dev;
    int64_t thresh = atomic_load_explicit(&d->pinned_staging_threshold, memory_order_relaxed);
    int64_t chunk = atomic_load_explicit(&d->pinned_staging_chunk_bytes, memory_order_relaxed);

    int stage_rc = 0;
    if (!d->supports_host_wrap && thresh > 0 && nbytes >= thresh) {
        stage_rc = ensure_pinned_staging_stream(s, chunk);
        if (stage_rc < 0) {
            return -1;
        }
    }

    if (stage_rc == 0) {
        void *bounce = malloc((size_t)nbytes);
        if (!bounce) {
            if (out_host_oom) *out_host_oom = 1;
            return -1;
        }
        uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        int32_t rc = d->buf_to_host(s->ctx_addr, buf_addr, (uint64_t)(uintptr_t)bounce, nbytes);
        if (rc == 0) {
            dfm_stream_set_completed_and_retired(s, seq);
            memcpy(dst, bounce, (size_t)nbytes);
            free(bounce);
        } else {
            if (gpu_sync_stream(s) == 0) {
                free(bounce);
            } else {
                stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_MALLOC, bounce, seq);
            }
        }
        return rc;
    }

    uint8_t *dst_b = (uint8_t *)dst;
    int64_t first_len = (nbytes > chunk) ? chunk : nbytes;
    uint64_t seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
    int32_t rc = d->buf_to_host_offset(
        s->ctx_addr,
        buf_addr,
        0,
        (uint64_t)(uintptr_t)s->stage_ptrs[0],
        first_len,
        1
    );
    if (rc != 0) {
        (void)gpu_sync_stream(s);
        return rc;
    }
    dfm_stream_set_completed_and_retired(s, seq);

    int64_t cur_off = 0;
    int64_t cur_len = first_len;
    int cur_slot = 0;
    while (cur_off + cur_len < nbytes) {
        int64_t next_off = cur_off + cur_len;
        int64_t next_len = nbytes - next_off;
        if (next_len > chunk) next_len = chunk;
        int next_slot = cur_slot ^ 1;
        seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        rc = d->buf_to_host_offset(
            s->ctx_addr,
            buf_addr,
            next_off,
            (uint64_t)(uintptr_t)s->stage_ptrs[next_slot],
            next_len,
            0
        );
        if (rc != 0) {
            (void)gpu_sync_stream(s);
            return rc;
        }
        /* Overlaps host DRAM copy of cur_slot with PCIe DMA of next_slot. */
        memcpy(dst_b + cur_off, s->stage_ptrs[cur_slot], (size_t)cur_len);
        rc = gpu_sync_stream(s);
        if (rc != 0) return rc;
        cur_off = next_off;
        cur_len = next_len;
        cur_slot = next_slot;
    }
    memcpy(dst_b + cur_off, s->stage_ptrs[cur_slot], (size_t)cur_len);
    return 0;
}
