#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

static inline int64_t backing_tracked_bytes(const DfmGpuBacking *bk) {
    return (bk != NULL && bk->origin == DFM_BACKING_OWNED) ? bk->alloc_bytes : 0;
}

static inline int backing_can_donate(
    const DfmGpuBacking *bk,
    int64_t buf_nbytes,
    int64_t out_size,
    int64_t out_alloc
) {
    if (!bk || buf_nbytes != out_size) return 0;
    if (bk->origin == DFM_BACKING_OWNED) {
        if ((bk->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u || !bk->writable) {
            return 0;
        }
        return bk->alloc_bytes >= out_alloc;
    }
    if (bk->origin == DFM_BACKING_BORROWED) {
        return bk->writable != 0 && bk->alloc_bytes >= out_size;
    }
    /* DFM_BACKING_DLPACK is never donatable into DFM ownership/pool. */
    return 0;
}

static inline void dfm_dlpack_call_deleter(void *managed, int versioned) {
    if (!managed) return;
    if (versioned) {
        DLManagedTensorVersioned *v = (DLManagedTensorVersioned *)managed;
        if (v->deleter != NULL) {
            v->deleter(v);
        }
    } else {
        DLManagedTensor *m = (DLManagedTensor *)managed;
        if (m->deleter != NULL) {
            m->deleter(m);
        }
    }
}

typedef struct {
    DfmGpuBacking *head;
    DfmGpuBacking *tail;
    DfmPendingHostOwner *host_head;
    DfmPendingHostOwner *host_tail;
} DfmDlpackDeferList;

static inline void dfm_dlpack_defer_push(DfmDlpackDeferList *list, DfmGpuBacking *b) {
    b->next = NULL;
    if (list->tail != NULL) {
        list->tail->next = b;
        list->tail = b;
    } else {
        list->head = b;
        list->tail = b;
    }
}

static inline void dfm_host_owner_defer_push(DfmDlpackDeferList *list, DfmPendingHostOwner *o) {
    o->next = NULL;
    if (list->host_tail != NULL) {
        list->host_tail->next = o;
        list->host_tail = o;
    } else {
        list->host_head = o;
        list->host_tail = o;
    }
}

/*
 * Releases one completed host DMA owner strictly outside all DFM mutexes.
 * Returns 1 if an ENV or DLPACK_CAP release ran (may have retired GPU backings via dtors/deleters).
 */
static int dfm_host_owner_release_one(DfmPendingHostOwner *node) {
    DfmHostOwnerKind kind = node->kind;
    void *ptr = node->ptr;
    free(node);
    if (!ptr) return 0;
    if (kind == DFM_HOST_OWNER_ENV) {
        enif_free_env((ErlNifEnv *)ptr);
        return 1;
    } else if (kind == DFM_HOST_OWNER_DLPACK_CAP) {
        DfmDlpackCapsule *cap = (DfmDlpackCapsule *)ptr;
        atomic_store_explicit(&cap->state, 0u, memory_order_release);
        enif_release_resource(cap);
        return 1;
    } else {
        free(ptr);
        return 0;
    }
}

/*
 * Drains stream-local physically retired host DMA owners (o->seq <= s->retired_seq).
 * Frees DFM_HOST_OWNER_MALLOC immediately; when defer_dlpack != NULL (unpinned inline mode
 * holding s->inline_lock), defers ENV/DLPACK_CAP releases so enif_free_env and
 * enif_release_resource NEVER execute while any mutex is held.
 * Returns 1 if any ENV or DLPACK_CAP owner was released directly (defer_dlpack == NULL).
 */
static int drain_completed_host_owners_stream(DfmGpuStream *s, DfmDlpackDeferList *defer_dlpack) {
    if (s->pending_host_owners == NULL) return 0;
    uint64_t comp_seq = atomic_load_explicit(&s->retired_seq, memory_order_acquire);
    DfmPendingHostOwner *hwork = s->pending_host_owners;
    s->pending_host_owners = NULL;
    DfmPendingHostOwner *hkeep = NULL;
    int released_external = 0;
    while (hwork != NULL) {
        DfmPendingHostOwner *o = hwork;
        hwork = o->next;
        o->next = NULL;
        if (o->seq <= comp_seq) {
            if (o->kind == DFM_HOST_OWNER_MALLOC) {
                free(o->ptr);
                free(o);
            } else if (defer_dlpack != NULL) {
                dfm_host_owner_defer_push(defer_dlpack, o);
            } else if (dfm_host_owner_release_one(o)) {
                released_external = 1;
            }
        } else {
            o->next = hkeep;
            hkeep = o;
        }
    }
    s->pending_host_owners = hkeep;
    return released_external;
}

static void dfm_dlpack_defer_run(DfmDlpackDeferList *list) {
    DfmGpuBacking *cur = list->head;
    list->head = NULL;
    list->tail = NULL;
    while (cur != NULL) {
        DfmGpuBacking *b = cur;
        cur = b->next;
        void *dlm = b->dlpack_managed;
        int ver = b->dlpack_versioned;
        free(b);
        dfm_dlpack_call_deleter(dlm, ver);
    }
    DfmPendingHostOwner *hcur = list->host_head;
    list->host_head = NULL;
    list->host_tail = NULL;
    while (hcur != NULL) {
        DfmPendingHostOwner *o = hcur;
        hcur = o->next;
        (void)dfm_host_owner_release_one(o);
    }
}

/*
 * Worker-only (or post-join teardown): destroys dead slabs and returns/destroys buffers
 * deferred by non-worker threads so d->buf_destroy() never executes off-worker.
 */
static void drain_deferred_destroys(DfmGpuDevice *d) {
    DfmMetalSlab *dead_slabs = NULL;
    DfmDeferredBuf *def_bufs = NULL;
    PooledGpuBuf inline_bufs[DFM_DEFERRED_INLINE_CAP];
    int inline_count = 0;

    int need_trim = atomic_exchange_explicit(&d->pool_needs_trim, 0, memory_order_acq_rel);

    pthread_mutex_lock(&d->retire_lock);
    dead_slabs = d->deferred_dead_slabs;
    d->deferred_dead_slabs = NULL;
    def_bufs = d->deferred_bufs;
    d->deferred_bufs = NULL;
    inline_count = d->deferred_inline_count;
    if (inline_count > 0) {
        memcpy(inline_bufs, d->deferred_inline, (size_t)inline_count * sizeof(PooledGpuBuf));
        d->deferred_inline_count = 0;
    }
    pthread_mutex_unlock(&d->retire_lock);

    while (dead_slabs != NULL) {
        DfmMetalSlab *sl = dead_slabs;
        dead_slabs = sl->next;
        free_slab_spans(sl->free_list);
        if (sl->m4_buf != NULL) {
            dfm_m4_call_unwrap_buf(sl->m4_buf);
            sl->m4_buf = NULL;
        }
        if (sl->slab_buf_addr != 0) {
            d->buf_destroy(sl->slab_buf_addr);
        }
        free(sl->base_host);
        free(sl);
    }

    while (def_bufs != NULL) {
        DfmDeferredBuf *nb = def_bufs;
        def_bufs = nb->next;
        pool_push_idle(d, nb->buf_addr, nb->host_mem, nb->slab, nb->alloc_bytes);
        free(nb);
    }

    for (int i = 0; i < inline_count; i++) {
        pool_push_idle_m4(d, inline_bufs[i].buf_addr, inline_bufs[i].host_mem,
                          inline_bufs[i].slab, inline_bufs[i].alloc_bytes, inline_bufs[i].m4_buf);
    }

    if (need_trim != 0) {
        trim_pool_to_limit(d);
    }
}

/*
 * Exclusively called by stream s's worker thread (or under s->inline_lock when unpinned,
 * or post-join teardown). Drains deferred non-worker frees and device-wide retired lists,
 * recycling any backing or kernel whose vector clock has completed across all streams.
 * Entries still in-flight on another stream T != s are pushed back onto the shared
 * device-wide retired lists so stream T can immediately reclaim them upon completion.
 * When defer_dlpack != NULL (unpinned inline fallback holding s->inline_lock), foreign
 * DLPack deleters are appended to defer_dlpack so they NEVER run while any mutex is held.
 * Byte accounting is kept monotonic (add-before-sub) so tracked_total_bytes never
 * exhibits a phantom headroom window across sync or recycling.
 */
static int32_t drain_retired_stream_ex(DfmGpuStream *s, int force_sync, DfmDlpackDeferList *defer_dlpack) {
    DfmGpuDevice *d = s->dev;
    drain_deferred_destroys(d);
    int32_t sync_rc = 0;

    for (int pass = 0; pass < 8; pass++) {
        pthread_mutex_lock(&d->retire_lock);
        DfmGpuBacking *incoming = d->retired;
        d->retired = NULL;
        DfmRetiredKernel *incoming_k = d->retired_kernels;
        d->retired_kernels = NULL;
        pthread_mutex_unlock(&d->retire_lock);

        DfmGpuBacking *work = s->pending_retire;
        s->pending_retire = NULL;
        s->pending_retire_bytes = 0;

        if (incoming != NULL) {
            int64_t popped_bytes = 0;
            uint64_t popped_count = 1;
            DfmGpuBacking *tail = incoming;
            popped_bytes += backing_tracked_bytes(tail);
            while (tail->next != NULL) {
                tail = tail->next;
                popped_bytes += backing_tracked_bytes(tail);
                popped_count++;
            }
            /* Transfer popped_bytes from retired_bytes to pending_retire_bytes without undercounting. */
            if (popped_bytes > 0) {
                atomic_fetch_add_explicit(&d->pending_retire_bytes, popped_bytes, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->retired_bytes, popped_bytes, memory_order_relaxed);
            }
            atomic_fetch_sub_explicit(&d->retired_count, popped_count, memory_order_acq_rel);
            tail->next = work;
            work = incoming;
        }

        DfmRetiredKernel *work_k = s->pending_retire_kernels;
        s->pending_retire_kernels = NULL;
        s->pending_retire_kernels_count = 0;

        if (incoming_k != NULL) {
            uint64_t popped_k = 1;
            DfmRetiredKernel *ktail = incoming_k;
            while (ktail->next != NULL) {
                ktail = ktail->next;
                popped_k++;
            }
            atomic_fetch_add_explicit(&d->pending_retire_kernels_count, popped_k, memory_order_relaxed);
            atomic_fetch_sub_explicit(&d->retired_kernels_count, popped_k, memory_order_relaxed);
            ktail->next = work_k;
            work_k = incoming_k;
        }

        if (force_sync && pass == 0 &&
            (work != NULL || work_k != NULL || s->pending_host_owners != NULL) &&
            atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
            atomic_load_explicit(&s->retired_seq, memory_order_relaxed)) {
            int32_t rc = gpu_sync_stream(s);
            if (rc != 0 && sync_rc == 0) {
                sync_rc = rc;
            }
        }

        DfmGpuBacking *still_local = NULL;
        int64_t still_local_bytes = 0;
        DfmGpuBacking *requeue_head = NULL;
        DfmGpuBacking *requeue_tail = NULL;
        int64_t requeue_bytes = 0;
        uint64_t requeue_count = 0;
        int ran_dlpack_deleter = 0;

        while (work != NULL) {
            DfmGpuBacking *b = work;
            work = work->next;
            b->next = NULL;

            if (all_streams_completed_backing(d, b)) {
                if (b->origin == DFM_BACKING_OWNED) {
                    int64_t ab = b->alloc_bytes;
                    void *m4b = b->m4_buf;
                    b->m4_buf = NULL;
                    if ((b->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u) {
                        if (b->m4_resident != 0 && m4b != NULL && m4b != DFM_M4_NOWRAP && d->m4_ctx != NULL) {
                            dfm_m4_call_residency_remove(d->m4_ctx, m4b);
                            b->m4_resident = 0;
                        }
                        destroy_raw_buf_unlocked_m4(d, b->buf_addr, b->host_mem, b->slab, ab, m4b);
                        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                    } else {
                        pool_push_idle_m4(d, b->buf_addr, b->host_mem, b->slab, ab, m4b);
                    }
                    atomic_fetch_sub_explicit(&d->pending_retire_bytes, ab, memory_order_relaxed);
                    free(b);
                } else if (b->origin == DFM_BACKING_BORROWED) {
                    if (b->m4_buf != NULL) {
                        dfm_m4_call_unwrap_buf(b->m4_buf);
                        b->m4_buf = NULL;
                    }
                    /* Destroy non-owning DeviceBuffer wrapper ONLY; never pool or free caller memory. */
                    if (b->buf_addr != 0) {
                        d->buf_destroy(b->buf_addr);
                    }
                    free(b);
                } else { /* DFM_BACKING_DLPACK */
                    if (b->m4_buf != NULL) {
                        dfm_m4_call_unwrap_buf(b->m4_buf);
                        b->m4_buf = NULL;
                    }
                    /* Destroy non-owning DeviceBuffer wrapper first, then call deleter OUTSIDE all mutexes. */
                    if (b->buf_addr != 0) {
                        d->buf_destroy(b->buf_addr);
                        b->buf_addr = 0;
                    }
                    if (defer_dlpack != NULL) {
                        dfm_dlpack_defer_push(defer_dlpack, b);
                    } else {
                        void *dlm = b->dlpack_managed;
                        int ver = b->dlpack_versioned;
                        free(b);
                        dfm_dlpack_call_deleter(dlm, ver);
                        ran_dlpack_deleter = 1;
                    }
                }
            } else if (all_other_streams_completed(d, s->stream_id, b)) {
                /* Only stream s still references this backing; keep on s->pending_retire. */
                b->next = still_local;
                still_local = b;
                still_local_bytes += backing_tracked_bytes(b);
            } else {
                /* Still in-flight on at least one other stream: push back to shared d->retired. */
                if (requeue_tail != NULL) {
                    requeue_tail->next = b;
                    requeue_tail = b;
                } else {
                    requeue_head = b;
                    requeue_tail = b;
                }
                requeue_bytes += backing_tracked_bytes(b);
                requeue_count++;
            }
        }
        s->pending_retire = still_local;
        s->pending_retire_bytes = still_local_bytes;

        DfmRetiredKernel *still_local_k = NULL;
        uint64_t still_local_k_count = 0;
        DfmRetiredKernel *requeue_k_head = NULL;
        DfmRetiredKernel *requeue_k_tail = NULL;
        uint64_t requeue_k_count = 0;

        while (work_k != NULL) {
            DfmRetiredKernel *rk = work_k;
            work_k = work_k->next;
            rk->next = NULL;

            if (all_streams_completed_seq_arr(d, rk->used_seq)) {
                if (rk->state_addr != 0 && rk->destroy_fn != NULL) {
                    rk->destroy_fn(rk->state_addr);
                    atomic_fetch_add_explicit(&d->destroyed_kernels_count, 1, memory_order_relaxed);
                }
                atomic_fetch_sub_explicit(&d->pending_retire_kernels_count, 1, memory_order_relaxed);
                free(rk);
            } else if (all_other_streams_completed_seq_arr(d, s->stream_id, rk->used_seq)) {
                rk->next = still_local_k;
                still_local_k = rk;
                still_local_k_count++;
            } else {
                if (requeue_k_tail != NULL) {
                    requeue_k_tail->next = rk;
                    requeue_k_tail = rk;
                } else {
                    requeue_k_head = rk;
                    requeue_k_tail = rk;
                }
                requeue_k_count++;
            }
        }
        s->pending_retire_kernels = still_local_k;
        s->pending_retire_kernels_count = still_local_k_count;

        if (drain_completed_host_owners_stream(s, defer_dlpack)) {
            ran_dlpack_deleter = 1;
        }

        int has_cascaded = 0;
        if (requeue_head != NULL || requeue_k_head != NULL || ran_dlpack_deleter) {
            pthread_mutex_lock(&d->retire_lock);
            if (ran_dlpack_deleter && d->retired != NULL) {
                has_cascaded = 1;
            }
            if (requeue_head != NULL) {
                requeue_tail->next = d->retired;
                d->retired = requeue_head;
                atomic_fetch_add_explicit(&d->retired_count, requeue_count, memory_order_release);
                if (requeue_bytes > 0) {
                    atomic_fetch_add_explicit(&d->retired_bytes, requeue_bytes, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&d->pending_retire_bytes, requeue_bytes, memory_order_relaxed);
                }
            }
            if (requeue_k_head != NULL) {
                requeue_k_tail->next = d->retired_kernels;
                d->retired_kernels = requeue_k_head;
                atomic_fetch_add_explicit(&d->retired_kernels_count, requeue_k_count, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->pending_retire_kernels_count, requeue_k_count, memory_order_relaxed);
            }
            pthread_mutex_unlock(&d->retire_lock);
        }

        if (!has_cascaded) {
            break;
        }
    }
    return sync_rc;
}

/*
 * Called strictly AFTER releasing s->inline_lock on the unpinned inline fallback path.
 * Invokes every deferred foreign DLPack deleter and deferred host DMA owner release
 * outside all mutexes and performs a bounded cascade drain if a foreign deleter retired
 * additional DFM GPU backings.
 */
static void dfm_gpu_inline_finish_dlpack_deleters(
    DfmGpuStream *s,
    DfmDlpackDeferList *defer_dlpack,
    void *extra_dlm,
    int extra_ver
) {
    int ran_any = 0;
    if (defer_dlpack->head != NULL || defer_dlpack->host_head != NULL) {
        dfm_dlpack_defer_run(defer_dlpack);
        ran_any = 1;
    }
    if (extra_dlm != NULL) {
        dfm_dlpack_call_deleter(extra_dlm, extra_ver);
        ran_any = 1;
    }
    for (int pass = 0; ran_any && pass < 8; pass++) {
        int has_retired = 0;
        pthread_mutex_lock(&s->dev->retire_lock);
        has_retired = (s->dev->retired != NULL);
        pthread_mutex_unlock(&s->dev->retire_lock);
        if (!has_retired) break;

        pthread_mutex_lock(&s->inline_lock);
        (void)drain_retired_stream_ex(s, 0, defer_dlpack);
        pthread_mutex_unlock(&s->inline_lock);

        if (defer_dlpack->head != NULL || defer_dlpack->host_head != NULL) {
            dfm_dlpack_defer_run(defer_dlpack);
        } else {
            break;
        }
    }
}

/* Must be called with d->retire_lock held! Non-blocking (< 50 ns). */
static void backing_unref_locked(DfmGpuDevice *d, DfmGpuBacking *backing) {
    if (!backing) return;
    int32_t prev = atomic_fetch_sub_explicit(&backing->refcount, 1, memory_order_acq_rel);
    if (prev == 1) {
        backing->next = d->retired;
        d->retired = backing;
        atomic_fetch_add_explicit(&d->retired_count, 1, memory_order_release);
        if (backing->origin == DFM_BACKING_OWNED) {
            /* Add retired_bytes BEFORE subtracting live_bytes (monotonic accounting). */
            atomic_fetch_add_explicit(&d->retired_bytes, backing->alloc_bytes, memory_order_relaxed);
            atomic_fetch_sub_explicit(&d->live_bytes, backing->alloc_bytes, memory_order_relaxed);
        }
    }
}

/*
 * Single atomic total VRAM tracker (live + inflight + retired + pending_retire + pooled +
 * scratch + quarantined). Category-to-category transfers leave total_tracked_bytes untouched,
 * eliminating multi-counter tearing and transient undercounting for concurrent budget readers.
 */
static inline int64_t tracked_total_bytes(DfmGpuDevice *d) {
    int64_t v = atomic_load_explicit(&d->total_tracked_bytes, memory_order_acquire);
    return (v > 0) ? v : 0;
}

static int32_t reclaim_stream(DfmGpuStream *s, int allow_free_scratch, DfmDlpackDeferList *defer_dlpack) {
    int32_t rc = drain_retired_stream_ex(s, 1, defer_dlpack);
    flush_pool(s->dev);
    if (allow_free_scratch) {
        int32_t scratch_rc = free_scratch_stream(s);
        if (scratch_rc != 0 && rc == 0) rc = scratch_rc;
        int32_t stage_rc = free_pinned_staging_stream(s);
        if (stage_rc != 0 && rc == 0) rc = stage_rc;
    }
    return rc;
}

/*
 * Pop an exact size-class buffer from the shared pool, or allocate fresh VRAM with soft-limit
 * enforcement and one local-reclaim retry. Never holds pool_lock across GPU driver calls.
 *
 * Monotonic multi-stream accounting postcondition:
 *   - Returns non-zero addr iff +ab has been reserved in d->inflight_upload_bytes under
 *     pool_lock (add-before-sub on pool hits, atomic reservation prior to fresh allocation).
 *   - Returns 0 with +0 net change to d->inflight_upload_bytes.
 *   - Callers MUST release +ab from d->inflight_upload_bytes strictly after transferring it
 *     into d->live_bytes, d->pool, or d->pending_retire_bytes.
 */
static uint64_t pool_acquire_buf_m4(
    DfmGpuStream *s,
    int64_t ab,
    int64_t reserved_extra,
    int allow_free_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    void **out_m4_buf,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    DfmGpuDevice *d = s->dev;
    *out_host_mem = NULL;
    if (out_slab) *out_slab = NULL;
    if (out_m4_buf) *out_m4_buf = NULL;
    if (out_oom_hard) *out_oom_hard = 0;

    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
        if (out_oom_hard) *out_oom_hard = 1;
        return 0;
    }

    int reserved_fresh = 0;

    /* Fast exact size-class match (or atomic fresh reservation) under pool_lock. */
    pthread_mutex_lock(&d->pool_lock);
    if (mem_limit == 0 || add_sat_i64(tracked_total_bytes(d), reserved_extra) <= mem_limit) {
        for (int i = d->pool_count - 1; i >= 0; i--) {
            if (d->pool[i].alloc_bytes == ab) {
                uint64_t addr = d->pool[i].buf_addr;
                void *hmem = d->pool[i].host_mem;
                DfmMetalSlab *sl = d->pool[i].slab;
                void *m4b = d->pool[i].m4_buf;
                /* Add to inflight_upload_bytes BEFORE decrementing pool_bytes (no headroom window). */
                atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                d->pool_bytes -= ab;
                d->pool[i] = d->pool[d->pool_count - 1];
                d->pool_count--;
                pthread_mutex_unlock(&d->pool_lock);
                *out_host_mem = hmem;
                if (out_slab) *out_slab = sl;
                if (out_m4_buf) {
                    *out_m4_buf = m4b;
                } else if (m4b != NULL) {
                    dfm_m4_call_unwrap_buf(m4b);
                }
                return addr;
            }
        }
    }
    int over_limit = (mem_limit > 0 &&
                      add_sat_i64(tracked_total_bytes(d), add_sat_i64(reserved_extra, ab)) > mem_limit);
    if (!over_limit) {
        if (!try_reserve_tracked_bytes(d, ab)) {
            pthread_mutex_unlock(&d->pool_lock);
            if (out_oom_hard) *out_oom_hard = 1;
            return 0;
        }
        atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
        reserved_fresh = 1;
    }
    pthread_mutex_unlock(&d->pool_lock);

    /* Soft memory limit pressure: drain retired buffers, evict excess pool entries, try pool reuse, then scratch. */
    if (over_limit) {
        drain_retired_stream_ex(s, 1, defer_dlpack);

        PooledGpuBuf evict_stack[32];
        int evict_count = 0;
        int64_t pending_evict_bytes = 0;
        uint64_t reused_addr = 0;
        void *reused_hmem = NULL;
        DfmMetalSlab *reused_slab = NULL;
        void *reused_m4 = NULL;
        int had_match = 0;

        pthread_mutex_lock(&d->pool_lock);
        int match_idx = -1;
        for (int i = d->pool_count - 1; i >= 0; i--) {
            if (d->pool[i].alloc_bytes == ab) {
                match_idx = i;
                break;
            }
        }
        if (match_idx >= 0) {
            had_match = 1;
            int scan = 0;
            while (d->pool_count > 1 &&
                   add_sat_i64(tracked_total_bytes(d) - pending_evict_bytes, reserved_extra) > mem_limit &&
                   scan < d->pool_count) {
                if (scan == match_idx) {
                    scan++;
                    continue;
                }
                if (evict_count == 32) {
                    pthread_mutex_unlock(&d->pool_lock);
                    for (int e = 0; e < evict_count; e++) {
                        int64_t ev_ab = evict_stack[e].alloc_bytes;
                        destroy_raw_buf_unlocked_m4(d, evict_stack[e].buf_addr, evict_stack[e].host_mem,
                                                    evict_stack[e].slab, ev_ab, evict_stack[e].m4_buf);
                        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
                    }
                    evict_count = 0;
                    pending_evict_bytes = 0;
                    pthread_mutex_lock(&d->pool_lock);
                    match_idx = -1;
                    for (int i = d->pool_count - 1; i >= 0; i--) {
                        if (d->pool[i].alloc_bytes == ab) { match_idx = i; break; }
                    }
                    if (match_idx < 0) { had_match = 0; break; }
                    scan = 0;
                    continue;
                }
                int64_t ev_ab = d->pool[scan].alloc_bytes;
                evict_stack[evict_count++] = d->pool[scan];
                d->pool_bytes -= ev_ab;
                pending_evict_bytes = add_sat_i64(pending_evict_bytes, ev_ab);
                d->pool_count--;
                if (scan < d->pool_count) {
                    memmove(&d->pool[scan], &d->pool[scan + 1], (size_t)(d->pool_count - scan) * sizeof(PooledGpuBuf));
                }
                if (match_idx > scan) match_idx--;
            }
            if (had_match && add_sat_i64(tracked_total_bytes(d) - pending_evict_bytes, reserved_extra) <= mem_limit) {
                reused_addr = d->pool[match_idx].buf_addr;
                reused_hmem = d->pool[match_idx].host_mem;
                reused_slab = d->pool[match_idx].slab;
                reused_m4 = d->pool[match_idx].m4_buf;
                atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                d->pool_bytes -= ab;
                d->pool[match_idx] = d->pool[d->pool_count - 1];
                d->pool_count--;
            }
        }
        if (!had_match) {
            while (d->pool_count > 0 &&
                   add_sat_i64(tracked_total_bytes(d) - pending_evict_bytes, add_sat_i64(reserved_extra, ab)) > mem_limit) {
                if (evict_count == 32) {
                    pthread_mutex_unlock(&d->pool_lock);
                    for (int e = 0; e < evict_count; e++) {
                        int64_t ev_ab = evict_stack[e].alloc_bytes;
                        destroy_raw_buf_unlocked_m4(d, evict_stack[e].buf_addr, evict_stack[e].host_mem,
                                                    evict_stack[e].slab, ev_ab, evict_stack[e].m4_buf);
                        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
                    }
                    evict_count = 0;
                    pending_evict_bytes = 0;
                    pthread_mutex_lock(&d->pool_lock);
                    continue;
                }
                int64_t ev_ab = d->pool[0].alloc_bytes;
                evict_stack[evict_count++] = d->pool[0];
                d->pool_bytes -= ev_ab;
                pending_evict_bytes = add_sat_i64(pending_evict_bytes, ev_ab);
                d->pool_count--;
                if (d->pool_count > 0) {
                    memmove(&d->pool[0], &d->pool[1], (size_t)d->pool_count * sizeof(PooledGpuBuf));
                }
            }
            if (add_sat_i64(tracked_total_bytes(d) - pending_evict_bytes, add_sat_i64(reserved_extra, ab)) <= mem_limit) {
                if (try_reserve_tracked_bytes(d, ab)) {
                    atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    reserved_fresh = 1;
                }
            }
        }
        pthread_mutex_unlock(&d->pool_lock);

        for (int e = 0; e < evict_count; e++) {
            int64_t ev_ab = evict_stack[e].alloc_bytes;
            destroy_raw_buf_unlocked_m4(d, evict_stack[e].buf_addr, evict_stack[e].host_mem,
                                        evict_stack[e].slab, ev_ab, evict_stack[e].m4_buf);
            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ev_ab, memory_order_release);
        }

        if (reused_addr != 0) {
            *out_host_mem = reused_hmem;
            if (out_slab) *out_slab = reused_slab;
            if (out_m4_buf) {
                *out_m4_buf = reused_m4;
            } else if (reused_m4 != NULL) {
                dfm_m4_call_unwrap_buf(reused_m4);
            }
            return reused_addr;
        }

        if (!reserved_fresh) {
            if (allow_free_scratch &&
                add_sat_i64(tracked_total_bytes(d), had_match ? reserved_extra : add_sat_i64(reserved_extra, ab)) > mem_limit) {
                (void)free_scratch_stream(s);
            }
            pthread_mutex_lock(&d->pool_lock);
            if (add_sat_i64(tracked_total_bytes(d), reserved_extra) <= mem_limit) {
                for (int i = d->pool_count - 1; i >= 0; i--) {
                    if (d->pool[i].alloc_bytes == ab) {
                        uint64_t addr = d->pool[i].buf_addr;
                        void *hmem = d->pool[i].host_mem;
                        DfmMetalSlab *sl = d->pool[i].slab;
                        void *m4b = d->pool[i].m4_buf;
                        atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        d->pool_bytes -= ab;
                        d->pool[i] = d->pool[d->pool_count - 1];
                        d->pool_count--;
                        pthread_mutex_unlock(&d->pool_lock);
                        *out_host_mem = hmem;
                        if (out_slab) *out_slab = sl;
                        if (out_m4_buf) {
                            *out_m4_buf = m4b;
                        } else if (m4b != NULL) {
                            dfm_m4_call_unwrap_buf(m4b);
                        }
                        return addr;
                    }
                }
            }
            if (add_sat_i64(tracked_total_bytes(d), add_sat_i64(reserved_extra, ab)) <= mem_limit) {
                if (try_reserve_tracked_bytes(d, ab)) {
                    atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    reserved_fresh = 1;
                } else if (out_oom_hard) {
                    *out_oom_hard = 1;
                }
            }
            pthread_mutex_unlock(&d->pool_lock);
            if (!reserved_fresh) {
                return 0;
            }
        }
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        if (d->supports_host_wrap) {
            if (d->use_metal_slabs && ab <= d->slab_max_bytes) {
                DfmMetalSlab *sl = NULL;
                uint64_t view = slab_alloc_for_stream(s, ab, mem_limit, out_host_mem, &sl);
                if (view != 0) {
                    if (out_slab) *out_slab = sl;
                    return view;
                }
            }
            int64_t wrap_sz = align_up_i64(ab, d->page_size);
            void *mem = NULL;
            if (wrap_sz > 0 && wrap_sz != INT64_MAX &&
                posix_memalign(&mem, (size_t)d->page_size, (size_t)wrap_sz) == 0 && mem != NULL) {
                uint64_t addr = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)mem, wrap_sz);
                if (addr != 0) {
                    *out_host_mem = mem;
                    if (out_slab) *out_slab = NULL;
                    return addr;
                }
                free(mem);
            }
        } else {
            uint64_t addr = d->buf_alloc(s->ctx_addr, ab);
            if (addr != 0) {
                return addr;
            }
        }
        if (attempt == 0) {
            (void)reclaim_stream(s, allow_free_scratch, defer_dlpack);
        }
    }

    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
    return 0;
}

static uint64_t pool_acquire_buf(
    DfmGpuStream *s,
    int64_t ab,
    int64_t reserved_extra,
    int allow_free_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    return pool_acquire_buf_m4(
        s, ab, reserved_extra, allow_free_scratch, out_host_mem, out_slab, NULL, out_oom_hard, defer_dlpack
    );
}

/*
 * Allocates a standalone exact page-aligned buffer for immutable persistent weights.
 * Never pops from d->pool and never allocates from Metal reuse slabs, preserving
 * the exact same monotonic total_tracked_bytes / inflight_upload_bytes postcondition
 * as pool_acquire_buf_m4().
 */
static uint64_t acquire_persistent_buf(
    DfmGpuStream *s,
    int64_t ab,
    void **out_host_mem,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    DfmGpuDevice *d = s->dev;
    *out_host_mem = NULL;
    if (out_oom_hard) *out_oom_hard = 0;

    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
        if (out_oom_hard) *out_oom_hard = 1;
        return 0;
    }

    int reserved = 0;
    for (int pass = 0; pass < 2; pass++) {
        pthread_mutex_lock(&d->pool_lock);
        int over_limit = (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), ab) > mem_limit);
        if (!over_limit) {
            if (try_reserve_tracked_bytes(d, ab)) {
                atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                reserved = 1;
            } else if (out_oom_hard) {
                *out_oom_hard = 1;
            }
        }
        pthread_mutex_unlock(&d->pool_lock);
        if (reserved || (out_oom_hard && *out_oom_hard) || pass == 1) {
            break;
        }
        (void)reclaim_stream(s, 1, defer_dlpack);
    }
    if (!reserved) {
        return 0;
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        if (d->supports_host_wrap) {
            int64_t wrap_sz = align_up_i64(ab, d->page_size);
            void *mem = NULL;
            if (wrap_sz > 0 && wrap_sz != INT64_MAX &&
                posix_memalign(&mem, (size_t)d->page_size, (size_t)wrap_sz) == 0 && mem != NULL) {
                uint64_t addr = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)mem, wrap_sz);
                if (addr != 0) {
                    *out_host_mem = mem;
                    return addr;
                }
                free(mem);
            }
        } else {
            uint64_t addr = d->buf_alloc(s->ctx_addr, ab);
            if (addr != 0) {
                return addr;
            }
        }
        if (attempt == 0) {
            (void)reclaim_stream(s, 1, defer_dlpack);
        }
    }

    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
    return 0;
}

static int ensure_scratch_stream_ex(
    DfmGpuStream *s,
    int64_t needed_bytes,
    int64_t reserved_extra,
    int force_shrink,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    DfmGpuDevice *d = s->dev;
    if (out_oom_hard) *out_oom_hard = 0;
    if (needed_bytes <= 0) return 0;

    int64_t cur = s->scratch_bytes;
    if (!force_shrink && s->scratch_addr != 0 && cur >= needed_bytes) {
        return 0;
    }

    int64_t min_ab = quantize_alloc_bytes(d, needed_bytes);
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (min_ab <= 0 || min_ab == INT64_MAX || (mem_limit > 0 && min_ab > mem_limit)) {
        if (out_oom_hard) *out_oom_hard = 1;
        return -1;
    }

    int64_t target_ab = min_ab;
    pthread_mutex_lock(&d->pool_lock);
    int64_t proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
    if (mem_limit > 0 && proj > mem_limit) {
        pthread_mutex_unlock(&d->pool_lock);
        drain_retired_stream_ex(s, 1, defer_dlpack);
        flush_pool(d);
        pthread_mutex_lock(&d->pool_lock);
        proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
        if (proj > mem_limit && s->m4_scratch != NULL) {
            pthread_mutex_unlock(&d->pool_lock);
            (void)free_m4_scratch_stream(s);
            pthread_mutex_lock(&d->pool_lock);
            proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
        }
        if (proj > mem_limit) {
            pthread_mutex_unlock(&d->pool_lock);
            return -1;
        }
    }
    if (!force_shrink && cur > 0) {
        int64_t doubled = quantize_alloc_bytes(d, add_sat_i64(cur, cur));
        if (doubled > target_ab && doubled < INT64_MAX) {
            int64_t cur_tracked = tracked_total_bytes(d);
            int64_t proj_doubled = add_sat_i64(cur_tracked - cur,
                                               add_sat_i64(reserved_extra, doubled));
            if (doubled <= INT64_MAX - cur_tracked &&
                (mem_limit == 0 || proj_doubled <= mem_limit)) {
                target_ab = doubled;
            }
        }
    }
    /* Reserve new scratch bytes BEFORE releasing old scratch (monotonic add-before-sub). */
    if (!try_reserve_tracked_bytes(d, target_ab)) {
        if (target_ab > min_ab && try_reserve_tracked_bytes(d, min_ab)) {
            target_ab = min_ab;
        } else {
            pthread_mutex_unlock(&d->pool_lock);
            if (out_oom_hard) *out_oom_hard = 1;
            return -1;
        }
    }
    atomic_fetch_add_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
    pthread_mutex_unlock(&d->pool_lock);

    if (free_mojo_scratch_stream(s) != 0) {
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, target_ab, memory_order_release);
        return -1;
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        uint64_t addr = d->buf_alloc(s->ctx_addr, target_ab);
        if (addr != 0) {
            s->scratch_addr = addr;
            s->scratch_bytes = target_ab;
            atomic_store_explicit(&s->scratch_bytes_atomic, add_sat_i64(s->scratch_bytes, s->m4_scratch_bytes), memory_order_relaxed);
            atomic_fetch_add_explicit(&d->scratch_bytes, target_ab, memory_order_relaxed);
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
            return 0;
        }
        if (attempt == 0) {
            (void)reclaim_stream(s, 0, defer_dlpack);
            if (target_ab > min_ab) {
                int64_t delta = target_ab - min_ab;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, delta, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, delta, memory_order_release);
                target_ab = min_ab;
            }
        }
    }

    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
    atomic_fetch_sub_explicit(&d->total_tracked_bytes, target_ab, memory_order_release);
    return -1;
}

static int ensure_m4_scratch_stream(
    DfmGpuStream *s,
    int64_t needed_bytes,
    int64_t reserved_extra,
    int *out_oom_hard,
    int32_t *out_sync_err,
    DfmDlpackDeferList *defer_dlpack
) {
    DfmGpuDevice *d = s->dev;
    if (out_oom_hard) *out_oom_hard = 0;
    if (out_sync_err) *out_sync_err = 0;
    if (needed_bytes <= 0) return 0;
    if (d->m4_ctx == NULL) return -1;

    int64_t cur = s->m4_scratch_bytes;
    if (s->m4_scratch != NULL && cur >= needed_bytes) {
        return 0;
    }

    int64_t min_ab = quantize_alloc_bytes(d, needed_bytes);
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (min_ab <= 0 || min_ab == INT64_MAX || (mem_limit > 0 && min_ab > mem_limit)) {
        if (out_oom_hard) *out_oom_hard = 1;
        return -1;
    }

    int64_t target_ab = min_ab;
    pthread_mutex_lock(&d->pool_lock);
    int64_t proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
    if (mem_limit > 0 && proj > mem_limit) {
        pthread_mutex_unlock(&d->pool_lock);
        drain_retired_stream_ex(s, 1, defer_dlpack);
        flush_pool(d);
        pthread_mutex_lock(&d->pool_lock);
        proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
        if (proj > mem_limit && s->scratch_addr != 0) {
            pthread_mutex_unlock(&d->pool_lock);
            int32_t m_sync = free_mojo_scratch_stream(s);
            if (m_sync != 0) {
                if (out_sync_err) *out_sync_err = m_sync;
                return -1;
            }
            pthread_mutex_lock(&d->pool_lock);
            proj = add_sat_i64(tracked_total_bytes(d) - cur, add_sat_i64(reserved_extra, min_ab));
        }
        if (proj > mem_limit) {
            pthread_mutex_unlock(&d->pool_lock);
            return -1;
        }
    }
    int64_t scratch_cap = atomic_load_explicit(&d->scratch_cap_bytes, memory_order_relaxed);
    if (cur > 0 && (scratch_cap <= 0 || min_ab <= scratch_cap)) {
        int64_t doubled = quantize_alloc_bytes(d, add_sat_i64(cur, cur));
        if (doubled > target_ab && doubled < INT64_MAX &&
            (scratch_cap <= 0 || doubled <= scratch_cap)) {
            int64_t cur_tracked = tracked_total_bytes(d);
            int64_t proj_doubled = add_sat_i64(cur_tracked - cur,
                                               add_sat_i64(reserved_extra, doubled));
            if (doubled <= INT64_MAX - cur_tracked &&
                (mem_limit == 0 || proj_doubled <= mem_limit)) {
                target_ab = doubled;
            }
        }
    }
    if (!try_reserve_tracked_bytes(d, target_ab)) {
        if (target_ab > min_ab && try_reserve_tracked_bytes(d, min_ab)) {
            target_ab = min_ab;
        } else {
            pthread_mutex_unlock(&d->pool_lock);
            if (out_oom_hard) *out_oom_hard = 1;
            return -1;
        }
    }
    atomic_fetch_add_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
    pthread_mutex_unlock(&d->pool_lock);

    int32_t scr_sync_rc = free_m4_scratch_stream(s);
    if (scr_sync_rc != 0) {
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, target_ab, memory_order_release);
        if (out_sync_err) *out_sync_err = scr_sync_rc;
        return -1;
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        void *mbuf = dfm_m4_call_alloc_buf(d->m4_ctx, (size_t)target_ab);
        if (mbuf != NULL) {
            s->m4_scratch = mbuf;
            s->m4_scratch_bytes = target_ab;
            atomic_store_explicit(&s->scratch_bytes_atomic, add_sat_i64(s->scratch_bytes, s->m4_scratch_bytes), memory_order_relaxed);
            atomic_fetch_add_explicit(&d->m4_scratch_bytes, target_ab, memory_order_relaxed);
            atomic_fetch_add_explicit(&d->scratch_bytes, target_ab, memory_order_relaxed);
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
            return 0;
        }
        if (attempt == 0) {
            (void)reclaim_stream(s, 0, defer_dlpack);
            if (target_ab > min_ab) {
                int64_t delta = target_ab - min_ab;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, delta, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, delta, memory_order_release);
                target_ab = min_ab;
            }
        }
    }

    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, target_ab, memory_order_relaxed);
    atomic_fetch_sub_explicit(&d->total_tracked_bytes, target_ab, memory_order_release);
    return -1;
}

static int ensure_scratch_stream(
    DfmGpuStream *s,
    int64_t needed_bytes,
    int64_t reserved_extra,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    return ensure_scratch_stream_ex(s, needed_bytes, reserved_extra, 0, out_oom_hard, defer_dlpack);
}

static uint64_t acquire_buf_or_shrink_scratch(
    DfmGpuStream *s,
    int64_t alloc_bytes,
    int64_t reserved_extra,
    int allow_free_scr,
    int64_t raw_scratch_bytes,
    int64_t q_scratch,
    int keep_exact_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    int *out_oom_hard,
    DfmDlpackDeferList *defer_dlpack
) {
    uint64_t addr = pool_acquire_buf(
        s, alloc_bytes, reserved_extra, allow_free_scr, out_host_mem, out_slab, out_oom_hard, defer_dlpack
    );
    if (addr != 0) return addr;
    if ((out_oom_hard && *out_oom_hard) || raw_scratch_bytes <= 0) return 0;

    if (s->scratch_bytes <= q_scratch) return 0;

    if (keep_exact_scratch) {
        int scr_hard = 0;
        if (ensure_scratch_stream_ex(
                s, raw_scratch_bytes, add_sat_i64(reserved_extra, alloc_bytes), 1, &scr_hard, defer_dlpack) != 0) {
            if (out_oom_hard && scr_hard) *out_oom_hard = 1;
            return 0;
        }
    } else {
        if (free_scratch_stream(s) != 0) {
            return 0;
        }
    }
    return pool_acquire_buf(
        s, alloc_bytes, reserved_extra, allow_free_scr, out_host_mem, out_slab, out_oom_hard, defer_dlpack
    );
}

static void init_backing_ex(
    DfmGpuBacking *bk,
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    DfmBackingOrigin origin,
    int writable,
    void *dlpack_managed,
    int dlpack_versioned,
    int32_t writer_stream,
    uint64_t seq
) {
    bk->dev = d;
    bk->buf_addr = buf_addr;
    bk->host_mem = host_mem;
    bk->slab = slab;
    bk->alloc_bytes = alloc_bytes;
    bk->origin = origin;
    bk->writable = writable;
    bk->dlpack_managed = dlpack_managed;
    bk->dlpack_versioned = dlpack_versioned;
    atomic_init(&bk->refcount, 1);
    atomic_init(&bk->writer_stream, writer_stream);
    bk->alloc_flags = DFM_ALLOC_DEFAULT;
    atomic_init(&bk->writer_seq, seq);
    for (int i = 0; i < DFM_MAX_STREAMS; i++) {
        atomic_init(&bk->used_seq[i], (i == writer_stream) ? seq : 0);
    }
    bk->next = NULL;
    bk->m4_buf = NULL;
    bk->host_cap = (origin == DFM_BACKING_OWNED && slab == NULL && host_mem != NULL && d != NULL)
        ? align_up_i64(alloc_bytes, d->page_size)
        : 0;
    bk->m4_resident = 0;
}

static DfmGpuBacking *make_backing_ex(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    DfmBackingOrigin origin,
    int writable,
    void *dlpack_managed,
    int dlpack_versioned,
    int32_t writer_stream,
    uint64_t seq
) {
    DfmGpuBacking *bk = (DfmGpuBacking *)malloc(sizeof(DfmGpuBacking));
    if (!bk) return NULL;
    init_backing_ex(
        bk, d, buf_addr, host_mem, slab, alloc_bytes,
        origin, writable, dlpack_managed, dlpack_versioned, writer_stream, seq
    );
    return bk;
}

static DfmGpuBacking *make_backing(
    DfmGpuDevice *d,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    int32_t writer_stream,
    uint64_t seq
) {
    return make_backing_ex(
        d, buf_addr, host_mem, slab, alloc_bytes,
        DFM_BACKING_OWNED, 1, NULL, 0, writer_stream, seq
    );
}

/*
 * Handles an owned buffer whose stream failed to synchronize (or is async in-flight):
 * pushes it onto s->pending_retire with a sequence strictly above completed_seq so it
 * can only be recycled after a future gpu_sync_stream(s) succeeds. If even make_backing
 * fails (sync error + host OOM), quarantines the buffer without pooling or destroying.
 * Caller holds +ab in d->inflight_upload_bytes (transferred monotonically here).
 */
static void retire_or_quarantine_inflight_buf(
    DfmGpuStream *s,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t ab,
    uint64_t seq
) {
    DfmGpuDevice *d = s->dev;
    uint64_t ret = atomic_load_explicit(&s->retired_seq, memory_order_relaxed);
    if (seq <= ret) {
        seq = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
    }
    DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
    if (bk != NULL) {
        bk->next = s->pending_retire;
        s->pending_retire = bk;
        s->pending_retire_bytes += ab;
        atomic_fetch_add_explicit(&d->pending_retire_bytes, ab, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&d->quarantined_bytes, ab, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
    }
}

static void commit_backing_telemetry(DfmGpuDevice *d, int64_t alloc_bytes) {
    int64_t now_live = atomic_fetch_add_explicit(&d->live_bytes, alloc_bytes, memory_order_relaxed) + alloc_bytes;
    update_peak_bytes(d, now_live);
    atomic_fetch_add_explicit(&d->alloc_seq, 1, memory_order_relaxed);
}

/*
 * Eagerly wraps a persistent weight backing in Metal 4 and registers it in the
 * device MTLResidencySet (must run on the GPU stream worker outside all locks).
 */
static void dfm_persistent_backing_attach_m4(DfmGpuDevice *d, DfmGpuBacking *bk) {
    if (!d || !bk || d->m4_ctx == NULL) return;
    if (bk->origin != DFM_BACKING_OWNED || bk->slab != NULL || bk->host_mem == NULL) return;
    if ((bk->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) == 0u) return;
    if (bk->m4_buf != NULL) return;
    int64_t cap_i = (bk->host_cap > 0) ? bk->host_cap : align_up_i64(bk->alloc_bytes, d->page_size);
    if (cap_i <= 0 || cap_i == INT64_MAX) return;
    void *wrapped = dfm_m4_call_wrap_host(d->m4_ctx, bk->host_mem, (size_t)cap_i);
    if (wrapped != NULL) {
        bk->m4_buf = wrapped;
        bk->m4_resident = dfm_m4_call_residency_add(d->m4_ctx, wrapped);
    } else {
        bk->m4_buf = DFM_M4_NOWRAP;
        bk->m4_resident = 0;
    }
}
