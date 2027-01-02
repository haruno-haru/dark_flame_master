/*
 * Native macOS 26+ Metal 4 command queue execution path for dfm_metal4_bridge.m.
 *
 * Uses MTL4CommandQueue + MTL4CommandAllocator + MTL4CommandBuffer +
 * MTL4ComputeCommandEncoder + MTL4ArgumentTable + explicit stage barriers +
 * MTLResidencySet + MTLSharedEvent completion tracking (default on macOS 27+,
 * opt-in via DFM_M4_API=4 on macOS 26, opt-out via DFM_M4_API=3).
 *
 * Included strictly from c_src/dfm_metal4_bridge.m so all helpers remain
 * translation-unit private under -fvisibility=hidden.
 */
#ifndef DFM_M4_BRIDGE_TU
#error "Include only from c_src/dfm_metal4_bridge.m"
#endif

#define DFM_M4_API_METAL3             3u
#define DFM_M4_API_METAL4             4u
#define DFM_M4_ARG_TABLE_SLOTS        16u
#define DFM_M4_PARAMS_INIT_CAP        65536u
#define DFM_M4_SEEN_INIT_CAP          128u
#define DFM_M4_ALLOC_INIT_CAP         64u
#define DFM_M4_WAIT_TIMEOUT_MS        60000ULL
#define DFM_M4_FB_SPIN_NS             200000ULL   /* 200 us fast spin */
#define DFM_M4_FB_MAX_WAIT_NS         50000000ULL /* 50 ms bounded drain */
#define DFM_M4_GPU_ADDR_STACK_CAP     512u

/*
 * Heap-allocated refcounted completion feedback box shared strictly between
 * the stream worker and Metal's commit feedback handler. Neither side retains
 * a pointer to DfmM4Stream or DfmM4Ctx inside the handler, eliminating UAF
 * across stream reset/destroy or GPU timeout.
 */
typedef struct {
    _Atomic uint32_t refcount; /* 2 initially: 1 worker + 1 feedback handler */
    _Atomic int had_error;
    _Atomic uint64_t gpu_ns;
} DfmM4CommitFeedbackState;

typedef struct {
    void *allocator;          /* CFBridgingRetain(id<MTL4CommandAllocator>) */
    void *cb;                 /* CFBridgingRetain(id<MTL4CommandBuffer>) */
    void *params_buf;         /* CFBridgingRetain(id<MTLBuffer>) */
    uint8_t *params_ptr;      /* Mapped CPU pointer for params_buf */
    uint64_t params_gpu_addr; /* Cached params_buf.gpuAddress */
    size_t params_cap;
    size_t params_used;
    void *transient_rset;     /* CFBridgingRetain(id<MTLResidencySet>) */
    void **seen_bufs;         /* Open-addressed hash table of unique transient MTLBuffers */
    uint32_t seen_cap;        /* Power-of-two capacity of seen_bufs */
    void **allocs;            /* Contiguous array passed to addAllocations:count: */
    uint32_t alloc_count;
    uint32_t alloc_cap;
    DfmM4CommitFeedbackState *pending_fb; /* Pre-allocated before point of no return */
    int in_use;
    int tainted;              /* 1 if GPU wait timed out; recreated on stream reset */
} DfmM4Slot;

struct DfmM4QueueState {
    void *queue;              /* CFBridgingRetain(id<MTL4CommandQueue>) */
    void *arg_table;          /* CFBridgingRetain(id<MTL4ArgumentTable>) */
    void *event;              /* CFBridgingRetain(id<MTLSharedEvent>) */
    void *static_rset;        /* CFBridgingRetain(id<MTLResidencySet>) for null_buf + params_bufs */
    int attached_static_rset;
    int attached_ctx_rset;
    uint64_t signal_seq;
    int open_slot_idx;        /* -1 when no command buffer is open */
    int pending_wait_event;   /* 1 when waitForEvent has no subsequent CB signal yet */
    uint64_t bound_addr[DFM_M4_ARG_TABLE_SLOTS];
    void *last_pso;
    DfmM4Slot slots[DFM_M4_RING_CAP];
    uint64_t inflight_signal[DFM_M4_RING_CAP];
    DfmM4CommitFeedbackState *inflight_fb[DFM_M4_RING_CAP];
    int inflight_slot_idx[DFM_M4_RING_CAP];
};

static uint32_t dfm_m4_env_api_version(void) {
    const char *env = getenv("DFM_M4_API");
    if (env != NULL && env[0] != '\0') {
        if (strcmp(env, "4") == 0) {
            return DFM_M4_API_METAL4;
        }
        if (strcmp(env, "3") == 0) {
            return DFM_M4_API_METAL3;
        }
    }
    NSOperatingSystemVersion os_ver = [[NSProcessInfo processInfo] operatingSystemVersion];
    if (os_ver.majorVersion >= 27) {
        return DFM_M4_API_METAL4;
    }
    return DFM_M4_API_METAL3;
}

static int dfm_m4_probe_mtl4_api(id<MTLDevice> dev) {
    if (dev == nil) return 0;
    if (@available(macOS 26.0, *)) {
        if (![dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
            return 0;
        }
        id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
        if (q == nil) return 0;
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        if (alloc == nil) return 0;
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        if (cb == nil) return 0;
        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        if (atd == nil) return 0;
        atd.maxBufferBindCount = DFM_M4_ARG_TABLE_SLOTS;
        atd.maxTextureBindCount = 0u;
        atd.maxSamplerStateBindCount = 0u;
        atd.initializeBindings = NO;
        atd.supportAttributeStrides = NO;
        NSError *err = nil;
        id<MTL4ArgumentTable> tbl = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (tbl == nil) return 0;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) return 0;
        MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
        if (rdesc == nil) return 0;
        rdesc.initialCapacity = 16u;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (rset == nil) return 0;
        return 1;
    }
    return 0;
}

static inline uint32_t dfm_m4_ptr_hash(const void *p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static int dfm_m4_slot_ensure_buf_cap(DfmM4Slot *slot, uint32_t need_count) {
    if (need_count <= slot->alloc_cap && (uint64_t)need_count * 2u <= (uint64_t)slot->seen_cap) {
        return 1;
    }
    uint32_t new_alloc_cap = (slot->alloc_cap > 0u) ? slot->alloc_cap : DFM_M4_ALLOC_INIT_CAP;
    while (new_alloc_cap < need_count) {
        if (new_alloc_cap > (UINT32_MAX / 2u)) return 0;
        new_alloc_cap *= 2u;
    }
    uint32_t new_seen_cap = (slot->seen_cap > 0u) ? slot->seen_cap : DFM_M4_SEEN_INIT_CAP;
    while ((uint64_t)new_seen_cap < (uint64_t)new_alloc_cap * 2u) {
        if (new_seen_cap > (UINT32_MAX / 2u)) return 0;
        new_seen_cap *= 2u;
    }
    void **new_allocs = (void **)realloc(slot->allocs, (size_t)new_alloc_cap * sizeof(void *));
    if (!new_allocs) return 0;
    slot->allocs = new_allocs;
    slot->alloc_cap = new_alloc_cap;

    if (new_seen_cap > slot->seen_cap) {
        void **new_seen = (void **)calloc(new_seen_cap, sizeof(void *));
        if (!new_seen) return 0;
        uint32_t mask = new_seen_cap - 1u;
        for (uint32_t i = 0u; i < slot->alloc_count; i++) {
            void *p = slot->allocs[i];
            uint32_t idx = dfm_m4_ptr_hash(p) & mask;
            while (new_seen[idx] != NULL) {
                idx = (idx + 1u) & mask;
            }
            new_seen[idx] = p;
        }
        free(slot->seen_bufs);
        slot->seen_bufs = new_seen;
        slot->seen_cap = new_seen_cap;
    }
    return 1;
}

static inline void dfm_m4_slot_track_buf(DfmM4Slot *slot, void *buf) {
    uint32_t mask = slot->seen_cap - 1u;
    uint32_t idx = dfm_m4_ptr_hash(buf) & mask;
    for (;;) {
        void *cur = slot->seen_bufs[idx];
        if (cur == buf) return;
        if (cur == NULL) {
            slot->seen_bufs[idx] = buf;
            slot->allocs[slot->alloc_count++] = buf;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static void dfm_m4_slot_clear_transient(DfmM4Slot *slot) {
    if (!slot) return;
    if (slot->alloc_count > 0u) {
        if (slot->transient_rset != NULL) {
            if (@available(macOS 15.0, *)) {
                __unsafe_unretained id<MTLResidencySet> rset =
                    (__bridge id<MTLResidencySet>)slot->transient_rset;
                [rset removeAllAllocations];
                [rset commit];
            }
        }
        if (slot->seen_bufs != NULL && slot->seen_cap > 0u) {
            memset(slot->seen_bufs, 0, (size_t)slot->seen_cap * sizeof(void *));
        }
        slot->alloc_count = 0u;
    }
}

static int dfm_m4_slot_ensure_params_cap(
    id<MTLDevice> dev,
    struct DfmM4QueueState *q4,
    DfmM4Slot *slot,
    size_t need_bytes
) {
    if (need_bytes <= slot->params_cap) {
        return 1;
    }
    size_t new_cap = (slot->params_cap > 0u) ? slot->params_cap : DFM_M4_PARAMS_INIT_CAP;
    while (new_cap < need_bytes) {
        if (new_cap > (SIZE_MAX / 2u)) return 0;
        new_cap *= 2u;
    }
    id<MTLBuffer> new_buf =
        [dev newBufferWithLength:new_cap
                         options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (new_buf == nil) {
        return 0;
    }
    if (q4->static_rset != NULL) {
        if (@available(macOS 15.0, *)) {
            __unsafe_unretained id<MTLResidencySet> srset =
                (__bridge id<MTLResidencySet>)q4->static_rset;
            if (slot->params_buf != NULL) {
                __unsafe_unretained id<MTLBuffer> old_buf =
                    (__bridge id<MTLBuffer>)slot->params_buf;
                [srset removeAllocation:old_buf];
            }
            [srset addAllocation:new_buf];
            [srset commit];
        }
    }
    if (slot->params_buf != NULL) {
        CFRelease(slot->params_buf);
    }
    slot->params_buf = (void *)CFBridgingRetain(new_buf);
    slot->params_ptr = (uint8_t *)[new_buf contents];
    slot->params_gpu_addr = (uint64_t)[new_buf gpuAddress];
    slot->params_cap = new_cap;
    return 1;
}

static int dfm_m4_slot_init(id<MTLDevice> dev, DfmM4Slot *slot) {
    memset(slot, 0, sizeof(*slot));
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        id<MTLBuffer> pbuf =
            [dev newBufferWithLength:DFM_M4_PARAMS_INIT_CAP
                             options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
        MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
        if (rdesc != nil) rdesc.initialCapacity = DFM_M4_ALLOC_INIT_CAP;
        NSError *rerr = nil;
        id<MTLResidencySet> trset = (rdesc != nil)
            ? [dev newResidencySetWithDescriptor:rdesc error:&rerr]
            : nil;
        void **seen = (void **)calloc(DFM_M4_SEEN_INIT_CAP, sizeof(void *));
        void **allocs = (void **)malloc(DFM_M4_ALLOC_INIT_CAP * sizeof(void *));
        if (alloc == nil || cb == nil || pbuf == nil || trset == nil || !seen || !allocs) {
            free(seen);
            free(allocs);
            return 0;
        }
        slot->allocator = (void *)CFBridgingRetain(alloc);
        slot->cb = (void *)CFBridgingRetain(cb);
        slot->params_buf = (void *)CFBridgingRetain(pbuf);
        slot->params_ptr = (uint8_t *)[pbuf contents];
        slot->params_gpu_addr = (uint64_t)[pbuf gpuAddress];
        slot->params_cap = DFM_M4_PARAMS_INIT_CAP;
        slot->transient_rset = (void *)CFBridgingRetain(trset);
        slot->seen_bufs = seen;
        slot->seen_cap = DFM_M4_SEEN_INIT_CAP;
        slot->allocs = allocs;
        slot->alloc_cap = DFM_M4_ALLOC_INIT_CAP;
        return 1;
    }
    return 0;
}

static void dfm_m4_slot_destroy(DfmM4Slot *slot, void *static_rset_ptr) {
    if (!slot) return;
    if (slot->pending_fb != NULL) {
        free(slot->pending_fb);
        slot->pending_fb = NULL;
    }
    if (!slot->tainted) {
        dfm_m4_slot_clear_transient(slot);
    }
    if (slot->transient_rset != NULL) {
        CFRelease(slot->transient_rset);
        slot->transient_rset = NULL;
    }
    free(slot->seen_bufs);
    slot->seen_bufs = NULL;
    slot->seen_cap = 0u;
    free(slot->allocs);
    slot->allocs = NULL;
    slot->alloc_count = 0u;
    slot->alloc_cap = 0u;
    if (slot->params_buf != NULL) {
        if (static_rset_ptr != NULL) {
            if (@available(macOS 15.0, *)) {
                __unsafe_unretained id<MTLResidencySet> srset =
                    (__bridge id<MTLResidencySet>)static_rset_ptr;
                __unsafe_unretained id<MTLBuffer> pbuf =
                    (__bridge id<MTLBuffer>)slot->params_buf;
                [srset removeAllocation:pbuf];
            }
        }
        CFRelease(slot->params_buf);
        slot->params_buf = NULL;
        slot->params_ptr = NULL;
        slot->params_gpu_addr = 0u;
        slot->params_cap = 0u;
    }
    if (slot->cb != NULL) {
        CFRelease(slot->cb);
        slot->cb = NULL;
    }
    if (slot->allocator != NULL) {
        CFRelease(slot->allocator);
        slot->allocator = NULL;
    }
    slot->in_use = 0;
    slot->tainted = 0;
}

static void dfm_m4_q4_destroy_state(DfmM4Ctx *ctx, struct DfmM4QueueState *q4) {
    if (!q4) return;
    if (@available(macOS 26.0, *)) {
        if (q4->queue != NULL) {
            __unsafe_unretained id<MTL4CommandQueue> q =
                (__bridge id<MTL4CommandQueue>)q4->queue;
            if (q4->attached_ctx_rset && ctx != NULL && ctx->residency != NULL) {
                DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
                pthread_mutex_lock(&r->lock);
                if (r->set != NULL) {
                    __unsafe_unretained id<MTLResidencySet> rset =
                        (__bridge id<MTLResidencySet>)r->set;
                    [q removeResidencySet:rset];
                }
                pthread_mutex_unlock(&r->lock);
                q4->attached_ctx_rset = 0;
            }
            if (q4->attached_static_rset && q4->static_rset != NULL) {
                __unsafe_unretained id<MTLResidencySet> srset =
                    (__bridge id<MTLResidencySet>)q4->static_rset;
                [q removeResidencySet:srset];
                q4->attached_static_rset = 0;
            }
        }
    }
    for (uint32_t i = 0u; i < DFM_M4_RING_CAP; i++) {
        if (q4->inflight_fb[i] != NULL) {
            DfmM4CommitFeedbackState *fb = q4->inflight_fb[i];
            q4->inflight_fb[i] = NULL;
            if (atomic_fetch_sub_explicit(&fb->refcount, 1u, memory_order_acq_rel) == 1u) {
                free(fb);
            }
        }
        dfm_m4_slot_destroy(&q4->slots[i], q4->static_rset);
    }
    if (q4->static_rset != NULL) {
        if (@available(macOS 15.0, *)) {
            __unsafe_unretained id<MTLResidencySet> srset =
                (__bridge id<MTLResidencySet>)q4->static_rset;
            [srset removeAllAllocations];
            [srset commit];
        }
        CFRelease(q4->static_rset);
        q4->static_rset = NULL;
    }
    if (q4->arg_table != NULL) {
        CFRelease(q4->arg_table);
        q4->arg_table = NULL;
    }
    if (q4->event != NULL) {
        CFRelease(q4->event);
        q4->event = NULL;
    }
    if (q4->queue != NULL) {
        CFRelease(q4->queue);
        q4->queue = NULL;
    }
    free(q4);
}

static struct DfmM4QueueState *dfm_m4_q4_create(DfmM4Ctx *ctx) {
    if (!ctx || !ctx->device) return NULL;
    if (@available(macOS 26.0, *)) {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
        if (q == nil) return NULL;

        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        if (atd == nil) return NULL;
        atd.maxBufferBindCount = DFM_M4_ARG_TABLE_SLOTS;
        atd.maxTextureBindCount = 0u;
        atd.maxSamplerStateBindCount = 0u;
        atd.initializeBindings = NO;
        atd.supportAttributeStrides = NO;
        NSError *err = nil;
        id<MTL4ArgumentTable> tbl = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (tbl == nil) return NULL;

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) return NULL;

        MTLResidencySetDescriptor *sdesc = [[MTLResidencySetDescriptor alloc] init];
        if (sdesc == nil) return NULL;
        sdesc.initialCapacity = DFM_M4_RING_CAP + 8u;
        id<MTLResidencySet> srset = [dev newResidencySetWithDescriptor:sdesc error:&err];
        if (srset == nil) return NULL;

        struct DfmM4QueueState *q4 =
            (struct DfmM4QueueState *)calloc(1, sizeof(struct DfmM4QueueState));
        if (!q4) return NULL;
        q4->open_slot_idx = -1;
        q4->queue = (void *)CFBridgingRetain(q);
        q4->arg_table = (void *)CFBridgingRetain(tbl);
        q4->event = (void *)CFBridgingRetain(ev);
        q4->static_rset = (void *)CFBridgingRetain(srset);

        if (ctx->null_buf != NULL) {
            __unsafe_unretained id<MTLBuffer> nbuf = (__bridge id<MTLBuffer>)ctx->null_buf;
            [srset addAllocation:nbuf];
        }
        if (ctx->prefault_sink != NULL) {
            __unsafe_unretained id<MTLBuffer> sbuf = (__bridge id<MTLBuffer>)ctx->prefault_sink;
            [srset addAllocation:sbuf];
        }
        for (uint32_t i = 0u; i < DFM_M4_RING_CAP; i++) {
            if (!dfm_m4_slot_init(dev, &q4->slots[i])) {
                dfm_m4_q4_destroy_state(ctx, q4);
                return NULL;
            }
            __unsafe_unretained id<MTLBuffer> pbuf =
                (__bridge id<MTLBuffer>)q4->slots[i].params_buf;
            [srset addAllocation:pbuf];
        }
        [srset commit];
        [q addResidencySet:srset];
        q4->attached_static_rset = 1;

        if (ctx->residency != NULL) {
            DfmM4Residency *r = (DfmM4Residency *)ctx->residency;
            pthread_mutex_lock(&r->lock);
            if (r->set != NULL) {
                __unsafe_unretained id<MTLResidencySet> rset =
                    (__bridge id<MTLResidencySet>)r->set;
                [q addResidencySet:rset];
                q4->attached_ctx_rset = 1;
            }
            pthread_mutex_unlock(&r->lock);
        }
        return q4;
    }
    return NULL;
}

static void dfm_m4_q4_wait_oldest_inflight(DfmM4Stream *st) {
    struct DfmM4QueueState *q4 = st->m4_q;
    if (!q4 || st->inflight_count == 0u) return;

    uint32_t ring_idx = st->inflight_head;
    int sidx = q4->inflight_slot_idx[ring_idx];
    uint64_t sig = q4->inflight_signal[ring_idx];
    DfmM4CommitFeedbackState *fb = q4->inflight_fb[ring_idx];
    CFMutableSetRef jit_hold = st->inflight_jit_hold[ring_idx];
    uint64_t cb_min_seq = st->inflight_min_seq[ring_idx];
    uint64_t cb_max_seq = st->inflight_max_seq[ring_idx];

    q4->inflight_slot_idx[ring_idx] = -1;
    q4->inflight_signal[ring_idx] = 0u;
    q4->inflight_fb[ring_idx] = NULL;
    st->inflight[ring_idx] = NULL;
    st->inflight_jit_hold[ring_idx] = NULL;
    st->inflight_min_seq[ring_idx] = 0u;
    st->inflight_max_seq[ring_idx] = 0u;
    st->inflight_head = (ring_idx + 1u) % DFM_M4_RING_CAP;
    st->inflight_count--;

    int wait_ok = 1;
    if (sig > 0u && q4->event != NULL) {
        if (@available(macOS 12.0, *)) {
            __unsafe_unretained id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)q4->event;
            wait_ok = [ev waitUntilSignaledValue:sig timeoutMS:DFM_M4_WAIT_TIMEOUT_MS] ? 1 : 0;
        }
    }

    int had_error = wait_ok ? 0 : 1;
    uint64_t gpu_ns = 0u;
    if (fb != NULL) {
        if (wait_ok) {
            if (atomic_load_explicit(&fb->refcount, memory_order_acquire) != 1u) {
                uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                while (atomic_load_explicit(&fb->refcount, memory_order_acquire) != 1u) {
                    uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
                    if (elapsed < DFM_M4_FB_SPIN_NS) {
                        __asm__ __volatile__("isb" ::: "memory");
                    } else if (elapsed < DFM_M4_FB_MAX_WAIT_NS) {
                        struct timespec ts = { 0, 50000L };
                        nanosleep(&ts, NULL);
                    } else {
                        break;
                    }
                }
            }
            if (atomic_load_explicit(&fb->refcount, memory_order_acquire) == 1u) {
                if (atomic_load_explicit(&fb->had_error, memory_order_relaxed) != 0) {
                    had_error = 1;
                }
                gpu_ns = atomic_load_explicit(&fb->gpu_ns, memory_order_relaxed);
            }
        }
        if (atomic_fetch_sub_explicit(&fb->refcount, 1u, memory_order_acq_rel) == 1u) {
            free(fb);
        }
    }

    if (sidx >= 0 && sidx < (int)DFM_M4_RING_CAP) {
        DfmM4Slot *slot = &q4->slots[sidx];
        slot->in_use = 0;
        slot->params_used = 0u;
        if (wait_ok) {
            /* Release transient buffer references strictly BEFORE last_retired_seq advances. */
            dfm_m4_slot_clear_transient(slot);
        } else {
            slot->tainted = 1;
        }
    }

    if (wait_ok) {
        if (cb_max_seq > st->last_retired_seq) {
            st->last_retired_seq = cb_max_seq;
        }
    }
    if (had_error) {
        uint64_t fseq = (cb_min_seq > 0u) ? cb_min_seq : 1u;
        if (st->first_failed_seq == 0u || fseq < st->first_failed_seq) {
            st->first_failed_seq = fseq;
        }
    } else {
        if (st->first_failed_seq == 0u && cb_max_seq > st->last_valid_seq) {
            st->last_valid_seq = cb_max_seq;
        }
        if (gpu_ns > 0u && st->ctx && st->ctx->counters) {
            atomic_fetch_add_explicit(&st->ctx->counters->gpu_time_ns, gpu_ns, memory_order_relaxed);
        }
    }
    if (jit_hold != NULL) {
        CFRelease(jit_hold);
    }
}

static int32_t dfm_m4_q4_flush(DfmM4Stream *st, uint64_t *out_completed_seq) {
    struct DfmM4QueueState *q4 = st->m4_q;
    if (!q4) return DFM_M4_OK;
    if (@available(macOS 26.0, *)) {
        if (st->open_enc != NULL) {
            __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
                (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
            [enc endEncoding];
            CFRelease(st->open_enc);
            st->open_enc = NULL;
        }
        st->open_concurrent = 0;
        st->hazard_read_count = 0u;
        st->hazard_write_count = 0u;
        q4->last_pso = NULL;
        memset(q4->bound_addr, 0, sizeof(q4->bound_addr));

        if (q4->open_slot_idx >= 0) {
            q4->pending_wait_event = 0;
            int sidx = q4->open_slot_idx;
            q4->open_slot_idx = -1;
            DfmM4Slot *slot = &q4->slots[sidx];
            __unsafe_unretained id<MTL4CommandBuffer> cb =
                (__bridge id<MTL4CommandBuffer>)slot->cb;
            if (slot->alloc_count > 0u && slot->transient_rset != NULL) {
                __unsafe_unretained id<MTLResidencySet> trset =
                    (__bridge id<MTLResidencySet>)slot->transient_rset;
                uint32_t pos = 0u;
                while (pos < slot->alloc_count) {
                    uint32_t chunk = slot->alloc_count - pos;
                    if (chunk > 64u) chunk = 64u;
                    __unsafe_unretained id<MTLAllocation> batch[64];
                    for (uint32_t k = 0u; k < chunk; k++) {
                        batch[k] = (__bridge id<MTLAllocation>)slot->allocs[pos + k];
                    }
                    [trset addAllocations:batch count:(NSUInteger)chunk];
                    pos += chunk;
                }
                [trset commit];
                [cb useResidencySet:trset];
            }
            [cb endCommandBuffer];

            while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                dfm_m4_q4_wait_oldest_inflight(st);
            }

            DfmM4CommitFeedbackState *fb_state = slot->pending_fb;
            slot->pending_fb = NULL;

            __unsafe_unretained id<MTL4CommandQueue> q =
                (__bridge id<MTL4CommandQueue>)q4->queue;
            __unsafe_unretained id<MTLSharedEvent> ev =
                (__bridge id<MTLSharedEvent>)q4->event;
            id<MTL4CommandBuffer> cbs[1] = { cb };

            MTL4CommitOptions *copts = (fb_state != NULL) ? [[MTL4CommitOptions alloc] init] : nil;
            if (copts != nil && fb_state != NULL) {
                [copts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    int is_err = (fb != nil && fb.error != nil) ? 1 : 0;
                    uint64_t dur_ns = 0u;
                    if (!is_err && fb != nil) {
                        CFTimeInterval t0 = fb.GPUStartTime;
                        CFTimeInterval t1 = fb.GPUEndTime;
                        if (t1 > t0 && t0 > 0.0) {
                            dur_ns = (uint64_t)((t1 - t0) * 1.0e9);
                        }
                    }
                    atomic_store_explicit(&fb_state->had_error, is_err, memory_order_relaxed);
                    atomic_store_explicit(&fb_state->gpu_ns, dur_ns, memory_order_relaxed);
                    if (atomic_fetch_sub_explicit(&fb_state->refcount, 1u, memory_order_acq_rel) == 1u) {
                        free(fb_state);
                    }
                }];
                [q commit:cbs count:1u options:copts];
            } else {
                if (fb_state != NULL) {
                    free(fb_state);
                    fb_state = NULL;
                }
                [q commit:cbs count:1u];
            }

            uint64_t sig = ++q4->signal_seq;
            [q signalEvent:ev value:sig];

            uint32_t ring_slot = (st->inflight_head + st->inflight_count) % DFM_M4_RING_CAP;
            q4->inflight_slot_idx[ring_slot] = sidx;
            q4->inflight_signal[ring_slot] = sig;
            q4->inflight_fb[ring_slot] = fb_state;
            st->inflight[ring_slot] = NULL;
            st->inflight_jit_hold[ring_slot] = st->open_jit_hold;
            st->inflight_min_seq[ring_slot] = st->open_min_seq;
            st->inflight_max_seq[ring_slot] = st->open_max_seq;
            st->inflight_count++;

            st->open_jit_hold = NULL;
            st->open_dispatches = 0u;
            st->open_min_seq = 0u;
            st->open_max_seq = 0u;
            if (st->ctx && st->ctx->counters) {
                atomic_fetch_add_explicit(&st->ctx->counters->cb_commit_count, 1, memory_order_relaxed);
            }
        } else if (q4->pending_wait_event != 0) {
            q4->pending_wait_event = 0;
            while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                dfm_m4_q4_wait_oldest_inflight(st);
            }
            __unsafe_unretained id<MTL4CommandQueue> q =
                (__bridge id<MTL4CommandQueue>)q4->queue;
            __unsafe_unretained id<MTLSharedEvent> ev =
                (__bridge id<MTLSharedEvent>)q4->event;
            uint64_t sig = ++q4->signal_seq;
            [q signalEvent:ev value:sig];

            uint32_t ring_slot = (st->inflight_head + st->inflight_count) % DFM_M4_RING_CAP;
            q4->inflight_slot_idx[ring_slot] = -1;
            q4->inflight_signal[ring_slot] = sig;
            q4->inflight_fb[ring_slot] = NULL;
            st->inflight[ring_slot] = NULL;
            st->inflight_jit_hold[ring_slot] = st->open_jit_hold;
            st->inflight_min_seq[ring_slot] = 0u;
            st->inflight_max_seq[ring_slot] = 0u;
            st->inflight_count++;
            st->open_jit_hold = NULL;
        } else if (st->open_jit_hold != NULL) {
            CFRelease(st->open_jit_hold);
            st->open_jit_hold = NULL;
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return (st->first_failed_seq != 0u) ? DFM_M4_E_GPU : DFM_M4_OK;
    }
    return DFM_M4_E_UNSUPPORTED;
}

static int32_t dfm_m4_q4_reset(DfmM4Stream *st, uint64_t reset_seq) {
    struct DfmM4QueueState *q4 = st->m4_q;
    if (!q4 || !st->ctx || !st->ctx->device) return DFM_M4_E_BOUNDS;
    if (@available(macOS 26.0, *)) {
        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)st->ctx->device;
        id<MTL4CommandQueue> new_q = [dev newMTL4CommandQueue];
        id<MTLSharedEvent> new_ev = [dev newSharedEvent];
        if (new_q == nil || new_ev == nil) {
            return DFM_M4_E_ENCODE;
        }

        for (uint32_t i = 0u; i < DFM_M4_RING_CAP; i++) {
            DfmM4Slot *slot = &q4->slots[i];
            if (slot->pending_fb != NULL) {
                free(slot->pending_fb);
                slot->pending_fb = NULL;
            }
            slot->in_use = 0;
            slot->params_used = 0u;
            if (slot->tainted) {
                id<MTL4CommandAllocator> new_alloc = [dev newCommandAllocator];
                id<MTL4CommandBuffer> new_cb = [dev newCommandBuffer];
                MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
                if (rdesc != nil) rdesc.initialCapacity = DFM_M4_ALLOC_INIT_CAP;
                NSError *rerr = nil;
                id<MTLResidencySet> new_trset = (rdesc != nil)
                    ? [dev newResidencySetWithDescriptor:rdesc error:&rerr]
                    : nil;
                if (new_alloc == nil || new_cb == nil || new_trset == nil) {
                    return DFM_M4_E_ENCODE;
                }
                if (slot->allocator != NULL) CFRelease(slot->allocator);
                if (slot->cb != NULL) CFRelease(slot->cb);
                if (slot->transient_rset != NULL) {
                    __unsafe_unretained id<MTLResidencySet> old_rset =
                        (__bridge id<MTLResidencySet>)slot->transient_rset;
                    [old_rset removeAllAllocations];
                    [old_rset commit];
                    CFRelease(slot->transient_rset);
                }
                slot->allocator = (void *)CFBridgingRetain(new_alloc);
                slot->cb = (void *)CFBridgingRetain(new_cb);
                slot->transient_rset = (void *)CFBridgingRetain(new_trset);
                if (slot->seen_bufs != NULL && slot->seen_cap > 0u) {
                    memset(slot->seen_bufs, 0, (size_t)slot->seen_cap * sizeof(void *));
                }
                slot->alloc_count = 0u;
                slot->tainted = 0;
            } else {
                dfm_m4_slot_clear_transient(slot);
            }
        }

        if (st->ctx->residency != NULL) {
            DfmM4Residency *r = (DfmM4Residency *)st->ctx->residency;
            pthread_mutex_lock(&r->lock);
            if (r->set != NULL) {
                __unsafe_unretained id<MTLResidencySet> rset =
                    (__bridge id<MTLResidencySet>)r->set;
                [new_q addResidencySet:rset];
                if (q4->queue != NULL) {
                    __unsafe_unretained id<MTL4CommandQueue> old_q =
                        (__bridge id<MTL4CommandQueue>)q4->queue;
                    [old_q removeResidencySet:rset];
                }
            }
            pthread_mutex_unlock(&r->lock);
        }
        if (q4->static_rset != NULL) {
            __unsafe_unretained id<MTLResidencySet> srset =
                (__bridge id<MTLResidencySet>)q4->static_rset;
            [new_q addResidencySet:srset];
            if (q4->queue != NULL) {
                __unsafe_unretained id<MTL4CommandQueue> old_q =
                    (__bridge id<MTL4CommandQueue>)q4->queue;
                [old_q removeResidencySet:srset];
            }
        }

        if (q4->queue != NULL) CFRelease(q4->queue);
        if (q4->event != NULL) CFRelease(q4->event);
        q4->queue = (void *)CFBridgingRetain(new_q);
        q4->event = (void *)CFBridgingRetain(new_ev);
        q4->signal_seq = 0u;
        q4->open_slot_idx = -1;
        q4->pending_wait_event = 0;
        q4->last_pso = NULL;
        memset(q4->bound_addr, 0, sizeof(q4->bound_addr));

        st->first_failed_seq = 0u;
        if (reset_seq > st->last_retired_seq) st->last_retired_seq = reset_seq;
        if (reset_seq > st->last_valid_seq) st->last_valid_seq = reset_seq;
        return DFM_M4_OK;
    }
    return DFM_M4_E_UNSUPPORTED;
}

static int32_t dfm_m4_q4_exec_encode(
    DfmM4Stream *st,
    const DfmM4PlanHdr *hdr,
    const uint8_t *cmd_bytes,
    uint32_t active_cmds,
    int has_jit,
    int want_conc,
    const DfmM4BufBinding *inputs,
    uint32_t num_inputs,
    const DfmM4BufBinding *outputs,
    uint32_t num_outputs,
    const DfmM4BufBinding *eff_scratch,
    const DfmM4JitView *jit_kernels,
    uint32_t num_jit_kernels,
    uint64_t exec_seq,
    int do_sync,
    uint64_t enc_t0,
    uint64_t *io_wait_ns,
    int *out_did_encode,
    uint64_t *out_completed_seq
) {
    struct DfmM4QueueState *q4 = st->m4_q;
    DfmM4Ctx *ctx = st->ctx;
    if (@available(macOS 26.0, *)) {
        size_t max_params_need = (size_t)active_cmds * (size_t)DFM_M4_MAX_PARAMS;

        if (q4->open_slot_idx >= 0) {
            DfmM4Slot *cur_slot = &q4->slots[q4->open_slot_idx];
            if (cur_slot->params_used + max_params_need > cur_slot->params_cap) {
                uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                int32_t frc = dfm_m4_q4_flush(st, out_completed_seq);
                uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (wt1 > wt0) *io_wait_ns += (wt1 - wt0);
                if (frc != DFM_M4_OK) {
                    return frc;
                }
            }
        }

        /* Allocate per-exec GPU address caches and JIT hold set BEFORE mutating Metal state. */
        uint64_t in_gpu_s[DFM_M4_GPU_ADDR_STACK_CAP];
        uint64_t out_gpu_s[DFM_M4_GPU_ADDR_STACK_CAP];
        int heap_in_gpu = (num_inputs > DFM_M4_GPU_ADDR_STACK_CAP);
        int heap_out_gpu = (num_outputs > DFM_M4_GPU_ADDR_STACK_CAP);
        uint64_t *in_gpu = heap_in_gpu
            ? (uint64_t *)calloc(num_inputs, sizeof(uint64_t))
            : in_gpu_s;
        uint64_t *out_gpu = heap_out_gpu
            ? (uint64_t *)calloc(num_outputs, sizeof(uint64_t))
            : out_gpu_s;
        if (!in_gpu || !out_gpu) {
            if (heap_in_gpu) free(in_gpu);
            if (heap_out_gpu) free(out_gpu);
            return DFM_M4_E_ENCODE;
        }
        if (!heap_in_gpu && num_inputs > 0u) memset(in_gpu_s, 0, (size_t)num_inputs * sizeof(uint64_t));
        if (!heap_out_gpu && num_outputs > 0u) memset(out_gpu_s, 0, (size_t)num_outputs * sizeof(uint64_t));

        CFMutableSetRef new_jit_hold = NULL;
        if (has_jit && st->open_jit_hold == NULL) {
            new_jit_hold = CFSetCreateMutable(kCFAllocatorDefault, 0, &kCFTypeSetCallBacks);
            if (new_jit_hold == NULL) {
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_ENCODE;
            }
        }

        uint32_t max_new_bufs = num_inputs + num_outputs + 1u;
        int need_open_cb = (q4->open_slot_idx < 0);
        int target_sidx = q4->open_slot_idx;

        if (need_open_cb) {
            if (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                uint64_t wt0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                while (st->inflight_count >= DFM_M4_MAX_INFLIGHT_CBS) {
                    dfm_m4_q4_wait_oldest_inflight(st);
                }
                uint64_t wt1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                if (wt1 > wt0) *io_wait_ns += (wt1 - wt0);
                if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            }
            if (st->first_failed_seq != 0u) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_GPU;
            }
            int start_sidx = (int)((st->inflight_head + st->inflight_count) % DFM_M4_RING_CAP);
            target_sidx = -1;
            for (int probe = 0; probe < (int)DFM_M4_RING_CAP; probe++) {
                int cand = (start_sidx + probe) % (int)DFM_M4_RING_CAP;
                if (!q4->slots[cand].in_use && !q4->slots[cand].tainted) {
                    target_sidx = cand;
                    break;
                }
            }
            if (target_sidx < 0) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_GPU;
            }
            DfmM4Slot *slot = &q4->slots[target_sidx];
            __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
            if (!dfm_m4_slot_ensure_params_cap(dev, q4, slot, max_params_need) ||
                !dfm_m4_slot_ensure_buf_cap(slot, max_new_bufs)) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_ENCODE;
            }
            if (slot->pending_fb == NULL) {
                slot->pending_fb =
                    (DfmM4CommitFeedbackState *)calloc(1, sizeof(DfmM4CommitFeedbackState));
                if (slot->pending_fb == NULL) {
                    if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                    if (heap_in_gpu) free(in_gpu);
                    if (heap_out_gpu) free(out_gpu);
                    return DFM_M4_E_ENCODE;
                }
                atomic_init(&slot->pending_fb->refcount, 2u);
                atomic_init(&slot->pending_fb->had_error, 0);
                atomic_init(&slot->pending_fb->gpu_ns, 0u);
            }
            __unsafe_unretained id<MTL4CommandAllocator> alloc =
                (__bridge id<MTL4CommandAllocator>)slot->allocator;
            __unsafe_unretained id<MTL4CommandBuffer> cb =
                (__bridge id<MTL4CommandBuffer>)slot->cb;
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                [cb endCommandBuffer];
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_ENCODE;
            }
            if (st->inflight_count > 0u) {
                /* Order this command buffer strictly after prior pipelined dispatches on this queue. */
                [enc barrierAfterQueueStages:MTLStageDispatch
                                beforeStages:MTLStageDispatch
                           visibilityOptions:MTL4VisibilityOptionDevice];
            }
            __unsafe_unretained id<MTL4ArgumentTable> tbl =
                (__bridge id<MTL4ArgumentTable>)q4->arg_table;
            [enc setArgumentTable:tbl];

            slot->in_use = 1;
            slot->params_used = 0u;
            q4->open_slot_idx = target_sidx;
            q4->last_pso = NULL;
            memset(q4->bound_addr, 0, sizeof(q4->bound_addr));
            st->open_enc = (void *)CFBridgingRetain(enc);
            st->open_concurrent = want_conc;
            st->open_dispatches = 0u;
            st->open_min_seq = 0u;
            st->open_max_seq = 0u;
            st->hazard_read_count = 0u;
            st->hazard_write_count = 0u;
        } else {
            DfmM4Slot *slot = &q4->slots[target_sidx];
            if (!dfm_m4_slot_ensure_buf_cap(slot, slot->alloc_count + max_new_bufs)) {
                if (new_jit_hold != NULL) CFRelease(new_jit_hold);
                if (heap_in_gpu) free(in_gpu);
                if (heap_out_gpu) free(out_gpu);
                return DFM_M4_E_ENCODE;
            }
            if (st->open_concurrent != want_conc) {
                if (st->open_concurrent == 0 && want_conc != 0 && st->open_dispatches > 0u) {
                    __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
                        (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
                st->open_concurrent = want_conc;
                st->hazard_read_count = 0u;
                st->hazard_write_count = 0u;
            }
        }

        if (new_jit_hold != NULL) {
            st->open_jit_hold = new_jit_hold;
        }

        /* Point of no return: encoder is open and commands for this job are being encoded. */
        if (out_did_encode) *out_did_encode = 1;

        DfmM4Slot *slot = &q4->slots[q4->open_slot_idx];
        __unsafe_unretained id<MTL4ComputeCommandEncoder> enc =
            (__bridge id<MTL4ComputeCommandEncoder>)st->open_enc;
        __unsafe_unretained id<MTL4ArgumentTable> tbl =
            (__bridge id<MTL4ArgumentTable>)q4->arg_table;
        int has_persistent_rset = (q4->attached_ctx_rset && ctx->residency != NULL);
        uint64_t null_gpu = ctx->null_gpu_addr;
        uint64_t scr_gpu = (eff_scratch != NULL && eff_scratch->mtl_buf != NULL)
            ? (uint64_t)[(__bridge id<MTLBuffer>)eff_scratch->mtl_buf gpuAddress]
            : 0u;
        uint64_t jit_dispatches = 0u;
        uint64_t concurrent_barriers = 0u;

        for (uint32_t ci = 0u; ci < hdr->ncmd; ci++) {
            DfmM4Cmd cmd;
            memcpy(&cmd, cmd_bytes + (size_t)ci * sizeof(DfmM4Cmd), sizeof(cmd));

            DfmM4ResolvedArg rargs[DFM_M4_MAX_ARGS];
            for (uint8_t a = 0u; a < cmd.nargs; a++) {
                int32_t arg_rc = dfm_m4_resolve_arg(
                    ctx, &cmd.args[a], inputs, num_inputs, outputs, num_outputs, eff_scratch, &rargs[a]
                );
                assert(arg_rc == DFM_M4_OK);
                (void)arg_rc;
            }

            void *pso_ptr = NULL;
            uint16_t write_mask = 0u;
            if (cmd.kernel_id >= DFM_M4_JIT_BASE) {
                uint32_t j = (uint32_t)cmd.kernel_id - DFM_M4_JIT_BASE;
                assert(j < num_jit_kernels);
                int use_inplace = 0;
                uint32_t eff_max_tg = 0u;
                int32_t prep_rc = dfm_m4_prepare_jit_bindings(
                    ctx, &cmd, &jit_kernels[j], rargs, &use_inplace, &pso_ptr, &eff_max_tg, NULL
                );
                assert(prep_rc == DFM_M4_OK && pso_ptr != NULL);
                (void)prep_rc;
                write_mask = jit_kernels[j].desc->write_mask;
                CFSetAddValue(st->open_jit_hold, pso_ptr);
                jit_dispatches++;
            } else {
                M4KernelMeta base_meta = dfm_m4_kernel_meta(cmd.kernel_id);
                uint16_t eff_kernel = cmd.kernel_id;
                int skip = 0;
                int32_t prep_rc = dfm_m4_prepare_cmd_bindings(
                    ctx, &cmd, &base_meta, rargs, &eff_kernel, &skip, NULL
                );
                assert(prep_rc == DFM_M4_OK);
                (void)prep_rc;
                if (skip) continue;
                M4KernelMeta eff_meta = dfm_m4_kernel_meta(eff_kernel);
                write_mask = eff_meta.write_mask;
                pso_ptr = ctx->psos[eff_kernel];
            }

            if (st->open_concurrent == 0) {
                if (st->open_dispatches > 0u) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                }
            } else {
                DfmM4HazardRange cmd_reads[DFM_M4_MAX_ARGS];
                DfmM4HazardRange cmd_writes[DFM_M4_MAX_ARGS];
                uint32_t n_reads = 0u;
                uint32_t n_writes = 0u;
                int need_barrier = 0;

                for (uint8_t a = 0u; a < cmd.nargs; a++) {
                    if (rargs[a].is_null || rargs[a].mtl_buf == NULL ||
                        rargs[a].mtl_buf == ctx->null_buf || rargs[a].length == 0u) {
                        continue;
                    }
                    const void *buf = rargs[a].mtl_buf;
                    uint64_t lo = rargs[a].abs_offset;
                    uint64_t hi = lo + rargs[a].length;
                    int is_write = (((write_mask & (uint16_t)(1u << a)) != 0u) &&
                                    ((cmd.args[a].flags & DFM_M4_ARG_WRITE) != 0u));
                    if (is_write) {
                        if (!need_barrier &&
                            (dfm_m4_hazard_overlaps_list(st->hazard_writes, st->hazard_write_count, buf, lo, hi) ||
                             dfm_m4_hazard_overlaps_list(st->hazard_reads, st->hazard_read_count, buf, lo, hi))) {
                            need_barrier = 1;
                        }
                        cmd_writes[n_writes].buf = buf;
                        cmd_writes[n_writes].lo = lo;
                        cmd_writes[n_writes].hi = hi;
                        n_writes++;
                    } else {
                        if (!need_barrier &&
                            dfm_m4_hazard_overlaps_list(st->hazard_writes, st->hazard_write_count, buf, lo, hi)) {
                            need_barrier = 1;
                        }
                        cmd_reads[n_reads].buf = buf;
                        cmd_reads[n_reads].lo = lo;
                        cmd_reads[n_reads].hi = hi;
                        n_reads++;
                    }
                }

                int cap_overflow =
                    (st->hazard_read_count + n_reads > DFM_M4_HAZARD_CAP ||
                     st->hazard_write_count + n_writes > DFM_M4_HAZARD_CAP);

                if (need_barrier || cap_overflow) {
                    if (st->hazard_read_count > 0u || st->hazard_write_count > 0u) {
                        [enc barrierAfterEncoderStages:MTLStageDispatch
                                   beforeEncoderStages:MTLStageDispatch
                                     visibilityOptions:MTL4VisibilityOptionDevice];
                        concurrent_barriers++;
                        st->hazard_read_count = 0u;
                        st->hazard_write_count = 0u;
                    }
                }

                for (uint32_t r = 0u; r < n_reads; r++) {
                    st->hazard_reads[st->hazard_read_count++] = cmd_reads[r];
                }
                for (uint32_t w = 0u; w < n_writes; w++) {
                    st->hazard_writes[st->hazard_write_count++] = cmd_writes[w];
                }
            }

            if (pso_ptr != q4->last_pso) {
                __unsafe_unretained id<MTLComputePipelineState> pso =
                    (__bridge id<MTLComputePipelineState>)pso_ptr;
                [enc setComputePipelineState:pso];
                q4->last_pso = pso_ptr;
            }

            for (uint8_t a = 0u; a < cmd.nargs; a++) {
                uint64_t base_gpu = 0u;
                void *mbuf = rargs[a].mtl_buf;
                if (rargs[a].is_null || mbuf == ctx->null_buf) {
                    base_gpu = null_gpu;
                } else {
                    if (!rargs[a].is_persistent || !has_persistent_rset) {
                        dfm_m4_slot_track_buf(slot, mbuf);
                    }
                    if (rargs[a].space == DFM_M4_SPACE_SCRATCH) {
                        base_gpu = scr_gpu;
                    } else if (rargs[a].space == DFM_M4_SPACE_IN) {
                        uint16_t s = rargs[a].slot;
                        base_gpu = in_gpu[s];
                        if (base_gpu == 0u) {
                            base_gpu = (uint64_t)[(__bridge id<MTLBuffer>)mbuf gpuAddress];
                            in_gpu[s] = base_gpu;
                        }
                    } else if (rargs[a].space == DFM_M4_SPACE_OUT) {
                        uint16_t s = rargs[a].slot;
                        base_gpu = out_gpu[s];
                        if (base_gpu == 0u) {
                            base_gpu = (uint64_t)[(__bridge id<MTLBuffer>)mbuf gpuAddress];
                            out_gpu[s] = base_gpu;
                        }
                    } else {
                        base_gpu = (uint64_t)[(__bridge id<MTLBuffer>)mbuf gpuAddress];
                    }
                }
                uint64_t addr = base_gpu + rargs[a].abs_offset;
                if (q4->bound_addr[a] != addr) {
                    [tbl setAddress:(MTLGPUAddress)addr atIndex:(NSUInteger)a];
                    q4->bound_addr[a] = addr;
                }
            }

            if (cmd.params_len > 0u) {
                size_t poff = slot->params_used;
                size_t step = ((size_t)cmd.params_len + 15u) & ~(size_t)15u;
                assert(poff + step <= slot->params_cap);
                memcpy(slot->params_ptr + poff, cmd.params, (size_t)cmd.params_len);
                slot->params_used = poff + step;
                uint64_t paddr = slot->params_gpu_addr + (uint64_t)poff;
                [tbl setAddress:(MTLGPUAddress)paddr atIndex:(NSUInteger)cmd.nargs];
                q4->bound_addr[cmd.nargs] = paddr;
            }

            [enc dispatchThreadgroups:MTLSizeMake(cmd.grid[0], cmd.grid[1], cmd.grid[2])
                threadsPerThreadgroup:MTLSizeMake(cmd.tg[0], cmd.tg[1], cmd.tg[2])];
            st->open_dispatches++;
        }

        if (heap_in_gpu) free(in_gpu);
        if (heap_out_gpu) free(out_gpu);

        if (st->open_min_seq == 0u || exec_seq < st->open_min_seq) {
            st->open_min_seq = exec_seq;
        }
        if (exec_seq > st->open_max_seq) {
            st->open_max_seq = exec_seq;
        }
        if (ctx->counters) {
            atomic_fetch_add_explicit(&ctx->counters->exec_count, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->counters->dispatch_count, (uint64_t)active_cmds, memory_order_relaxed);
            if (jit_dispatches > 0u) {
                atomic_fetch_add_explicit(&ctx->counters->jit_dispatch_count, jit_dispatches, memory_order_relaxed);
            }
            if (st->open_concurrent != 0) {
                atomic_fetch_add_explicit(&ctx->counters->concurrent_exec_count, 1, memory_order_relaxed);
            }
            if (concurrent_barriers > 0u) {
                atomic_fetch_add_explicit(&ctx->counters->concurrent_barrier_count, concurrent_barriers, memory_order_relaxed);
            }
            uint64_t enc_t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            if (enc_t1 > enc_t0 + *io_wait_ns) {
                atomic_fetch_add_explicit(&ctx->counters->host_encode_ns, (enc_t1 - enc_t0) - *io_wait_ns, memory_order_relaxed);
            }
        }

        if (do_sync) {
            return dfm_m4_stream_sync(st, out_completed_seq);
        }
        if ((hdr->flags & DFM_M4_PLAN_FLAG_FLUSH) != 0u ||
            st->open_dispatches >= DFM_M4_MAX_DISPATCHES_PER_CB) {
            return dfm_m4_q4_flush(st, out_completed_seq);
        }
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
    return DFM_M4_E_UNSUPPORTED;
}

static int32_t dfm_m4_q4_wait_event(
    DfmM4Stream *st,
    void *mtl_event,
    uint64_t value,
    uint64_t *out_completed_seq
) {
    struct DfmM4QueueState *q4 = st->m4_q;
    if (!q4 || !mtl_event) return DFM_M4_E_BOUNDS;
    if (st->first_failed_seq != 0u) {
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_E_GPU;
    }
    if (@available(macOS 26.0, *)) {
        if (q4->open_slot_idx >= 0) {
            int32_t frc = dfm_m4_q4_flush(st, out_completed_seq);
            if (frc != DFM_M4_OK) {
                return frc;
            }
        }
        __unsafe_unretained id<MTL4CommandQueue> q =
            (__bridge id<MTL4CommandQueue>)q4->queue;
        __unsafe_unretained id<MTLSharedEvent> ev =
            (__bridge id<MTLSharedEvent>)mtl_event;
        [q waitForEvent:ev value:value];
        q4->pending_wait_event = 1;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
    return DFM_M4_E_UNSUPPORTED;
}

static int32_t dfm_m4_q4_prefault_buffers(
    DfmM4Stream *st,
    const DfmM4BufBinding *bufs,
    uint32_t num_bufs,
    uint64_t *out_pages,
    uint64_t *out_bytes,
    uint64_t *out_completed_seq
) {
    struct DfmM4QueueState *q4 = st->m4_q;
    DfmM4Ctx *ctx = st->ctx;
    if (!q4 || !ctx || !ctx->device || !ctx->prefault_sink ||
        ctx->psos[DFM_M4_K_PREFAULT_PAGES] == NULL) {
        return DFM_M4_E_UNSUPPORTED;
    }
    if (st->first_failed_seq != 0u) {
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_E_GPU;
    }
    if (@available(macOS 26.0, *)) {
        if (q4->open_slot_idx >= 0) {
            int32_t frc = dfm_m4_q4_flush(st, out_completed_seq);
            if (frc != DFM_M4_OK) return frc;
        }
        while (st->inflight_count > 0u) {
            dfm_m4_q4_wait_oldest_inflight(st);
        }
        if (st->first_failed_seq != 0u) {
            if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
            return DFM_M4_E_GPU;
        }

        __unsafe_unretained id<MTLDevice> dev = (__bridge id<MTLDevice>)ctx->device;
        __unsafe_unretained id<MTL4CommandQueue> q = (__bridge id<MTL4CommandQueue>)q4->queue;
        __unsafe_unretained id<MTL4ArgumentTable> tbl = (__bridge id<MTL4ArgumentTable>)q4->arg_table;
        __unsafe_unretained id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)q4->event;
        __unsafe_unretained id<MTLComputePipelineState> pso =
            (__bridge id<MTLComputePipelineState>)ctx->psos[DFM_M4_K_PREFAULT_PAGES];
        int has_persistent_rset = (q4->attached_ctx_rset && ctx->residency != NULL);

        uint64_t total_pages = 0u;
        uint64_t total_bytes = 0u;
        const uint32_t chunk_max = 1024u;

        uint32_t offset_idx = 0u;
        while (offset_idx < num_bufs) {
            uint32_t batch_n = num_bufs - offset_idx;
            if (batch_n > chunk_max) batch_n = chunk_max;

            int sidx = -1;
            for (uint32_t i = 0u; i < DFM_M4_RING_CAP; i++) {
                if (!q4->slots[i].in_use && !q4->slots[i].tainted) {
                    sidx = (int)i;
                    break;
                }
            }
            if (sidx < 0) return DFM_M4_E_ENCODE;

            DfmM4Slot *slot = &q4->slots[sidx];
            size_t need_params = (size_t)batch_n * 16u;
            if (!dfm_m4_slot_ensure_params_cap(dev, q4, slot, need_params) ||
                !dfm_m4_slot_ensure_buf_cap(slot, batch_n)) {
                return DFM_M4_E_ENCODE;
            }
            dfm_m4_slot_clear_transient(slot);

            __unsafe_unretained id<MTL4CommandAllocator> alloc =
                (__bridge id<MTL4CommandAllocator>)slot->allocator;
            __unsafe_unretained id<MTL4CommandBuffer> cb =
                (__bridge id<MTL4CommandBuffer>)slot->cb;
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                [cb endCommandBuffer];
                return DFM_M4_E_ENCODE;
            }
            [enc setArgumentTable:tbl];
            [enc setComputePipelineState:pso];
            q4->last_pso = ctx->psos[DFM_M4_K_PREFAULT_PAGES];
            memset(q4->bound_addr, 0, sizeof(q4->bound_addr));

            slot->params_used = 0u;
            uint32_t dispatched = 0u;
            for (uint32_t bi = 0u; bi < batch_n; bi++) {
                const DfmM4BufBinding *b = &bufs[offset_idx + bi];
                if (!b->supported || b->mtl_buf == NULL || b->logical_len == 0u) continue;
                if (b->base_offset >= b->mtl_cap) continue;
                uint64_t avail = b->mtl_cap - b->base_offset;
                uint64_t span = (b->logical_len < avail) ? b->logical_len : avail;
                if (span == 0u) continue;

                uint64_t np = (span + 16383u) / 16384u;
                if (!b->persistent || !has_persistent_rset) {
                    dfm_m4_slot_track_buf(slot, b->mtl_buf);
                }
                __unsafe_unretained id<MTLBuffer> mbuf = (__bridge id<MTLBuffer>)b->mtl_buf;
                uint64_t buf_addr = (uint64_t)[mbuf gpuAddress] + b->base_offset;
                uint64_t sink_addr = ctx->prefault_sink_gpu_addr + ((uint64_t)(dispatched & 4095u) * 4u);

                M4PrefaultPagesParams pp;
                pp.num_pages = np;
                pp.pad0 = 0u;
                pp.pad1 = 0u;
                size_t poff = slot->params_used;
                memcpy(slot->params_ptr + poff, &pp, sizeof(pp));
                slot->params_used = poff + 16u;
                uint64_t paddr = slot->params_gpu_addr + (uint64_t)poff;

                [tbl setAddress:(MTLGPUAddress)buf_addr atIndex:0u];
                [tbl setAddress:(MTLGPUAddress)sink_addr atIndex:1u];
                [tbl setAddress:(MTLGPUAddress)paddr atIndex:2u];

                uint64_t gx = dfm_m4_ceil_div_u64(np, 256u);
                if (gx > 256u) gx = 256u;
                if (gx == 0u) gx = 1u;
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                total_pages += np;
                total_bytes += span;
                dispatched++;
            }

            [enc endEncoding];
            if (dispatched > 0u) {
                if (slot->alloc_count > 0u && slot->transient_rset != NULL) {
                    __unsafe_unretained id<MTLResidencySet> trset =
                        (__bridge id<MTLResidencySet>)slot->transient_rset;
                    uint32_t pos = 0u;
                    while (pos < slot->alloc_count) {
                        uint32_t chunk = slot->alloc_count - pos;
                        if (chunk > 64u) chunk = 64u;
                        __unsafe_unretained id<MTLAllocation> batch[64];
                        for (uint32_t k = 0u; k < chunk; k++) {
                            batch[k] = (__bridge id<MTLAllocation>)slot->allocs[pos + k];
                        }
                        [trset addAllocations:batch count:(NSUInteger)chunk];
                        pos += chunk;
                    }
                    [trset commit];
                    [cb useResidencySet:trset];
                }
                [cb endCommandBuffer];

                id<MTL4CommandBuffer> cbs[1] = { cb };
                [q commit:cbs count:1u];
                uint64_t sig = ++q4->signal_seq;
                [q signalEvent:ev value:sig];
                BOOL ok_wait = [ev waitUntilSignaledValue:sig timeoutMS:DFM_M4_WAIT_TIMEOUT_MS];
                if (!ok_wait) {
                    slot->tainted = 1;
                    st->first_failed_seq = st->last_valid_seq + 1u;
                    if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
                    return DFM_M4_E_GPU;
                }
                dfm_m4_slot_clear_transient(slot);
            } else {
                [cb endCommandBuffer];
            }
            offset_idx += batch_n;
        }

        if (out_pages) *out_pages = total_pages;
        if (out_bytes) *out_bytes = total_bytes;
        if (out_completed_seq) *out_completed_seq = st->last_valid_seq;
        return DFM_M4_OK;
    }
    return DFM_M4_E_UNSUPPORTED;
}
