#include <dlfcn.h>
#include <erl_nif.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Raw 2-arg user Mojo kernel signature (DarkFlameMaster.compile_mojo/2) */
typedef int32_t (*dfm_raw_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs
);

/* Unified compiler-generated CPU kernel function signatures */
typedef int32_t (*dfm_entry_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs,
    uint64_t cpu_ctx_addr,
    const int64_t *dims_ptr,
    int64_t num_dims
);
typedef int32_t (*dfm_range_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs,
    int64_t start_idx,
    int64_t end_idx,
    uint64_t cpu_ctx_addr,
    const int64_t *dims_ptr,
    int64_t num_dims
);

/* Persistent CPU/GPU runtime function signatures (exported by runtime shared lib) */
typedef uint64_t (*dfm_cpu_ctx_create_fn)(void);
typedef int32_t (*dfm_cpu_ctx_destroy_fn)(uint64_t ctx_addr);

typedef int32_t (*dfm_gpu_device_count_fn)(void);
typedef uint64_t (*dfm_gpu_ctx_create_fn)(int32_t device_id);
typedef int32_t (*dfm_gpu_ctx_info_fn)(
    uint64_t ctx_addr,
    char *out_name,
    int64_t name_cap,
    char *out_api,
    int64_t api_cap,
    int32_t *out_id
);
typedef int32_t (*dfm_gpu_ctx_destroy_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_ctx_sync_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_mem_info_fn)(uint64_t ctx_addr, int64_t *out_free, int64_t *out_total);
typedef uint64_t (*dfm_gpu_buf_alloc_fn)(uint64_t ctx_addr, int64_t nbytes);
typedef uint64_t (*dfm_gpu_buf_wrap_host_fn)(uint64_t ctx_addr, uint64_t host_ptr, int64_t nbytes);
typedef uint64_t (*dfm_gpu_buf_from_host_fn)(uint64_t ctx_addr, uint64_t host_ptr, int64_t nbytes);
typedef int32_t (*dfm_gpu_buf_upload_fn)(
    uint64_t ctx_addr,
    uint64_t buf_addr,
    uint64_t host_ptr,
    int64_t nbytes,
    int32_t do_sync
);
typedef int32_t (*dfm_gpu_buf_to_host_fn)(
    uint64_t ctx_addr,
    uint64_t buf_addr,
    uint64_t host_ptr,
    int64_t nbytes
);
typedef int32_t (*dfm_gpu_buf_destroy_fn)(uint64_t buf_addr);

/* Unified compiled GPU graph kernel function signatures */
typedef uint64_t (*dfm_gpu_init_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_exec_fn)(
    uint64_t ctx_addr,
    uint64_t state_addr,
    uint64_t scratch_addr,
    const uint64_t *dev_ins,
    const uint64_t *dev_outs,
    const int64_t *dims_ptr,
    int64_t num_dims,
    int32_t do_sync
);
typedef int32_t (*dfm_gpu_destroy_fn)(uint64_t state_addr);

typedef enum {
    DFM_ABI_RAW = 0,
    DFM_ABI_ENTRY = 1,
    DFM_ABI_RANGE = 2
} DfmKernelAbi;

typedef struct {
    void *dl_handle;
    void *fn_ptr;
    DfmKernelAbi abi_kind;
} DfmKernel;

typedef struct {
    void *rt_handle;
    uint64_t ctx_addr;
    dfm_cpu_ctx_destroy_fn ctx_destroy;
} DfmCpuCtx;

#define DFM_GPU_POOL_MAX_ENTRIES 128

typedef struct {
    uint64_t buf_addr;
    void *host_mem;
    int64_t alloc_bytes;
} PooledGpuBuf;

typedef struct DfmGpuCtx DfmGpuCtx;

typedef struct DfmGpuBacking {
    DfmGpuCtx *ctx;
    uint64_t buf_addr;
    void *host_mem;
    int64_t nbytes;
    int64_t alloc_bytes;
    uint64_t last_used_seq;
    _Atomic int32_t refcount;
    struct DfmGpuBacking *next;
} DfmGpuBacking;

struct DfmGpuCtx {
    void *rt_handle;
    uint64_t ctx_addr;

    /* exec_lock: Dirty NIFs only (GPU stream, pool, pending_retire, scratch, sync). */
    pthread_mutex_t exec_lock;
    /* retire_lock: < 50 ns critical sections only (dtor retired list, backing pin/detach). */
    pthread_mutex_t retire_lock;

    dfm_gpu_ctx_destroy_fn ctx_destroy;
    dfm_gpu_ctx_sync_fn ctx_sync;
    dfm_gpu_mem_info_fn mem_info;
    dfm_gpu_buf_alloc_fn buf_alloc;
    dfm_gpu_buf_wrap_host_fn buf_wrap_host;
    dfm_gpu_buf_from_host_fn buf_from_host;
    dfm_gpu_buf_upload_fn buf_upload;
    dfm_gpu_buf_to_host_fn buf_to_host;
    dfm_gpu_buf_destroy_fn buf_destroy;

    int32_t device_id;
    char device_name[128];
    char device_api[32];

    int unified_mem;
    int64_t page_size;
    int64_t total_vram;
    _Atomic int64_t memory_limit;
    _Atomic int64_t cache_limit;

    int pending_async;
    uint64_t submitted_seq;
    uint64_t completed_seq;

    /* Shared ctx-level device scratch arena (all mutations guarded by exec_lock). */
    uint64_t scratch_addr;
    _Atomic int64_t scratch_bytes;

    /* Ready-to-reuse idle buffers (all have last_used_seq <= completed_seq). */
    PooledGpuBuf pool[DFM_GPU_POOL_MAX_ENTRIES];
    int pool_count;
    int64_t pool_bytes;

    /* Buffers whose BEAM refs hit 0 while still in-flight on the GPU stream. */
    DfmGpuBacking *pending_retire;
    int64_t pending_retire_bytes;

    /* Retired list populated by non-blocking dtor under retire_lock. */
    DfmGpuBacking *retired;

    /* Atomic telemetry counters (read lock-free). */
    _Atomic int64_t live_bytes;
    _Atomic int64_t retired_bytes;
    _Atomic int64_t peak_bytes;
    _Atomic uint64_t alloc_seq;
};

typedef struct {
    DfmGpuCtx *ctx;
    DfmGpuBacking *backing; /* NULL once explicitly deallocated or freed */
    int64_t nbytes;
} DfmGpuBuf;

typedef struct {
    DfmGpuCtx *ctx;
    DfmGpuBacking *backing; /* Keeps DfmGpuBacking alive for zero-copy to_binary */
} DfmGpuBinPin;

typedef struct {
    DfmGpuCtx *ctx;
    void *dl_handle;
    uint64_t state_addr;
    dfm_gpu_exec_fn exec_fn;
    dfm_gpu_destroy_fn destroy_fn;
} DfmGpuKernel;

static ErlNifResourceType *DFM_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_CPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BIN_PIN_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_KERNEL_TYPE = NULL;

static void update_peak_bytes(DfmGpuCtx *c, int64_t current) {
    int64_t prev = atomic_load_explicit(&c->peak_bytes, memory_order_relaxed);
    while (current > prev) {
        if (atomic_compare_exchange_weak_explicit(
                &c->peak_bytes, &prev, current, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static int64_t add_sat_i64(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) {
        return INT64_MAX;
    }
    return a + b;
}

/* Fine-grained segregated size class: 8 linear sub-buckets per power-of-2 (<= 12.5% waste). */
static int64_t quantize_alloc_bytes(const DfmGpuCtx *c, int64_t nbytes) {
    int64_t min_unit = (c->unified_mem && c->page_size > 0) ? c->page_size : 256;
    int64_t sz = nbytes > 0 ? nbytes : 1;
    if (sz <= min_unit * 8) {
        return ((sz + min_unit - 1) / min_unit) * min_unit;
    }
    uint64_t u = (uint64_t)sz;
    int msb = 63 - __builtin_clzll(u);
    int shift = msb - 3;
    int64_t gran = (shift > 0 && shift < 62) ? (int64_t)((uint64_t)1 << shift) : min_unit;
    if (gran < min_unit) {
        gran = min_unit;
    }
    if (sz > INT64_MAX - gran) {
        return sz;
    }
    return ((sz + gran - 1) / gran) * gran;
}

/* Must be called with c->exec_lock held. */
static int32_t gpu_sync_locked(DfmGpuCtx *c) {
    if (c->ctx_addr == 0 || c->ctx_sync == NULL) {
        return 0;
    }
    int32_t rc = c->ctx_sync(c->ctx_addr);
    if (rc == 0) {
        c->completed_seq = c->submitted_seq;
        c->pending_async = 0;
    }
    return rc;
}

/* Must be called with c->exec_lock held. */
static void destroy_gpu_buf_raw_locked(DfmGpuCtx *c, uint64_t buf_addr, void *host_mem, int must_sync) {
    if (must_sync && c->pending_async) {
        gpu_sync_locked(c);
    }
    if (buf_addr != 0 && c->buf_destroy != NULL) {
        c->buf_destroy(buf_addr);
    }
    if (host_mem != NULL) {
        free(host_mem);
    }
}

/* Must be called with c->exec_lock held. Buffer must already be idle on GPU. */
static void pool_push_idle_locked(DfmGpuCtx *c, uint64_t buf_addr, void *host_mem, int64_t alloc_bytes) {
    if (buf_addr == 0) {
        if (host_mem != NULL) {
            free(host_mem);
        }
        return;
    }
    int64_t cl = atomic_load_explicit(&c->cache_limit, memory_order_relaxed);
    if (c->ctx_addr != 0 &&
        c->pool_count < DFM_GPU_POOL_MAX_ENTRIES &&
        c->pool_bytes + alloc_bytes <= cl) {
        c->pool[c->pool_count].buf_addr = buf_addr;
        c->pool[c->pool_count].host_mem = host_mem;
        c->pool[c->pool_count].alloc_bytes = alloc_bytes;
        c->pool_count++;
        c->pool_bytes += alloc_bytes;
    } else {
        destroy_gpu_buf_raw_locked(c, buf_addr, host_mem, 0);
    }
}

/* Must be called with c->exec_lock held. */
static void flush_pool_locked(DfmGpuCtx *c) {
    for (int i = 0; i < c->pool_count; i++) {
        destroy_gpu_buf_raw_locked(c, c->pool[i].buf_addr, c->pool[i].host_mem, 0);
    }
    c->pool_count = 0;
    c->pool_bytes = 0;
}

/* Must be called with c->exec_lock held. */
static void trim_pool_to_limit_locked(DfmGpuCtx *c) {
    int64_t cl = atomic_load_explicit(&c->cache_limit, memory_order_relaxed);
    while (c->pool_count > 0 && c->pool_bytes > cl) {
        int idx = 0;
        destroy_gpu_buf_raw_locked(c, c->pool[idx].buf_addr, c->pool[idx].host_mem, 0);
        c->pool_bytes -= c->pool[idx].alloc_bytes;
        c->pool[idx] = c->pool[c->pool_count - 1];
        c->pool_count--;
    }
}

/* Must be called with c->exec_lock held. */
static void free_scratch_locked(DfmGpuCtx *c) {
    if (c->scratch_addr != 0) {
        destroy_gpu_buf_raw_locked(c, c->scratch_addr, NULL, 1);
        c->scratch_addr = 0;
        atomic_store_explicit(&c->scratch_bytes, 0, memory_order_relaxed);
    }
}

/*
 * Must be called with c->exec_lock held.
 * Drains c->retired (populated by non-blocking dtors) and c->pending_retire.
 * If force_sync != 0 and any buffer is still in-flight on the GPU, synchronizes once.
 */
static void drain_retired_locked(DfmGpuCtx *c, int force_sync) {
    DfmGpuBacking *incoming = NULL;
    pthread_mutex_lock(&c->retire_lock);
    incoming = c->retired;
    c->retired = NULL;
    pthread_mutex_unlock(&c->retire_lock);

    /* Merge existing pending_retire + newly retired lists. */
    DfmGpuBacking *work = c->pending_retire;
    c->pending_retire = NULL;
    c->pending_retire_bytes = 0;

    if (incoming != NULL) {
        DfmGpuBacking *tail = incoming;
        int64_t inc_bytes = 0;
        while (tail != NULL) {
            inc_bytes += tail->alloc_bytes;
            if (tail->next == NULL) {
                tail->next = work;
                break;
            }
            tail = tail->next;
        }
        atomic_fetch_sub_explicit(&c->retired_bytes, inc_bytes, memory_order_relaxed);
        work = incoming;
    }

    if (force_sync && work != NULL && c->pending_async) {
        gpu_sync_locked(c);
    }

    DfmGpuBacking *still_pending = NULL;
    int64_t still_pending_bytes = 0;

    while (work != NULL) {
        DfmGpuBacking *b = work;
        work = work->next;
        b->next = NULL;

        if (b->last_used_seq > c->completed_seq) {
            if (force_sync) {
                gpu_sync_locked(c);
            }
        }

        if (b->last_used_seq > c->completed_seq) {
            b->next = still_pending;
            still_pending = b;
            still_pending_bytes += b->alloc_bytes;
        } else {
            pool_push_idle_locked(c, b->buf_addr, b->host_mem, b->alloc_bytes);
            free(b);
        }
    }

    c->pending_retire = still_pending;
    c->pending_retire_bytes = still_pending_bytes;
}

/* Must be called with c->retire_lock held! Non-blocking (< 50 ns). */
static void backing_unref_locked(DfmGpuCtx *c, DfmGpuBacking *backing) {
    if (!backing) {
        return;
    }
    int32_t prev = atomic_fetch_sub_explicit(&backing->refcount, 1, memory_order_acq_rel);
    if (prev == 1) {
        backing->next = c->retired;
        c->retired = backing;
        atomic_fetch_sub_explicit(&c->live_bytes, backing->alloc_bytes, memory_order_relaxed);
        atomic_fetch_add_explicit(&c->retired_bytes, backing->alloc_bytes, memory_order_relaxed);
    }
}

/* Must be called with c->exec_lock held. */
static int64_t tracked_total_bytes_locked(DfmGpuCtx *c) {
    int64_t live = atomic_load_explicit(&c->live_bytes, memory_order_relaxed);
    int64_t ret = atomic_load_explicit(&c->retired_bytes, memory_order_relaxed);
    int64_t scr = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    return live + ret + c->pending_retire_bytes + c->pool_bytes + scr;
}

/*
 * Must be called with c->exec_lock held.
 * Acquires a ready GPU buffer (idle on GPU) using segregated size-class best-fit matching.
 * Performs local reclaim (drain + sync + pool/scratch flush) if needed before failing.
 */
static uint64_t pool_acquire_buf_locked(
    DfmGpuCtx *c,
    int64_t nbytes,
    int64_t reserved_extra,
    int allow_free_scratch,
    void **out_host_mem,
    int64_t *out_alloc_bytes,
    int *out_oom_hard
) {
    int64_t ab = quantize_alloc_bytes(c, nbytes);
    *out_host_mem = NULL;
    *out_alloc_bytes = ab;
    if (out_oom_hard) {
        *out_oom_hard = 0;
    }

    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && ab > mem_limit) {
        if (out_oom_hard) {
            *out_oom_hard = 1;
        }
        return 0;
    }

    /* Fast path: drain any ready retired buffers (no sync). */
    drain_retired_locked(c, 0);

    /* Best-fit search in ready pool: ab <= pool[i].alloc_bytes <= ab + ab/4. */
    int64_t max_acceptable = add_sat_i64(ab, ab / 4);
    int best_idx = -1;
    int64_t best_size = INT64_MAX;
    for (int i = 0; i < c->pool_count; i++) {
        int64_t pb = c->pool[i].alloc_bytes;
        if (pb >= ab && pb <= max_acceptable && pb < best_size) {
            best_idx = i;
            best_size = pb;
            if (pb == ab) {
                break;
            }
        }
    }

    if (best_idx >= 0) {
        uint64_t addr = c->pool[best_idx].buf_addr;
        void *hmem = c->pool[best_idx].host_mem;
        int64_t actual_ab = c->pool[best_idx].alloc_bytes;
        c->pool_bytes -= actual_ab;
        c->pool[best_idx] = c->pool[c->pool_count - 1];
        c->pool_count--;
        *out_host_mem = hmem;
        *out_alloc_bytes = actual_ab;
        return addr;
    }

    /* Enforce soft memory limit: reclaim retired/pool/(idle scratch) before fresh VRAM alloc. */
    if (mem_limit > 0 && tracked_total_bytes_locked(c) + reserved_extra + ab > mem_limit) {
        drain_retired_locked(c, 1);
        for (int i = 0; i < c->pool_count; i++) {
            int64_t pb = c->pool[i].alloc_bytes;
            if (pb >= ab && pb <= max_acceptable) {
                uint64_t addr = c->pool[i].buf_addr;
                void *hmem = c->pool[i].host_mem;
                c->pool_bytes -= pb;
                c->pool[i] = c->pool[c->pool_count - 1];
                c->pool_count--;
                *out_host_mem = hmem;
                *out_alloc_bytes = pb;
                return addr;
            }
        }
        flush_pool_locked(c);
        if (allow_free_scratch && tracked_total_bytes_locked(c) + reserved_extra + ab > mem_limit) {
            free_scratch_locked(c);
        }
        if (tracked_total_bytes_locked(c) + reserved_extra + ab > mem_limit) {
            return 0;
        }
    }

    /* Fresh allocation with one local-reclaim OOM retry if driver refuses. */
    for (int attempt = 0; attempt < 2; attempt++) {
        if (c->unified_mem && c->buf_wrap_host != NULL) {
            void *mem = NULL;
            if (posix_memalign(&mem, (size_t)c->page_size, (size_t)ab) == 0 && mem != NULL) {
                uint64_t addr = c->buf_wrap_host(c->ctx_addr, (uint64_t)(uintptr_t)mem, ab);
                if (addr != 0) {
                    *out_host_mem = mem;
                    *out_alloc_bytes = ab;
                    return addr;
                }
                free(mem);
            }
        } else {
            uint64_t addr = c->buf_alloc(c->ctx_addr, ab);
            if (addr != 0) {
                *out_host_mem = NULL;
                *out_alloc_bytes = ab;
                return addr;
            }
        }

        if (attempt == 0) {
            drain_retired_locked(c, 1);
            flush_pool_locked(c);
            if (allow_free_scratch) {
                free_scratch_locked(c);
            }
        }
    }

    return 0;
}

/* Must be called with c->exec_lock held. Ensures shared ctx scratch arena >= needed. */
static int ensure_scratch_locked(DfmGpuCtx *c, int64_t needed_bytes, int64_t reserved_extra, int *out_oom_hard) {
    if (out_oom_hard) {
        *out_oom_hard = 0;
    }
    if (needed_bytes <= 0) {
        return 0;
    }
    if (c->scratch_addr != 0 &&
        atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed) >= needed_bytes) {
        return 0;
    }

    int64_t target = quantize_alloc_bytes(c, needed_bytes);
    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && target > mem_limit) {
        if (out_oom_hard) {
            *out_oom_hard = 1;
        }
        return -1;
    }

    /* Sync before freeing old scratch so no in-flight async stage references it. */
    free_scratch_locked(c);

    if (mem_limit > 0 && tracked_total_bytes_locked(c) + reserved_extra + target > mem_limit) {
        drain_retired_locked(c, 1);
        flush_pool_locked(c);
        if (tracked_total_bytes_locked(c) + reserved_extra + target > mem_limit) {
            return -1;
        }
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        uint64_t addr = c->buf_alloc(c->ctx_addr, target);
        if (addr != 0) {
            c->scratch_addr = addr;
            atomic_store_explicit(&c->scratch_bytes, target, memory_order_relaxed);
            int64_t cur = atomic_load_explicit(&c->live_bytes, memory_order_relaxed) + target;
            update_peak_bytes(c, cur);
            return 0;
        }
        if (attempt == 0) {
            drain_retired_locked(c, 1);
            flush_pool_locked(c);
        }
    }
    return -1;
}

/* Creates a DfmGpuBacking owned by caller (refcount = 1) and increments live_bytes. */
static DfmGpuBacking *make_backing(
    DfmGpuCtx *c,
    uint64_t buf_addr,
    void *host_mem,
    int64_t nbytes,
    int64_t alloc_bytes,
    uint64_t seq
) {
    DfmGpuBacking *bk = (DfmGpuBacking *)calloc(1, sizeof(DfmGpuBacking));
    if (!bk) {
        return NULL;
    }
    bk->ctx = c;
    bk->buf_addr = buf_addr;
    bk->host_mem = host_mem;
    bk->nbytes = nbytes;
    bk->alloc_bytes = alloc_bytes;
    bk->last_used_seq = seq;
    atomic_init(&bk->refcount, 1);
    bk->next = NULL;

    int64_t live = atomic_fetch_add_explicit(&c->live_bytes, alloc_bytes, memory_order_relaxed) + alloc_bytes;
    int64_t scr = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->alloc_seq, 1, memory_order_relaxed);
    update_peak_bytes(c, live + scr);
    return bk;
}

/* ---------------- Resource Destructors ---------------- */

static void dfm_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmKernel *k = (DfmKernel *)obj;
    if (k->dl_handle != NULL) {
        dlclose(k->dl_handle);
        k->dl_handle = NULL;
        k->fn_ptr = NULL;
    }
}

static void dfm_cpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmCpuCtx *c = (DfmCpuCtx *)obj;
    if (c->ctx_addr != 0 && c->ctx_destroy != NULL) {
        c->ctx_destroy(c->ctx_addr);
        c->ctx_addr = 0;
    }
    if (c->rt_handle != NULL) {
        dlclose(c->rt_handle);
        c->rt_handle = NULL;
    }
}

static void dfm_gpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuCtx *c = (DfmGpuCtx *)obj;
    pthread_mutex_lock(&c->exec_lock);
    gpu_sync_locked(c);
    drain_retired_locked(c, 1);
    flush_pool_locked(c);
    free_scratch_locked(c);
    if (c->ctx_addr != 0 && c->ctx_destroy != NULL) {
        c->ctx_destroy(c->ctx_addr);
        c->ctx_addr = 0;
    }
    pthread_mutex_unlock(&c->exec_lock);
    pthread_mutex_destroy(&c->exec_lock);
    pthread_mutex_destroy(&c->retire_lock);
    if (c->rt_handle != NULL) {
        dlclose(c->rt_handle);
        c->rt_handle = NULL;
    }
}

/* Non-blocking normal-scheduler GC dtor: < 50 ns, zero GPU driver calls. */
static void dfm_gpu_buf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuBuf *b = (DfmGpuBuf *)obj;
    DfmGpuCtx *c = b->ctx;
    if (c != NULL) {
        pthread_mutex_lock(&c->retire_lock);
        DfmGpuBacking *bk = b->backing;
        b->backing = NULL;
        if (bk != NULL) {
            backing_unref_locked(c, bk);
        }
        pthread_mutex_unlock(&c->retire_lock);
        enif_release_resource(c);
        b->ctx = NULL;
    }
}

/* Non-blocking normal-scheduler GC dtor for zero-copy to_binary pins. */
static void dfm_gpu_bin_pin_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuBinPin *p = (DfmGpuBinPin *)obj;
    DfmGpuCtx *c = p->ctx;
    if (c != NULL) {
        pthread_mutex_lock(&c->retire_lock);
        DfmGpuBacking *bk = p->backing;
        p->backing = NULL;
        if (bk != NULL) {
            backing_unref_locked(c, bk);
        }
        pthread_mutex_unlock(&c->retire_lock);
        enif_release_resource(c);
        p->ctx = NULL;
    }
}

static void dfm_gpu_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuKernel *k = (DfmGpuKernel *)obj;
    if (k->ctx != NULL) {
        pthread_mutex_lock(&k->ctx->exec_lock);
        if (k->ctx->pending_async) {
            gpu_sync_locked(k->ctx);
        }
        if (k->state_addr != 0 && k->destroy_fn != NULL) {
            k->destroy_fn(k->state_addr);
            k->state_addr = 0;
        }
        pthread_mutex_unlock(&k->ctx->exec_lock);
    }
    if (k->dl_handle != NULL) {
        dlclose(k->dl_handle);
        k->dl_handle = NULL;
    }
    if (k->ctx != NULL) {
        enif_release_resource(k->ctx);
        k->ctx = NULL;
    }
}

static int on_load(ErlNifEnv *env, void **priv_data, ERL_NIF_TERM load_info) {
    (void)priv_data;
    (void)load_info;
    ErlNifResourceFlags flags = ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER;

    DFM_KERNEL_TYPE = enif_open_resource_type(env, NULL, "dfm_kernel", dfm_kernel_dtor, flags, NULL);
    DFM_CPU_CTX_TYPE = enif_open_resource_type(env, NULL, "dfm_cpu_ctx", dfm_cpu_ctx_dtor, flags, NULL);
    DFM_GPU_CTX_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_ctx", dfm_gpu_ctx_dtor, flags, NULL);
    DFM_GPU_BUF_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_buf", dfm_gpu_buf_dtor, flags, NULL);
    DFM_GPU_BIN_PIN_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_bin_pin", dfm_gpu_bin_pin_dtor, flags, NULL);
    DFM_GPU_KERNEL_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_kernel", dfm_gpu_kernel_dtor, flags, NULL);

    if (!DFM_KERNEL_TYPE || !DFM_CPU_CTX_TYPE || !DFM_GPU_CTX_TYPE ||
        !DFM_GPU_BUF_TYPE || !DFM_GPU_BIN_PIN_TYPE || !DFM_GPU_KERNEL_TYPE) {
        return -1;
    }
    return 0;
}

/* ---------------- Common Term Helpers ---------------- */

static ERL_NIF_TERM make_cstr_binary(ErlNifEnv *env, const char *s) {
    size_t len = s ? strlen(s) : 0;
    ERL_NIF_TERM bin_term;
    unsigned char *buf = enif_make_new_binary(env, len, &bin_term);
    if (buf && len > 0) {
        memcpy(buf, s, len);
    }
    return bin_term;
}

static ERL_NIF_TERM make_error_binary(ErlNifEnv *env, const char *msg) {
    return enif_make_tuple2(env, enif_make_atom(env, "error"), make_cstr_binary(env, msg));
}

static ERL_NIF_TERM make_oom_error(ErlNifEnv *env, int is_hard, int64_t needed_bytes) {
    ERL_NIF_TERM tag = enif_make_atom(env, is_hard ? "oom_hard" : "oom_retry");
    ERL_NIF_TERM inner = enif_make_tuple2(env, tag, enif_make_int64(env, needed_bytes));
    return enif_make_tuple2(env, enif_make_atom(env, "error"), inner);
}

static char *bin_to_cstr(const ErlNifBinary *bin) {
    char *s = (char *)malloc(bin->size + 1);
    if (!s) {
        return NULL;
    }
    if (bin->size > 0 && bin->data != NULL) {
        memcpy(s, bin->data, bin->size);
    }
    s[bin->size] = '\0';
    return s;
}

/* Parses dims_tuple (e.g. {} or {17, 64}) into stack/heap int64 array; validates every dim >= 1. */
static int parse_dims_tuple(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    int64_t *stack_buf,
    int stack_cap,
    int64_t **out_ptr,
    int64_t *out_len
) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    if (!enif_get_tuple(env, term, &arity, &elems)) {
        return -1;
    }
    if (arity == 0) {
        *out_ptr = NULL;
        *out_len = 0;
        return 0;
    }
    int64_t *buf = stack_buf;
    if (arity > stack_cap) {
        buf = (int64_t *)malloc((size_t)arity * sizeof(int64_t));
        if (!buf) {
            return -2;
        }
    }
    for (int i = 0; i < arity; i++) {
        ErlNifSInt64 v = 0;
        if (!enif_get_int64(env, elems[i], &v) || v < 1) {
            if (buf != stack_buf) {
                free(buf);
            }
            return -1;
        }
        buf[i] = (int64_t)v;
    }
    *out_ptr = buf;
    *out_len = (int64_t)arity;
    return 0;
}

static int get_optional_cpu_ctx_addr(ErlNifEnv *env, ERL_NIF_TERM term, uint64_t *out_addr) {
    if (enif_is_atom(env, term)) {
        char atom_buf[16];
        if (enif_get_atom(env, term, atom_buf, sizeof(atom_buf), ERL_NIF_LATIN1) &&
            strcmp(atom_buf, "nil") == 0) {
            *out_addr = 0;
            return 1;
        }
        return 0;
    }
    DfmCpuCtx *ctx = NULL;
    if (enif_get_resource(env, term, DFM_CPU_CTX_TYPE, (void **)&ctx) && ctx != NULL && ctx->ctx_addr != 0) {
        *out_addr = ctx->ctx_addr;
        return 1;
    }
    return 0;
}

/* ---------------- CPU Runtime & Kernel NIFs ---------------- */

static ERL_NIF_TERM nif_cpu_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argc;
    (void)argv;
    long count = sysconf(_SC_NPROCESSORS_ONLN);
    if (count < 1) {
        count = 1;
    }
    return enif_make_int64(env, (int64_t)count);
}

static ERL_NIF_TERM nif_cpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin)) {
        return enif_make_badarg(env);
    }
    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *rt = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!rt) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "failed to dlopen CPU runtime");
    }

    dfm_cpu_ctx_create_fn ctx_create = (dfm_cpu_ctx_create_fn)dlsym(rt, "dfm_cpu_ctx_create");
    dfm_cpu_ctx_destroy_fn ctx_destroy = (dfm_cpu_ctx_destroy_fn)dlsym(rt, "dfm_cpu_ctx_destroy");
    if (!ctx_create || !ctx_destroy) {
        dlclose(rt);
        return make_error_binary(env, "missing dfm_cpu_ctx_create/destroy in runtime library");
    }

    uint64_t ctx_addr = ctx_create();
    if (ctx_addr == 0) {
        dlclose(rt);
        return make_error_binary(env, "failed to create persistent CPU DeviceContext");
    }

    DfmCpuCtx *c = (DfmCpuCtx *)enif_alloc_resource(DFM_CPU_CTX_TYPE, sizeof(DfmCpuCtx));
    if (!c) {
        ctx_destroy(ctx_addr);
        dlclose(rt);
        return make_error_binary(env, "out of memory");
    }
    c->rt_handle = rt;
    c->ctx_addr = ctx_addr;
    c->ctx_destroy = ctx_destroy;

    ERL_NIF_TERM term = enif_make_resource(env, c);
    enif_release_resource(c);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM nif_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) {
        return enif_make_badarg(env);
    }

    ErlNifBinary path_bin;
    ErlNifBinary sym_bin;
    char abi_atom[16];
    if (!enif_inspect_binary(env, argv[0], &path_bin) ||
        !enif_inspect_binary(env, argv[1], &sym_bin) ||
        !enif_get_atom(env, argv[2], abi_atom, sizeof(abi_atom), ERL_NIF_LATIN1)) {
        return enif_make_badarg(env);
    }

    DfmKernelAbi abi_kind;
    if (strcmp(abi_atom, "raw") == 0) {
        abi_kind = DFM_ABI_RAW;
    } else if (strcmp(abi_atom, "entry") == 0) {
        abi_kind = DFM_ABI_ENTRY;
    } else if (strcmp(abi_atom, "range") == 0) {
        abi_kind = DFM_ABI_RANGE;
    } else {
        return enif_make_badarg(env);
    }

    char *path = bin_to_cstr(&path_bin);
    char *sym = bin_to_cstr(&sym_bin);
    if (!path || !sym) {
        free(path);
        free(sym);
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char *err = dlerror();
        ERL_NIF_TERM res = make_error_binary(env, err ? err : "dlopen failed");
        free(path);
        free(sym);
        return res;
    }

    dlerror();
    void *fn_ptr = dlsym(handle, sym);
    const char *dlsym_err = dlerror();
    if (!fn_ptr || dlsym_err) {
        ERL_NIF_TERM res = make_error_binary(env, dlsym_err ? dlsym_err : "dlsym failed");
        dlclose(handle);
        free(path);
        free(sym);
        return res;
    }

    free(path);
    free(sym);

    DfmKernel *res_obj = (DfmKernel *)enif_alloc_resource(DFM_KERNEL_TYPE, sizeof(DfmKernel));
    if (!res_obj) {
        dlclose(handle);
        return make_error_binary(env, "failed to allocate kernel resource");
    }
    res_obj->dl_handle = handle;
    res_obj->fn_ptr = fn_ptr;
    res_obj->abi_kind = abi_kind;

    ERL_NIF_TERM res_term = enif_make_resource(env, res_obj);
    enif_release_resource(res_obj);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), res_term);
}

static int parse_inputs_and_outputs(
    ErlNifEnv *env,
    ERL_NIF_TERM inputs_list,
    ERL_NIF_TERM output_sizes_list,
    uint64_t **out_in_ptrs,
    unsigned *out_in_len,
    uint64_t **out_out_ptrs,
    ERL_NIF_TERM **out_out_terms,
    unsigned *out_out_len
) {
    unsigned in_len = 0;
    unsigned out_len = 0;
    if (!enif_get_list_length(env, inputs_list, &in_len) ||
        !enif_get_list_length(env, output_sizes_list, &out_len)) {
        return -1;
    }

    uint64_t *in_ptrs = (uint64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(uint64_t));
    uint64_t *out_ptrs = (uint64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(uint64_t));
    ERL_NIF_TERM *out_terms = (ERL_NIF_TERM *)calloc(out_len > 0 ? out_len : 1, sizeof(ERL_NIF_TERM));
    if (!in_ptrs || !out_ptrs || !out_terms) {
        free(in_ptrs);
        free(out_ptrs);
        free(out_terms);
        return -2;
    }

    ERL_NIF_TERM cur = inputs_list;
    ERL_NIF_TERM head;
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifBinary bin;
        if (!enif_inspect_binary(env, head, &bin)) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -1;
        }
        in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
    }

    cur = output_sizes_list;
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifUInt64 sz = 0;
        if (!enif_get_uint64(env, head, &sz)) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -1;
        }
        unsigned char *buf = enif_make_new_binary(env, (size_t)sz, &out_terms[j]);
        if (!buf && sz > 0) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -2;
        }
        out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    *out_in_ptrs = in_ptrs;
    *out_in_len = in_len;
    *out_out_ptrs = out_ptrs;
    *out_out_terms = out_terms;
    *out_out_len = out_len;
    return 0;
}

static ERL_NIF_TERM nif_invoke_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 5) {
        return enif_make_badarg(env);
    }

    uint64_t cpu_ctx_addr = 0;
    DfmKernel *k = NULL;
    if (!get_optional_cpu_ctx_addr(env, argv[0], &cpu_ctx_addr) ||
        !enif_get_resource(env, argv[1], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr ||
        (k->abi_kind != DFM_ABI_ENTRY && k->abi_kind != DFM_ABI_RAW)) {
        return enif_make_badarg(env);
    }

    int64_t dims_stack[16];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[4], dims_stack, 16, &dims_ptr, &num_dims);
    if (dims_rc == -1) {
        return enif_make_badarg(env);
    }
    if (dims_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    uint64_t *in_ptrs = NULL;
    uint64_t *out_ptrs = NULL;
    ERL_NIF_TERM *out_terms = NULL;
    unsigned in_len = 0, out_len = 0;

    int parse_rc = parse_inputs_and_outputs(
        env, argv[2], argv[3],
        &in_ptrs, &in_len, &out_ptrs, &out_terms, &out_len
    );
    if (parse_rc != 0) {
        if (dims_ptr && dims_ptr != dims_stack) {
            free(dims_ptr);
        }
        return parse_rc == -1 ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
    }

    int32_t rc = 0;
    if (k->abi_kind == DFM_ABI_RAW) {
        dfm_raw_fn fn = (dfm_raw_fn)k->fn_ptr;
        rc = fn(in_ptrs, out_ptrs);
    } else {
        dfm_entry_fn fn = (dfm_entry_fn)k->fn_ptr;
        rc = fn(in_ptrs, out_ptrs, cpu_ctx_addr, dims_ptr, num_dims);
    }

    ERL_NIF_TERM result;
    if (rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    if (dims_ptr && dims_ptr != dims_stack) {
        free(dims_ptr);
    }
    free(in_ptrs);
    free(out_ptrs);
    free(out_terms);
    return result;
}

typedef struct {
    dfm_range_fn fn;
    uint64_t cpu_ctx_addr;
    const uint64_t *inputs;
    const uint64_t *outputs;
    int64_t start_idx;
    int64_t end_idx;
    const int64_t *dims_ptr;
    int64_t num_dims;
    int32_t rc;
} RangeWorkerArg;

static void *range_worker_main(void *arg) {
    RangeWorkerArg *w = (RangeWorkerArg *)arg;
    w->rc = w->fn(
        w->inputs, w->outputs, w->start_idx, w->end_idx, w->cpu_ctx_addr, w->dims_ptr, w->num_dims
    );
    return NULL;
}

static ERL_NIF_TERM nif_invoke_parallel_range(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 7) {
        return enif_make_badarg(env);
    }

    uint64_t cpu_ctx_addr = 0;
    DfmKernel *k = NULL;
    ErlNifSInt64 total_items = 0;
    ErlNifSInt64 req_threads = 0;
    if (!get_optional_cpu_ctx_addr(env, argv[0], &cpu_ctx_addr) ||
        !enif_get_resource(env, argv[1], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr ||
        k->abi_kind != DFM_ABI_RANGE ||
        !enif_get_int64(env, argv[4], &total_items) ||
        !enif_get_int64(env, argv[5], &req_threads)) {
        return enif_make_badarg(env);
    }
    if (total_items < 0) {
        return enif_make_badarg(env);
    }

    int64_t dims_stack[16];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[6], dims_stack, 16, &dims_ptr, &num_dims);
    if (dims_rc == -1) {
        return enif_make_badarg(env);
    }
    if (dims_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    uint64_t *in_ptrs = NULL;
    uint64_t *out_ptrs = NULL;
    ERL_NIF_TERM *out_terms = NULL;
    unsigned in_len = 0, out_len = 0;

    int parse_rc = parse_inputs_and_outputs(
        env, argv[2], argv[3],
        &in_ptrs, &in_len, &out_ptrs, &out_terms, &out_len
    );
    if (parse_rc != 0) {
        if (dims_ptr && dims_ptr != dims_stack) {
            free(dims_ptr);
        }
        return parse_rc == -1 ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
    }

    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1) {
        ncpus = 1;
    }
    int64_t nthreads = req_threads > 0 ? req_threads : (int64_t)ncpus;
    if (nthreads > total_items) {
        nthreads = total_items;
    }
    if (nthreads < 1) {
        nthreads = 1;
    }
    if (nthreads > 128) {
        nthreads = 128;
    }

    dfm_range_fn fn = (dfm_range_fn)k->fn_ptr;
    int32_t rc = 0;

    if (total_items == 0) {
        rc = 0;
    } else if (nthreads == 1 || total_items < 16384) {
        rc = fn(in_ptrs, out_ptrs, 0, (int64_t)total_items, cpu_ctx_addr, dims_ptr, num_dims);
    } else {
        pthread_t threads[128];
        RangeWorkerArg args[128];
        int64_t base = (int64_t)total_items / nthreads;
        int64_t rem = (int64_t)total_items % nthreads;
        int64_t offset = 0;

        for (int64_t t = 0; t < nthreads; t++) {
            int64_t chunk = base + (t < rem ? 1 : 0);
            args[t].fn = fn;
            args[t].cpu_ctx_addr = cpu_ctx_addr;
            args[t].inputs = in_ptrs;
            args[t].outputs = out_ptrs;
            args[t].start_idx = offset;
            args[t].end_idx = offset + chunk;
            args[t].dims_ptr = dims_ptr;
            args[t].num_dims = num_dims;
            args[t].rc = 0;
            offset += chunk;
        }

        int64_t spawned = 0;
        for (int64_t t = 1; t < nthreads; t++) {
            if (pthread_create(&threads[t], NULL, range_worker_main, &args[t]) != 0) {
                for (int64_t u = t; u < nthreads; u++) {
                    args[u].rc = fn(
                        in_ptrs, out_ptrs, args[u].start_idx, args[u].end_idx, cpu_ctx_addr, dims_ptr, num_dims
                    );
                }
                break;
            }
            spawned = t;
        }

        args[0].rc = fn(in_ptrs, out_ptrs, args[0].start_idx, args[0].end_idx, cpu_ctx_addr, dims_ptr, num_dims);

        for (int64_t t = 1; t <= spawned; t++) {
            pthread_join(threads[t], NULL);
        }

        for (int64_t t = 0; t < nthreads; t++) {
            if (args[t].rc != 0) {
                rc = args[t].rc;
                break;
            }
        }
    }

    ERL_NIF_TERM result;
    if (rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    if (dims_ptr && dims_ptr != dims_stack) {
        free(dims_ptr);
    }
    free(in_ptrs);
    free(out_ptrs);
    free(out_terms);
    return result;
}

/* ---------------- Persistent GPU Runtime & Resource NIFs ---------------- */

static ERL_NIF_TERM nif_gpu_device_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin)) {
        return enif_make_badarg(env);
    }
    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *rt = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!rt) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "failed to dlopen GPU runtime");
    }

    dfm_gpu_device_count_fn count_fn = (dfm_gpu_device_count_fn)dlsym(rt, "dfm_gpu_device_count");
    if (!count_fn) {
        dlclose(rt);
        return make_error_binary(env, "missing dfm_gpu_device_count symbol in GPU runtime library");
    }

    int32_t count = count_fn();
    dlclose(rt);
    if (count < 0) {
        count = 0;
    }
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, count));
}

static ERL_NIF_TERM nif_gpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    ErlNifBinary path_bin;
    int device_id = 0;
    if (!enif_inspect_binary(env, argv[0], &path_bin) ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0) {
        return enif_make_badarg(env);
    }
    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *rt = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!rt) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "failed to dlopen GPU runtime");
    }

    dfm_gpu_ctx_create_fn ctx_create = (dfm_gpu_ctx_create_fn)dlsym(rt, "dfm_gpu_ctx_create");
    dfm_gpu_ctx_info_fn ctx_info = (dfm_gpu_ctx_info_fn)dlsym(rt, "dfm_gpu_ctx_info");
    dfm_gpu_ctx_destroy_fn ctx_destroy = (dfm_gpu_ctx_destroy_fn)dlsym(rt, "dfm_gpu_ctx_destroy");
    dfm_gpu_ctx_sync_fn ctx_sync = (dfm_gpu_ctx_sync_fn)dlsym(rt, "dfm_gpu_ctx_sync");
    dfm_gpu_mem_info_fn mem_info = (dfm_gpu_mem_info_fn)dlsym(rt, "dfm_gpu_mem_info");
    dfm_gpu_buf_alloc_fn buf_alloc = (dfm_gpu_buf_alloc_fn)dlsym(rt, "dfm_gpu_buf_alloc");
    dfm_gpu_buf_wrap_host_fn buf_wrap_host = (dfm_gpu_buf_wrap_host_fn)dlsym(rt, "dfm_gpu_buf_wrap_host");
    dfm_gpu_buf_from_host_fn buf_from_host = (dfm_gpu_buf_from_host_fn)dlsym(rt, "dfm_gpu_buf_from_host");
    dfm_gpu_buf_upload_fn buf_upload = (dfm_gpu_buf_upload_fn)dlsym(rt, "dfm_gpu_buf_upload");
    dfm_gpu_buf_to_host_fn buf_to_host = (dfm_gpu_buf_to_host_fn)dlsym(rt, "dfm_gpu_buf_to_host");
    dfm_gpu_buf_destroy_fn buf_destroy = (dfm_gpu_buf_destroy_fn)dlsym(rt, "dfm_gpu_buf_destroy");

    if (!ctx_create || !ctx_destroy || !ctx_sync || !buf_alloc || !buf_from_host || !buf_upload || !buf_to_host || !buf_destroy) {
        dlclose(rt);
        return make_error_binary(env, "missing required symbols in GPU runtime library");
    }

    uint64_t ctx_addr = ctx_create((int32_t)device_id);
    if (ctx_addr == 0) {
        dlclose(rt);
        char msg[128];
        snprintf(msg, sizeof(msg), "failed to create GPU DeviceContext for device %d", device_id);
        return make_error_binary(env, msg);
    }

    DfmGpuCtx *c = (DfmGpuCtx *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuCtx));
    if (!c) {
        ctx_destroy(ctx_addr);
        dlclose(rt);
        return make_error_binary(env, "out of memory");
    }

    memset(c, 0, sizeof(DfmGpuCtx));
    c->rt_handle = rt;
    c->ctx_addr = ctx_addr;
    c->device_id = (int32_t)device_id;
    snprintf(c->device_name, sizeof(c->device_name), "gpu:%d", device_id);
    snprintf(c->device_api, sizeof(c->device_api), "unknown");
    if (ctx_info != NULL) {
        int32_t reported_id = (int32_t)device_id;
        if (ctx_info(ctx_addr, c->device_name, (int64_t)sizeof(c->device_name),
                     c->device_api, (int64_t)sizeof(c->device_api), &reported_id) == 0) {
            c->device_name[sizeof(c->device_name) - 1] = '\0';
            c->device_api[sizeof(c->device_api) - 1] = '\0';
            if (reported_id >= 0) {
                c->device_id = reported_id;
            }
        }
    }
    pthread_mutex_init(&c->exec_lock, NULL);
    pthread_mutex_init(&c->retire_lock, NULL);
    c->ctx_destroy = ctx_destroy;
    c->ctx_sync = ctx_sync;
    c->mem_info = mem_info;
    c->buf_alloc = buf_alloc;
    c->buf_wrap_host = buf_wrap_host;
    c->buf_from_host = buf_from_host;
    c->buf_upload = buf_upload;
    c->buf_to_host = buf_to_host;
    c->buf_destroy = buf_destroy;
    c->unified_mem = 0;
    c->page_size = (int64_t)sysconf(_SC_PAGESIZE);
    if (c->page_size <= 0) {
        c->page_size = 4096;
    }

    const char *force_discrete = getenv("DFM_FORCE_DISCRETE_GPU");
    int force_discrete_flag = (force_discrete != NULL && strcmp(force_discrete, "1") == 0);

#if defined(__APPLE__)
    /* Probe zero-copy cached unified memory wrapping on Apple Silicon Metal unless forced discrete. */
    if (!force_discrete_flag && buf_wrap_host != NULL) {
        void *probe_mem = NULL;
        if (posix_memalign(&probe_mem, (size_t)c->page_size, (size_t)c->page_size) == 0 && probe_mem != NULL) {
            uint64_t probe_buf = buf_wrap_host(ctx_addr, (uint64_t)(uintptr_t)probe_mem, c->page_size);
            if (probe_buf != 0) {
                buf_destroy(probe_buf);
                c->unified_mem = 1;
            }
            free(probe_mem);
        }
    }
#else
    (void)force_discrete_flag;
#endif

    /* Query device VRAM once at init (never on hot path). */
    int64_t dev_free = 0;
    int64_t dev_total = 0;
    if (mem_info != NULL && mem_info(ctx_addr, &dev_free, &dev_total) == 0 && dev_total > 0) {
        c->total_vram = dev_total;
    } else {
        c->total_vram = (int64_t)8 * 1024 * 1024 * 1024;
    }

    int64_t default_limit = c->unified_mem ? ((c->total_vram * 70) / 100) : ((c->total_vram * 85) / 100);
    atomic_init(&c->memory_limit, default_limit);
    atomic_init(&c->cache_limit, default_limit / 4);
    atomic_init(&c->scratch_bytes, 0);
    atomic_init(&c->live_bytes, 0);
    atomic_init(&c->retired_bytes, 0);
    atomic_init(&c->peak_bytes, 0);
    atomic_init(&c->alloc_seq, 0);

    ERL_NIF_TERM term = enif_make_resource(env, c);
    enif_release_resource(c);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM nif_gpu_ctx_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }

    ERL_NIF_TERM keys[5] = {
        enif_make_atom(env, "id"),
        enif_make_atom(env, "name"),
        enif_make_atom(env, "api"),
        enif_make_atom(env, "unified_memory"),
        enif_make_atom(env, "total_vram")
    };
    ERL_NIF_TERM vals[5] = {
        enif_make_int(env, c->device_id),
        make_cstr_binary(env, c->device_name),
        make_cstr_binary(env, c->device_api),
        enif_make_atom(env, c->unified_mem ? "true" : "false"),
        enif_make_int64(env, c->total_vram)
    };

    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, 5, &map)) {
        return make_error_binary(env, "failed to construct device info map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_from_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifBinary bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &bin)) {
        return enif_make_badarg(env);
    }

    void *host_mem = NULL;
    int64_t alloc_bytes = 0;
    int oom_hard = 0;
    int32_t rc = 0;
    uint64_t seq = 0;

    pthread_mutex_lock(&c->exec_lock);
    uint64_t buf_addr = pool_acquire_buf_locked(c, (int64_t)bin.size, 0, 1, &host_mem, &alloc_bytes, &oom_hard);
    if (buf_addr != 0 && bin.size > 0) {
        if (host_mem != NULL) {
            memcpy(host_mem, bin.data, bin.size);
        } else {
            /* Always synchronize discrete H2D upload (safe BEAM lifetime + AMD HIP ordering). */
            rc = c->buf_upload(c->ctx_addr, buf_addr, (uint64_t)(uintptr_t)bin.data, (int64_t)bin.size, 1);
            if (rc == 0) {
                c->completed_seq = c->submitted_seq;
                c->pending_async = 0;
            } else {
                pool_push_idle_locked(c, buf_addr, host_mem, alloc_bytes);
                buf_addr = 0;
                host_mem = NULL;
            }
        }
    }
    seq = c->completed_seq;
    DfmGpuBacking *bk = NULL;
    int host_oom = 0;
    if (buf_addr != 0) {
        bk = make_backing(c, buf_addr, host_mem, (int64_t)bin.size, alloc_bytes, seq);
        if (!bk) {
            pool_push_idle_locked(c, buf_addr, host_mem, alloc_bytes);
            buf_addr = 0;
            host_mem = NULL;
            host_oom = 1;
        }
    }
    pthread_mutex_unlock(&c->exec_lock);

    if (host_oom) {
        return make_error_binary(env, "out of memory");
    }
    if (buf_addr == 0) {
        if (rc != 0) {
            return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
        }
        return make_oom_error(env, oom_hard, alloc_bytes);
    }

    DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
    if (!b) {
        pthread_mutex_lock(&c->retire_lock);
        backing_unref_locked(c, bk);
        pthread_mutex_unlock(&c->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    b->ctx = c;
    b->backing = bk;
    b->nbytes = (int64_t)bin.size;

    ERL_NIF_TERM handle = enif_make_resource(env, b);
    enif_release_resource(b);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), handle);
}

static ERL_NIF_TERM nif_gpu_to_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_BUF_TYPE, (void **)&b) || !b) {
        return enif_make_badarg(env);
    }
    if (b->ctx != c) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "device_mismatch"));
    }

    /* Atomically pin backing under retire_lock to eliminate TOCTOU UAF vs backend_deallocate. */
    pthread_mutex_lock(&c->retire_lock);
    DfmGpuBacking *bk = b->backing;
    if (bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&c->retire_lock);

    if (bk == NULL) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "buffer_deallocated"));
    }

    if (bk->nbytes == 0) {
        pthread_mutex_lock(&c->retire_lock);
        backing_unref_locked(c, bk);
        pthread_mutex_unlock(&c->retire_lock);
        ERL_NIF_TERM empty_term;
        enif_make_new_binary(env, 0, &empty_term);
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), empty_term);
    }

    if (bk->host_mem != NULL) {
        int32_t rc = 0;
        pthread_mutex_lock(&c->exec_lock);
        if (c->pending_async && bk->last_used_seq > c->completed_seq) {
            rc = gpu_sync_locked(c);
        }
        pthread_mutex_unlock(&c->exec_lock);

        if (rc != 0) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
            return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
        }

        /* Attach zero-copy binary to dedicated DfmGpuBinPin so backend_deallocate never invalidates it. */
        DfmGpuBinPin *pin = (DfmGpuBinPin *)enif_alloc_resource(DFM_GPU_BIN_PIN_TYPE, sizeof(DfmGpuBinPin));
        if (!pin) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(c);
        pin->ctx = c;
        pin->backing = bk; /* Transfers our +1 refcount on bk to pin */

        ERL_NIF_TERM out_term = enif_make_resource_binary(env, pin, bk->host_mem, (size_t)bk->nbytes);
        enif_release_resource(pin);
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), out_term);
    }

    ERL_NIF_TERM out_term;
    unsigned char *out_ptr = enif_make_new_binary(env, (size_t)bk->nbytes, &out_term);
    if (!out_ptr) {
        pthread_mutex_lock(&c->retire_lock);
        backing_unref_locked(c, bk);
        pthread_mutex_unlock(&c->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    pthread_mutex_lock(&c->exec_lock);
    int32_t rc = c->buf_to_host(c->ctx_addr, bk->buf_addr, (uint64_t)(uintptr_t)out_ptr, bk->nbytes);
    if (rc == 0) {
        c->completed_seq = c->submitted_seq;
        c->pending_async = 0;
    }
    pthread_mutex_unlock(&c->exec_lock);

    pthread_mutex_lock(&c->retire_lock);
    backing_unref_locked(c, bk);
    pthread_mutex_unlock(&c->retire_lock);

    if (rc != 0) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), out_term);
}

static ERL_NIF_TERM nif_gpu_buf_size(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b) {
        return enif_make_badarg(env);
    }
    return enif_make_int64(env, b->nbytes);
}

static ERL_NIF_TERM nif_gpu_deallocate(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->ctx) {
        return enif_make_badarg(env);
    }

    DfmGpuCtx *c = b->ctx;
    pthread_mutex_lock(&c->retire_lock);
    DfmGpuBacking *bk = b->backing;
    b->backing = NULL;
    if (bk != NULL) {
        backing_unref_locked(c, bk);
    }
    pthread_mutex_unlock(&c->retire_lock);

    return enif_make_atom(env, bk != NULL ? "ok" : "already_deallocated");
}

static ERL_NIF_TERM nif_gpu_sync(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }
    pthread_mutex_lock(&c->exec_lock);
    int32_t rc = gpu_sync_locked(c);
    if (rc == 0) {
        drain_retired_locked(c, 0);
    }
    pthread_mutex_unlock(&c->exec_lock);
    if (rc != 0) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_clear_cache(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }
    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 1);
    flush_pool_locked(c);
    free_scratch_locked(c);
    pthread_mutex_unlock(&c->exec_lock);
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_reset_peak_memory(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c) {
        return enif_make_badarg(env);
    }
    int64_t live = atomic_load_explicit(&c->live_bytes, memory_order_relaxed);
    atomic_store_explicit(&c->peak_bytes, live, memory_order_relaxed);
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_set_memory_limit(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifSInt64 lim = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c ||
        !enif_get_int64(env, argv[1], &lim) || lim <= 0) {
        return enif_make_badarg(env);
    }
    atomic_store_explicit(&c->memory_limit, (int64_t)lim, memory_order_relaxed);
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_set_cache_limit(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifSInt64 lim = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c ||
        !enif_get_int64(env, argv[1], &lim) || lim < 0) {
        return enif_make_badarg(env);
    }
    atomic_store_explicit(&c->cache_limit, (int64_t)lim, memory_order_relaxed);
    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);
    trim_pool_to_limit_locked(c);
    pthread_mutex_unlock(&c->exec_lock);
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_memory_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }

    int64_t dev_free = 0;
    int64_t dev_total = c->total_vram;
    int64_t pool_bytes = 0;
    int64_t scratch_bytes = 0;
    int64_t pending_retire_bytes = 0;

    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);
    if (c->mem_info != NULL) {
        int64_t f = 0, t = 0;
        if (c->mem_info(c->ctx_addr, &f, &t) == 0 && t > 0) {
            dev_free = f;
            dev_total = t;
        }
    }
    pool_bytes = c->pool_bytes;
    scratch_bytes = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    pending_retire_bytes = c->pending_retire_bytes;
    pthread_mutex_unlock(&c->exec_lock);

    int64_t live_bytes = atomic_load_explicit(&c->live_bytes, memory_order_relaxed);
    int64_t retired_bytes = atomic_load_explicit(&c->retired_bytes, memory_order_relaxed);
    int64_t peak_bytes = atomic_load_explicit(&c->peak_bytes, memory_order_relaxed);
    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    int64_t cache_limit = atomic_load_explicit(&c->cache_limit, memory_order_relaxed);
    uint64_t alloc_seq = atomic_load_explicit(&c->alloc_seq, memory_order_relaxed);

    ERL_NIF_TERM keys[15] = {
        enif_make_atom(env, "device_id"),
        enif_make_atom(env, "device_name"),
        enif_make_atom(env, "device_api"),
        enif_make_atom(env, "live_bytes"),
        enif_make_atom(env, "retired_bytes"),
        enif_make_atom(env, "pending_retire_bytes"),
        enif_make_atom(env, "pooled_bytes"),
        enif_make_atom(env, "scratch_bytes"),
        enif_make_atom(env, "peak_bytes"),
        enif_make_atom(env, "memory_limit"),
        enif_make_atom(env, "cache_limit"),
        enif_make_atom(env, "device_free"),
        enif_make_atom(env, "device_total"),
        enif_make_atom(env, "unified_memory"),
        enif_make_atom(env, "alloc_seq")
    };
    ERL_NIF_TERM vals[15] = {
        enif_make_int(env, c->device_id),
        make_cstr_binary(env, c->device_name),
        make_cstr_binary(env, c->device_api),
        enif_make_int64(env, live_bytes),
        enif_make_int64(env, retired_bytes),
        enif_make_int64(env, pending_retire_bytes),
        enif_make_int64(env, pool_bytes),
        enif_make_int64(env, scratch_bytes),
        enif_make_int64(env, peak_bytes),
        enif_make_int64(env, mem_limit),
        enif_make_int64(env, cache_limit),
        enif_make_int64(env, dev_free),
        enif_make_int64(env, dev_total),
        enif_make_atom(env, c->unified_mem ? "true" : "false"),
        enif_make_uint64(env, alloc_seq)
    };

    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, 15, &map)) {
        return make_error_binary(env, "failed to construct memory info map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifBinary path_bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &path_bin)) {
        return enif_make_badarg(env);
    }

    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!handle) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "dlopen failed");
    }

    dfm_gpu_init_fn init_fn = (dfm_gpu_init_fn)dlsym(handle, "dfm_gpu_init");
    dfm_gpu_exec_fn exec_fn = (dfm_gpu_exec_fn)dlsym(handle, "dfm_gpu_exec");
    dfm_gpu_destroy_fn destroy_fn = (dfm_gpu_destroy_fn)dlsym(handle, "dfm_gpu_destroy");
    if (!init_fn || !exec_fn || !destroy_fn) {
        dlclose(handle);
        return make_error_binary(env, "missing dfm_gpu_init/dfm_gpu_exec/dfm_gpu_destroy symbols");
    }

    pthread_mutex_lock(&c->exec_lock);
    if (c->pending_async) {
        gpu_sync_locked(c);
    }
    uint64_t state_addr = init_fn(c->ctx_addr);
    pthread_mutex_unlock(&c->exec_lock);

    if (state_addr == 0) {
        dlclose(handle);
        return make_error_binary(env, "dfm_gpu_init failed");
    }

    DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
    if (!k) {
        pthread_mutex_lock(&c->exec_lock);
        destroy_fn(state_addr);
        pthread_mutex_unlock(&c->exec_lock);
        dlclose(handle);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    k->ctx = c;
    k->dl_handle = handle;
    k->state_addr = state_addr;
    k->exec_fn = exec_fn;
    k->destroy_fn = destroy_fn;

    ERL_NIF_TERM term = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

/*
 * gpu_invoke_device(ctx, kernel, inputs, out_sizes, scratch_bytes, dims_tuple, do_sync)
 * Inputs may mix DfmGpuBuf resources AND raw host binaries (uploaded into pooled transient GPU buffers).
 */
static ERL_NIF_TERM nif_gpu_invoke_device(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 7) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuKernel *k = NULL;
    ErlNifSInt64 scratch_bytes = 0;
    int do_sync = 1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->exec_fn ||
        !enif_get_int64(env, argv[4], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_int(env, argv[6], &do_sync)) {
        return enif_make_badarg(env);
    }
    if (k->ctx != c) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "device_mismatch"));
    }

    int64_t dims_stack[16];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[5], dims_stack, 16, &dims_ptr, &num_dims);
    if (dims_rc == -1) {
        return enif_make_badarg(env);
    }
    if (dims_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    unsigned in_len = 0, out_len = 0;
    if (!enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len)) {
        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        return enif_make_badarg(env);
    }

    size_t in_cnt = in_len > 0 ? in_len : 1;
    size_t out_cnt = out_len > 0 ? out_len : 1;

    uint64_t *in_addrs = (uint64_t *)calloc(in_cnt, sizeof(uint64_t));
    DfmGpuBacking **pinned_ins = (DfmGpuBacking **)calloc(in_cnt, sizeof(DfmGpuBacking *));
    int *in_is_bin = (int *)calloc(in_cnt, sizeof(int));
    ErlNifBinary *in_bins = (ErlNifBinary *)calloc(in_cnt, sizeof(ErlNifBinary));
    void **transient_hosts = (void **)calloc(in_cnt, sizeof(void *));
    int64_t *transient_allocs = (int64_t *)calloc(in_cnt, sizeof(int64_t));

    uint64_t *out_addrs = (uint64_t *)calloc(out_cnt, sizeof(uint64_t));
    void **out_hosts = (void **)calloc(out_cnt, sizeof(void *));
    int64_t *out_sizes = (int64_t *)calloc(out_cnt, sizeof(int64_t));
    int64_t *out_allocs = (int64_t *)calloc(out_cnt, sizeof(int64_t));
    ERL_NIF_TERM *out_terms = (ERL_NIF_TERM *)calloc(out_cnt, sizeof(ERL_NIF_TERM));

    if (!in_addrs || !pinned_ins || !in_is_bin || !in_bins || !transient_hosts || !transient_allocs ||
        !out_addrs || !out_hosts || !out_sizes || !out_allocs || !out_terms) {
        goto oom_host;
    }

    /* Parse inputs: either DfmGpuBuf resource (atomically pinned!) or raw BEAM binary. */
    ERL_NIF_TERM cur = argv[2], head;
    int badarg = 0;
    int deallocated = 0;
    int device_mismatch = 0;

    pthread_mutex_lock(&c->retire_lock);
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        DfmGpuBuf *b = NULL;
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b) {
                badarg = 1;
                break;
            }
            if (b->ctx != c) {
                device_mismatch = 1;
                break;
            }
            if (b->backing == NULL) {
                deallocated = 1;
                break;
            }
            atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
            pinned_ins[i] = b->backing;
            in_addrs[i] = b->backing->buf_addr;
        } else if (enif_inspect_binary(env, head, &in_bins[i])) {
            in_is_bin[i] = 1;
        } else {
            badarg = 1;
            break;
        }
    }
    if (badarg || deallocated || device_mismatch) {
        for (unsigned i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
                pinned_ins[i] = NULL;
            }
        }
    }
    pthread_mutex_unlock(&c->retire_lock);

    if (badarg) {
        goto cleanup_badarg;
    }
    if (device_mismatch || deallocated) {
        goto cleanup_return_err;
    }

    /* Parse output sizes and calculate peak single-call VRAM requirement. */
    int64_t peak_needed = scratch_bytes > 0 ? quantize_alloc_bytes(c, scratch_bytes) : 0;
    cur = argv[3];
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifSInt64 sz = 0;
        if (!enif_get_int64(env, head, &sz) || sz < 0) {
            badarg = 1;
            break;
        }
        out_sizes[j] = (int64_t)sz;
        peak_needed = add_sat_i64(peak_needed, quantize_alloc_bytes(c, (int64_t)sz));
    }
    if (!badarg) {
        for (unsigned i = 0; i < in_len; i++) {
            if (in_is_bin[i]) {
                peak_needed = add_sat_i64(peak_needed, quantize_alloc_bytes(c, (int64_t)in_bins[i].size));
            }
        }
    }

    if (badarg) {
        pthread_mutex_lock(&c->retire_lock);
        for (unsigned i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
                pinned_ins[i] = NULL;
            }
        }
        pthread_mutex_unlock(&c->retire_lock);
        goto cleanup_badarg;
    }

    /* Pre-flight single-call impossible-size fast fail (< 1 us, zero driver calls). */
    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && peak_needed > mem_limit) {
        pthread_mutex_lock(&c->retire_lock);
        for (unsigned i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
                pinned_ins[i] = NULL;
            }
        }
        pthread_mutex_unlock(&c->retire_lock);
        ERL_NIF_TERM err_term = make_oom_error(env, 1, peak_needed);
        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
        free(transient_hosts); free(transient_allocs);
        free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
        return err_term;
    }

    pthread_mutex_lock(&c->exec_lock);
    int alloc_ok = 1;
    int oom_hard = 0;
    int32_t rc = 0;
    int64_t reserved_in_call = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;

    /* 1. Upload any transient host binary inputs into pooled GPU buffers. */
    for (unsigned i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) {
            continue;
        }
        in_addrs[i] = pool_acquire_buf_locked(
            c, (int64_t)in_bins[i].size, reserved_in_call, allow_free_scr,
            &transient_hosts[i], &transient_allocs[i], &oom_hard
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        reserved_in_call += transient_allocs[i];
        if (in_bins[i].size > 0) {
            if (transient_hosts[i] != NULL) {
                memcpy(transient_hosts[i], in_bins[i].data, in_bins[i].size);
            } else {
                rc = c->buf_upload(
                    c->ctx_addr, in_addrs[i], (uint64_t)(uintptr_t)in_bins[i].data, (int64_t)in_bins[i].size, 1
                );
                if (rc != 0) {
                    alloc_ok = 0;
                    break;
                }
                c->completed_seq = c->submitted_seq;
                c->pending_async = 0;
            }
        }
    }

    /* 2. Pre-allocate all output GPU buffers before launching kernel (enables clean atomic rollback). */
    if (alloc_ok) {
        for (unsigned j = 0; j < out_len; j++) {
            out_addrs[j] = pool_acquire_buf_locked(
                c, out_sizes[j], reserved_in_call, allow_free_scr,
                &out_hosts[j], &out_allocs[j], &oom_hard
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
            reserved_in_call += out_allocs[j];
        }
    }

    /* 3. Ensure shared ctx scratch arena capacity after inputs/outputs are reserved. */
    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_scratch_locked(c, (int64_t)scratch_bytes, reserved_in_call, &oom_hard) != 0) {
            alloc_ok = 0;
        }
    }

    /* 4. Execute GPU kernel. */
    uint64_t ticket = 0;
    if (alloc_ok) {
        ticket = ++c->submitted_seq;
        rc = k->exec_fn(
            c->ctx_addr,
            k->state_addr,
            c->scratch_addr,
            in_addrs,
            out_addrs,
            dims_ptr,
            num_dims,
            do_sync
        );
        if (rc == 0) {
            if (do_sync != 0) {
                c->completed_seq = ticket;
                c->pending_async = 0;
            } else {
                c->pending_async = 1;
            }
        } else {
            /* Always sync before rolling back outputs so no partial async stage writes into recycled pool. */
            gpu_sync_locked(c);
        }
    }

    /* Stamp last_used_seq on all pinned inputs (async fence safety if concurrently deallocated). */
    for (unsigned i = 0; i < in_len; i++) {
        if (pinned_ins[i] != NULL && ticket > 0) {
            pinned_ins[i]->last_used_seq = ticket;
        }
    }

    /* Recycle transient host-binary input buffers safely (deferred if do_sync == 0!). */
    for (unsigned i = 0; i < in_len; i++) {
        if (in_is_bin[i] && in_addrs[i] != 0) {
            if (!alloc_ok || rc != 0 || do_sync != 0 || ticket <= c->completed_seq) {
                pool_push_idle_locked(c, in_addrs[i], transient_hosts[i], transient_allocs[i]);
            } else {
                /* Async kernel is still reading this transient input; park in pending_retire until sync. */
                DfmGpuBacking *tbk = (DfmGpuBacking *)calloc(1, sizeof(DfmGpuBacking));
                if (tbk) {
                    tbk->ctx = c;
                    tbk->buf_addr = in_addrs[i];
                    tbk->host_mem = transient_hosts[i];
                    tbk->nbytes = (int64_t)in_bins[i].size;
                    tbk->alloc_bytes = transient_allocs[i];
                    tbk->last_used_seq = ticket;
                    atomic_init(&tbk->refcount, 0);
                    tbk->next = c->pending_retire;
                    c->pending_retire = tbk;
                    c->pending_retire_bytes += tbk->alloc_bytes;
                } else {
                    gpu_sync_locked(c);
                    pool_push_idle_locked(c, in_addrs[i], transient_hosts[i], transient_allocs[i]);
                }
            }
        }
    }

    if (!alloc_ok || rc != 0) {
        for (unsigned j = 0; j < out_len; j++) {
            if (out_addrs[j] != 0) {
                pool_push_idle_locked(c, out_addrs[j], out_hosts[j], out_allocs[j]);
            }
        }
        pthread_mutex_unlock(&c->exec_lock);

        pthread_mutex_lock(&c->retire_lock);
        for (unsigned i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
                pinned_ins[i] = NULL;
            }
        }
        pthread_mutex_unlock(&c->retire_lock);

        ERL_NIF_TERM err_term = (!alloc_ok && rc == 0)
            ? make_oom_error(env, oom_hard, peak_needed)
            : enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));

        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
        free(transient_hosts); free(transient_allocs);
        free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
        return err_term;
    }

    uint64_t out_seq = (do_sync != 0) ? c->completed_seq : ticket;
    DfmGpuBacking **out_bks = (DfmGpuBacking **)calloc(out_cnt, sizeof(DfmGpuBacking *));
    int out_bk_ok = (out_bks != NULL);
    if (out_bk_ok) {
        for (unsigned j = 0; j < out_len; j++) {
            out_bks[j] = make_backing(c, out_addrs[j], out_hosts[j], out_sizes[j], out_allocs[j], out_seq);
            if (!out_bks[j]) {
                out_bk_ok = 0;
                break;
            }
        }
    }
    if (!out_bk_ok) {
        if (c->pending_async) {
            gpu_sync_locked(c);
        }
        for (unsigned j = 0; j < out_len; j++) {
            if (out_bks && out_bks[j]) {
                atomic_fetch_sub_explicit(&c->live_bytes, out_allocs[j], memory_order_relaxed);
                free(out_bks[j]);
                out_bks[j] = NULL;
            }
            if (out_addrs[j] != 0) {
                pool_push_idle_locked(c, out_addrs[j], out_hosts[j], out_allocs[j]);
            }
        }
        pthread_mutex_unlock(&c->exec_lock);
        free(out_bks);

        pthread_mutex_lock(&c->retire_lock);
        for (unsigned i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
                pinned_ins[i] = NULL;
            }
        }
        pthread_mutex_unlock(&c->retire_lock);
        goto oom_host;
    }
    pthread_mutex_unlock(&c->exec_lock);

    /* Release our temporary pin on input backings. */
    pthread_mutex_lock(&c->retire_lock);
    for (unsigned i = 0; i < in_len; i++) {
        if (pinned_ins[i] != NULL) {
            backing_unref_locked(c, pinned_ins[i]);
            pinned_ins[i] = NULL;
        }
    }
    pthread_mutex_unlock(&c->retire_lock);

    /* Wrap output buffers into refcounted DfmGpuBuf resource handles. */
    for (unsigned j = 0; j < out_len; j++) {
        DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
        if (!b) {
            pthread_mutex_lock(&c->retire_lock);
            for (unsigned u = j; u < out_len; u++) {
                backing_unref_locked(c, out_bks[u]);
            }
            pthread_mutex_unlock(&c->retire_lock);
            free(out_bks);
            goto oom_host;
        }
        enif_keep_resource(c);
        b->ctx = c;
        b->backing = out_bks[j];
        b->nbytes = out_sizes[j];
        out_terms[j] = enif_make_resource(env, b);
        enif_release_resource(b);
    }
    free(out_bks);

    ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
    free(transient_hosts); free(transient_allocs);
    free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), list);

cleanup_return_err:
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
    free(transient_hosts); free(transient_allocs);
    free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
    return enif_make_tuple2(
        env,
        enif_make_atom(env, "error"),
        enif_make_atom(env, device_mismatch ? "device_mismatch" : "buffer_deallocated")
    );

cleanup_badarg:
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
    free(transient_hosts); free(transient_allocs);
    free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
    return enif_make_badarg(env);

oom_host:
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    free(in_addrs); free(pinned_ins); free(in_is_bin); free(in_bins);
    free(transient_hosts); free(transient_allocs);
    free(out_addrs); free(out_hosts); free(out_sizes); free(out_allocs); free(out_terms);
    return make_error_binary(env, "out of memory");
}

/*
 * gpu_invoke_host(ctx, kernel, in_bins, out_sizes, scratch_bytes, dims_tuple)
 */
static ERL_NIF_TERM nif_gpu_invoke_host(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 6) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuKernel *k = NULL;
    ErlNifSInt64 scratch_bytes = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->exec_fn ||
        !enif_get_int64(env, argv[4], &scratch_bytes) || scratch_bytes < 0) {
        return enif_make_badarg(env);
    }
    if (k->ctx != c) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "device_mismatch"));
    }

    int64_t dims_stack[16];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[5], dims_stack, 16, &dims_ptr, &num_dims);
    if (dims_rc == -1) {
        return enif_make_badarg(env);
    }
    if (dims_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    unsigned in_len = 0, out_len = 0;
    if (!enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len)) {
        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        return enif_make_badarg(env);
    }

    size_t in_cnt = in_len > 0 ? in_len : 1;
    size_t out_cnt = out_len > 0 ? out_len : 1;

    int64_t *in_sizes = (int64_t *)calloc(in_cnt, sizeof(int64_t));
    int64_t *in_allocs = (int64_t *)calloc(in_cnt, sizeof(int64_t));
    int64_t *out_sizes = (int64_t *)calloc(out_cnt, sizeof(int64_t));
    int64_t *out_allocs = (int64_t *)calloc(out_cnt, sizeof(int64_t));
    uint64_t *dev_ins = (uint64_t *)calloc(in_cnt, sizeof(uint64_t));
    uint64_t *dev_outs = (uint64_t *)calloc(out_cnt, sizeof(uint64_t));
    void **in_hosts = (void **)calloc(in_cnt, sizeof(void *));
    void **out_hosts = (void **)calloc(out_cnt, sizeof(void *));
    uint64_t *host_in_ptrs = (uint64_t *)calloc(in_cnt, sizeof(uint64_t));
    uint64_t *host_out_ptrs = (uint64_t *)calloc(out_cnt, sizeof(uint64_t));
    ERL_NIF_TERM *out_terms = (ERL_NIF_TERM *)calloc(out_cnt, sizeof(ERL_NIF_TERM));

    if (!in_sizes || !in_allocs || !out_sizes || !out_allocs || !dev_ins || !dev_outs ||
        !in_hosts || !out_hosts || !host_in_ptrs || !host_out_ptrs || !out_terms) {
        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
        free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
        free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
        return make_error_binary(env, "out of memory");
    }

    int64_t peak_needed = scratch_bytes > 0 ? quantize_alloc_bytes(c, scratch_bytes) : 0;
    ERL_NIF_TERM cur = argv[2], head;
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifBinary bin;
        if (!enif_inspect_binary(env, head, &bin)) {
            if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return enif_make_badarg(env);
        }
        host_in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
        in_sizes[i] = (int64_t)bin.size;
        peak_needed = add_sat_i64(peak_needed, quantize_alloc_bytes(c, (int64_t)bin.size));
    }

    cur = argv[3];
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifSInt64 sz = 0;
        if (!enif_get_int64(env, head, &sz) || sz < 0) {
            if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return enif_make_badarg(env);
        }
        out_sizes[j] = (int64_t)sz;
        peak_needed = add_sat_i64(peak_needed, quantize_alloc_bytes(c, (int64_t)sz));
    }

    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && peak_needed > mem_limit) {
        if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
        free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
        free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
        free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
        return make_oom_error(env, 1, peak_needed);
    }

    for (unsigned j = 0; j < out_len; j++) {
        unsigned char *buf = enif_make_new_binary(env, (size_t)out_sizes[j], &out_terms[j]);
        if (!buf && out_sizes[j] > 0) {
            if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return make_error_binary(env, "out of memory");
        }
        host_out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    pthread_mutex_lock(&c->exec_lock);
    int ok = 1;
    int oom_hard = 0;
    int32_t rc = 0;
    int64_t reserved_in_call = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;

    for (unsigned i = 0; i < in_len; i++) {
        dev_ins[i] = pool_acquire_buf_locked(
            c, in_sizes[i], reserved_in_call, allow_free_scr,
            &in_hosts[i], &in_allocs[i], &oom_hard
        );
        if (dev_ins[i] == 0) {
            ok = 0;
            break;
        }
        reserved_in_call += in_allocs[i];
        if (in_sizes[i] > 0) {
            if (in_hosts[i] != NULL) {
                memcpy(in_hosts[i], (const void *)(uintptr_t)host_in_ptrs[i], (size_t)in_sizes[i]);
            } else {
                /* Force do_sync = 1 on discrete GPUs (fixes AMD HIP fresh-ctx FlashAttention H2D race). */
                rc = c->buf_upload(c->ctx_addr, dev_ins[i], host_in_ptrs[i], in_sizes[i], 1);
                if (rc != 0) {
                    ok = 0;
                    break;
                }
                c->completed_seq = c->submitted_seq;
                c->pending_async = 0;
            }
        }
    }

    if (ok) {
        for (unsigned j = 0; j < out_len; j++) {
            dev_outs[j] = pool_acquire_buf_locked(
                c, out_sizes[j], reserved_in_call, allow_free_scr,
                &out_hosts[j], &out_allocs[j], &oom_hard
            );
            if (dev_outs[j] == 0) {
                ok = 0;
                break;
            }
            reserved_in_call += out_allocs[j];
        }
    }

    if (ok && scratch_bytes > 0) {
        if (ensure_scratch_locked(c, (int64_t)scratch_bytes, reserved_in_call, &oom_hard) != 0) {
            ok = 0;
        }
    }

    if (ok) {
        ++c->submitted_seq;
        if (c->unified_mem) {
            rc = k->exec_fn(c->ctx_addr, k->state_addr, c->scratch_addr, dev_ins, dev_outs, dims_ptr, num_dims, 1);
            if (rc == 0) {
                c->completed_seq = c->submitted_seq;
                c->pending_async = 0;
                for (unsigned j = 0; j < out_len; j++) {
                    if (out_sizes[j] > 0 && out_hosts[j] != NULL) {
                        memcpy((void *)(uintptr_t)host_out_ptrs[j], out_hosts[j], (size_t)out_sizes[j]);
                    }
                }
            } else {
                gpu_sync_locked(c);
            }
        } else {
            rc = k->exec_fn(c->ctx_addr, k->state_addr, c->scratch_addr, dev_ins, dev_outs, dims_ptr, num_dims, 1);
            if (rc == 0) {
                int copied_any = 0;
                for (unsigned j = 0; j < out_len; j++) {
                    if (out_sizes[j] > 0) {
                        rc = c->buf_to_host(c->ctx_addr, dev_outs[j], host_out_ptrs[j], out_sizes[j]);
                        copied_any = 1;
                        if (rc != 0) {
                            break;
                        }
                    }
                }
                if (rc == 0 && !copied_any) {
                    rc = gpu_sync_locked(c);
                } else if (rc == 0) {
                    c->completed_seq = c->submitted_seq;
                    c->pending_async = 0;
                } else {
                    gpu_sync_locked(c);
                }
            } else {
                gpu_sync_locked(c);
            }
        }
    }

    for (unsigned i = 0; i < in_len; i++) {
        if (dev_ins[i] != 0) {
            pool_push_idle_locked(c, dev_ins[i], in_hosts[i], in_allocs[i]);
        }
    }
    for (unsigned j = 0; j < out_len; j++) {
        if (dev_outs[j] != 0) {
            pool_push_idle_locked(c, dev_outs[j], out_hosts[j], out_allocs[j]);
        }
    }
    pthread_mutex_unlock(&c->exec_lock);

    ERL_NIF_TERM result;
    if (ok && rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else if (!ok && rc == 0) {
        result = make_oom_error(env, oom_hard, peak_needed);
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
    free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
    free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
    return result;
}

static ErlNifFunc nif_funcs[] = {
    {"cpu_count", 0, nif_cpu_count, 0},
    {"cpu_init_runtime", 1, nif_cpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"load_kernel", 3, nif_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"invoke_kernel", 5, nif_invoke_kernel, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"invoke_parallel_range", 7, nif_invoke_parallel_range, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_device_count", 1, nif_gpu_device_count, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_init_runtime", 2, nif_gpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_ctx_info", 1, nif_gpu_ctx_info, 0},
    {"gpu_from_binary", 2, nif_gpu_from_binary, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_to_binary", 2, nif_gpu_to_binary, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_buf_size", 1, nif_gpu_buf_size, 0},
    {"gpu_deallocate", 1, nif_gpu_deallocate, 0},
    {"gpu_sync", 1, nif_gpu_sync, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_clear_cache", 1, nif_gpu_clear_cache, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_reset_peak_memory", 1, nif_gpu_reset_peak_memory, 0},
    {"gpu_set_memory_limit", 2, nif_gpu_set_memory_limit, 0},
    {"gpu_set_cache_limit", 2, nif_gpu_set_cache_limit, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_memory_info", 1, nif_gpu_memory_info, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_load_kernel", 2, nif_gpu_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_invoke_device", 7, nif_gpu_invoke_device, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_invoke_host", 6, nif_gpu_invoke_host, ERL_NIF_DIRTY_JOB_CPU_BOUND}
};

ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, nif_funcs, on_load, NULL, NULL, NULL)
