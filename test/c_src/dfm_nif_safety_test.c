/*
 * Standalone C11 sanitizer harness for c_src/dfm_nif.c safety invariants.
 *
 * Run via: make test-c-nif-sanitizers
 */
#ifdef NDEBUG
#error "dfm_nif_safety_test.c must be compiled without NDEBUG"
#endif

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <assert.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <pthread/qos.h>
#elif defined(__linux__)
#include <elf.h>
#include <link.h>
#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif
#endif
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "erl_nif.h"

/* Thread-local allocator fault injection (only wraps calls inside dfm_nif.c below). */
static _Thread_local int g_tls_alloc_fail_mode = 0; /* 0=off, 1=fail all, 2=fail on countdown */
static _Thread_local int g_tls_alloc_countdown = 0;

static int test_should_fail_alloc(void) {
    if (g_tls_alloc_fail_mode == 1) return 1;
    if (g_tls_alloc_fail_mode == 2) {
        if (g_tls_alloc_countdown == 0) return 1;
        g_tls_alloc_countdown--;
    }
    return 0;
}

static void *dfm_test_malloc(size_t n) {
    if (test_should_fail_alloc()) return NULL;
    return malloc(n);
}

static void *dfm_test_calloc(size_t nmemb, size_t sz) {
    if (test_should_fail_alloc()) return NULL;
    return calloc(nmemb, sz);
}

static void *dfm_test_realloc(void *ptr, size_t sz) {
    if (test_should_fail_alloc()) return NULL;
    return realloc(ptr, sz);
}

static char *dfm_test_strdup(const char *s) {
    if (test_should_fail_alloc()) return NULL;
    return strdup(s);
}

#define malloc(n) dfm_test_malloc(n)
#define calloc(nm, sz) dfm_test_calloc((nm), (sz))
#define realloc(p, sz) dfm_test_realloc((p), (sz))
#define strdup(s) dfm_test_strdup(s)

#include "../../c_src/dfm_nif.c"

#undef malloc
#undef calloc
#undef realloc
#undef strdup

/* ---------------- Bounded Monotonic Wait Helpers ---------------- */

static int wait_for_send_count_gt(uint64_t before, int timeout_ms) {
    int64_t deadline = dfm_monotonic_ns() + (int64_t)timeout_ms * 1000000LL;
    while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == before) {
        if (dfm_monotonic_ns() >= deadline) return 0;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        nanosleep(&ts, NULL);
    }
    return 1;
}

/* ---------------- Mock GPU Runtime ---------------- */

static _Atomic uint64_t g_mock_next_ctx = 1000;
static _Atomic uint64_t g_mock_next_buf = 10000;
static _Atomic uint64_t g_mock_ctx_creates = 0;
static _Atomic uint64_t g_mock_ctx_destroys = 0;
static _Atomic uint64_t g_mock_ctx_sync_calls = 0;
static _Atomic uint64_t g_mock_buf_destroys = 0;
static _Atomic uint64_t g_mock_host_buf_destroys = 0;
static _Atomic uint64_t g_mock_off_worker_destroys = 0;
static _Atomic int g_mock_check_worker_tid = 0;
static _Atomic int g_mock_fail_ctx_create = 0;
static _Atomic int g_mock_fail_ctx_sync = 0;
static _Atomic int g_mock_fail_exec = 0;
static _Atomic int g_mock_fail_buf_alloc = 0;
static _Atomic int g_mock_fail_buf_upload = 0;
static _Atomic uint64_t g_mock_buf_upload_calls = 0;
static _Atomic int32_t g_mock_last_buf_upload_sync = -1;
static _Atomic int g_mock_fail_buf_to_host = 0;
static _Atomic int g_mock_fail_sync_after_async_dl = 0;
static _Atomic int g_mock_fail_sync_after_async_ul = 0;
static pthread_t g_mock_expected_worker_tid;

static pthread_mutex_t g_stall_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stall_cond = PTHREAD_COND_INITIALIZER;
static int g_stall_active = 0;
static int g_stall_entered = 0;
static uint64_t g_stall_target_ctx = 0; /* 0 = stall any ctx; non-zero = stall only matching ctx */
static DfmGpuDevice *g_stall_probe_dev = NULL; /* optional: read streams[0]->completed_seq while stalled */
static _Atomic int g_stall_probe_read_done = 0;

/* Optional buf_destroy observer proving total_tracked_bytes remains accounted during destruction. */
static DfmGpuDevice *g_mock_destroy_watch_dev = NULL;
static int64_t g_mock_destroy_min_tracked = 0;
static _Atomic uint64_t g_mock_destroy_watch_hits = 0;
static DfmGpuDevice *g_mock_destroy_zero_cache_dev = NULL;
static _Atomic int g_mock_destroy_zero_cache_fired = 0;

/* Optional enif_free_env observer proving inline_lock is unlocked during DFM_HOST_OWNER_ENV release. */
static ErlNifEnv *g_env_free_watch_env = NULL;
static pthread_mutex_t *g_env_free_watch_lock = NULL;
static _Atomic uint64_t g_env_free_watch_hits = 0;

static void check_inline_lock_unlocked_on_env_free(ErlNifEnv *env) {
    if (env != NULL && env == g_env_free_watch_env && g_env_free_watch_lock != NULL) {
        g_env_free_watch_env = NULL;
        int trc = pthread_mutex_trylock(g_env_free_watch_lock);
        assert(trc == 0);
        pthread_mutex_unlock(g_env_free_watch_lock);
        atomic_fetch_add_explicit(&g_env_free_watch_hits, 1, memory_order_release);
    }
}

static int wait_for_stall_entered(int timeout_ms) {
    int64_t deadline = dfm_monotonic_ns() + (int64_t)timeout_ms * 1000000LL;
    for (;;) {
        pthread_mutex_lock(&g_stall_lock);
        int entered = g_stall_entered;
        pthread_mutex_unlock(&g_stall_lock);
        if (entered) return 1;
        if (dfm_monotonic_ns() >= deadline) return 0;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        nanosleep(&ts, NULL);
    }
}

static uint64_t mock_ctx_create(int32_t dev_id) {
    (void)dev_id;
    if (atomic_load_explicit(&g_mock_fail_ctx_create, memory_order_acquire) != 0) {
        return 0;
    }
    atomic_fetch_add_explicit(&g_mock_ctx_creates, 1, memory_order_relaxed);
    return atomic_fetch_add_explicit(&g_mock_next_ctx, 1, memory_order_relaxed);
}

static int32_t mock_ctx_destroy(uint64_t ctx) {
    (void)ctx;
    atomic_fetch_add_explicit(&g_mock_ctx_destroys, 1, memory_order_relaxed);
    return 0;
}

static int32_t mock_ctx_sync(uint64_t ctx) {
    atomic_fetch_add_explicit(&g_mock_ctx_sync_calls, 1, memory_order_relaxed);
    if (atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    pthread_mutex_lock(&g_stall_lock);
    if (g_stall_active && (g_stall_target_ctx == 0 || g_stall_target_ctx == ctx)) {
        g_stall_entered = 1;
        pthread_cond_broadcast(&g_stall_cond);
        while (g_stall_active) {
            pthread_cond_wait(&g_stall_cond, &g_stall_lock);
        }
        if (g_stall_probe_dev != NULL) {
            /* Unconditionally touch sibling stream[0]->completed_seq while stopping to verify ASan/TSan safety. */
            assert(g_stall_probe_dev->streams[0] != NULL);
            (void)atomic_load_explicit(&g_stall_probe_dev->streams[0]->completed_seq, memory_order_acquire);
            atomic_store_explicit(&g_stall_probe_read_done, 1, memory_order_release);
        }
    }
    pthread_mutex_unlock(&g_stall_lock);
    return 0;
}

static int32_t mock_mem_info(uint64_t ctx, int64_t *f, int64_t *t) {
    (void)ctx;
    *f = 1024LL * 1024 * 1024;
    *t = 1024LL * 1024 * 1024;
    return 0;
}

static uint64_t mock_buf_alloc(uint64_t ctx, int64_t nbytes) {
    (void)ctx; (void)nbytes;
    if (atomic_load_explicit(&g_mock_fail_buf_alloc, memory_order_acquire) != 0) {
        return 0;
    }
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_wrap_host(uint64_t ctx, uint64_t ptr, int64_t nbytes) {
    (void)ctx; (void)ptr; (void)nbytes;
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_wrap_device(uint64_t ctx, uint64_t ptr, int64_t nbytes) {
    (void)ctx; (void)ptr; (void)nbytes;
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_device_ptr(uint64_t buf_addr) {
    return buf_addr;
}

static int32_t mock_buf_upload(uint64_t ctx, uint64_t buf_addr, uint64_t host_addr, int64_t nbytes, int32_t do_sync) {
    (void)ctx; (void)buf_addr; (void)host_addr; (void)nbytes;
    atomic_fetch_add_explicit(&g_mock_buf_upload_calls, 1, memory_order_relaxed);
    atomic_store_explicit(&g_mock_last_buf_upload_sync, do_sync, memory_order_release);
    if (atomic_load_explicit(&g_mock_fail_buf_upload, memory_order_acquire) != 0) {
        return -11;
    }
    if (do_sync && atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    return 0;
}

static int32_t mock_buf_to_host(uint64_t ctx, uint64_t buf_addr, uint64_t host_addr, int64_t nbytes) {
    (void)ctx; (void)buf_addr;
    if (atomic_load_explicit(&g_mock_fail_buf_to_host, memory_order_acquire) != 0) {
        return -12;
    }
    if (atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    if (host_addr != 0 && nbytes > 0) {
        memset((void *)(uintptr_t)host_addr, 0x42, (size_t)nbytes);
    }
    return 0;
}

static uint64_t mock_host_buf_alloc(uint64_t ctx, int64_t nbytes, uint64_t *out_ptr) {
    (void)ctx;
    void *p = calloc(1, (size_t)(nbytes > 0 ? nbytes : 1));
    if (!p) {
        *out_ptr = 0;
        return 0;
    }
    *out_ptr = (uint64_t)(uintptr_t)p;
    return (uint64_t)(uintptr_t)p;
}

static int32_t mock_buf_upload_offset(
    uint64_t ctx, uint64_t buf_addr, int64_t dev_off, uint64_t host_addr, int64_t nbytes, int32_t do_sync
) {
    (void)ctx; (void)buf_addr; (void)dev_off; (void)host_addr; (void)nbytes;
    if (atomic_load_explicit(&g_mock_fail_buf_upload, memory_order_acquire) != 0) {
        return -11;
    }
    if (!do_sync && atomic_load_explicit(&g_mock_fail_sync_after_async_ul, memory_order_acquire) != 0) {
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    }
    if (do_sync && atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    return 0;
}

static int32_t mock_buf_to_host_offset(
    uint64_t ctx, uint64_t buf_addr, int64_t dev_off, uint64_t host_addr, int64_t nbytes, int32_t do_sync
) {
    (void)ctx; (void)buf_addr; (void)dev_off;
    if (atomic_load_explicit(&g_mock_fail_buf_to_host, memory_order_acquire) != 0) {
        return -12;
    }
    if (!do_sync && atomic_load_explicit(&g_mock_fail_sync_after_async_dl, memory_order_acquire) != 0) {
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    }
    if (do_sync && atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    if (host_addr != 0 && nbytes > 0) {
        memset((void *)(uintptr_t)host_addr, 0x33, (size_t)nbytes);
    }
    return 0;
}

static int32_t mock_buf_destroy(uint64_t addr) {
    (void)addr;
    if (g_mock_destroy_zero_cache_dev != NULL) {
        int expected = 0;
        if (atomic_compare_exchange_strong_explicit(
                &g_mock_destroy_zero_cache_fired, &expected, 1,
                memory_order_acq_rel, memory_order_acquire)) {
            DfmGpuDevice *zd = g_mock_destroy_zero_cache_dev;
            atomic_store_explicit(&zd->cache_limit, 0, memory_order_release);
            trim_pool_to_limit(zd);
        }
    }
    if (g_mock_destroy_watch_dev != NULL) {
        int64_t cur_tracked = tracked_total_bytes(g_mock_destroy_watch_dev);
        assert(cur_tracked >= g_mock_destroy_min_tracked);
        atomic_fetch_add_explicit(&g_mock_destroy_watch_hits, 1, memory_order_relaxed);
    }
    if (atomic_load_explicit(&g_mock_check_worker_tid, memory_order_acquire) != 0) {
        if (!pthread_equal(pthread_self(), g_mock_expected_worker_tid)) {
            atomic_fetch_add_explicit(&g_mock_off_worker_destroys, 1, memory_order_relaxed);
        }
    }
    atomic_fetch_add_explicit(&g_mock_buf_destroys, 1, memory_order_relaxed);
    return 0;
}

static int32_t mock_host_buf_destroy(uint64_t hbuf_addr) {
    if (hbuf_addr != 0) {
        free((void *)(uintptr_t)hbuf_addr);
    }
    atomic_fetch_add_explicit(&g_mock_host_buf_destroys, 1, memory_order_relaxed);
    return 0;
}

static int32_t mock_gpu_exec(
    uint64_t ctx_addr,
    uint64_t state_addr,
    uint64_t scratch_addr,
    const uint64_t *dev_ins,
    const uint64_t *dev_outs,
    const uint64_t *scalars,
    const int64_t *dims,
    int64_t num_dims,
    int32_t do_sync
) {
    (void)ctx_addr; (void)state_addr; (void)scratch_addr;
    (void)dev_ins; (void)dev_outs; (void)scalars; (void)dims; (void)num_dims; (void)do_sync;
    if (atomic_load_explicit(&g_mock_fail_exec, memory_order_acquire) != 0) {
        return -9;
    }
    return 0;
}

static void assert_accounting_balanced(DfmGpuDevice *d) {
    pthread_mutex_lock(&d->pool_lock);
    int64_t pooled = d->pool_bytes;
    pthread_mutex_unlock(&d->pool_lock);
    int64_t sum = atomic_load_explicit(&d->live_bytes, memory_order_acquire)
                + atomic_load_explicit(&d->inflight_upload_bytes, memory_order_acquire)
                + atomic_load_explicit(&d->retired_bytes, memory_order_acquire)
                + atomic_load_explicit(&d->pending_retire_bytes, memory_order_acquire)
                + pooled
                + atomic_load_explicit(&d->scratch_bytes, memory_order_acquire)
                + atomic_load_explicit(&d->quarantined_bytes, memory_order_acquire);
    int64_t total = atomic_load_explicit(&d->total_tracked_bytes, memory_order_acquire);
    assert(total == sum);
}

static DfmGpuDevice *make_mock_device_ex(int pinned_mode, int max_streams, int unified_mem) {
    g_dfm_priv.pinned = pinned_mode;
    DfmGpuDevice *d = (DfmGpuDevice *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuDevice));
    assert(d != NULL);
    memset(d, 0, sizeof(DfmGpuDevice));
    int mrc0 = pthread_mutex_init(&d->pool_lock, NULL);
    int mrc1 = pthread_mutex_init(&d->retire_lock, NULL);
    int mrc2 = pthread_mutex_init(&d->stream_init_lock, NULL);
    assert(mrc0 == 0 && mrc1 == 0 && mrc2 == 0);
    d->locks_initialized = 1;
    d->ctx_create = mock_ctx_create;
    d->ctx_destroy = mock_ctx_destroy;
    d->ctx_sync = mock_ctx_sync;
    d->mem_info = mock_mem_info;
    d->buf_alloc = mock_buf_alloc;
    d->buf_wrap_host = mock_buf_wrap_host;
    d->buf_wrap_device = mock_buf_wrap_device;
    d->buf_device_ptr = mock_buf_device_ptr;
    d->buf_upload = mock_buf_upload;
    d->buf_to_host = mock_buf_to_host;
    d->buf_destroy = mock_buf_destroy;
    d->host_buf_alloc = mock_host_buf_alloc;
    d->host_buf_destroy = mock_host_buf_destroy;
    d->buf_upload_offset = mock_buf_upload_offset;
    d->buf_to_host_offset = mock_buf_to_host_offset;
    d->device_id = 0;
    d->unified_mem = unified_mem;
    d->use_metal_slabs = 0;
    d->page_size = 4096;
    d->max_streams = max_streams;
    snprintf(d->device_name, sizeof(d->device_name), "MockGPU");
    snprintf(d->device_api, sizeof(d->device_api), "cuda");
    d->empty_buf_addr = mock_buf_alloc(0, 1);
    atomic_init(&d->num_streams, 0);
    atomic_init(&d->memory_limit, 0);
    atomic_init(&d->cache_limit, 0);
    atomic_init(&d->pinned_staging_threshold, DFM_PINNED_STAGING_DEFAULT_THRESHOLD);
    atomic_init(&d->pinned_staging_chunk_bytes, DFM_PINNED_STAGING_DEFAULT_CHUNK);
    atomic_init(&d->pool_needs_trim, 0);
    atomic_init(&d->total_tracked_bytes, 0);
    atomic_init(&d->live_bytes, 0);
    atomic_init(&d->inflight_upload_bytes, 0);
    atomic_init(&d->retired_bytes, 0);
    atomic_init(&d->pending_retire_bytes, 0);
    atomic_init(&d->scratch_bytes, 0);
    atomic_init(&d->quarantined_bytes, 0);
    atomic_init(&d->quarantined_buf_count, 0);
    atomic_init(&d->peak_bytes, 0);
    atomic_init(&d->alloc_seq, 0);
    atomic_init(&d->retired_kernels_count, 0);
    atomic_init(&d->pending_retire_kernels_count, 0);
    atomic_init(&d->destroyed_kernels_count, 0);

    uint64_t ctx0 = mock_ctx_create(0);
    DfmGpuStream *s0 = dfm_gpu_stream_alloc(d, 0, ctx0);
    assert(s0 != NULL);
    int start_rc = dfm_gpu_stream_start(s0);
    assert(start_rc == 0);
    d->streams[0] = s0;
    atomic_store_explicit(&d->num_streams, 1, memory_order_release);
    return d;
}

static DfmGpuDevice *make_mock_device(int pinned_mode, int max_streams) {
    return make_mock_device_ex(pinned_mode, max_streams, 1);
}

static void destroy_mock_device(DfmGpuDevice *d) {
    int td_rc = dfm_gpu_test_teardown_device(d);
    assert(td_rc == 0);
    enif_release_resource(d);
}

static ERL_NIF_TERM make_test_bin(ErlNifEnv *env, const char *s) {
    size_t len = strlen(s);
    ERL_NIF_TERM t = 0;
    unsigned char *p = enif_make_new_binary(env, len, &t);
    assert(p != NULL);
    memcpy(p, s, len);
    return t;
}

static ERL_NIF_TERM make_test_bin_bytes(ErlNifEnv *env, const unsigned char *data, size_t len) {
    ERL_NIF_TERM t = 0;
    unsigned char *p = enif_make_new_binary(env, len, &t);
    assert(p != NULL);
    if (len > 0) memcpy(p, data, len);
    return t;
}

/* ---------------- Test 1: Unpinned inline fallback + reentrant/deep DLPack cascades ---------------- */

typedef struct {
    DfmGpuStream *stream;
    DfmGpuDevice *dev;
    DfmGpuBacking *cascade_owned;
    DfmGpuBacking *cascade_dlpack;
    int reenter_sync;
    int calls;
    int inline_lock_was_free;
} ReentrantDeleterCtx;

static void reentrant_dlpack_deleter(DLManagedTensor *self) {
    ReentrantDeleterCtx *ctx = (ReentrantDeleterCtx *)self->manager_ctx;
    ctx->calls++;

    /* Prove inline_lock is NOT held by checking trylock succeeds! */
    int trc = pthread_mutex_trylock(&ctx->stream->inline_lock);
    assert(trc == 0);
    ctx->inline_lock_was_free = 1;
    pthread_mutex_unlock(&ctx->stream->inline_lock);

    /* Prove re-entering dfm_gpu_submit_job on the same unpinned stream does NOT deadlock! */
    if (ctx->reenter_sync) {
        ErlNifEnv *renv = enif_alloc_env();
        DfmGpuJob *rjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(ctx->dev);
        rjob->kind = DFM_JOB_SYNC;
        rjob->dev = ctx->dev;
        rjob->env = enif_alloc_env();
        rjob->ref = mock_term(&g_mock_ref_node);
        rjob->u.sync.target_seq = 0;
        ERL_NIF_TERM rep = dfm_gpu_submit_job(renv, ctx->stream, rjob);
        assert(enif_is_identical(rep, g_atoms.ok));
        enif_free_env(renv);
    }

    /* Trigger GPU->DLPack->GPU cascade by retiring owned + another DLPack backing. */
    if (ctx->cascade_owned != NULL || ctx->cascade_dlpack != NULL) {
        pthread_mutex_lock(&ctx->dev->retire_lock);
        if (ctx->cascade_owned != NULL) {
            backing_unref_locked(ctx->dev, ctx->cascade_owned);
            ctx->cascade_owned = NULL;
        }
        if (ctx->cascade_dlpack != NULL) {
            backing_unref_locked(ctx->dev, ctx->cascade_dlpack);
            ctx->cascade_dlpack = NULL;
        }
        pthread_mutex_unlock(&ctx->dev->retire_lock);
    }

    free(self);
}

static void submit_inline_sync(DfmGpuDevice *d, DfmGpuStream *s0) {
    ErlNifEnv *env = enif_alloc_env();
    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = enif_alloc_env();
    job->ref = mock_term(&g_mock_ref_node);
    job->u.sync.target_seq = 0;
    ERL_NIF_TERM rep = dfm_gpu_submit_job(env, s0, job);
    assert(enif_is_identical(rep, g_atoms.ok));
    enif_free_env(env);
}

static void test_inline_fallback_dlpack_no_lock_deadlock(void) {
    DfmGpuDevice *d = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    DfmGpuStream *s0 = d->streams[0];
    assert(s0->worker_started == 0);

    /* Case A: DFM_JOB_SYNC drains retired DLPack with reentrant deleter + 2-level cascade. */
    ReentrantDeleterCtx ctx2 = {
        .stream = s0, .dev = d, .cascade_owned = NULL, .cascade_dlpack = NULL,
        .reenter_sync = 0, .calls = 0, .inline_lock_was_free = 0
    };
    DLManagedTensor *dlm2 = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    dlm2->manager_ctx = &ctx2;
    dlm2->deleter = reentrant_dlpack_deleter;

    DfmGpuBacking *bk_casc_dl = make_backing_ex(
        d, mock_buf_alloc(0, 64), NULL, NULL, 64,
        DFM_BACKING_DLPACK, 0, dlm2, 0, -1, 0
    );
    DfmGpuBacking *bk_casc_owned = make_backing(d, mock_buf_alloc(0, 128), malloc(128), NULL, 128, -1, 0);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, 128, memory_order_release);
    commit_backing_telemetry(d, 128);

    ReentrantDeleterCtx ctx1 = {
        .stream = s0, .dev = d, .cascade_owned = bk_casc_owned, .cascade_dlpack = bk_casc_dl,
        .reenter_sync = 1, .calls = 0, .inline_lock_was_free = 0
    };
    DLManagedTensor *dlm1 = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    dlm1->manager_ctx = &ctx1;
    dlm1->deleter = reentrant_dlpack_deleter;

    DfmGpuBacking *bk1 = make_backing_ex(
        d, mock_buf_alloc(0, 64), NULL, NULL, 64,
        DFM_BACKING_DLPACK, 0, dlm1, 0, -1, 0
    );
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, bk1);
    pthread_mutex_unlock(&d->retire_lock);

    submit_inline_sync(d, s0);
    assert(ctx1.calls == 1 && ctx1.inline_lock_was_free == 1);
    assert(ctx2.calls == 1 && ctx2.inline_lock_was_free == 1);
    assert(atomic_load_explicit(&d->retired_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->pending_retire_bytes, memory_order_relaxed) == 0);

    /* Case B: DFM_JOB_INVOKE path on unpinned inline stream also defers DLPack deleters. */
    ReentrantDeleterCtx ctx3 = {
        .stream = s0, .dev = d, .cascade_owned = NULL, .cascade_dlpack = NULL,
        .reenter_sync = 1, .calls = 0, .inline_lock_was_free = 0
    };
    DLManagedTensor *dlm3 = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    dlm3->manager_ctx = &ctx3;
    dlm3->deleter = reentrant_dlpack_deleter;
    DfmGpuBacking *bk3 = make_backing_ex(
        d, mock_buf_alloc(0, 64), NULL, NULL, 64,
        DFM_BACKING_DLPACK, 0, dlm3, 0, -1, 0
    );
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, bk3);
    pthread_mutex_unlock(&d->retire_lock);

    DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
    memset(k, 0, sizeof(*k));
    enif_keep_resource(d);
    k->dev = d;
    k->state_addr = 777;
    k->exec_fn = mock_gpu_exec;
    k->destroy_fn = NULL;
    k->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));

    ErlNifEnv *ienv = enif_alloc_env();
    DfmGpuJob *ijob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    enif_keep_resource(k);
    ijob->kind = DFM_JOB_INVOKE;
    ijob->dev = d;
    ijob->env = enif_alloc_env();
    ijob->ref = mock_term(&g_mock_ref_node);
    ijob->u.invoke.kernel = k;
    ijob->u.invoke.mode = DFM_GPU_MODE_DEVICE_SYNC;
    ijob->u.invoke.in_len = 0;
    ijob->u.invoke.out_len = 0;

    ERL_NIF_TERM irep = dfm_gpu_submit_job(ienv, s0, ijob);
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = enif_get_tuple(ienv, irep, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    assert(ctx3.calls == 1 && ctx3.inline_lock_was_free == 1);
    enif_free_env(ienv);
    enif_release_resource(k);

    /* Case C1: >8-deep DLPack cascade (depth 12) stays intact on d->retired and drains on next op. */
    ReentrantDeleterCtx deep_ctxs[12];
    memset(deep_ctxs, 0, sizeof(deep_ctxs));
    DfmGpuBacking *deep_bks[12];
    for (int i = 11; i >= 0; i--) {
        deep_ctxs[i].stream = s0;
        deep_ctxs[i].dev = d;
        deep_ctxs[i].cascade_dlpack = (i < 11) ? deep_bks[i + 1] : NULL;
        DLManagedTensor *dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm->manager_ctx = &deep_ctxs[i];
        dlm->deleter = reentrant_dlpack_deleter;
        deep_bks[i] = make_backing_ex(
            d, mock_buf_alloc(0, 64), NULL, NULL, 64,
            DFM_BACKING_DLPACK, 0, dlm, 0, -1, 0
        );
    }
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, deep_bks[0]);
    pthread_mutex_unlock(&d->retire_lock);

    submit_inline_sync(d, s0);
    /* Initial pass + 8 cascade passes = 9 deleters run; levels 9..11 stay intact on d->retired. */
    for (int i = 0; i < 9; i++) {
        assert(deep_ctxs[i].calls == 1 && deep_ctxs[i].inline_lock_was_free == 1);
    }
    assert(deep_ctxs[9].calls == 0);
    pthread_mutex_lock(&d->retire_lock);
    int still_retired = (d->retired != NULL);
    pthread_mutex_unlock(&d->retire_lock);
    assert(still_retired == 1);

    submit_inline_sync(d, s0);
    for (int i = 0; i < 12; i++) {
        assert(deep_ctxs[i].calls == 1 && deep_ctxs[i].inline_lock_was_free == 1);
    }
    pthread_mutex_lock(&d->retire_lock);
    assert(d->retired == NULL);
    pthread_mutex_unlock(&d->retire_lock);

    /* Case D: post_unlock_deleter_ptr (extra_dlm) path in dfm_gpu_inline_finish_dlpack_deleters. */
    unsigned char raw_unaligned[32];
    memset(raw_unaligned, 0x5A, sizeof(raw_unaligned));
    uint64_t unaligned_addr = (uint64_t)(uintptr_t)(raw_unaligned + 1);
    ReentrantDeleterCtx extra_ctx = {
        .stream = s0, .dev = d, .cascade_owned = NULL, .cascade_dlpack = NULL,
        .reenter_sync = 1, .calls = 0, .inline_lock_was_free = 0
    };
    DLManagedTensor *extra_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    extra_dlm->manager_ctx = &extra_ctx;
    extra_dlm->deleter = reentrant_dlpack_deleter;

    ErlNifEnv *denv = enif_alloc_env();
    DfmGpuJob *djob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    djob->kind = DFM_JOB_FROM_DLPACK;
    djob->dev = d;
    djob->env = enif_alloc_env();
    djob->ref = mock_term(&g_mock_ref_node);
    djob->u.from_dlpack.cap = NULL;
    djob->u.from_dlpack.dlm = extra_dlm;
    djob->u.from_dlpack.versioned = 0;
    djob->u.from_dlpack.eff_addr = unaligned_addr;
    djob->u.from_dlpack.nbytes = 16;
    djob->u.from_dlpack.dl_device_type = kDLCPU;
    djob->u.from_dlpack.type_code = kDLFloat;
    djob->u.from_dlpack.bits = 32;
    djob->u.from_dlpack.ndim = 1;
    djob->u.from_dlpack.shape[0] = 4;
    djob->u.from_dlpack.copy_if_unaligned = 1;
    djob->u.from_dlpack.copy_if_host = 1;

    ERL_NIF_TERM drep = dfm_gpu_submit_job(denv, s0, djob);
    got_tpl = enif_get_tuple(denv, drep, &arity, &elems);
    assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
    assert(extra_ctx.calls == 1 && extra_ctx.inline_lock_was_free == 1);
    enif_free_env(denv);

    /* Case E1: Generous memory_limit avoids unnecessary force_sync when well below limit. */
    submit_inline_sync(d, s0);
    flush_pool(d);
    assert(tracked_total_bytes(d) == 0);
    assert_accounting_balanced(d);
    atomic_store_explicit(&d->memory_limit, 64 * 1024 * 1024, memory_order_relaxed);
    atomic_store_explicit(&s0->submitted_seq, 5, memory_order_relaxed);
    atomic_store_explicit(&s0->completed_seq, 4, memory_order_relaxed);
    DfmGpuBacking *inflight_bk = make_backing(d, mock_buf_alloc(0, 4096), malloc(4096), NULL, 4096, 0, 5);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
    commit_backing_telemetry(d, 4096);
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, inflight_bk);
    pthread_mutex_unlock(&d->retire_lock);

    {
        uint64_t syncs_before = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed);
        ErlNifEnv *henv = enif_alloc_env();
        unsigned char hpay[64];
        memset(hpay, 0x11, sizeof(hpay));
        ERL_NIF_TERM hargv[3] = {
            enif_make_resource(henv, d), make_test_bin_bytes(henv, hpay, sizeof(hpay)), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM hrep = nif_gpu_from_binary_async(henv, 3, hargv);
        got_tpl = enif_get_tuple(henv, hrep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
        /* Well below memory_limit (4096 + 4096 <= 64 MiB): pre-job flush MUST NOT force ctx_sync! */
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == syncs_before);
        enif_free_env(henv);
    }

    /* Case E2: Tight memory_limit with retired DLPack-wrapped owned backing avoids soft OOM. */
    submit_inline_sync(d, s0);
    flush_pool(d);
    assert(tracked_total_bytes(d) == 0);
    assert_accounting_balanced(d);
    atomic_store_explicit(&d->memory_limit, 4096, memory_order_relaxed);
    DfmGpuBacking *owned_a = make_backing(d, mock_buf_alloc(0, 4096), malloc(4096), NULL, 4096, -1, 0);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
    commit_backing_telemetry(d, 4096);
    ReentrantDeleterCtx wrap_ctx = {
        .stream = s0, .dev = d, .cascade_owned = owned_a, .cascade_dlpack = NULL,
        .reenter_sync = 0, .calls = 0, .inline_lock_was_free = 0
    };
    DLManagedTensor *wrap_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    wrap_dlm->manager_ctx = &wrap_ctx;
    wrap_dlm->deleter = reentrant_dlpack_deleter;
    DfmGpuBacking *dl_b = make_backing_ex(
        d, mock_buf_alloc(0, 4096), NULL, NULL, 4096,
        DFM_BACKING_DLPACK, 0, wrap_dlm, 0, -1, 0
    );
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, dl_b);
    pthread_mutex_unlock(&d->retire_lock);

    ErlNifEnv *fenv = enif_alloc_env();
    unsigned char payload[64];
    memset(payload, 0x3C, sizeof(payload));
    ERL_NIF_TERM dev_t = enif_make_resource(fenv, d);
    ERL_NIF_TERM bin_t = make_test_bin_bytes(fenv, payload, sizeof(payload));
    ERL_NIF_TERM fargv[3] = { dev_t, bin_t, mock_term(&g_mock_ref_node) };
    ERL_NIF_TERM frep = nif_gpu_from_binary_async(fenv, 3, fargv);
    got_tpl = enif_get_tuple(fenv, frep, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    assert(wrap_ctx.calls == 1 && wrap_ctx.inline_lock_was_free == 1);
    enif_free_env(fenv);
    atomic_store_explicit(&d->memory_limit, 0, memory_order_relaxed);

    /* Case E3: Zero-copy FROM_POINTER / FROM_DLPACK under tight memory_limit MUST NOT force ctx_sync. */
    {
        submit_inline_sync(d, s0);
        flush_pool(d);
        assert(tracked_total_bytes(d) == 0);
        atomic_store_explicit(&d->memory_limit, 4096, memory_order_relaxed);
        atomic_store_explicit(&s0->submitted_seq, 9, memory_order_relaxed);
        atomic_store_explicit(&s0->completed_seq, 8, memory_order_relaxed);
        DfmGpuBacking *inflight_e3 = make_backing(d, mock_buf_alloc(0, 4096), malloc(4096), NULL, 4096, 0, 9);
        atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
        commit_backing_telemetry(d, 4096);
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, inflight_e3);
        pthread_mutex_unlock(&d->retire_lock);

        void *aligned_host = NULL;
        int pm_rc = posix_memalign(&aligned_host, 4096, 4096);
        assert(pm_rc == 0 && aligned_host != NULL);
        memset(aligned_host, 0x22, 4096);

        uint64_t syncs_before = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed);

        /* Aligned unified FROM_POINTER with copy_if_unaligned=1 is zero-copy (est_alloc == 0). */
        ErlNifEnv *penv = enif_alloc_env();
        DfmGpuJob *pjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d);
        pjob->kind = DFM_JOB_FROM_POINTER;
        pjob->dev = d;
        pjob->env = enif_alloc_env();
        pjob->ref = mock_term(&g_mock_ref_node);
        pjob->u.from_ptr.addr = (uint64_t)(uintptr_t)aligned_host;
        pjob->u.from_ptr.nbytes = 4096;
        pjob->u.from_ptr.writable = 0;
        pjob->u.from_ptr.copy_if_unaligned = 1;
        ERL_NIF_TERM prep = dfm_gpu_submit_job(penv, s0, pjob);
        got_tpl = enif_get_tuple(penv, prep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == syncs_before);
        enif_free_env(penv);

        /* Aligned unified kDLCPU FROM_DLPACK with copy flags set is zero-copy (est_alloc == 0). */
        ReentrantDeleterCtx e3_ctx = {
            .stream = s0, .dev = d, .cascade_owned = NULL, .cascade_dlpack = NULL,
            .reenter_sync = 0, .calls = 0, .inline_lock_was_free = 0
        };
        DLManagedTensor *e3_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        e3_dlm->manager_ctx = &e3_ctx;
        e3_dlm->deleter = reentrant_dlpack_deleter;
        ErlNifEnv *dlenv = enif_alloc_env();
        DfmGpuJob *dljob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d);
        dljob->kind = DFM_JOB_FROM_DLPACK;
        dljob->dev = d;
        dljob->env = enif_alloc_env();
        dljob->ref = mock_term(&g_mock_ref_node);
        dljob->u.from_dlpack.cap = NULL;
        dljob->u.from_dlpack.dlm = e3_dlm;
        dljob->u.from_dlpack.versioned = 0;
        dljob->u.from_dlpack.eff_addr = (uint64_t)(uintptr_t)aligned_host;
        dljob->u.from_dlpack.nbytes = 4096;
        dljob->u.from_dlpack.dl_device_type = kDLCPU;
        dljob->u.from_dlpack.type_code = kDLFloat;
        dljob->u.from_dlpack.bits = 32;
        dljob->u.from_dlpack.ndim = 1;
        dljob->u.from_dlpack.shape[0] = 1024;
        dljob->u.from_dlpack.copy_if_unaligned = 1;
        dljob->u.from_dlpack.copy_if_host = 1;
        ERL_NIF_TERM dlrep = dfm_gpu_submit_job(dlenv, s0, dljob);
        got_tpl = enif_get_tuple(dlenv, dlrep, &arity, &elems);
        assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == syncs_before);
        enif_free_env(dlenv);

        /* Zero-copy kDLCUDA FROM_DLPACK with copy flags set also MUST NOT force ctx_sync. */
        ReentrantDeleterCtx e3_cuda_ctx = {
            .stream = s0, .dev = d, .cascade_owned = NULL, .cascade_dlpack = NULL,
            .reenter_sync = 0, .calls = 0, .inline_lock_was_free = 0
        };
        DLManagedTensor *e3_cuda_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        e3_cuda_dlm->manager_ctx = &e3_cuda_ctx;
        e3_cuda_dlm->deleter = reentrant_dlpack_deleter;
        ErlNifEnv *cenv = enif_alloc_env();
        DfmGpuJob *cjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d);
        cjob->kind = DFM_JOB_FROM_DLPACK;
        cjob->dev = d;
        cjob->env = enif_alloc_env();
        cjob->ref = mock_term(&g_mock_ref_node);
        cjob->u.from_dlpack.cap = NULL;
        cjob->u.from_dlpack.dlm = e3_cuda_dlm;
        cjob->u.from_dlpack.versioned = 0;
        cjob->u.from_dlpack.eff_addr = 0x100000ULL;
        cjob->u.from_dlpack.nbytes = 4096;
        cjob->u.from_dlpack.dl_device_type = kDLCUDA;
        cjob->u.from_dlpack.type_code = kDLFloat;
        cjob->u.from_dlpack.bits = 32;
        cjob->u.from_dlpack.ndim = 1;
        cjob->u.from_dlpack.shape[0] = 1024;
        cjob->u.from_dlpack.copy_if_unaligned = 1;
        cjob->u.from_dlpack.copy_if_host = 1;
        ERL_NIF_TERM crep = dfm_gpu_submit_job(cenv, s0, cjob);
        got_tpl = enif_get_tuple(cenv, crep, &arity, &elems);
        assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == syncs_before);
        enif_free_env(cenv);

        submit_inline_sync(d, s0);
        assert(e3_ctx.calls == 1 && e3_cuda_ctx.calls == 1);
        free(aligned_host);
        flush_pool(d);
        atomic_store_explicit(&d->memory_limit, 0, memory_order_relaxed);
        assert_accounting_balanced(d);
    }

    /* Case F: Unpinned inline DFM_JOB_CLEAR_CACHE flushes pool again after DLPack deleter cascade. */
    {
        submit_inline_sync(d, s0);
        flush_pool(d);
        atomic_store_explicit(&d->cache_limit, 64 * 1024 * 1024, memory_order_relaxed);
        DfmGpuBacking *casc_owned = make_backing(d, mock_buf_alloc(0, 4096), malloc(4096), NULL, 4096, -1, 0);
        atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
        commit_backing_telemetry(d, 4096);
        ReentrantDeleterCtx clear_ctx = {
            .stream = s0, .dev = d, .cascade_owned = casc_owned, .cascade_dlpack = NULL,
            .reenter_sync = 0, .calls = 0, .inline_lock_was_free = 0
        };
        DLManagedTensor *clear_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        clear_dlm->manager_ctx = &clear_ctx;
        clear_dlm->deleter = reentrant_dlpack_deleter;
        DfmGpuBacking *clear_dl = make_backing_ex(
            d, mock_buf_alloc(0, 4096), NULL, NULL, 4096,
            DFM_BACKING_DLPACK, 0, clear_dlm, 0, -1, 0
        );
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, clear_dl);
        pthread_mutex_unlock(&d->retire_lock);

        ErlNifEnv *clenv = enif_alloc_env();
        DfmGpuJob *cljob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d);
        cljob->kind = DFM_JOB_CLEAR_CACHE;
        cljob->dev = d;
        cljob->env = enif_alloc_env();
        cljob->ref = mock_term(&g_mock_ref_node);
        ERL_NIF_TERM clrep = dfm_gpu_submit_job(clenv, s0, cljob);
        assert(enif_is_identical(clrep, g_atoms.ok));
        assert(clear_ctx.calls == 1 && clear_ctx.inline_lock_was_free == 1);
        /* Cascaded owned backing MUST NOT remain pooled after DFM_JOB_CLEAR_CACHE! */
        assert(d->pool_count == 0 && d->pool_bytes == 0);
        assert(tracked_total_bytes(d) == 0);
        assert_accounting_balanced(d);
        enif_free_env(clenv);
        atomic_store_explicit(&d->cache_limit, 0, memory_order_relaxed);
    }

    /* Case C2: >8-deep (depth 12) cascade left on d->retired drains cleanly during teardown. */
    ReentrantDeleterCtx td_ctxs[12];
    memset(td_ctxs, 0, sizeof(td_ctxs));
    DfmGpuBacking *td_bks[12];
    for (int i = 11; i >= 0; i--) {
        td_ctxs[i].stream = s0;
        td_ctxs[i].dev = d;
        td_ctxs[i].cascade_dlpack = (i < 11) ? td_bks[i + 1] : NULL;
        DLManagedTensor *dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm->manager_ctx = &td_ctxs[i];
        dlm->deleter = reentrant_dlpack_deleter;
        td_bks[i] = make_backing_ex(
            d, mock_buf_alloc(0, 64), NULL, NULL, 64,
            DFM_BACKING_DLPACK, 0, dlm, 0, -1, 0
        );
    }
    pthread_mutex_lock(&d->retire_lock);
    backing_unref_locked(d, td_bks[0]);
    pthread_mutex_unlock(&d->retire_lock);

    int td_rc = dfm_gpu_test_teardown_device(d);
    assert(td_rc == 0);
    for (int i = 0; i < 12; i++) {
        assert(td_ctxs[i].calls == 1);
    }
    assert(d->retired == NULL);
    enif_release_resource(d);
    printf("PASS: test_inline_fallback_dlpack_no_lock_deadlock\n");
}

/* ---------------- Test 2: DirtyCpu pre-alloc OOM + legacy deferred-queue drain ---------------- */

static void test_dirty_cpu_prealloc_oom_and_legacy_deferred_drain(void) {
    /* Subtest 2A: nif_gpu_from_binary_dirty_cpu pre-allocates before popping from d->pool. */
    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    atomic_store_explicit(&d->cache_limit, 64 * 1024 * 1024, memory_order_relaxed);

    int64_t ab = quantize_alloc_bytes(d, 4096);
    void *pooled_host = malloc((size_t)ab);
    assert(pooled_host != NULL);
    memset(pooled_host, 0xCD, (size_t)ab);
    unsigned char sentinel_bytes[4096];
    memset(sentinel_bytes, 0xCD, sizeof(sentinel_bytes));
    uint64_t pooled_addr = mock_buf_alloc(0, ab);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, ab, memory_order_release);
    pool_push_idle(d, pooled_addr, pooled_host, NULL, ab);
    assert(d->pool_count == 1 && d->pool_bytes == ab);
    assert_accounting_balanced(d);

    ErlNifEnv *env = enif_alloc_env();
    unsigned char src_bytes[4096];
    for (size_t i = 0; i < sizeof(src_bytes); i++) src_bytes[i] = (unsigned char)(i & 0xFF);
    ERL_NIF_TERM dev_t = enif_make_resource(env, d);
    ERL_NIF_TERM bin_t = make_test_bin_bytes(env, src_bytes, sizeof(src_bytes));
    ERL_NIF_TERM argv[3] = { dev_t, bin_t, mock_term(&g_mock_ref_node) };

    /* 2A-1: Fail malloc(DfmGpuBacking) -> pool buffer & contents untouched, zero byte/seq drift. */
    g_tls_alloc_fail_mode = 1;
    ERL_NIF_TERM r1 = nif_gpu_from_binary_dirty_cpu(env, 3, argv);
    g_tls_alloc_fail_mode = 0;
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = enif_get_tuple(env, r1, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(d->pool_count == 1 && d->pool_bytes == ab);
    assert(atomic_load_explicit(&d->live_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->inflight_upload_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->retired_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->alloc_seq, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->peak_bytes, memory_order_relaxed) == 0);
    assert(memcmp(pooled_host, sentinel_bytes, sizeof(sentinel_bytes)) == 0);
    assert_accounting_balanced(d);

    /* 2A-2: Fail enif_alloc_resource(DFM_GPU_BUF_TYPE) -> pool buffer untouched, zero leak. */
    g_mock_fail_res_type = DFM_GPU_BUF_TYPE;
    g_mock_fail_res_next = 1;
    ERL_NIF_TERM r2 = nif_gpu_from_binary_dirty_cpu(env, 3, argv);
    g_mock_fail_res_type = NULL;
    got_tpl = enif_get_tuple(env, r2, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(d->pool_count == 1 && d->pool_bytes == ab);
    assert(atomic_load_explicit(&d->live_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->inflight_upload_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->retired_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->alloc_seq, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->peak_bytes, memory_order_relaxed) == 0);
    assert(memcmp(pooled_host, sentinel_bytes, sizeof(sentinel_bytes)) == 0);
    assert_accounting_balanced(d);

    /* 2A-4: Pool-miss rollback (8192B misses 4096B pool, job calloc fails -> clean rollback). */
    {
        unsigned char big_bytes[8192];
        memset(big_bytes, 0x77, sizeof(big_bytes));
        ERL_NIF_TERM big_bin = make_test_bin_bytes(env, big_bytes, sizeof(big_bytes));
        ERL_NIF_TERM miss_argv[3] = { dev_t, big_bin, mock_term(&g_mock_ref_node) };
        /* Countdown=1 lets pre_bk malloc succeed, then fails calloc(1, sizeof(DfmGpuJob)). */
        g_tls_alloc_fail_mode = 2;
        g_tls_alloc_countdown = 1;
        ERL_NIF_TERM rm = nif_gpu_from_binary_dirty_cpu(env, 3, miss_argv);
        g_tls_alloc_fail_mode = 0;
        got_tpl = enif_get_tuple(env, rm, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(d->pool_count == 1 && d->pool_bytes == ab);
        assert(atomic_load_explicit(&d->inflight_upload_bytes, memory_order_relaxed) == 0);
        assert(atomic_load_explicit(&d->live_bytes, memory_order_relaxed) == 0);
        assert_accounting_balanced(d);
    }

    /* 2A-3: With OOM off, exact pooled buffer is popped, copied, and accounted cleanly. */
    ERL_NIF_TERM r3 = nif_gpu_from_binary_dirty_cpu(env, 3, argv);
    got_tpl = enif_get_tuple(env, r3, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    assert(d->pool_count == 0 && d->pool_bytes == 0);
    assert(atomic_load_explicit(&d->live_bytes, memory_order_relaxed) == ab);
    assert(atomic_load_explicit(&d->inflight_upload_bytes, memory_order_relaxed) == 0);
    assert(memcmp(pooled_host, src_bytes, sizeof(src_bytes)) == 0);

    /* Release env -> dfm_gpu_buf_dtor calls backing_unref_locked (retired += ab before live -= ab). */
    enif_free_env(env);
    assert(atomic_load_explicit(&d->live_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->retired_bytes, memory_order_relaxed) == ab);
    destroy_mock_device(d);

    /* Subtest 2B: Legacy deferred_inline + deferred_bufs + pool_needs_trim drain on ABI-13 worker. */
    atomic_store_explicit(&g_mock_buf_destroys, 0, memory_order_relaxed);
    atomic_store_explicit(&g_mock_off_worker_destroys, 0, memory_order_relaxed);
    DfmGpuDevice *d2 = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    assert(d2->streams[0]->worker_started == 1);
    g_mock_expected_worker_tid = d2->streams[0]->worker_tid;
    atomic_store_explicit(&g_mock_check_worker_tid, 1, memory_order_release);
    atomic_store_explicit(&d2->cache_limit, 0, memory_order_relaxed);

    pthread_mutex_lock(&d2->retire_lock);
    for (int i = 0; i < DFM_DEFERRED_INLINE_CAP; i++) {
        PooledGpuBuf *slot = &d2->deferred_inline[d2->deferred_inline_count++];
        slot->buf_addr = mock_buf_alloc(0, 4096);
        slot->host_mem = malloc(4096);
        slot->slab = NULL;
        slot->alloc_bytes = 4096;
        atomic_fetch_add_explicit(&d2->total_tracked_bytes, 4096, memory_order_release);
    }
    for (int i = 0; i < 4; i++) {
        DfmDeferredBuf *nb = (DfmDeferredBuf *)malloc(sizeof(DfmDeferredBuf));
        nb->buf_addr = mock_buf_alloc(0, 4096);
        nb->host_mem = malloc(4096);
        nb->slab = NULL;
        nb->alloc_bytes = 4096;
        nb->next = d2->deferred_bufs;
        d2->deferred_bufs = nb;
        atomic_fetch_add_explicit(&d2->total_tracked_bytes, 4096, memory_order_release);
    }
    pthread_mutex_unlock(&d2->retire_lock);
    atomic_store_explicit(&d2->pool_needs_trim, 1, memory_order_release);

    ErlNifEnv *senv = enif_alloc_env();
    DfmGpuJob *sjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d2);
    sjob->kind = DFM_JOB_SYNC;
    sjob->dev = d2;
    sjob->env = enif_alloc_env();
    sjob->ref = mock_term(&g_mock_ref_node);
    sjob->u.sync.target_seq = 0;
    uint64_t sends_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
    ERL_NIF_TERM sub_rep = dfm_gpu_submit_job(senv, d2->streams[0], sjob);
    assert(enif_is_identical(sub_rep, g_atoms.pending));
    int waited = wait_for_send_count_gt(sends_before, 5000);
    assert(waited == 1);
    enif_free_env(senv);

    atomic_store_explicit(&g_mock_check_worker_tid, 0, memory_order_release);
    assert(atomic_load_explicit(&g_mock_off_worker_destroys, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == DFM_DEFERRED_INLINE_CAP + 4);
    assert(atomic_load_explicit(&d2->pool_needs_trim, memory_order_acquire) == 0);
    destroy_mock_device(d2);

    /* Subtest 2C: pool_push_idle with buf_addr == 0 releases non-NULL Metal slab cleanly. */
    DfmGpuDevice *d3 = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    DfmMetalSlab *sl = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
    sl->base_host = malloc(4096);
    sl->slab_buf_addr = mock_buf_alloc(0, 4096);
    sl->capacity = 4096;
    sl->alloc_count = 1;
    pthread_mutex_lock(&d3->pool_lock);
    d3->slabs = sl;
    d3->slab_count = 1;
    d3->slab_total_bytes = 4096;
    pthread_mutex_unlock(&d3->pool_lock);
    atomic_fetch_add_explicit(&d3->total_tracked_bytes, 4096, memory_order_release);
    pool_push_idle(d3, 0, sl->base_host, sl, 4096);
    assert(d3->slab_count == 0 && d3->slabs == NULL);
    assert_accounting_balanced(d3);
    destroy_mock_device(d3);

    /* Subtest 2D: total_tracked_bytes stays accounted until buf_destroy finishes across all pool paths. */
    {
        DfmGpuDevice *d4 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0);
        DfmGpuStream *s4 = d4->streams[0];
        g_mock_destroy_watch_dev = d4;

        /* 1. pool_push_idle with cap <= 0 must still account alloc_bytes inside buf_destroy. */
        atomic_store_explicit(&d4->cache_limit, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&d4->total_tracked_bytes, 4096, memory_order_release);
        g_mock_destroy_min_tracked = 4096;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        pool_push_idle(d4, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 0);
        assert_accounting_balanced(d4);

        /* 2. pool_push_idle eviction must keep evicted bytes accounted during buf_destroy. */
        atomic_store_explicit(&d4->cache_limit, 4096, memory_order_relaxed);
        atomic_fetch_add_explicit(&d4->total_tracked_bytes, 4096, memory_order_release);
        pool_push_idle(d4, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        atomic_fetch_add_explicit(&d4->total_tracked_bytes, 4096, memory_order_release);
        /* Incoming 4096 + evicted 4096 = 8192 must still be accounted while evicted destroys! */
        g_mock_destroy_min_tracked = 8192;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        pool_push_idle(d4, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 4096 && d4->pool_count == 1 && d4->pool_bytes == 4096);
        assert_accounting_balanced(d4);

        /* 3. trim_pool_to_limit must keep evicted bytes accounted during buf_destroy. */
        atomic_store_explicit(&d4->cache_limit, 0, memory_order_relaxed);
        g_mock_destroy_min_tracked = 4096;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        trim_pool_to_limit(d4);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 0 && d4->pool_count == 0);
        assert_accounting_balanced(d4);

        /* 4. flush_pool must keep evicted bytes accounted during buf_destroy. */
        atomic_store_explicit(&d4->cache_limit, 65536, memory_order_relaxed);
        atomic_fetch_add_explicit(&d4->total_tracked_bytes, 4096, memory_order_release);
        pool_push_idle(d4, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        g_mock_destroy_min_tracked = 4096;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        flush_pool(d4);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 0 && d4->pool_count == 0);
        assert_accounting_balanced(d4);

        /* 5. pool_acquire_buf eviction under memory_limit must keep evicted + new reservation accounted during destroy. */
        atomic_store_explicit(&d4->memory_limit, 8192, memory_order_relaxed);
        atomic_fetch_add_explicit(&d4->total_tracked_bytes, 4096, memory_order_release);
        pool_push_idle(d4, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        /* Request fresh 8192B: evicts 4096B and reserves 8192B before destroying 4096B -> >= 12288 during destroy! */
        g_mock_destroy_min_tracked = 12288;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        void *acq_host = NULL;
        DfmMetalSlab *acq_slab = NULL;
        int oom_hard = 0;
        uint64_t acq_addr = pool_acquire_buf(s4, 8192, 0, 1, &acq_host, &acq_slab, &oom_hard, NULL);
        assert(acq_addr != 0 && oom_hard == 0);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 8192);
        assert(atomic_load_explicit(&d4->inflight_upload_bytes, memory_order_acquire) == 8192);
        assert_accounting_balanced(d4);

        /* Clean up acquired buffer via pool_push_idle (cap=0 -> destroy with min_tracked=8192). */
        atomic_store_explicit(&d4->cache_limit, 0, memory_order_relaxed);
        g_mock_destroy_min_tracked = 8192;
        atomic_store_explicit(&g_mock_destroy_watch_hits, 0, memory_order_relaxed);
        pool_push_idle(d4, acq_addr, acq_host, acq_slab, 8192);
        atomic_fetch_sub_explicit(&d4->inflight_upload_bytes, 8192, memory_order_relaxed);
        assert(atomic_load_explicit(&g_mock_destroy_watch_hits, memory_order_relaxed) == 1);
        assert(tracked_total_bytes(d4) == 0);
        assert_accounting_balanced(d4);

        g_mock_destroy_watch_dev = NULL;
        g_mock_destroy_min_tracked = 0;
        destroy_mock_device(d4);
    }

    /* Subtest 2E: pool_push_idle reloads cache_limit under pool_lock (incl. after batch unlock/relock). */
    {
        DfmGpuDevice *d5 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0);
        atomic_store_explicit(&d5->cache_limit, 160LL * 1024, memory_order_release);
        for (int i = 0; i < 33; i++) {
            atomic_fetch_add_explicit(&d5->total_tracked_bytes, 4096, memory_order_release);
            pool_push_idle(d5, mock_buf_alloc(0, 4096), NULL, NULL, 4096);
        }
        assert(d5->pool_count == 33 && d5->pool_bytes == 33LL * 4096);

        /* Lower cache_limit so pushing 8192B must evict all 33 entries (>32 stack batch); fail batch
         * malloc on first growth past the 32-entry stack batch so pool_push_idle unlocks mid-eviction,
         * during which mock_buf_destroy zeroes cache_limit and runs trim_pool_to_limit. Reloading
         * cache_limit on relock must prevent insertion. */
        atomic_store_explicit(&d5->cache_limit, 8192, memory_order_release);
        atomic_fetch_add_explicit(&d5->total_tracked_bytes, 8192, memory_order_release);
        g_mock_destroy_zero_cache_dev = d5;
        atomic_store_explicit(&g_mock_destroy_zero_cache_fired, 0, memory_order_release);
        g_tls_alloc_fail_mode = 1;
        pool_push_idle(d5, mock_buf_alloc(0, 8192), NULL, NULL, 8192);
        g_tls_alloc_fail_mode = 0;
        g_mock_destroy_zero_cache_dev = NULL;

        assert(atomic_load_explicit(&g_mock_destroy_zero_cache_fired, memory_order_acquire) == 1);
        assert(d5->pool_count == 0 && d5->pool_bytes == 0);
        assert(tracked_total_bytes(d5) == 0);
        assert_accounting_balanced(d5);
        destroy_mock_device(d5);
    }

    /* Subtest 2F: Signed int64_t overflow guard on total_tracked_bytes and post-eviction oom_hard reset. */
    {
        DfmGpuDevice *d6 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0);
        DfmGpuStream *s6 = d6->streams[0];
        atomic_store_explicit(&d6->memory_limit, 0, memory_order_relaxed);

        /* 1. Exact INT64_MAX sentinel checks run first with 0 tracked bytes so try_reserve_tracked_bytes
         *    cannot mask removal of the explicit INT64_MAX guards in pool_acquire_buf/ensure_scratch. */
        void *h = NULL;
        DfmMetalSlab *sl6 = NULL;
        int oom_hard = 0;
        int64_t qmax = quantize_alloc_bytes(d6, INT64_MAX);
        assert(qmax == INT64_MAX);
        uint64_t a1 = pool_acquire_buf(s6, qmax, 0, 1, &h, &sl6, &oom_hard, NULL);
        assert(a1 == 0 && oom_hard == 1);
        assert(atomic_load_explicit(&d6->total_tracked_bytes, memory_order_acquire) == 0);
        assert(atomic_load_explicit(&d6->inflight_upload_bytes, memory_order_acquire) == 0);

        oom_hard = 0;
        int sr1 = ensure_scratch_stream_ex(s6, INT64_MAX, 0, 0, &oom_hard, NULL);
        assert(sr1 == -1 && oom_hard == 1);
        assert(atomic_load_explicit(&d6->total_tracked_bytes, memory_order_acquire) == 0);

        /* 2. Seed 4096 tracked bytes and verify near-INT64_MAX overflow rejection in pool_acquire_buf. */
        atomic_store_explicit(&d6->live_bytes, 4096, memory_order_relaxed);
        atomic_store_explicit(&d6->total_tracked_bytes, 4096, memory_order_release);

        oom_hard = 0;
        uint64_t a2 = pool_acquire_buf(s6, INT64_MAX - 2048, 0, 1, &h, &sl6, &oom_hard, NULL);
        assert(a2 == 0 && oom_hard == 1);
        assert(atomic_load_explicit(&d6->total_tracked_bytes, memory_order_acquire) == 4096);
        assert(atomic_load_explicit(&d6->inflight_upload_bytes, memory_order_acquire) == 0);

        /* 3. ensure_scratch_stream_ex rejects tracked+target overflow cleanly. */
        int64_t huge_non_sat = quantize_alloc_bytes(d6, (INT64_MAX / 2) + 4096);
        assert(huge_non_sat > 0 && huge_non_sat < INT64_MAX);
        atomic_store_explicit(&d6->live_bytes, huge_non_sat, memory_order_relaxed);
        atomic_store_explicit(&d6->total_tracked_bytes, huge_non_sat, memory_order_release);
        oom_hard = 0;
        int sr2 = ensure_scratch_stream_ex(s6, huge_non_sat, 0, 0, &oom_hard, NULL);
        assert(sr2 == -1 && oom_hard == 1);
        assert(atomic_load_explicit(&d6->total_tracked_bytes, memory_order_acquire) == huge_non_sat);
        assert(atomic_load_explicit(&d6->inflight_upload_bytes, memory_order_acquire) == 0);

        /* 4. Post-eviction reservation recovery near INT64_MAX must not leave stale oom_hard == 1
         *    when a subsequent driver buf_alloc fails. */
        atomic_store_explicit(&d6->live_bytes, 0, memory_order_relaxed);
        atomic_store_explicit(&d6->total_tracked_bytes, 0, memory_order_release);
        atomic_store_explicit(&d6->cache_limit, 16384, memory_order_release);
        atomic_fetch_add_explicit(&d6->total_tracked_bytes, 12288, memory_order_release);
        pool_push_idle(d6, mock_buf_alloc(0, 12288), NULL, NULL, 12288);
        assert(d6->pool_count == 1 && d6->pool_bytes == 12288);

        int64_t base_live = INT64_MAX - 16384;
        atomic_store_explicit(&d6->live_bytes, base_live, memory_order_relaxed);
        atomic_store_explicit(&d6->total_tracked_bytes, base_live + 12288, memory_order_release);
        atomic_store_explicit(&d6->memory_limit, INT64_MAX - 8192, memory_order_relaxed);
        assert_accounting_balanced(d6);

        oom_hard = 0;
        atomic_store_explicit(&g_mock_fail_buf_alloc, 1, memory_order_release);
        uint64_t a3 = pool_acquire_buf(s6, 8192, 0, 1, &h, &sl6, &oom_hard, NULL);
        atomic_store_explicit(&g_mock_fail_buf_alloc, 0, memory_order_release);
        assert(a3 == 0 && oom_hard == 0);
        assert(d6->pool_count == 0 && d6->pool_bytes == 0);
        assert(atomic_load_explicit(&d6->total_tracked_bytes, memory_order_acquire) == base_live);
        assert(atomic_load_explicit(&d6->inflight_upload_bytes, memory_order_acquire) == 0);
        assert_accounting_balanced(d6);

        /* Restore accounting to zero before teardown. */
        atomic_store_explicit(&d6->memory_limit, 0, memory_order_relaxed);
        atomic_store_explicit(&d6->cache_limit, 0, memory_order_release);
        atomic_store_explicit(&d6->live_bytes, 0, memory_order_relaxed);
        atomic_store_explicit(&d6->total_tracked_bytes, 0, memory_order_release);
        assert_accounting_balanced(d6);
        destroy_mock_device(d6);
    }

    printf("PASS: test_dirty_cpu_prealloc_oom_and_legacy_deferred_drain\n");
}

/* ---------------- Test 3: nif_lock_and_preload_runtime OOM + taint + retry merge ---------------- */

static void reset_global_rt_for_test(void) {
    DfmRtState *rt = get_rt();
    pthread_mutex_lock(&rt->lock);
    free(rt->sha);
    rt->sha = NULL;
    rt->sha_len = 0;
    if (rt->basenames) {
        for (size_t i = 0; i < rt->lib_count; i++) free(rt->basenames[i]);
        free(rt->basenames);
        rt->basenames = NULL;
    }
    free(rt->bases); rt->bases = NULL;
    free(rt->devs); rt->devs = NULL;
    free(rt->inos); rt->inos = NULL;
    rt->lib_count = 0;
    atomic_store_explicit(&rt->locked, 0, memory_order_release);
    atomic_store_explicit(&rt->tainted, 0, memory_order_release);
    pthread_mutex_unlock(&rt->lock);
}

static void build_dummy_shared_lib(const char *c_path, const char *so_path, const char *sym_name) {
    FILE *fp = fopen(c_path, "w");
    assert(fp != NULL);
    fprintf(fp, "int %s(void) { return 42; }\n", sym_name);
    fclose(fp);

    char cmd[PATH_MAX * 3];
#if defined(__APPLE__)
    snprintf(cmd, sizeof(cmd), "cc -dynamiclib -o \"%s\" \"%s\"", so_path, c_path);
#else
    snprintf(cmd, sizeof(cmd), "cc -shared -fPIC -o \"%s\" \"%s\"", so_path, c_path);
#endif
    int sys_rc = system(cmd);
    assert(sys_rc == 0);
}

static void test_preload_runtime_oom_and_taint(void) {
    char tmp_dir[] = "/tmp/dfm_safety_rt_XXXXXX";
    char *mk_res = mkdtemp(tmp_dir);
    assert(mk_res != NULL);
    char c_path_a[PATH_MAX], so_path_a[PATH_MAX];
    char c_path_b[PATH_MAX], so_path_b[PATH_MAX];
    char missing_path[PATH_MAX];
    snprintf(c_path_a, sizeof(c_path_a), "%s/libdfm_dummy_rt_a.c", tmp_dir);
    snprintf(so_path_a, sizeof(so_path_a), "%s/libdfm_dummy_rt_a.so", tmp_dir);
    snprintf(c_path_b, sizeof(c_path_b), "%s/libdfm_dummy_rt_b.c", tmp_dir);
    snprintf(so_path_b, sizeof(so_path_b), "%s/libdfm_dummy_rt_b.so", tmp_dir);
    snprintf(missing_path, sizeof(missing_path), "%s/libdfm_missing_rt.so", tmp_dir);

    build_dummy_shared_lib(c_path_a, so_path_a, "dfm_dummy_rt_sym_a");
    build_dummy_shared_lib(c_path_b, so_path_b, "dfm_dummy_rt_sym_b");

    /* Verify standalone verifier accepts real OS-only dylib/so and rejects trailing/misaligned cmds. */
    int standalone_ok = verify_binary_is_standalone(so_path_a);
    assert(standalone_ok == 1);
#if defined(__APPLE__)
    {
        struct mach_header_64 bad_hdr;
        memset(&bad_hdr, 0, sizeof(bad_hdr));
        bad_hdr.magic = MH_MAGIC_64;
        bad_hdr.filetype = MH_DYLIB;
        bad_hdr.ncmds = 1;
        /* Trailing unparsed command bytes: ncmds=1 consumes 8 bytes, sizeofcmds=16 -> MUST reject. */
        bad_hdr.sizeofcmds = 16;
        unsigned char cmds_buf[16];
        memset(cmds_buf, 0, sizeof(cmds_buf));
        struct load_command lc = { .cmd = LC_UUID, .cmdsize = 8 };
        memcpy(cmds_buf, &lc, sizeof(lc));
        int macho_rc1 = verify_macho_cmds(&bad_hdr, cmds_buf);
        assert(macho_rc1 == 0);
        /* 4-byte-only cmdsize alignment on 64-bit Mach-O -> MUST reject. */
        bad_hdr.sizeofcmds = 12;
        lc.cmdsize = 12;
        memcpy(cmds_buf, &lc, sizeof(lc));
        int macho_rc2 = verify_macho_cmds(&bad_hdr, cmds_buf);
        assert(macho_rc2 == 0);
    }
#endif

    const char *sha1 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *sha2 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    /*
     * 3A: Sweep OOM at every pre-dlopen allocation site.
     * On EVERY iteration, inspect elems[1]:
     *   - "out of memory" => MUST leave rt->tainted == 0 && rt->locked == 0 && rt->lib_count == 0
     *   - {:dlopen_failed, _} => MUST leave rt->tainted == 1 && rt->lib_count == 1 && sha == sha1
     * (Strictly catches pre-fix bug where post-dlopen bookkeeping OOM returned :dlopen_failed untainted.)
     */
    int saw_oom = 0;
    int saw_dlopen_taint = 0;
    for (int k = 0; k < 24; k++) {
        reset_global_rt_for_test();
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM sha_t = make_test_bin(env, sha1);
        ERL_NIF_TERM arr[2] = { make_test_bin(env, so_path_a), make_test_bin(env, missing_path) };
        ERL_NIF_TERM list_t = enif_make_list_from_array(env, arr, 2);
        ERL_NIF_TERM argv[2] = { sha_t, list_t };

        g_tls_alloc_fail_mode = 2;
        g_tls_alloc_countdown = k;
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        g_tls_alloc_fail_mode = 0;

        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        int got_tpl = enif_get_tuple(env, res, &arity, &elems);
        assert(got_tpl && arity == 2);
        assert(enif_is_identical(elems[0], g_atoms.error));

        DfmRtState *rt = get_rt();
        ErlNifBinary err_bin;
        int inner_arity = 0;
        const ERL_NIF_TERM *inner = NULL;
        if (enif_inspect_binary(env, elems[1], &err_bin)) {
            assert(err_bin.size == strlen("out of memory") &&
                   memcmp(err_bin.data, "out of memory", err_bin.size) == 0);
            assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 0);
            assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
            assert(rt->lib_count == 0);
            void *noload_h = dlopen(so_path_a, RTLD_NOLOAD | RTLD_NOW);
            assert(noload_h == NULL);
            saw_oom++;
        } else {
            int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
            assert(got_inner && inner_arity == 2);
            assert(enif_is_identical(inner[0], g_atoms.dlopen_failed));
            assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
            assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
            assert(rt->lib_count == 1);
            assert(rt->sha != NULL && memcmp(rt->sha, sha1, 64) == 0);
            void *loaded_h = dlopen(so_path_a, RTLD_NOLOAD | RTLD_NOW);
            assert(loaded_h != NULL);
            int dl_rc = dlclose(loaded_h);
            assert(dl_rc == 0);
            saw_dlopen_taint++;
            enif_free_env(env);
            break;
        }
        enif_free_env(env);
    }
    assert(saw_oom >= 10 && saw_dlopen_taint == 1);

    /* 3B: Confirm tainted rt permanently rejects a conflicting SHA with :runtime_mismatch. */
    DfmRtState *rt = get_rt();
    assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
    {
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM arr[1] = { make_test_bin(env, so_path_a) };
        ERL_NIF_TERM argv[2] = { make_test_bin(env, sha2), enif_make_list_from_array(env, arr, 1) };
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        int arity = 0, inner_arity = 0;
        const ERL_NIF_TERM *elems = NULL, *inner = NULL;
        int got_tpl = enif_get_tuple(env, res, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
        assert(got_inner && inner_arity == 2 && enif_is_identical(inner[0], g_atoms.runtime_mismatch));
        enif_free_env(env);
    }

    /* 3C-1: Tainted retry dropping previously mapped lib ([B, missing]) is rejected BEFORE dlopen(B). */
    {
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM arr[2] = { make_test_bin(env, so_path_b), make_test_bin(env, missing_path) };
        ERL_NIF_TERM argv[2] = { make_test_bin(env, sha1), enif_make_list_from_array(env, arr, 2) };
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        int arity = 0, inner_arity = 0;
        const ERL_NIF_TERM *elems = NULL, *inner = NULL;
        int got_tpl = enif_get_tuple(env, res, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
        assert(got_inner && inner_arity == 2 && enif_is_identical(inner[0], g_atoms.foreign_runtime));
        assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
        assert(rt->lib_count == 1 && strcmp(rt->basenames[0], "libdfm_dummy_rt_a.so") == 0);
        enif_free_env(env);
    }

    /* 3C-2: Tainted retry mapping B then failing before A ([B, missing, A]) merges BOTH B and A! */
    {
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM arr[3] = {
            make_test_bin(env, so_path_b),
            make_test_bin(env, missing_path),
            make_test_bin(env, so_path_a)
        };
        ERL_NIF_TERM argv[2] = { make_test_bin(env, sha1), enif_make_list_from_array(env, arr, 3) };
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        int arity = 0, inner_arity = 0;
        const ERL_NIF_TERM *elems = NULL, *inner = NULL;
        int got_tpl = enif_get_tuple(env, res, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
        assert(got_inner && inner_arity == 2 && enif_is_identical(inner[0], g_atoms.dlopen_failed));
        assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
        assert(rt->lib_count == 2);
        int has_a = 0, has_b = 0;
        for (size_t i = 0; i < rt->lib_count; i++) {
            if (strcmp(rt->basenames[i], "libdfm_dummy_rt_a.so") == 0) has_a = 1;
            if (strcmp(rt->basenames[i], "libdfm_dummy_rt_b.so") == 0) has_b = 1;
        }
        assert(has_a == 1 && has_b == 1);
        enif_free_env(env);
    }

    /* 3D-1: preload_taint_merge_and_commit_locked preserves verified (dev, ino) if post-dlopen stat gives (0, 0). */
    {
        struct stat st_a;
        int src_a = stat(so_path_a, &st_a);
        assert(src_a == 0);
        dev_t orig_dev = 0;
        ino_t orig_ino = 0;
        for (size_t i = 0; i < rt->lib_count; i++) {
            if (strcmp(rt->basenames[i], "libdfm_dummy_rt_a.so") == 0) {
                orig_dev = rt->devs[i];
                orig_ino = rt->inos[i];
            }
        }
        assert(orig_dev == st_a.st_dev && orig_ino == st_a.st_ino);

        char *sha_dup = strdup(sha1);
        char **bn_arr = (char **)calloc(3, sizeof(char *));
        dev_t *dev_arr = (dev_t *)calloc(3, sizeof(dev_t));
        ino_t *ino_arr = (ino_t *)calloc(3, sizeof(ino_t));
        assert(sha_dup && bn_arr && dev_arr && ino_arr);
        /* Simulate post-dlopen stat() failure leaving (dev_arr[0], ino_arr[0]) == (0, 0) for lib A. */
        bn_arr[0] = strdup("libdfm_dummy_rt_a.so");
        dev_arr[0] = 0;
        ino_arr[0] = 0;
        pthread_mutex_lock(&rt->lock);
        preload_taint_merge_and_commit_locked(
            rt, 1, 1, 1, &sha_dup, 64, &bn_arr, &dev_arr, &ino_arr
        );
        pthread_mutex_unlock(&rt->lock);
        assert(sha_dup == NULL && bn_arr == NULL && dev_arr == NULL && ino_arr == NULL);
        assert(rt->lib_count == 2);
        int verified_a = 0;
        for (size_t i = 0; i < rt->lib_count; i++) {
            if (strcmp(rt->basenames[i], "libdfm_dummy_rt_a.so") == 0) {
                assert(rt->devs[i] == st_a.st_dev && rt->inos[i] == st_a.st_ino);
                verified_a = 1;
            }
        }
        assert(verified_a == 1);
    }

    /* 3D-2: Post-scan missing-base error (duplicate basename leaves found[2]==0) transitions untainted -> tainted & preserves (dev, ino). */
    {
        reset_global_rt_for_test();
        assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 0);
        struct stat st_a, st_b;
        int src_a = stat(so_path_a, &st_a);
        int src_b = stat(so_path_b, &st_b);
        assert(src_a == 0 && src_b == 0);

        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM arr[3] = {
            make_test_bin(env, so_path_a),
            make_test_bin(env, so_path_b),
            make_test_bin(env, so_path_a)
        };
        ERL_NIF_TERM argv[2] = { make_test_bin(env, sha1), enif_make_list_from_array(env, arr, 3) };
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        int arity = 0, inner_arity = 0;
        const ERL_NIF_TERM *elems = NULL, *inner = NULL;
        int got_tpl = enif_get_tuple(env, res, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
        assert(got_inner && inner_arity == 2 && enif_is_identical(inner[0], g_atoms.foreign_runtime));
        ErlNifBinary diag_bin;
        int got_diag = enif_inspect_binary(env, inner[1], &diag_bin);
        const char *exp_diag = "preloaded Mojo runtime library not found in OS dynamic loader table";
        assert(got_diag && diag_bin.size == strlen(exp_diag) &&
               memcmp(diag_bin.data, exp_diag, diag_bin.size) == 0);
        assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
        int found_a = 0, found_b = 0;
        for (size_t i = 0; i < rt->lib_count; i++) {
            if (rt->basenames[i] && strcmp(rt->basenames[i], "libdfm_dummy_rt_a.so") == 0) {
                assert(rt->devs[i] == st_a.st_dev && rt->inos[i] == st_a.st_ino);
                found_a = 1;
            } else if (rt->basenames[i] && strcmp(rt->basenames[i], "libdfm_dummy_rt_b.so") == 0) {
                assert(rt->devs[i] == st_b.st_dev && rt->inos[i] == st_b.st_ino);
                found_b = 1;
            }
        }
        assert(found_a == 1 && found_b == 1);
        enif_free_env(env);
    }

    reset_global_rt_for_test();
    unlink(c_path_a);
    unlink(so_path_a);
    unlink(c_path_b);
    unlink(so_path_b);
    rmdir(tmp_dir);
    printf("PASS: test_preload_runtime_oom_and_taint\n");
}

/* ---------------- Test 4: nif_gpu_create_stream all error paths + 0xA5 poison ---------------- */

static void test_create_stream_oom_no_slot_burn(void) {
    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/4);
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);

    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM dev_term = enif_make_resource(env, d);
    ERL_NIF_TERM argv[1] = { dev_term };

    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = 0;

    /* Path 1: enif_alloc_resource(DFM_GPU_STREAM_TYPE) fails -> 0 slots burned, 0 ctx_create calls. */
    uint64_t creates_before = atomic_load_explicit(&g_mock_ctx_creates, memory_order_relaxed);
    g_mock_fail_res_type = DFM_GPU_STREAM_TYPE;
    g_mock_fail_res_next = 1;
    ERL_NIF_TERM res = nif_gpu_create_stream(env, 1, argv);
    g_mock_fail_res_type = NULL;
    got_tpl = enif_get_tuple(env, res, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&g_mock_ctx_creates, memory_order_relaxed) == creates_before);

    /* Path 2: ctx_create fails -> releases 0xA5-poisoned sh (with sh->dev = NULL) cleanly. */
    atomic_store_explicit(&g_mock_fail_ctx_create, 1, memory_order_release);
    res = nif_gpu_create_stream(env, 1, argv);
    atomic_store_explicit(&g_mock_fail_ctx_create, 0, memory_order_release);
    got_tpl = enif_get_tuple(env, res, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);

    /* Path 3: dfm_gpu_stream_alloc OOM -> destroys new_ctx, releases sh cleanly, 0 slots burned. */
    uint64_t destroys_before = atomic_load_explicit(&g_mock_ctx_destroys, memory_order_relaxed);
    g_tls_alloc_fail_mode = 1;
    res = nif_gpu_create_stream(env, 1, argv);
    g_tls_alloc_fail_mode = 0;
    got_tpl = enif_get_tuple(env, res, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&g_mock_ctx_destroys, memory_order_relaxed) == destroys_before + 1);

    /* Create all remaining streams (1, 2, 3) up to max_streams = 4. */
    for (int expected_id = 1; expected_id < 4; expected_id++) {
        ERL_NIF_TERM ok_res = nif_gpu_create_stream(env, 1, argv);
        got_tpl = enif_get_tuple(env, ok_res, &arity, &elems);
        assert(got_tpl && arity == 3 && enif_is_identical(elems[0], g_atoms.ok));
        int sid = -1;
        int got_int = enif_get_int(env, elems[2], &sid);
        assert(got_int && sid == expected_id);
    }
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 4);

    /* Path 4: 5th stream fails with :invalid_stream and releases sh outside stream_init_lock. */
    ERL_NIF_TERM full_res = nif_gpu_create_stream(env, 1, argv);
    got_tpl = enif_get_tuple(env, full_res, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.invalid_stream));

    enif_free_env(env);
    destroy_mock_device(d);
    printf("PASS: test_create_stream_oom_no_slot_burn\n");
}

/* ---------------- Test 5: Teardown retention, atexit >16 OOM batching, multi-stream dtor ---------------- */

typedef struct {
    DfmGpuDevice *dm;
    DfmGpuStream *target_stream;
    _Atomic int entered_s1_wait;
    _Atomic int unstalled;
} WaitStopUnstallCtx;

static WaitStopUnstallCtx *g_test5c_wait_ctx = NULL;

static void test5c_wait_stop_unstall_hook(DfmGpuStream *s) {
    WaitStopUnstallCtx *ctx = g_test5c_wait_ctx;
    if (ctx == NULL || s != ctx->target_stream) return;
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &ctx->unstalled, &expected, 1, memory_order_acq_rel, memory_order_acquire)) {
        /* Deterministically verify stream 0 already exited and has NOT been freed before stream 1 stops. */
        assert(ctx->dm->streams[0] != NULL);
        assert(atomic_load_explicit(&ctx->dm->streams[0]->worker_exited, memory_order_acquire) == 1);
        atomic_store_explicit(&ctx->entered_s1_wait, 1, memory_order_release);
        pthread_mutex_lock(&g_stall_lock);
        g_stall_active = 0;
        pthread_cond_broadcast(&g_stall_cond);
        pthread_mutex_unlock(&g_stall_lock);
    }
}

static void test_teardown_and_atexit_drain_safety(void) {
    /* Subtest 5A: Short-timeout teardown refuses UAF and preserves all live stream state. */
    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    assert(d->streams[0]->worker_started == 1);

    pthread_mutex_lock(&g_stall_lock);
    g_stall_active = 1;
    g_stall_entered = 0;
    pthread_mutex_unlock(&g_stall_lock);

    ErlNifEnv *env = enif_alloc_env();
    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = enif_alloc_env();
    job->ref = mock_term(&g_mock_ref_node);
    job->u.sync.target_seq = 0;
    ERL_NIF_TERM sub_rep = dfm_gpu_submit_job(env, d->streams[0], job);
    assert(enif_is_identical(sub_rep, g_atoms.pending));

    int entered = wait_for_stall_entered(5000);
    assert(entered == 1);

    uint64_t ctx_destroys_before = atomic_load_explicit(&g_mock_ctx_destroys, memory_order_relaxed);
    uint64_t buf_destroys_before = atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed);
    int td_to_rc = dfm_gpu_test_teardown_device_timeout(d, 20);
    assert(td_to_rc == -1);
    /* Explicitly assert zero stream/mutex/driver destruction on timeout. */
    assert(d->streams[0] != NULL);
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);
    assert(d->locks_initialized == 1);
    assert(atomic_load_explicit(&g_mock_ctx_destroys, memory_order_relaxed) == ctx_destroys_before);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == buf_destroys_before);

    pthread_mutex_lock(&g_stall_lock);
    g_stall_active = 0;
    pthread_cond_broadcast(&g_stall_cond);
    pthread_mutex_unlock(&g_stall_lock);

    int td_ok_rc = dfm_gpu_test_teardown_device(d);
    assert(td_ok_rc == 0);
    enif_free_env(env);
    enif_release_resource(d);

    /* Subtest 5B: dfm_gpu_atexit_drain_with_budget_ms handles 18 devices (>16) under OOM + shared budget. */
    DfmGpuDevice *devs[18];
    for (int i = 0; i < 18; i++) {
        devs[i] = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    }
    /* Stall device 17 so shared deadline is exercised while devices 0..16 stop cleanly. */
    pthread_mutex_lock(&g_stall_lock);
    g_stall_active = 1;
    g_stall_entered = 0;
    pthread_mutex_unlock(&g_stall_lock);

    ErlNifEnv *aenv = enif_alloc_env();
    DfmGpuJob *ajob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(devs[17]);
    ajob->kind = DFM_JOB_SYNC;
    ajob->dev = devs[17];
    ajob->env = enif_alloc_env();
    ajob->ref = mock_term(&g_mock_ref_node);
    ajob->u.sync.target_seq = 0;
    sub_rep = dfm_gpu_submit_job(aenv, devs[17]->streams[0], ajob);
    assert(enif_is_identical(sub_rep, g_atoms.pending));
    entered = wait_for_stall_entered(5000);
    assert(entered == 1);

    DfmRtState *rt = get_rt();
    pthread_mutex_lock(&rt->lock);
    DfmPinnedGpuEntry *saved_ctxs = rt->gpu_ctxs;
    size_t saved_count = rt->gpu_ctx_count;
    size_t saved_cap = rt->gpu_ctx_cap;
    DfmPinnedGpuEntry local_entries[18];
    for (int i = 0; i < 18; i++) {
        local_entries[i].device_id = i;
        local_entries[i].dev = devs[i];
    }
    rt->gpu_ctxs = local_entries;
    rt->gpu_ctx_count = 18;
    rt->gpu_ctx_cap = 18;
    pthread_mutex_unlock(&rt->lock);

    int64_t t0 = dfm_monotonic_ns();
    g_tls_alloc_fail_mode = 1; /* Prove atexit drain performs ZERO heap allocations! */
    dfm_gpu_atexit_drain_with_budget_ms(40);
    g_tls_alloc_fail_mode = 0;
    int64_t elapsed_ms = (dfm_monotonic_ns() - t0) / 1000000LL;

    /* All 17 unstalled workers across both 16-slot batches MUST have stopped under OOM! */
    for (int i = 0; i < 17; i++) {
        assert(atomic_load_explicit(&devs[i]->streams[0]->worker_exited, memory_order_acquire) == 1);
    }
    assert(elapsed_ms < 500);

    pthread_mutex_lock(&rt->lock);
    rt->gpu_ctxs = saved_ctxs;
    rt->gpu_ctx_count = saved_count;
    rt->gpu_ctx_cap = saved_cap;
    pthread_mutex_unlock(&rt->lock);

    pthread_mutex_lock(&g_stall_lock);
    g_stall_active = 0;
    pthread_cond_broadcast(&g_stall_cond);
    pthread_mutex_unlock(&g_stall_lock);

    for (int i = 0; i < 18; i++) {
        destroy_mock_device(devs[i]);
    }
    enif_free_env(aenv);

    /* Subtest 5C: Multi-stream dfm_gpu_ctx_dtor waits on stalled stream 1 before freeing stream 0. */
    DfmGpuDevice *dm = make_mock_device(/*pinned=*/1, /*max_streams=*/2);
    ErlNifEnv *menv = enif_alloc_env();
    ERL_NIF_TERM mdev_t = enif_make_resource(menv, dm);
    ERL_NIF_TERM mres = nif_gpu_create_stream(menv, 1, &mdev_t);
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = enif_get_tuple(menv, mres, &arity, &elems);
    assert(got_tpl && arity == 3 && enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&dm->num_streams, memory_order_acquire) == 2);
    enif_free_env(menv);

    /* Stall ONLY stream 1 while stream 0 exits immediately; stream 1 reads streams[0]->completed_seq on exit. */
    pthread_mutex_lock(&g_stall_lock);
    g_stall_target_ctx = dm->streams[1]->ctx_addr;
    g_stall_probe_dev = dm;
    g_stall_active = 1;
    g_stall_entered = 0;
    pthread_mutex_unlock(&g_stall_lock);

    ErlNifEnv *s1env = enif_alloc_env();
    DfmGpuJob *s1job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(dm);
    s1job->kind = DFM_JOB_SYNC;
    s1job->dev = dm;
    s1job->env = enif_alloc_env();
    s1job->ref = mock_term(&g_mock_ref_node);
    s1job->u.sync.target_seq = 0;
    sub_rep = dfm_gpu_submit_job(s1env, dm->streams[1], s1job);
    assert(enif_is_identical(sub_rep, g_atoms.pending));
    entered = wait_for_stall_entered(5000);
    assert(entered == 1);
    enif_free_env(s1env);

    /* Deterministically synchronize on exact entry into stream 1 wait inside dfm_gpu_ctx_dtor (zero sleeps). */
    atomic_store_explicit(&g_stall_probe_read_done, 0, memory_order_release);
    WaitStopUnstallCtx wait_ctx = {
        .dm = dm,
        .target_stream = dm->streams[1],
        .entered_s1_wait = 0,
        .unstalled = 0
    };
    g_test5c_wait_ctx = &wait_ctx;
    g_dfm_test_wait_stop_hook = test5c_wait_stop_unstall_hook;

    /* Directly exercise dfm_gpu_ctx_dtor while stream 1 is stalled and stream 0 stops immediately. */
    dfm_gpu_ctx_dtor(NULL, dm);
    g_dfm_test_wait_stop_hook = NULL;
    g_test5c_wait_ctx = NULL;
    assert(dm->streams[0] == NULL && dm->streams[1] == NULL);
    assert(dm->locks_initialized == 0);
    assert(atomic_load_explicit(&wait_ctx.entered_s1_wait, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&g_stall_probe_read_done, memory_order_acquire) == 1);
    pthread_mutex_lock(&g_stall_lock);
    g_stall_target_ctx = 0;
    g_stall_probe_dev = NULL;
    pthread_mutex_unlock(&g_stall_lock);

    /* Release final ref (dtor is now an idempotent no-op and frees dm cleanly). */
    enif_release_resource(dm);

    /* Subtest 5D: ABI-14 atexit registration state + on_upgrade ABI gating (reject ABI 11/12/13, accept ABI 14). */
    assert(DFM_NIF_STATE_ABI == 14u);
    assert(atomic_load_explicit(&rt->gpu_atexit_registered, memory_order_acquire) == 2);
    {
        ErlNifEnv *uenv = enif_alloc_env();
        void *new_priv = NULL;
        DfmNifPriv old_abi11 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 11u, .pinned = 1, .rt = rt };
        void *old_ptr11 = &old_abi11;
        int upg11 = on_upgrade(uenv, &new_priv, &old_ptr11, 0);
        assert(upg11 != 0);

        DfmNifPriv old_abi12 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 12u, .pinned = 1, .rt = rt };
        void *old_ptr12 = &old_abi12;
        int upg12 = on_upgrade(uenv, &new_priv, &old_ptr12, 0);
        assert(upg12 != 0);

        DfmNifPriv old_abi13 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 13u, .pinned = 1, .rt = rt };
        void *old_ptr13 = &old_abi13;
        int upg13 = on_upgrade(uenv, &new_priv, &old_ptr13, 0);
        assert(upg13 != 0);

        DfmNifPriv old_abi14 = {
            .magic = DFM_NIF_PRIV_MAGIC,
            .abi = DFM_NIF_STATE_ABI,
            .pinned = 1,
            .build_flags = DFM_NIF_BUILD_FLAGS,
            .rt = rt
        };
        void *old_ptr14 = &old_abi14;
        int saved_pinned = g_dfm_priv.pinned;
        int upg14 = on_upgrade(uenv, &new_priv, &old_ptr14, 0);
        assert(upg14 == 0 && new_priv == (void *)&g_dfm_priv);
        assert(atomic_load_explicit(&rt->gpu_atexit_registered, memory_order_acquire) == 2);

        DfmNifPriv old_bad_flags = {
            .magic = DFM_NIF_PRIV_MAGIC,
            .abi = DFM_NIF_STATE_ABI,
            .pinned = 1,
            .build_flags = DFM_NIF_BUILD_FLAGS ^ 1u,
            .rt = rt
        };
        void *old_ptr_bf = &old_bad_flags;
        int upg_bf = on_upgrade(uenv, &new_priv, &old_ptr_bf, 0);
        assert(upg_bf != 0);

        g_dfm_priv.pinned = saved_pinned;
        enif_free_env(uenv);
    }

    printf("PASS: test_teardown_and_atexit_drain_safety\n");
}

/* ---------------- Test 6: Failed gpu_sync_stream safety (DMA owners, staging, CLEAR_CACHE, quarantine) ---------------- */

static _Atomic int g_dlpack_test_deleters = 0;

static void counting_dlpack_deleter(DLManagedTensor *self) {
    atomic_fetch_add_explicit(&g_dlpack_test_deleters, 1, memory_order_relaxed);
    free(self);
}

static void test_failed_gpu_sync_quarantines_inflight_buffers(void) {
    DfmGpuDevice *d = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    DfmGpuStream *s0 = d->streams[0];

    /* 6A: free_scratch_stream refuses to destroy scratch when gpu_sync_stream fails. */
    s0->scratch_addr = mock_buf_alloc(0, 4096);
    s0->scratch_bytes = 4096;
    atomic_store_explicit(&s0->scratch_bytes_atomic, 4096, memory_order_relaxed);
    atomic_store_explicit(&d->scratch_bytes, 4096, memory_order_relaxed);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
    atomic_store_explicit(&s0->submitted_seq, 5, memory_order_relaxed);
    atomic_store_explicit(&s0->completed_seq, 4, memory_order_relaxed);

    uint64_t bd_before = atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    int32_t frc = free_scratch_stream(s0);
    assert(frc == -7);
    assert(s0->scratch_addr != 0 && s0->scratch_bytes == 4096);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
    frc = free_scratch_stream(s0);
    assert(frc == 0 && s0->scratch_addr == 0 && s0->scratch_bytes == 0);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before + 1);
    assert_accounting_balanced(d);

    /* 6B: free_pinned_staging_stream refuses to destroy staging buffers on sync failure. */
    uint64_t sp0 = 0, sp1 = 0;
    s0->stage_bufs[0] = mock_host_buf_alloc(0, 4096, &sp0);
    s0->stage_bufs[1] = mock_host_buf_alloc(0, 4096, &sp1);
    s0->stage_ptrs[0] = (void *)(uintptr_t)sp0;
    s0->stage_ptrs[1] = (void *)(uintptr_t)sp1;
    s0->stage_cap = 4096;
    atomic_store_explicit(&s0->submitted_seq, 6, memory_order_relaxed);
    atomic_store_explicit(&s0->completed_seq, 5, memory_order_relaxed);

    uint64_t hbd_before = atomic_load_explicit(&g_mock_host_buf_destroys, memory_order_relaxed);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    frc = free_pinned_staging_stream(s0);
    assert(frc == -7);
    assert(s0->stage_bufs[0] != 0 && s0->stage_bufs[1] != 0 && s0->stage_cap == 4096);
    assert(atomic_load_explicit(&g_mock_host_buf_destroys, memory_order_relaxed) == hbd_before);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
    frc = free_pinned_staging_stream(s0);
    assert(frc == 0 && s0->stage_bufs[0] == 0 && s0->stage_bufs[1] == 0 && s0->stage_cap == 0);
    assert(atomic_load_explicit(&g_mock_host_buf_destroys, memory_order_relaxed) == hbd_before + 2);

    /* 6C: Async invoke !wrap_ok + failed gpu_sync_stream retains output on pending_retire (not pool). */
    atomic_store_explicit(&d->cache_limit, 64 * 1024 * 1024, memory_order_relaxed);
    DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
    memset(k, 0, sizeof(*k));
    enif_keep_resource(d);
    k->dev = d;
    k->state_addr = 888;
    k->exec_fn = mock_gpu_exec;
    k->destroy_fn = NULL;
    k->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));

    ErlNifEnv *ienv = enif_alloc_env();
    DfmGpuJob *ijob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    enif_keep_resource(k);
    ijob->kind = DFM_JOB_INVOKE;
    ijob->dev = d;
    ijob->env = enif_alloc_env();
    ijob->ref = mock_term(&g_mock_ref_node);
    ijob->u.invoke.kernel = k;
    ijob->u.invoke.mode = DFM_GPU_MODE_DEVICE_ASYNC;
    ijob->u.invoke.in_len = 0;
    ijob->u.invoke.out_len = 1;
    int64_t *out_slab = (int64_t *)calloc(4, sizeof(int64_t));
    out_slab[0] = 4096;
    out_slab[1] = quantize_alloc_bytes(d, 4096);
    out_slab[2] = -1;
    out_slab[3] = 0;
    ijob->u.invoke.slab_mem = out_slab;
    ijob->u.invoke.out_sizes = &out_slab[0];
    ijob->u.invoke.out_allocs = &out_slab[1];
    ijob->u.invoke.don_slots = &out_slab[2];
    ijob->u.invoke.don_est = (unsigned char *)&out_slab[3];

    bd_before = atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed);
    g_mock_fail_res_type = DFM_GPU_BUF_TYPE;
    g_mock_fail_res_next = 1;
    atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    ERL_NIF_TERM irep = dfm_gpu_submit_job(ienv, s0, ijob);
    g_mock_fail_res_type = NULL;

    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = enif_get_tuple(ienv, irep, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    /* Output buffer MUST NOT be pooled or destroyed while sync fails! */
    assert(d->pool_count == 0);
    assert(s0->pending_retire != NULL);
    assert(atomic_load_explicit(&d->pending_retire_bytes, memory_order_relaxed) == 4096);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before);
    assert_accounting_balanced(d);

    /* 6D: Teardown refuses to destroy buffers/contexts while gpu_sync_stream fails! */
    int td_fail = dfm_gpu_test_teardown_device_timeout(d, 50);
    assert(td_fail == -1);
    assert(d->streams[0] != NULL);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before);

    /* Once sync recovers, pending_retire and teardown drain cleanly with 0 leaks. */
    atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
    enif_free_env(ienv);
    enif_release_resource(k);
    destroy_mock_device(d);

    /* ---- Discrete GPU (unified_mem = 0) transfer, staging, host DMA, CLEAR_CACHE, quarantine ---- */
    DfmGpuDevice *dd = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0);
    DfmGpuStream *ds0 = dd->streams[0];
    atomic_store_explicit(&dd->cache_limit, 64 * 1024 * 1024, memory_order_relaxed);
    atomic_store_explicit(&dd->pinned_staging_threshold, 32768, memory_order_relaxed);
    atomic_store_explicit(&dd->pinned_staging_chunk_bytes, 65536, memory_order_relaxed);

    /* 6E: Discrete invoke with binary input + failing exec_fn + failing ctx_sync exercises
     * retire_or_quarantine_inflight_buf AND defers job->env until stream quiescence. */
    {
        DfmGpuKernel *dk = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
        memset(dk, 0, sizeof(*dk));
        enif_keep_resource(dd);
        dk->dev = dd;
        dk->state_addr = 999;
        dk->exec_fn = mock_gpu_exec;
        dk->destroy_fn = NULL;
        dk->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));

        ErlNifEnv *e_caller = enif_alloc_env();
        ErlNifEnv *e_job = enif_alloc_env();
        unsigned char in_pay[256];
        memset(in_pay, 0xAB, sizeof(in_pay));
        ERL_NIF_TERM bin_in = make_test_bin_bytes(e_job, in_pay, sizeof(in_pay));

        DfmGpuJob *ej = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(dd);
        enif_keep_resource(dk);
        ej->kind = DFM_JOB_INVOKE;
        ej->dev = dd;
        ej->env = e_job;
        ej->ref = mock_term(&g_mock_ref_node);
        ej->has_bin_in = 1;
        ej->u.invoke.kernel = dk;
        ej->u.invoke.mode = DFM_GPU_MODE_DEVICE_SYNC;
        ej->u.invoke.in_len = 1;
        ej->u.invoke.out_len = 1;

        void *slab = calloc(1, 256);
        DfmGpuBuf **in_bufs = (DfmGpuBuf **)((uint8_t *)slab + 0);
        DfmGpuBacking **pinned_ins = (DfmGpuBacking **)((uint8_t *)slab + 16);
        ERL_NIF_TERM *in_bin_terms = (ERL_NIF_TERM *)((uint8_t *)slab + 32);
        int64_t *in_allocs = (int64_t *)((uint8_t *)slab + 48);
        int64_t *out_sizes = (int64_t *)((uint8_t *)slab + 64);
        int64_t *out_allocs = (int64_t *)((uint8_t *)slab + 80);
        int64_t *don_slots = (int64_t *)((uint8_t *)slab + 96);
        unsigned char *in_is_bin = (unsigned char *)((uint8_t *)slab + 112);
        unsigned char *in_is_scalar = (unsigned char *)((uint8_t *)slab + 120);
        unsigned char *don_est = (unsigned char *)((uint8_t *)slab + 128);
        int64_t exp_in_ab = quantize_alloc_bytes(dd, 256);
        int64_t exp_out_ab = quantize_alloc_bytes(dd, 256);
        in_bin_terms[0] = bin_in;
        in_allocs[0] = exp_in_ab;
        out_sizes[0] = 256;
        out_allocs[0] = exp_out_ab;
        don_slots[0] = -1;
        in_is_bin[0] = 1;
        ej->u.invoke.slab_mem = slab;
        ej->u.invoke.in_bufs = in_bufs;
        ej->u.invoke.pinned_ins = pinned_ins;
        ej->u.invoke.in_bin_terms = in_bin_terms;
        ej->u.invoke.in_allocs = in_allocs;
        ej->u.invoke.out_sizes = out_sizes;
        ej->u.invoke.out_allocs = out_allocs;
        ej->u.invoke.don_slots = don_slots;
        ej->u.invoke.in_is_bin = in_is_bin;
        ej->u.invoke.in_is_scalar = in_is_scalar;
        ej->u.invoke.don_est = don_est;

        uint64_t env_frees_before = atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire);
        atomic_store_explicit(&g_mock_fail_exec, 1, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        ERL_NIF_TERM rep = dfm_gpu_submit_job(e_caller, ds0, ej);
        atomic_store_explicit(&g_mock_fail_exec, 0, memory_order_release);

        got_tpl = enif_get_tuple(e_caller, rep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(dd->pool_count == 0);
        assert(ds0->pending_retire != NULL);
        assert(ds0->pending_host_owners != NULL);
        assert(atomic_load_explicit(&dd->pending_retire_bytes, memory_order_relaxed) == exp_in_ab + exp_out_ab);
        /* job->env MUST NOT be freed while DMA may still read it! */
        assert(atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire) == env_frees_before);
        assert_accounting_balanced(dd);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_retire == NULL);
        assert(ds0->pending_host_owners == NULL);
        assert(dd->pool_count == 2);
        /* 2 envs from submit_inline_sync + 1 deferred job->env = +3 env frees. */
        assert(atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire) == env_frees_before + 3);
        assert_accounting_balanced(dd);

        enif_free_env(e_caller);
        enif_release_resource(dk);
    }

    /* 6F: Discrete DFM_JOB_FROM_BINARY failing direct buf_upload + failing ctx_sync retains
     * both device buffer and job->env until stream sync recovers. */
    {
        flush_pool(dd);
        ErlNifEnv *fenv = enif_alloc_env();
        unsigned char fpay[64];
        memset(fpay, 0x55, sizeof(fpay));
        ERL_NIF_TERM fargv[3] = {
            enif_make_resource(fenv, dd), make_test_bin_bytes(fenv, fpay, sizeof(fpay)), mock_term(&g_mock_ref_node)
        };
        uint64_t env_frees_before = atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire);
        atomic_store_explicit(&g_mock_fail_buf_upload, 1, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        ERL_NIF_TERM frep = nif_gpu_from_binary_async(fenv, 3, fargv);
        atomic_store_explicit(&g_mock_fail_buf_upload, 0, memory_order_release);

        got_tpl = enif_get_tuple(fenv, frep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(dd->pool_count == 0);
        assert(ds0->pending_retire != NULL);
        assert(ds0->pending_host_owners != NULL);
        assert(atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire) == env_frees_before);
        assert_accounting_balanced(dd);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_retire == NULL);
        assert(ds0->pending_host_owners == NULL);
        assert(dd->pool_count == 1);
        /* 2 envs from submit_inline_sync + 1 deferred job->env = +3 env frees. */
        assert(atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire) == env_frees_before + 3);
        assert_accounting_balanced(dd);
        enif_free_env(fenv);
    }

    /* 6G: Discrete DFM_JOB_FROM_DLPACK failing direct upload + failing ctx_sync keeps cap in
     * DFM_CAP_CLAIMING and defers release/deleter until stream sync confirms quiescence. */
    {
        flush_pool(dd);
        atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_relaxed);
        float host_src[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        int64_t shape1[1] = { 4 };
        DLManagedTensor *dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm->dl_tensor.data = host_src;
        dlm->dl_tensor.device.device_type = kDLCPU;
        dlm->dl_tensor.device.device_id = 0;
        dlm->dl_tensor.ndim = 1;
        dlm->dl_tensor.dtype.code = kDLFloat;
        dlm->dl_tensor.dtype.bits = 32;
        dlm->dl_tensor.dtype.lanes = 1;
        dlm->dl_tensor.shape = shape1;
        dlm->deleter = counting_dlpack_deleter;

        DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
            DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
        );
        atomic_init(&cap->state, 0u);
        cap->versioned = 0;
        cap->ptr = dlm;

        ErlNifEnv *denv = enif_alloc_env();
        ERL_NIF_TERM dargv[6] = {
            enif_make_resource(denv, dd),
            enif_make_resource(denv, cap),
            g_atoms.false_atom,
            g_atoms.false_atom,
            g_atoms.true_atom,
            mock_term(&g_mock_ref_node)
        };
        atomic_store_explicit(&g_mock_fail_buf_upload, 1, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        ERL_NIF_TERM drep = nif_dlpack_import_gpu_async(denv, 6, dargv);
        atomic_store_explicit(&g_mock_fail_buf_upload, 0, memory_order_release);

        got_tpl = enif_get_tuple(denv, drep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING);
        assert(ds0->pending_host_owners != NULL);

        /* Drop caller references to cap while DMA is unconfirmed: deleter MUST NOT run yet! */
        enif_free_env(denv);
        enif_release_resource(cap);
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 0);

        /* Once stream sync recovers, deferred cap releases and runs foreign deleter outside locks! */
        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_host_owners == NULL);
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 1);
        assert_accounting_balanced(dd);
    }

    /* 6H: Staged multi-chunk download & upload track submitted_seq, bk->used_seq, and guard
     * stage_ptrs reuse; unstaged direct download bounces through stream-owned memory. */
    {
        flush_pool(dd);
        int64_t big_sz = 131072; /* 2 x 64 KiB chunks >= 32 KiB threshold */
        int64_t big_ab = quantize_alloc_bytes(dd, big_sz);
        DfmGpuBacking *dbk = make_backing(dd, mock_buf_alloc(0, big_ab), NULL, NULL, big_ab, 0, 0);
        atomic_fetch_add_explicit(&dd->total_tracked_bytes, big_ab, memory_order_release);
        commit_backing_telemetry(dd, big_ab);

        ErlNifEnv *tenv = enif_alloc_env();
        DfmGpuJob *tjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(dd);
        tjob->kind = DFM_JOB_TO_BINARY;
        tjob->dev = dd;
        tjob->env = enif_alloc_env();
        tjob->ref = mock_term(&g_mock_ref_node);
        tjob->u.to_bin.backing = dbk; /* transfers dbk refcount=1 to job */
        tjob->u.to_bin.nbytes = big_sz;
        tjob->u.to_bin.copy_len = big_sz;

        atomic_store_explicit(&g_mock_fail_sync_after_async_dl, 1, memory_order_release);
        ERL_NIF_TERM trep = dfm_gpu_submit_job(tenv, ds0, tjob);
        atomic_store_explicit(&g_mock_fail_sync_after_async_dl, 0, memory_order_release);

        got_tpl = enif_get_tuple(tenv, trep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        uint64_t sub = atomic_load_explicit(&ds0->submitted_seq, memory_order_acquire);
        uint64_t comp = atomic_load_explicit(&ds0->completed_seq, memory_order_acquire);
        assert(sub > comp);
        assert(atomic_load_explicit(&dbk->used_seq[0], memory_order_acquire) == sub);
        /* dbk was retired with used_seq == sub > comp: MUST NOT be pooled! */
        assert(dd->pool_count == 0);
        /* ensure_pinned_staging_stream MUST refuse reuse (-1) while submitted_seq != completed_seq! */
        int stage_rc = ensure_pinned_staging_stream(ds0, 65536);
        assert(stage_rc == -1);
        (void)drain_retired_stream_ex(ds0, 0, NULL);
        assert(dd->pool_count == 0 && ds0->pending_retire == dbk);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_retire == NULL && dd->pool_count == 1);
        stage_rc = ensure_pinned_staging_stream(ds0, 65536);
        assert(stage_rc == 1);
        enif_free_env(tenv);

        /* Staged upload chunk 0 async -> sync fails before chunk 1 -> stage_ptrs reuse blocked! */
        unsigned char *big_src = (unsigned char *)calloc(1, (size_t)big_sz);
        assert(big_src != NULL);
        atomic_store_explicit(&g_mock_fail_sync_after_async_ul, 1, memory_order_release);
        int32_t urc = gpu_upload_staged(ds0, mock_buf_alloc(0, big_sz), big_src, big_sz, 1, 0, NULL, NULL, NULL);
        atomic_store_explicit(&g_mock_fail_sync_after_async_ul, 0, memory_order_release);
        assert(urc == -7);
        assert(atomic_load_explicit(&ds0->submitted_seq, memory_order_acquire) >
               atomic_load_explicit(&ds0->completed_seq, memory_order_acquire));
        stage_rc = ensure_pinned_staging_stream(ds0, 65536);
        assert(stage_rc == -1);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        stage_rc = ensure_pinned_staging_stream(ds0, 65536);
        assert(stage_rc == 1);
        free(big_src);

        /* Direct unstaged DFM_JOB_TO_BINARY (< 32 KiB) failing buf_to_host + ctx_sync retains bounce buffer. */
        flush_pool(dd);
        int64_t sm_ab = quantize_alloc_bytes(dd, 64);
        DfmGpuBacking *sbk = make_backing(dd, mock_buf_alloc(0, sm_ab), NULL, NULL, sm_ab, 0, 0);
        atomic_fetch_add_explicit(&dd->total_tracked_bytes, sm_ab, memory_order_release);
        commit_backing_telemetry(dd, sm_ab);

        ErlNifEnv *senv = enif_alloc_env();
        DfmGpuJob *sjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(dd);
        sjob->kind = DFM_JOB_TO_BINARY;
        sjob->dev = dd;
        sjob->env = enif_alloc_env();
        sjob->ref = mock_term(&g_mock_ref_node);
        sjob->u.to_bin.backing = sbk;
        sjob->u.to_bin.nbytes = 64;
        sjob->u.to_bin.copy_len = 64;

        atomic_store_explicit(&g_mock_fail_buf_to_host, 1, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        ERL_NIF_TERM srep = dfm_gpu_submit_job(senv, ds0, sjob);
        atomic_store_explicit(&g_mock_fail_buf_to_host, 0, memory_order_release);
        got_tpl = enif_get_tuple(senv, srep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(ds0->pending_host_owners != NULL && ds0->pending_host_owners->kind == DFM_HOST_OWNER_MALLOC);
        enif_free_env(senv);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_host_owners == NULL && dd->pool_count == 1);
        assert_accounting_balanced(dd);
    }

    /* 6I: DFM_JOB_CLEAR_CACHE propagates sync failure instead of silently replying :ok. */
    {
        ds0->scratch_addr = mock_buf_alloc(0, 4096);
        ds0->scratch_bytes = 4096;
        atomic_store_explicit(&ds0->scratch_bytes_atomic, 4096, memory_order_relaxed);
        atomic_store_explicit(&dd->scratch_bytes, 4096, memory_order_relaxed);
        atomic_fetch_add_explicit(&dd->total_tracked_bytes, 4096, memory_order_release);
        atomic_fetch_add_explicit(&ds0->submitted_seq, 1, memory_order_relaxed);

        ErlNifEnv *cenv = enif_alloc_env();
        DfmGpuJob *cjob = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(dd);
        cjob->kind = DFM_JOB_CLEAR_CACHE;
        cjob->dev = dd;
        cjob->env = enif_alloc_env();
        cjob->ref = mock_term(&g_mock_ref_node);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        ERL_NIF_TERM crep = dfm_gpu_submit_job(cenv, ds0, cjob);
        got_tpl = enif_get_tuple(cenv, crep, &arity, &elems);
        assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(ds0->scratch_addr != 0 && ds0->stage_bufs[0] != 0);

        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        DfmGpuJob *cjob2 = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(dd);
        cjob2->kind = DFM_JOB_CLEAR_CACHE;
        cjob2->dev = dd;
        cjob2->env = enif_alloc_env();
        cjob2->ref = mock_term(&g_mock_ref_node);
        ERL_NIF_TERM crep2 = dfm_gpu_submit_job(cenv, ds0, cjob2);
        assert(enif_is_identical(crep2, g_atoms.ok));
        assert(ds0->scratch_addr == 0 && ds0->stage_bufs[0] == 0);
        assert_accounting_balanced(dd);
        enif_free_env(cenv);
    }

    /* 6J: Double-fault quarantine increments quarantined_buf_count/bytes and blocks teardown == 0. */
    {
        atomic_fetch_add_explicit(&dd->inflight_upload_bytes, 4096, memory_order_relaxed);
        atomic_fetch_add_explicit(&dd->total_tracked_bytes, 4096, memory_order_release);
        g_tls_alloc_fail_mode = 1;
        retire_or_quarantine_inflight_buf(ds0, mock_buf_alloc(0, 4096), NULL, NULL, 4096, 1);
        g_tls_alloc_fail_mode = 0;

        assert(atomic_load_explicit(&dd->quarantined_buf_count, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&dd->quarantined_bytes, memory_order_acquire) == 4096);
        assert(atomic_load_explicit(&dd->inflight_upload_bytes, memory_order_acquire) == 0);
        assert_accounting_balanced(dd);
        int td_q_rc = dfm_gpu_test_teardown_device_timeout(dd, 50);
        assert(td_q_rc == -1);

        /* Clear synthetic quarantine record (0 real heap bytes held) so teardown finishes leak-free. */
        atomic_store_explicit(&dd->quarantined_buf_count, 0, memory_order_release);
        atomic_store_explicit(&dd->quarantined_bytes, 0, memory_order_release);
        atomic_fetch_sub_explicit(&dd->total_tracked_bytes, 4096, memory_order_release);
        assert_accounting_balanced(dd);
    }

    /* 6K: Readback-only recovery (DFM_JOB_TO_BINARY, nonzero DFM_JOB_SYNC, TO_POINTER, TO_DLPACK)
     * drains completed pending_host_owners with zero accumulation and zero leaks. */
    {
        flush_pool(dd);
        int64_t rb_ab = quantize_alloc_bytes(dd, 64);
        DfmGpuBacking *rbk = make_backing(dd, mock_buf_alloc(0, rb_ab), NULL, NULL, rb_ab, 0, 0);
        atomic_fetch_add_explicit(&dd->total_tracked_bytes, rb_ab, memory_order_release);
        commit_backing_telemetry(dd, rb_ab);

        /* 1. Alternating failed/successful DFM_JOB_TO_BINARY readbacks drain bounce buffers cleanly. */
        for (int iter = 0; iter < 12; iter++) {
            /* Failing readback defers malloc bounce buffer on ds0->pending_host_owners. */
            atomic_fetch_add_explicit(&rbk->refcount, 1, memory_order_relaxed);
            ErlNifEnv *e_fail = enif_alloc_env();
            DfmGpuJob *j_fail = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            enif_keep_resource(dd);
            j_fail->kind = DFM_JOB_TO_BINARY;
            j_fail->dev = dd;
            j_fail->env = enif_alloc_env();
            j_fail->ref = mock_term(&g_mock_ref_node);
            j_fail->u.to_bin.backing = rbk;
            j_fail->u.to_bin.nbytes = 64;
            j_fail->u.to_bin.copy_len = 64;

            atomic_store_explicit(&g_mock_fail_buf_to_host, 1, memory_order_release);
            atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
            ERL_NIF_TERM rep_fail = dfm_gpu_submit_job(e_fail, ds0, j_fail);
            atomic_store_explicit(&g_mock_fail_buf_to_host, 0, memory_order_release);
            atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
            got_tpl = enif_get_tuple(e_fail, rep_fail, &arity, &elems);
            assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
            assert(ds0->pending_host_owners != NULL);
            enif_free_env(e_fail);

            /* Subsequent successful DFM_JOB_TO_BINARY ONLY (no DFM_JOB_SYNC) MUST drain it! */
            atomic_fetch_add_explicit(&rbk->refcount, 1, memory_order_relaxed);
            ErlNifEnv *e_ok = enif_alloc_env();
            DfmGpuJob *j_ok = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            enif_keep_resource(dd);
            j_ok->kind = DFM_JOB_TO_BINARY;
            j_ok->dev = dd;
            j_ok->env = enif_alloc_env();
            j_ok->ref = mock_term(&g_mock_ref_node);
            j_ok->u.to_bin.backing = rbk;
            j_ok->u.to_bin.nbytes = 64;
            j_ok->u.to_bin.copy_len = 64;

            ERL_NIF_TERM rep_ok = dfm_gpu_submit_job(e_ok, ds0, j_ok);
            got_tpl = enif_get_tuple(e_ok, rep_ok, &arity, &elems);
            assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
            assert(ds0->pending_host_owners == NULL);
            enif_free_env(e_ok);
        }

        /* 2. Nonzero-target DFM_JOB_SYNC drains deferred ENV host owner with inline_lock unlocked. */
        {
            uint64_t env_frees_before = atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire);
            uint64_t next_seq = atomic_fetch_add_explicit(&ds0->submitted_seq, 1, memory_order_relaxed) + 1;
            ErlNifEnv *def_env = enif_alloc_env();
            stream_defer_or_quarantine_host_owner(ds0, DFM_HOST_OWNER_ENV, def_env, next_seq);
            assert(ds0->pending_host_owners != NULL);

            g_env_free_watch_env = def_env;
            g_env_free_watch_lock = &ds0->inline_lock;
            atomic_store_explicit(&g_env_free_watch_hits, 0, memory_order_release);
            g_mock_env_free_hook = check_inline_lock_unlocked_on_env_free;

            ErlNifEnv *se = enif_alloc_env();
            DfmGpuJob *sj = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            enif_keep_resource(dd);
            sj->kind = DFM_JOB_SYNC;
            sj->dev = dd;
            sj->env = enif_alloc_env();
            sj->ref = mock_term(&g_mock_ref_node);
            sj->u.sync.target_seq = next_seq;
            ERL_NIF_TERM srep = dfm_gpu_submit_job(se, ds0, sj);

            g_mock_env_free_hook = NULL;
            g_env_free_watch_env = NULL;
            g_env_free_watch_lock = NULL;

            assert(enif_is_identical(srep, g_atoms.ok));
            assert(ds0->pending_host_owners == NULL);
            assert(atomic_load_explicit(&g_env_free_watch_hits, memory_order_acquire) == 1);
            /* sj->env + def_env freed = +2 before freeing se. */
            assert(atomic_load_explicit(&g_mock_env_free_count, memory_order_acquire) == env_frees_before + 2);
            enif_free_env(se);
        }

        /* 3. DFM_JOB_TO_POINTER drains deferred MALLOC host owner when syncing writer_seq. */
        {
            uint64_t next_seq = atomic_fetch_add_explicit(&ds0->submitted_seq, 1, memory_order_relaxed) + 1;
            atomic_store_explicit(&rbk->writer_seq, next_seq, memory_order_release);
            void *bounce_p = malloc(32);
            assert(bounce_p != NULL);
            stream_defer_or_quarantine_host_owner(ds0, DFM_HOST_OWNER_MALLOC, bounce_p, next_seq);
            assert(ds0->pending_host_owners != NULL);

            atomic_fetch_add_explicit(&rbk->refcount, 1, memory_order_relaxed);
            ErlNifEnv *pe = enif_alloc_env();
            DfmGpuJob *pj = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            enif_keep_resource(dd);
            pj->kind = DFM_JOB_TO_POINTER;
            pj->dev = dd;
            pj->env = enif_alloc_env();
            pj->ref = mock_term(&g_mock_ref_node);
            pj->u.to_ptr.backing = rbk;
            pj->u.to_ptr.nbytes = 64;
            pj->u.to_ptr.do_sync = 1;
            ERL_NIF_TERM prep = dfm_gpu_submit_job(pe, ds0, pj);
            got_tpl = enif_get_tuple(pe, prep, &arity, &elems);
            assert(got_tpl && arity == 3 && enif_is_identical(elems[0], g_atoms.ok));
            assert(ds0->pending_host_owners == NULL);
            enif_free_env(pe);
        }

        /* 4. DFM_JOB_TO_DLPACK drains deferred MALLOC host owner when syncing writer_seq. */
        {
            uint64_t next_seq = atomic_fetch_add_explicit(&ds0->submitted_seq, 1, memory_order_relaxed) + 1;
            atomic_store_explicit(&rbk->writer_seq, next_seq, memory_order_release);
            void *bounce_d = malloc(32);
            assert(bounce_d != NULL);
            stream_defer_or_quarantine_host_owner(ds0, DFM_HOST_OWNER_MALLOC, bounce_d, next_seq);
            assert(ds0->pending_host_owners != NULL);

            atomic_fetch_add_explicit(&rbk->refcount, 1, memory_order_relaxed);
            ErlNifEnv *de = enif_alloc_env();
            DfmGpuJob *dj = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            enif_keep_resource(dd);
            dj->kind = DFM_JOB_TO_DLPACK;
            dj->dev = dd;
            dj->env = enif_alloc_env();
            dj->ref = mock_term(&g_mock_ref_node);
            dj->u.to_dlpack.backing = rbk;
            dj->u.to_dlpack.nbytes = 64;
            dj->u.to_dlpack.do_sync = 1;
            dj->u.to_dlpack.versioned = 0;
            dj->u.to_dlpack.ndim = 1;
            dj->u.to_dlpack.shape[0] = 16;
            dj->u.to_dlpack.type_code = kDLFloat;
            dj->u.to_dlpack.bits = 32;
            ERL_NIF_TERM drep = dfm_gpu_submit_job(de, ds0, dj);
            got_tpl = enif_get_tuple(de, drep, &arity, &elems);
            assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
            assert(ds0->pending_host_owners == NULL);
            enif_free_env(de);
        }

        pthread_mutex_lock(&dd->retire_lock);
        backing_unref_locked(dd, rbk);
        pthread_mutex_unlock(&dd->retire_lock);
        submit_inline_sync(dd, ds0);
        flush_pool(dd);
        assert_accounting_balanced(dd);
    }

    /* 6L: must_bounce_direct upload OOM sync fallback, async attach, and upload-failure branches. */
    {
        unsigned char bsrc[64];
        memset(bsrc, 0x7E, sizeof(bsrc));
        int did_async = 1;
        int host_oom = 0;

        /* 6L-1: Countdown=1 lets malloc(bounce) succeed and fails malloc(sizeof(DfmPendingHostOwner));
         * must invoke mock_buf_upload with eff_sync == 1 so bounce frees cleanly with 0 quarantine. */
        uint64_t ul_before = atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire);
        atomic_store_explicit(&g_mock_last_buf_upload_sync, -1, memory_order_release);
        g_tls_alloc_fail_mode = 2;
        g_tls_alloc_countdown = 1;
        int32_t brc = gpu_upload_staged(
            ds0, mock_buf_alloc(0, 64), bsrc, 64, /*do_sync=*/0, /*must_bounce_direct=*/1,
            &did_async, NULL, &host_oom
        );
        g_tls_alloc_fail_mode = 0;
        assert(brc == 0 && did_async == 0 && host_oom == 0);
        assert(atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire) == ul_before + 1);
        assert(atomic_load_explicit(&g_mock_last_buf_upload_sync, memory_order_acquire) == 1);
        assert(ds0->pending_host_owners == NULL);
        assert(atomic_load_explicit(&dd->quarantined_buf_count, memory_order_acquire) == 0);

        /* 6L-2: Normal async must_bounce_direct attaches pre-allocated owner_node with do_sync == 0. */
        ul_before = atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire);
        atomic_store_explicit(&g_mock_last_buf_upload_sync, -1, memory_order_release);
        brc = gpu_upload_staged(
            ds0, mock_buf_alloc(0, 64), bsrc, 64, /*do_sync=*/0, /*must_bounce_direct=*/1,
            &did_async, NULL, &host_oom
        );
        assert(brc == 0 && did_async == 1 && host_oom == 0);
        assert(atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire) == ul_before + 1);
        assert(atomic_load_explicit(&g_mock_last_buf_upload_sync, memory_order_acquire) == 0);
        assert(ds0->pending_host_owners != NULL && ds0->pending_host_owners->kind == DFM_HOST_OWNER_MALLOC);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_host_owners == NULL);

        /* 6L-3: Upload failure + sync failure attaches pre-allocated owner_node (0 quarantine), drains on recovery. */
        atomic_store_explicit(&g_mock_fail_buf_upload, 1, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        brc = gpu_upload_staged(
            ds0, mock_buf_alloc(0, 64), bsrc, 64, /*do_sync=*/0, /*must_bounce_direct=*/1,
            &did_async, NULL, &host_oom
        );
        atomic_store_explicit(&g_mock_fail_buf_upload, 0, memory_order_release);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        assert(brc == -11 && host_oom == 0);
        assert(ds0->pending_host_owners != NULL);
        assert(atomic_load_explicit(&dd->quarantined_buf_count, memory_order_acquire) == 0);
        submit_inline_sync(dd, ds0);
        assert(ds0->pending_host_owners == NULL);

        /* 6L-4: Upload failure + sync success immediately frees owner_node and bounce. */
        atomic_store_explicit(&g_mock_fail_buf_upload, 1, memory_order_release);
        brc = gpu_upload_staged(
            ds0, mock_buf_alloc(0, 64), bsrc, 64, /*do_sync=*/0, /*must_bounce_direct=*/1,
            &did_async, NULL, &host_oom
        );
        atomic_store_explicit(&g_mock_fail_buf_upload, 0, memory_order_release);
        assert(brc == -11 && host_oom == 0);
        assert(ds0->pending_host_owners == NULL);
        assert(atomic_load_explicit(&dd->quarantined_buf_count, memory_order_acquire) == 0);
    }

    destroy_mock_device(dd);
    printf("PASS: test_failed_gpu_sync_quarantines_inflight_buffers\n");
}

/* ---------------- Test 7: DFM_CAP_CLAIMING_STRIDED_CPU mid-copy isolation & rollback ---------------- */

static void freeing_dlpack_deleter(DLManagedTensor *self) {
    atomic_fetch_add_explicit(&g_dlpack_test_deleters, 1, memory_order_relaxed);
    free(self->manager_ctx);
    free(self);
}

static int g_mid_copy_hook_ran = 0;

static void mid_strided_copy_verify_hook(DfmDlpackCapsule *cap, size_t copied_bytes) {
    assert(cap != NULL);
    /* Verify hook fired genuinely mid-copy inside dlpack_copy_strided_to_contig (>= 1 elem copied, not finished). */
    assert(copied_bytes == sizeof(float));
    /* Mid-copy state MUST be non-finishable DFM_CAP_CLAIMING (NOT DFM_CAP_CLAIMING_STRIDED_CPU)! */
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING);
    ErlNifEnv *henv = enif_alloc_env();
    ERL_NIF_TERM cap_t = enif_make_resource(henv, cap);
    ERL_NIF_TERM f_commit[3] = { cap_t, g_atoms.false_atom, g_atoms.true_atom };
    ERL_NIF_TERM f_abort[3]  = { cap_t, g_atoms.false_atom, g_atoms.false_atom };
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    ERL_NIF_TERM r_c = nif_dlpack_finish_claimed(henv, 3, f_commit);
    int gt = enif_get_tuple(henv, r_c, &arity, &elems);
    assert(gt && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.already_consumed));
    ERL_NIF_TERM r_a = nif_dlpack_finish_claimed(henv, 3, f_abort);
    gt = enif_get_tuple(henv, r_a, &arity, &elems);
    assert(gt && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.already_consumed));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING);
    assert(cap->ptr != NULL);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 0);
    enif_free_env(henv);
    g_mid_copy_hook_ran++;
}

typedef struct {
    DfmDlpackCapsule *cap;
    _Atomic int mid_copy_entered;
    _Atomic int rejected_during_copy;
    _Atomic int stop;
    _Atomic int finish_succeeded;
} FinishRaceCtx;

static FinishRaceCtx *g_race_ctx = NULL;

static void race_mid_strided_copy_hook(DfmDlpackCapsule *cap, size_t copied_bytes) {
    assert(cap != NULL);
    /* Verify >= 1 element was already copied and remaining elements still read big_buf after hook returns. */
    assert(copied_bytes == sizeof(float));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING);
    FinishRaceCtx *ctx = g_race_ctx;
    assert(ctx != NULL);
    atomic_store_explicit(&ctx->mid_copy_entered, 1, memory_order_release);
    int64_t deadline = dfm_monotonic_ns() + 5000LL * 1000000LL;
    while (atomic_load_explicit(&ctx->rejected_during_copy, memory_order_acquire) == 0) {
        if (dfm_monotonic_ns() >= deadline) break;
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 100000L };
        nanosleep(&ts, NULL);
    }
    assert(atomic_load_explicit(&ctx->rejected_during_copy, memory_order_acquire) >= 1);
}

static void *dlpack_finish_racer_thread(void *arg) {
    FinishRaceCtx *ctx = (FinishRaceCtx *)arg;
    ErlNifEnv *cap_env = enif_alloc_env();
    ERL_NIF_TERM cap_t = enif_make_resource(cap_env, ctx->cap);
    ERL_NIF_TERM f_commit[3] = { cap_t, g_atoms.false_atom, g_atoms.true_atom };
    int64_t deadline = dfm_monotonic_ns() + 5000LL * 1000000LL;
    while (atomic_load_explicit(&ctx->stop, memory_order_acquire) == 0 &&
           dfm_monotonic_ns() < deadline) {
        int in_copy = atomic_load_explicit(&ctx->mid_copy_entered, memory_order_acquire);
        ErlNifEnv *iter_env = enif_alloc_env();
        ERL_NIF_TERM r = nif_dlpack_finish_claimed(iter_env, 3, f_commit);
        if (enif_is_identical(r, g_atoms.ok)) {
            atomic_store_explicit(&ctx->finish_succeeded, 1, memory_order_release);
            enif_free_env(iter_env);
            break;
        }
        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        int gt = enif_get_tuple(iter_env, r, &arity, &elems);
        assert(gt && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        assert(enif_is_identical(elems[1], g_atoms.already_consumed));
        enif_free_env(iter_env);
        if (in_copy) {
            atomic_fetch_add_explicit(&ctx->rejected_during_copy, 1, memory_order_release);
        }
        sched_yield();
    }
    enif_free_env(cap_env);
    return NULL;
}

static void test_dlpack_claiming_strided_cpu_isolation(void) {
    atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_relaxed);
    g_mid_copy_hook_ran = 0;

    /* Build a strided 2x2 Float32 kDLCPU tensor: shape=[2,2], strides=[4,2] over 8 floats. */
    float backing_data[8] = { 1.0f, 99.0f, 2.0f, 99.0f, 3.0f, 99.0f, 4.0f, 99.0f };
    int64_t shape[2] = { 2, 2 };
    int64_t strides[2] = { 4, 2 };

    DLManagedTensor *dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    dlm->dl_tensor.data = backing_data;
    dlm->dl_tensor.device.device_type = kDLCPU;
    dlm->dl_tensor.device.device_id = 0;
    dlm->dl_tensor.ndim = 2;
    dlm->dl_tensor.dtype.code = kDLFloat;
    dlm->dl_tensor.dtype.bits = 32;
    dlm->dl_tensor.dtype.lanes = 1;
    dlm->dl_tensor.shape = shape;
    dlm->dl_tensor.strides = strides;
    dlm->dl_tensor.byte_offset = 0;
    dlm->deleter = counting_dlpack_deleter;

    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
    );
    atomic_init(&cap->state, 0u);
    cap->versioned = 0;
    cap->ptr = dlm;

    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM cap_t = enif_make_resource(env, cap);

    /* Simulate queued nif_dlpack_import_gpu_async holding DFM_CAP_CLAIMING. */
    int claimed_gpu = dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING);
    assert(claimed_gpu == 1);

    /* nif_dlpack_finish_claimed (commit=true AND commit=false) MUST reject DFM_CAP_CLAIMING! */
    ERL_NIF_TERM f_commit[3] = { cap_t, g_atoms.false_atom, g_atoms.true_atom };
    ERL_NIF_TERM f_abort[3]  = { cap_t, g_atoms.false_atom, g_atoms.false_atom };
    ERL_NIF_TERM rc_c = nif_dlpack_finish_claimed(env, 3, f_commit);
    ERL_NIF_TERM rc_a = nif_dlpack_finish_claimed(env, 3, f_abort);
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int got_tpl = enif_get_tuple(env, rc_c, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.already_consumed));
    got_tpl = enif_get_tuple(env, rc_a, &arity, &elems);
    assert(got_tpl && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.already_consumed));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING);
    assert(cap->ptr == dlm);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 0);

    /* Release GPU claim, run strided-CPU claim with mid-copy isolation hook -> rollback (commit=false) -> retry -> commit. */
    atomic_store_explicit(&cap->state, 0u, memory_order_release);
    ERL_NIF_TERM c_argv[2] = { cap_t, g_atoms.false_atom };
    g_dfm_test_mid_strided_copy_hook = mid_strided_copy_verify_hook;
    ERL_NIF_TERM cres = nif_dlpack_claim_copy_strided_cpu(env, 2, c_argv);
    g_dfm_test_mid_strided_copy_hook = NULL;
    assert(g_mid_copy_hook_ran == 1);
    got_tpl = enif_get_tuple(env, cres, &arity, &elems);
    assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING_STRIDED_CPU);

    ErlNifBinary out_bin;
    int got_bin = enif_inspect_binary(env, elems[1], &out_bin);
    assert(got_bin && out_bin.size == 4 * sizeof(float));
    float expected[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    assert(memcmp(out_bin.data, expected, sizeof(expected)) == 0);

    /* Rollback (commit=false): returns :ok, resets state to 0u, does NOT invoke deleter, allows retry! */
    ERL_NIF_TERM abort_res = nif_dlpack_finish_claimed(env, 3, f_abort);
    assert(enif_is_identical(abort_res, g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == 0u);
    assert(cap->ptr == dlm);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 0);

    /* Retry claim after rollback -> commit (commit=true): consumes capsule & runs deleter once. */
    ERL_NIF_TERM cres2 = nif_dlpack_claim_copy_strided_cpu(env, 2, c_argv);
    got_tpl = enif_get_tuple(env, cres2, &arity, &elems);
    assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING_STRIDED_CPU);

    ERL_NIF_TERM fin_res = nif_dlpack_finish_claimed(env, 3, f_commit);
    assert(enif_is_identical(fin_res, g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CONSUMED);
    assert(cap->ptr == NULL);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 1);

    enif_free_env(env);
    enif_release_resource(cap);

    /* 7C: Concurrent TSan/ASan stress: racer hammers finish_claimed(commit=true) during 16K-elem strided copy. */
    {
        const int64_t n = 16384;
        float *big_buf = (float *)malloc((size_t)(n * 2) * sizeof(float));
        assert(big_buf != NULL);
        for (int64_t i = 0; i < n; i++) {
            big_buf[2 * i] = (float)i;
            big_buf[2 * i + 1] = -1.0f;
        }
        int64_t rshape[1] = { n };
        int64_t rstrides[1] = { 2 };
        DLManagedTensor *rdlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        rdlm->dl_tensor.data = big_buf;
        rdlm->dl_tensor.device.device_type = kDLCPU;
        rdlm->dl_tensor.ndim = 1;
        rdlm->dl_tensor.dtype.code = kDLFloat;
        rdlm->dl_tensor.dtype.bits = 32;
        rdlm->dl_tensor.dtype.lanes = 1;
        rdlm->dl_tensor.shape = rshape;
        rdlm->dl_tensor.strides = rstrides;
        rdlm->manager_ctx = big_buf;
        rdlm->deleter = freeing_dlpack_deleter;

        DfmDlpackCapsule *rcap = (DfmDlpackCapsule *)enif_alloc_resource(
            DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
        );
        atomic_init(&rcap->state, 0u);
        rcap->versioned = 0;
        rcap->ptr = rdlm;

        FinishRaceCtx rctx = {
            .cap = rcap, .mid_copy_entered = 0, .rejected_during_copy = 0,
            .stop = 0, .finish_succeeded = 0
        };
        g_race_ctx = &rctx;
        g_dfm_test_mid_strided_copy_hook = race_mid_strided_copy_hook;
        pthread_t rtid;
        int pt_rc = pthread_create(&rtid, NULL, dlpack_finish_racer_thread, &rctx);
        assert(pt_rc == 0);

        ErlNifEnv *renv = enif_alloc_env();
        ERL_NIF_TERM rargv[2] = { enif_make_resource(renv, rcap), g_atoms.false_atom };
        ERL_NIF_TERM rres = nif_dlpack_claim_copy_strided_cpu(renv, 2, rargv);
        g_dfm_test_mid_strided_copy_hook = NULL;
        g_race_ctx = NULL;
        atomic_store_explicit(&rctx.stop, 1, memory_order_release);
        int jrc = pthread_join(rtid, NULL);
        assert(jrc == 0);
        assert(atomic_load_explicit(&rctx.rejected_during_copy, memory_order_acquire) >= 1);

        got_tpl = enif_get_tuple(renv, rres, &arity, &elems);
        assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
        ErlNifBinary rbin;
        int got_rbin = enif_inspect_binary(renv, elems[1], &rbin);
        assert(got_rbin && rbin.size == (size_t)n * sizeof(float));
        float f0 = 0.0f, flast = 0.0f;
        memcpy(&f0, rbin.data, sizeof(float));
        memcpy(&flast, rbin.data + (size_t)(n - 1) * sizeof(float), sizeof(float));
        assert(f0 == 0.0f && flast == (float)(n - 1));

        if (!atomic_load_explicit(&rctx.finish_succeeded, memory_order_acquire)) {
            ERL_NIF_TERM fc[3] = { enif_make_resource(renv, rcap), g_atoms.false_atom, g_atoms.true_atom };
            ERL_NIF_TERM fin_r = nif_dlpack_finish_claimed(renv, 3, fc);
            assert(enif_is_identical(fin_r, g_atoms.ok));
        }
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 2);
        enif_free_env(renv);
        enif_release_resource(rcap);
    }

    /* Verify capsule GC dtor invokes deleter if caller crashed while holding DFM_CAP_CLAIMING_STRIDED_CPU. */
    DLManagedTensor *dlm2 = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    dlm2->deleter = counting_dlpack_deleter;
    DfmDlpackCapsule *cap2 = (DfmDlpackCapsule *)enif_alloc_resource(
        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
    );
    atomic_init(&cap2->state, DFM_CAP_CLAIMING_STRIDED_CPU);
    cap2->versioned = 0;
    cap2->ptr = dlm2;
    enif_release_resource(cap2);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 3);

    printf("PASS: test_dlpack_claiming_strided_cpu_isolation\n");
}

int main(void) {
    (void)dfm_test_nif_init_placeholder();
    ErlNifEnv *init_env = enif_alloc_env();
    init_atoms(init_env);
    int pinned_out = 0;
    int rt_rc = init_resource_types(init_env, &pinned_out);
    assert(rt_rc == 0);
    enif_free_env(init_env);

    test_inline_fallback_dlpack_no_lock_deadlock();
    test_dirty_cpu_prealloc_oom_and_legacy_deferred_drain();
    test_preload_runtime_oom_and_taint();
    test_create_stream_oom_no_slot_burn();
    test_teardown_and_atexit_drain_safety();
    test_failed_gpu_sync_quarantines_inflight_buffers();
    test_dlpack_claiming_strided_cpu_isolation();

    printf("ALL 7 DFM NIF SAFETY TESTS PASSED\n");
    return 0;
}
