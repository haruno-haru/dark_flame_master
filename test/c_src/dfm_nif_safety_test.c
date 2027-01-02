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
#include <mach/mach.h>
#include <mach/mach_host.h>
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
    while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) <= before) {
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
static _Atomic uint64_t g_mock_buf_upload_bytes = 0;
static _Atomic uint64_t g_mock_buf_upload_offset_calls = 0;
static _Atomic uint64_t g_mock_buf_upload_offset_bytes = 0;
static pthread_mutex_t g_mock_upload_capture_lock = PTHREAD_MUTEX_INITIALIZER;
static uint8_t *g_mock_upload_capture_buf = NULL;
static int64_t g_mock_upload_capture_cap = 0;
static int64_t g_mock_upload_capture_max_chunk = 0;
static uint64_t g_mock_upload_capture_calls = 0;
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

static _Atomic uint64_t g_mock_buf_wrap_host_calls = 0;
static _Atomic uint64_t g_mock_buf_wrap_device_calls = 0;

static uint64_t mock_buf_wrap_host(uint64_t ctx, uint64_t ptr, int64_t nbytes) {
    (void)ctx; (void)ptr; (void)nbytes;
    atomic_fetch_add_explicit(&g_mock_buf_wrap_host_calls, 1, memory_order_relaxed);
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_wrap_device(uint64_t ctx, uint64_t ptr, int64_t nbytes) {
    (void)ctx; (void)ptr; (void)nbytes;
    atomic_fetch_add_explicit(&g_mock_buf_wrap_device_calls, 1, memory_order_relaxed);
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_subview(uint64_t ctx, uint64_t buf_addr, int64_t offset, int64_t nbytes) {
    (void)ctx; (void)buf_addr; (void)offset; (void)nbytes;
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_device_ptr(uint64_t buf_addr) {
    return buf_addr;
}

static int32_t mock_buf_upload(uint64_t ctx, uint64_t buf_addr, uint64_t host_addr, int64_t nbytes, int32_t do_sync) {
    (void)ctx; (void)buf_addr; (void)host_addr;
    atomic_fetch_add_explicit(&g_mock_buf_upload_calls, 1, memory_order_relaxed);
    if (nbytes > 0) {
        atomic_fetch_add_explicit(&g_mock_buf_upload_bytes, (uint64_t)nbytes, memory_order_relaxed);
    }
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
    (void)ctx; (void)buf_addr;
    atomic_fetch_add_explicit(&g_mock_buf_upload_offset_calls, 1, memory_order_relaxed);
    if (nbytes > 0) {
        atomic_fetch_add_explicit(&g_mock_buf_upload_offset_bytes, (uint64_t)nbytes, memory_order_relaxed);
    }
    pthread_mutex_lock(&g_mock_upload_capture_lock);
    if (g_mock_upload_capture_buf != NULL && nbytes > 0) {
        assert(dev_off >= 0 && dev_off <= g_mock_upload_capture_cap - nbytes);
        assert(host_addr != 0u);
        memcpy(
            g_mock_upload_capture_buf + dev_off,
            (const void *)(uintptr_t)host_addr,
            (size_t)nbytes
        );
        if (nbytes > g_mock_upload_capture_max_chunk) {
            g_mock_upload_capture_max_chunk = nbytes;
        }
        g_mock_upload_capture_calls++;
    }
    pthread_mutex_unlock(&g_mock_upload_capture_lock);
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

static DfmGpuDevice *make_mock_device_ex(
    int pinned_mode,
    int max_streams,
    int unified_mem,
    int supports_host_wrap
) {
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
    d->supports_host_wrap = supports_host_wrap;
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
    atomic_init(&d->io_bounce_buf, NULL);
    d->io_bounce_cap = (size_t)DFM_FILE_LOAD_CHUNK_BYTES;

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
    return make_mock_device_ex(pinned_mode, max_streams, 1, 1);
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
        DfmGpuDevice *d4 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0, /*supports_host_wrap=*/0);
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
        DfmGpuDevice *d5 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0, /*supports_host_wrap=*/0);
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
        DfmGpuDevice *d6 = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0, /*supports_host_wrap=*/0);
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

    /* Subtest 5D: ABI-26 atexit registration state + on_upgrade ABI gating (reject ABI 11..25, accept ABI 26). */
    assert(DFM_NIF_STATE_ABI == 26u);
    assert(atomic_load_explicit(&rt->gpu_atexit_registered, memory_order_acquire) == 2);
    {
        ErlNifEnv *uenv = enif_alloc_env();
        void *new_priv = NULL;
        DfmNifPriv old_abi11 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 11u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr11 = &old_abi11;
        int upg11 = on_upgrade(uenv, &new_priv, &old_ptr11, 0);
        assert(upg11 != 0);

        DfmNifPriv old_abi12 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 12u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr12 = &old_abi12;
        int upg12 = on_upgrade(uenv, &new_priv, &old_ptr12, 0);
        assert(upg12 != 0);

        DfmNifPriv old_abi13 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 13u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr13 = &old_abi13;
        int upg13 = on_upgrade(uenv, &new_priv, &old_ptr13, 0);
        assert(upg13 != 0);

        DfmNifPriv old_abi14 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 14u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr14 = &old_abi14;
        int upg14 = on_upgrade(uenv, &new_priv, &old_ptr14, 0);
        assert(upg14 != 0);

        DfmNifPriv old_abi15 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 15u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr15 = &old_abi15;
        int upg15 = on_upgrade(uenv, &new_priv, &old_ptr15, 0);
        assert(upg15 != 0);

        DfmNifPriv old_abi16 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 16u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr16 = &old_abi16;
        int upg16 = on_upgrade(uenv, &new_priv, &old_ptr16, 0);
        assert(upg16 != 0);

        DfmNifPriv old_abi17 = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 17u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr17 = &old_abi17;
        int upg17 = on_upgrade(uenv, &new_priv, &old_ptr17, 0);
        assert(upg17 != 0);

        DfmNifPriv old_abi18_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 18u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr18_old = &old_abi18_old;
        int upg18_old = on_upgrade(uenv, &new_priv, &old_ptr18_old, 0);
        assert(upg18_old != 0);

        DfmNifPriv old_abi19_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 19u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr19_old = &old_abi19_old;
        int upg19_old = on_upgrade(uenv, &new_priv, &old_ptr19_old, 0);
        assert(upg19_old != 0);

        DfmNifPriv old_abi20_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 20u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr20_old = &old_abi20_old;
        int upg20_old = on_upgrade(uenv, &new_priv, &old_ptr20_old, 0);
        assert(upg20_old != 0);

        DfmNifPriv old_abi21_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 21u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr21_old = &old_abi21_old;
        int upg21_old = on_upgrade(uenv, &new_priv, &old_ptr21_old, 0);
        assert(upg21_old != 0);

        DfmNifPriv old_abi22_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 22u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr22_old = &old_abi22_old;
        int upg22_old = on_upgrade(uenv, &new_priv, &old_ptr22_old, 0);
        assert(upg22_old != 0);

        DfmNifPriv old_abi23_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 23u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr23_old = &old_abi23_old;
        int upg23_old = on_upgrade(uenv, &new_priv, &old_ptr23_old, 0);
        assert(upg23_old != 0);

        DfmNifPriv old_abi24_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 24u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr24_old = &old_abi24_old;
        int upg24_old = on_upgrade(uenv, &new_priv, &old_ptr24_old, 0);
        assert(upg24_old != 0);

        DfmNifPriv old_abi25_old = { .magic = DFM_NIF_PRIV_MAGIC, .abi = 25u, .pinned = 1, .build_flags = DFM_NIF_BUILD_FLAGS, .rt = rt };
        void *old_ptr25_old = &old_abi25_old;
        int upg25_old = on_upgrade(uenv, &new_priv, &old_ptr25_old, 0);
        assert(upg25_old != 0);

        DfmNifPriv old_abi_cur = {
            .magic = DFM_NIF_PRIV_MAGIC,
            .abi = DFM_NIF_STATE_ABI,
            .pinned = 1,
            .build_flags = DFM_NIF_BUILD_FLAGS,
            .rt = rt
        };
        void *old_ptr_cur = &old_abi_cur;
        int saved_pinned = g_dfm_priv.pinned;
        int upg_cur = on_upgrade(uenv, &new_priv, &old_ptr_cur, 0);
        assert(upg_cur == 0 && new_priv == (void *)&g_dfm_priv);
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

    /* ---- Discrete GPU (unified_mem = 0, supports_host_wrap = 0) transfer, staging, host DMA, CLEAR_CACHE, quarantine ---- */
    DfmGpuDevice *dd = make_mock_device_ex(/*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/0, /*supports_host_wrap=*/0);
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

/* ---------------- Test 8: Metal 4 bridge queue exclusivity, idle-drain flush, & lifecycle safety ---------------- */

static _Atomic uint64_t g_m4_wraps = 0;
static _Atomic uint64_t g_m4_unwraps = 0;
static _Atomic uint64_t g_m4_residency_adds = 0;
static _Atomic uint64_t g_m4_residency_removes = 0;
static _Atomic uint64_t g_m4_residency_remove_unwraps_seen = 0;
static _Atomic uint64_t g_m4_res_bytes = 0;
static _Atomic uint64_t g_m4_res_cap_bytes = 0;
static _Atomic uint64_t g_m4_res_overflows = 0;
static _Atomic int g_m4_last_in0_persistent = -1;
static _Atomic uint64_t g_m4_execs = 0;
static _Atomic uint64_t g_m4_flushes = 0;
static _Atomic uint64_t g_m4_waits = 0;
static _Atomic uint64_t g_m4_syncs = 0;
static _Atomic uint64_t g_m4_validates = 0;
static _Atomic uint64_t g_m4_fallbacks = 0;
static _Atomic uint64_t g_m4_switches = 0;
static _Atomic int32_t g_m4_force_rc = DFM_M4_OK;
static _Atomic int32_t g_m4_force_validate_rc = DFM_M4_OK;
static _Atomic int g_m4_force_did_encode = 1;
static _Atomic uint64_t g_m4_force_exec_comp_seq = 0;
static _Atomic int g_m4_force_wait_partial = 0;
static _Atomic int g_m4_force_wait_fail = 0;
static _Atomic int g_m4_force_wait_below = 0;
static _Atomic int g_m4_force_nowrap = 0;
static _Atomic uint64_t g_m4_mock_retired_seq = 0;
static _Atomic uint64_t g_m4_force_retired_seq = 0;
static _Atomic uint64_t g_m4_resets = 0;
static _Atomic int32_t g_m4_force_reset_rc = DFM_M4_OK;
static _Atomic uint64_t g_m4_force_sync_comp_seq = 0;
static _Atomic int g_m4_concurrent_dealloc_done = 0;
static _Atomic int g_m4_last_exec_donated = 0;
static _Atomic uintptr_t g_m4_last_scr_ptr = 0;
static _Atomic uint64_t g_m4_last_scr_cap = 0;
static _Atomic uint64_t g_m4_reset_saw_ctx_syncs = 0;
static _Atomic uint64_t g_m4_reset_saw_m4_syncs = 0;
static pthread_mutex_t g_m4_pause_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_m4_pause_cv = PTHREAD_COND_INITIALIZER;
static int g_m4_pause_armed = 0;
static int g_m4_paused_now = 0;
static int g_m4_pause_release = 0;

static void *concurrent_dealloc_thread(void *arg) {
    DfmGpuBuf *b = (DfmGpuBuf *)arg;
    ErlNifEnv *tenv = enif_alloc_env();
    ERL_NIF_TERM bt = enif_make_resource(tenv, b);
    ERL_NIF_TERM r1 = nif_gpu_deallocate(tenv, 1, &bt);
    assert(enif_is_identical(r1, g_atoms.ok));
    ERL_NIF_TERM r2 = nif_gpu_deallocate(tenv, 1, &bt);
    assert(enif_is_identical(r2, g_atoms.already_deallocated));
    enif_free_env(tenv);
    atomic_store_explicit(&g_m4_concurrent_dealloc_done, 1, memory_order_release);
    return NULL;
}

static void mock_m4_post_donate_dealloc_hook(DfmGpuBuf *b) {
    pthread_t tid;
    assert(pthread_create(&tid, NULL, concurrent_dealloc_thread, b) == 0);
    assert(pthread_join(tid, NULL) == 0);
}

/* Reply inspector installed via g_mock_send_hook during Test 8 subtests. */
static _Atomic int g_m4_reply_kind = 0; /* 1=ok, 2=err_atom, 3=err_kernel_code, 4=other */
static _Atomic int g_m4_reply_code = 0;
static _Atomic uintptr_t g_m4_reply_atom = 0;
static DfmGpuBuf *g_m4_captured_out_buf = NULL;
static pthread_mutex_t g_m4_reply_lock = PTHREAD_MUTEX_INITIALIZER;

static void mock_m4_send_hook(ErlNifEnv *msg_env, ERL_NIF_TERM msg) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    int kind = 4;
    int code = 0;
    uintptr_t atom = 0;
    DfmGpuBuf *captured = NULL;

    /* Worker replies have shape {ref, reply_val}. */
    if (enif_get_tuple(msg_env, msg, &arity, &elems) && arity == 2) {
        ERL_NIF_TERM val = elems[1];
        if (enif_is_identical(val, g_atoms.ok)) {
            kind = 1;
        } else {
            int va = 0;
            const ERL_NIF_TERM *ve = NULL;
            if (enif_get_tuple(msg_env, val, &va, &ve) && (va == 2 || va == 3)) {
                if (enif_is_identical(ve[0], g_atoms.ok)) {
                    kind = 1;
                    if (va == 2) {
                        /* Retain {:ok, [buf | _]} or {:ok, buf} output resource for caller inspection. */
                        ERL_NIF_TERM hd = 0, tl = 0;
                        void *res_ptr = NULL;
                        if (enif_get_list_cell(msg_env, ve[1], &hd, &tl)) {
                            if (enif_get_resource(msg_env, hd, DFM_GPU_BUF_TYPE, &res_ptr) && res_ptr != NULL) {
                                DfmGpuBuf *b = (DfmGpuBuf *)res_ptr;
                                enif_keep_resource(b);
                                captured = b;
                            }
                        } else if (enif_get_resource(msg_env, ve[1], DFM_GPU_BUF_TYPE, &res_ptr) && res_ptr != NULL) {
                            DfmGpuBuf *b = (DfmGpuBuf *)res_ptr;
                            enif_keep_resource(b);
                            captured = b;
                        }
                    }
                } else if (va == 2 && enif_is_identical(ve[0], g_atoms.error)) {
                    int ea = 0;
                    const ERL_NIF_TERM *ee = NULL;
                    if (enif_get_tuple(msg_env, ve[1], &ea, &ee) && ea == 2 &&
                        enif_is_identical(ee[0], g_atoms.kernel_error)) {
                        int c = 0;
                        if (enif_get_int(msg_env, ee[1], &c)) {
                            kind = 3;
                            code = c;
                        }
                    } else {
                        kind = 2;
                        atom = (uintptr_t)ve[1];
                    }
                }
            }
        }
    }

    pthread_mutex_lock(&g_m4_reply_lock);
    if (g_m4_captured_out_buf != NULL) {
        enif_release_resource(g_m4_captured_out_buf);
    }
    g_m4_captured_out_buf = captured;
    pthread_mutex_unlock(&g_m4_reply_lock);

    atomic_store_explicit(&g_m4_reply_code, code, memory_order_relaxed);
    atomic_store_explicit(&g_m4_reply_atom, atom, memory_order_relaxed);
    atomic_store_explicit(&g_m4_reply_kind, kind, memory_order_release);
}

static DfmGpuBuf *take_captured_m4_out_buf(void) {
    pthread_mutex_lock(&g_m4_reply_lock);
    DfmGpuBuf *b = g_m4_captured_out_buf;
    g_m4_captured_out_buf = NULL;
    pthread_mutex_unlock(&g_m4_reply_lock);
    return b;
}

static void mock_m4_global_info(const DfmM4Counters *counters, DfmM4Info *out) {
    out->compiled = 1;
    out->available = 1;
    out->enabled = 1;
    out->apple10_nax = 1;
    out->metallib_bytes = 65536;
    if (counters != NULL) {
        out->exec_count = atomic_load_explicit(&counters->exec_count, memory_order_relaxed);
        out->fallback_count = atomic_load_explicit(&counters->fallback_count, memory_order_relaxed);
        out->queue_switch_count = atomic_load_explicit(&counters->queue_switch_count, memory_order_relaxed);
    }
    snprintf(out->device_name, sizeof(out->device_name), "MockGPU");
    snprintf(out->reason, sizeof(out->reason), "ok");
}

static DfmM4Ctx *mock_m4_ctx_create(
    const char *name, DfmM4Counters *counters, char *err_reason, size_t err_reason_cap
) {
    (void)name; (void)counters;
    if (err_reason && err_reason_cap > 0) snprintf(err_reason, err_reason_cap, "ready");
    return (DfmM4Ctx *)calloc(1, 16);
}
static void mock_m4_ctx_destroy(DfmM4Ctx *ctx) {
    free(ctx);
}
static int mock_m4_ctx_fast_nax_ok(const DfmM4Ctx *ctx) {
    return ctx != NULL ? 1 : 0;
}
static void *mock_m4_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t len) {
    (void)ctx; (void)ptr;
    if (atomic_load_explicit(&g_m4_force_nowrap, memory_order_acquire) != 0) {
        return NULL;
    }
    atomic_fetch_add_explicit(&g_m4_wraps, 1, memory_order_relaxed);
    uint64_t *box = (uint64_t *)calloc(2, sizeof(uint64_t));
    if (box != NULL) {
        box[0] = (uint64_t)len;
    }
    return box;
}
static void mock_m4_unwrap_buf(void *buf) {
    if (buf != NULL && buf != DFM_M4_NOWRAP) {
        atomic_fetch_add_explicit(&g_m4_unwraps, 1, memory_order_relaxed);
        free(buf);
    }
}
static int mock_m4_residency_add(DfmM4Ctx *ctx, void *buf) {
    (void)ctx;
    assert(buf != NULL && buf != DFM_M4_NOWRAP);
    uint64_t blen = *(const uint64_t *)buf;
    uint64_t cap = atomic_load_explicit(&g_m4_res_cap_bytes, memory_order_acquire);
    uint64_t cur = atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire);
    if (cap > 0u && (blen > cap || cur > cap - blen)) {
        atomic_fetch_add_explicit(&g_m4_res_overflows, 1u, memory_order_release);
        return 0;
    }
    atomic_fetch_add_explicit(&g_m4_res_bytes, blen, memory_order_release);
    atomic_fetch_add_explicit(&g_m4_residency_adds, 1, memory_order_release);
    atomic_fetch_add_explicit(&get_rt()->m4_counters.residency_count, 1, memory_order_relaxed);
    return 1;
}
static void mock_m4_residency_remove(DfmM4Ctx *ctx, void *buf) {
    (void)ctx;
    assert(buf != NULL && buf != DFM_M4_NOWRAP);
    /* Dereference under ASan to prove residency_remove ALWAYS runs BEFORE unwrap_buf/free. */
    uint64_t blen = *(const uint64_t *)buf;
    atomic_store_explicit(
        &g_m4_residency_remove_unwraps_seen,
        atomic_load_explicit(&g_m4_unwraps, memory_order_acquire),
        memory_order_release
    );
    uint64_t cur = atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire);
    atomic_store_explicit(&g_m4_res_bytes, (cur >= blen) ? (cur - blen) : 0u, memory_order_release);
    atomic_fetch_add_explicit(&g_m4_residency_removes, 1, memory_order_release);
    atomic_fetch_sub_explicit(&get_rt()->m4_counters.residency_count, 1, memory_order_relaxed);
}
static void mock_m4_residency_set_cap(DfmM4Ctx *ctx, uint64_t cap_bytes) {
    (void)ctx;
    atomic_store_explicit(&g_m4_res_cap_bytes, cap_bytes, memory_order_release);
}
static void mock_m4_residency_stats(
    const DfmM4Ctx *ctx, uint64_t *out_bytes, uint64_t *out_cap_bytes, uint64_t *out_overflow_count
) {
    (void)ctx;
    if (out_bytes) *out_bytes = atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire);
    if (out_cap_bytes) *out_cap_bytes = atomic_load_explicit(&g_m4_res_cap_bytes, memory_order_acquire);
    if (out_overflow_count) *out_overflow_count = atomic_load_explicit(&g_m4_res_overflows, memory_order_acquire);
}
static void *mock_m4_alloc_buf(DfmM4Ctx *ctx, size_t len) {
    (void)ctx; (void)len;
    atomic_fetch_add_explicit(&g_m4_wraps, 1, memory_order_relaxed);
    return calloc(1, 16);
}
static DfmM4Stream *mock_m4_stream_create(DfmM4Ctx *ctx) {
    (void)ctx;
    return (DfmM4Stream *)calloc(1, 16);
}
static void mock_m4_stream_destroy(DfmM4Stream *st) {
    free(st);
}
static int32_t mock_m4_validate_plan(
    const DfmM4Ctx *ctx, const uint8_t *plan, size_t plan_len,
    const DfmM4BufBinding *in, uint32_t nin,
    const DfmM4BufBinding *out, uint32_t nout,
    const DfmM4BufBinding *scr,
    const DfmM4JitView *jit, uint32_t njit
) {
    (void)ctx; (void)plan; (void)plan_len; (void)in; (void)nin; (void)out; (void)nout;
    (void)jit; (void)njit;
    if (scr != NULL && scr->mtl_buf != NULL) {
        volatile uint8_t probe = *(const volatile uint8_t *)scr->mtl_buf;
        (void)probe;
    }
    atomic_fetch_add_explicit(&g_m4_validates, 1, memory_order_relaxed);
    return atomic_load_explicit(&g_m4_force_validate_rc, memory_order_acquire);
}
static int32_t mock_m4_stream_exec(
    DfmM4Stream *st, const uint8_t *plan, size_t plan_len,
    const DfmM4BufBinding *in, uint32_t nin,
    const DfmM4BufBinding *out, uint32_t nout,
    const DfmM4BufBinding *scr,
    const DfmM4JitView *jit, uint32_t njit,
    uint64_t exec_seq, int do_sync,
    int *out_did_encode, uint64_t *out_completed_seq
) {
    (void)st; (void)plan; (void)plan_len; (void)do_sync;
    pthread_mutex_lock(&g_m4_pause_lock);
    if (g_m4_pause_armed) {
        g_m4_pause_armed = 0;
        g_m4_paused_now = 1;
        pthread_cond_broadcast(&g_m4_pause_cv);
        while (!g_m4_pause_release) {
            pthread_cond_wait(&g_m4_pause_cv, &g_m4_pause_lock);
        }
        g_m4_paused_now = 0;
        g_m4_pause_release = 0;
    }
    pthread_mutex_unlock(&g_m4_pause_lock);
    for (uint32_t k = 0; k < njit; k++) {
        /* Touch descriptor and PSO allocations so ASan flags any mid-flight GC UAF. */
        assert(jit != NULL && jit[k].desc != NULL && jit[k].pso != NULL);
        volatile uint32_t ktag = jit[k].desc->key_tag;
        volatile uint8_t pprobe = *(const volatile uint8_t *)jit[k].pso;
        (void)ktag;
        (void)pprobe;
        if (jit[k].pso_inplace != NULL) {
            volatile uint8_t iprobe = *(const volatile uint8_t *)jit[k].pso_inplace;
            (void)iprobe;
        }
    }
    if (scr != NULL && scr->mtl_buf != NULL) {
        /* Touch bound scratch allocation so ASan immediately flags any UAF on scr_bind.mtl_buf. */
        volatile uint8_t probe = *(const volatile uint8_t *)scr->mtl_buf;
        (void)probe;
        atomic_store_explicit(&g_m4_last_scr_ptr, (uintptr_t)scr->mtl_buf, memory_order_release);
        atomic_store_explicit(&g_m4_last_scr_cap, scr->mtl_cap, memory_order_release);
    }
    int donated = (nin > 0 && nout > 0 && in[0].mtl_buf != NULL &&
                   in[0].mtl_buf == out[0].mtl_buf &&
                   in[0].base_offset == out[0].base_offset) ? 1 : 0;
    atomic_store_explicit(&g_m4_last_exec_donated, donated, memory_order_release);
    atomic_store_explicit(&g_m4_last_in0_persistent, (nin > 0) ? (int)in[0].persistent : -1, memory_order_release);
    uint64_t forced_comp = atomic_load_explicit(&g_m4_force_exec_comp_seq, memory_order_acquire);
    if (out_completed_seq) *out_completed_seq = forced_comp;
    int32_t frc = atomic_load_explicit(&g_m4_force_rc, memory_order_acquire);
    if (frc != DFM_M4_OK) {
        if (out_did_encode) {
            int fde = atomic_load_explicit(&g_m4_force_did_encode, memory_order_acquire);
            *out_did_encode = (frc == DFM_M4_E_UNSUPPORTED || frc == DFM_M4_E_BOUNDS) ? 0 : fde;
        }
        return frc;
    }
    if (out_did_encode) *out_did_encode = 1;
    if (do_sync && out_completed_seq && *out_completed_seq < exec_seq) {
        *out_completed_seq = exec_seq;
    }
    atomic_fetch_add_explicit(&g_m4_execs, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&get_rt()->m4_counters.exec_count, 1, memory_order_relaxed);
    return DFM_M4_OK;
}
static int32_t mock_m4_stream_flush(DfmM4Stream *st, uint64_t *out_comp) {
    (void)st;
    if (out_comp) *out_comp = 0;
    atomic_fetch_add_explicit(&g_m4_flushes, 1, memory_order_release);
    return DFM_M4_OK;
}
static int32_t mock_m4_stream_wait_seq(
    DfmM4Stream *st, uint64_t target_seq, uint64_t *out_comp, int *out_idle
) {
    (void)st;
    atomic_fetch_add_explicit(&g_m4_waits, 1, memory_order_release);
    uint64_t fret = atomic_load_explicit(&g_m4_force_retired_seq, memory_order_acquire);
    if (fret > atomic_load_explicit(&g_m4_mock_retired_seq, memory_order_relaxed)) {
        atomic_store_explicit(&g_m4_mock_retired_seq, fret, memory_order_release);
    }
    if (atomic_load_explicit(&g_m4_force_wait_fail, memory_order_acquire) != 0) {
        if (out_comp) *out_comp = (target_seq > 0) ? (target_seq - 1u) : 0u;
        if (out_idle) *out_idle = 0;
        return DFM_M4_E_GPU;
    }
    if (atomic_load_explicit(&g_m4_force_wait_below, memory_order_acquire) != 0) {
        if (out_comp) *out_comp = (target_seq > 0) ? (target_seq - 1u) : 0u;
        if (out_idle) *out_idle = 0;
        return DFM_M4_OK;
    }
    if (atomic_load_explicit(&g_m4_force_wait_partial, memory_order_acquire) != 0) {
        if (out_comp) *out_comp = target_seq;
        if (out_idle) *out_idle = 0;
        return DFM_M4_OK;
    }
    if (out_comp) *out_comp = target_seq;
    if (out_idle) *out_idle = 1;
    return DFM_M4_OK;
}
static int32_t mock_m4_stream_sync(DfmM4Stream *st, uint64_t *out_comp) {
    (void)st;
    atomic_fetch_add_explicit(&g_m4_syncs, 1, memory_order_release);
    uint64_t fret = atomic_load_explicit(&g_m4_force_retired_seq, memory_order_acquire);
    if (fret > atomic_load_explicit(&g_m4_mock_retired_seq, memory_order_relaxed)) {
        atomic_store_explicit(&g_m4_mock_retired_seq, fret, memory_order_release);
    }
    if (out_comp) *out_comp = atomic_load_explicit(&g_m4_force_sync_comp_seq, memory_order_acquire);
    if (atomic_load_explicit(&g_m4_force_wait_fail, memory_order_acquire) != 0) {
        return DFM_M4_E_GPU;
    }
    return DFM_M4_OK;
}
static uint64_t mock_m4_stream_retired_seq(const DfmM4Stream *st) {
    (void)st;
    return atomic_load_explicit(&g_m4_mock_retired_seq, memory_order_acquire);
}
static int32_t mock_m4_stream_reset(DfmM4Stream *st, uint64_t resume_seq) {
    (void)st;
    atomic_store_explicit(
        &g_m4_reset_saw_ctx_syncs,
        atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire),
        memory_order_release
    );
    atomic_store_explicit(
        &g_m4_reset_saw_m4_syncs,
        atomic_load_explicit(&g_m4_syncs, memory_order_acquire),
        memory_order_release
    );
    atomic_fetch_add_explicit(&g_m4_resets, 1, memory_order_release);
    int32_t rrc = atomic_load_explicit(&g_m4_force_reset_rc, memory_order_acquire);
    if (rrc != DFM_M4_OK) {
        return rrc;
    }
    atomic_store_explicit(&g_m4_mock_retired_seq, resume_seq, memory_order_release);
    return DFM_M4_OK;
}
static void mock_m4_record_fallback(void) {
    atomic_fetch_add_explicit(&g_m4_fallbacks, 1, memory_order_relaxed);
}
static void mock_m4_record_queue_switch(void) {
    atomic_fetch_add_explicit(&g_m4_switches, 1, memory_order_relaxed);
}

static void test_metal4_bridge_queue_and_lifecycle_safety(void) {
    atomic_store_explicit(&g_m4_wraps, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_unwraps, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_residency_adds, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_residency_removes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_residency_remove_unwraps_seen, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_res_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_res_cap_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_res_overflows, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_last_in0_persistent, -1, memory_order_relaxed);
    atomic_store_explicit(&g_m4_execs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_flushes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_waits, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_syncs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_validates, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_fallbacks, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_switches, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_rc, DFM_M4_OK, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_validate_rc, DFM_M4_OK, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_did_encode, 1, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_exec_comp_seq, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_wait_partial, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_wait_fail, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_wait_below, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_nowrap, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_mock_retired_seq, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_retired_seq, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_resets, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_concurrent_dealloc_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_last_exec_donated, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_last_scr_ptr, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_last_scr_cap, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_reset_saw_ctx_syncs, 0, memory_order_relaxed);
    atomic_store_explicit(&g_m4_reset_saw_m4_syncs, 0, memory_order_relaxed);

    memset(&g_dfm_m4_test_ops, 0, sizeof(g_dfm_m4_test_ops));
    g_dfm_m4_test_ops.global_info = mock_m4_global_info;
    g_dfm_m4_test_ops.ctx_create = mock_m4_ctx_create;
    g_dfm_m4_test_ops.ctx_destroy = mock_m4_ctx_destroy;
    g_dfm_m4_test_ops.ctx_fast_nax_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.ctx_staged_w4_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.ctx_prefill_nax_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.wrap_host = mock_m4_wrap_host;
    g_dfm_m4_test_ops.unwrap_buf = mock_m4_unwrap_buf;
    g_dfm_m4_test_ops.residency_add = mock_m4_residency_add;
    g_dfm_m4_test_ops.residency_remove = mock_m4_residency_remove;
    g_dfm_m4_test_ops.residency_set_cap = mock_m4_residency_set_cap;
    g_dfm_m4_test_ops.residency_stats = mock_m4_residency_stats;
    g_dfm_m4_test_ops.alloc_buf = mock_m4_alloc_buf;
    g_dfm_m4_test_ops.stream_create = mock_m4_stream_create;
    g_dfm_m4_test_ops.stream_destroy = mock_m4_stream_destroy;
    g_dfm_m4_test_ops.validate_plan = mock_m4_validate_plan;
    g_dfm_m4_test_ops.stream_exec = mock_m4_stream_exec;
    g_dfm_m4_test_ops.stream_flush = mock_m4_stream_flush;
    g_dfm_m4_test_ops.stream_wait_seq = mock_m4_stream_wait_seq;
    g_dfm_m4_test_ops.stream_sync = mock_m4_stream_sync;
    g_dfm_m4_test_ops.stream_retired_seq = mock_m4_stream_retired_seq;
    g_dfm_m4_test_ops.stream_reset = mock_m4_stream_reset;
    g_dfm_m4_test_ops.record_fallback = mock_m4_record_fallback;
    g_dfm_m4_test_ops.record_queue_switch = mock_m4_record_queue_switch;

    g_mock_send_hook = mock_m4_send_hook;

    /* 8A: gpu_metal4_bridge_info returns map cleanly and shares counters in DfmRtState across on_upgrade. */
    ErlNifEnv *env = enif_alloc_env();
    {
        uint64_t fb_before = atomic_load_explicit(&get_rt()->m4_counters.fallback_count, memory_order_relaxed);
        ERL_NIF_TERM info_map = nif_gpu_metal4_bridge_info(env, 0, NULL);
        assert(info_map != 0);
        assert(dfm_m4_call_ctx_api_version(NULL) == 0u);
        assert(dfm_m4_call_ctx_apple11(NULL) == 0);
        assert(dfm_m4_call_ctx_metal41_ok(NULL) == 0);
        assert(dfm_m4_call_ctx_persistent_tg_128(NULL) == 0u);
        assert(dfm_m4_call_ctx_gpu_core_count(NULL) == 0u);

        /* Simulate a compatible cross-image NIF upgrade sharing DfmRtState.m4_counters. */
        DfmRtState shared_rt = { .lock = PTHREAD_MUTEX_INITIALIZER };
        atomic_store_explicit(&shared_rt.m4_counters.exec_count, 77, memory_order_relaxed);
        DfmNifPriv old_priv = {
            .magic = DFM_NIF_PRIV_MAGIC,
            .abi = DFM_NIF_STATE_ABI,
            .pinned = 1,
            .build_flags = DFM_NIF_BUILD_FLAGS,
            .rt = &shared_rt
        };
        void *old_ptr = &old_priv;
        void *new_ptr = NULL;
        DfmRtState *saved_rt = get_rt();
        int saved_pinned = g_dfm_priv.pinned;
        assert(on_upgrade(env, &new_ptr, &old_ptr, 0) == 0);
        assert(get_rt() == &shared_rt);
        dfm_m4_call_record_fallback();
        assert(atomic_load_explicit(&shared_rt.m4_counters.fallback_count, memory_order_relaxed) == 1);
        DfmM4Info snap;
        dfm_m4_call_global_info(&get_rt()->m4_counters, &snap);
        assert(snap.exec_count == 77 && snap.fallback_count == 1);
        /* Restore test harness rt state cleanly. */
        atomic_store_explicit(&g_rt_ptr, saved_rt, memory_order_release);
        g_dfm_priv.rt = saved_rt;
        g_dfm_priv.pinned = saved_pinned;
        atomic_store_explicit(&g_m4_fallbacks, 0, memory_order_relaxed);
        assert(atomic_load_explicit(&get_rt()->m4_counters.fallback_count, memory_order_relaxed) == fb_before);
    }

    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    char m4_reason[128] = {0};
    d->m4_ctx = dfm_m4_call_ctx_create(d->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
    assert(d->m4_ctx != NULL);

    /* Create an owned unified buffer and a borrowed foreign buffer. */
    void *owned_mem = NULL;
    assert(posix_memalign(&owned_mem, 4096, 4096) == 0 && owned_mem != NULL);
    memset(owned_mem, 0x11, 4096);
    DfmGpuBacking *owned_bk = make_backing(d, mock_buf_alloc(0, 4096), owned_mem, NULL, 4096, -1, 0);
    atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
    commit_backing_telemetry(d, 4096);
    DfmGpuBuf *owned_buf = dfm_alloc_gpu_buf_res();
    enif_keep_resource(d);
    owned_buf->dev = d;
    owned_buf->backing = owned_bk;
    owned_buf->nbytes = 1024;
    owned_buf->deallocated = 0;

    void *foreign_mem = NULL;
    assert(posix_memalign(&foreign_mem, 4096, 4096) == 0 && foreign_mem != NULL);
    DfmGpuBacking *foreign_bk = make_backing_ex(
        d, mock_buf_alloc(0, 4096), foreign_mem, NULL, 1024, DFM_BACKING_BORROWED, 1, NULL, 0, -1, 0
    );
    DfmGpuBuf *foreign_buf = dfm_alloc_gpu_buf_res();
    enif_keep_resource(d);
    foreign_buf->dev = d;
    foreign_buf->backing = foreign_bk;
    foreign_buf->nbytes = 1024;
    foreign_buf->deallocated = 0;

    DfmM4PlanHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = DFM_M4_PLAN_MAGIC;
    hdr.plan_abi = DFM_M4_PLAN_ABI;
    hdr.ncmd = 0;
    ERL_NIF_TERM plan_t = make_test_bin_bytes(env, (const unsigned char *)&hdr, sizeof(hdr));
    ERL_NIF_TERM dev_t = enif_make_resource(env, d);

    /* 8B: Foreign BORROWED input rejected pre-encode on normal scheduler without touching buffer. */
    {
        ERL_NIF_TERM empty = enif_make_list(env, 0);
        ERL_NIF_TERM ins = enif_make_list_cell(env, enif_make_resource(env, foreign_buf), empty);
        ERL_NIF_TERM outs = enif_make_list_cell(env, enif_make_int64(env, 1024), empty);
        ERL_NIF_TERM dons = enif_make_list_cell(env, enif_make_int64(env, 0), empty);
        ERL_NIF_TERM argv[10] = {
            dev_t, plan_t, empty, ins, outs, enif_make_int64(env, 0),
            g_atoms.device, dons, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM rep = nif_gpu_exec_metal4_async(env, 10, argv);
        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2);
        assert(enif_is_identical(elems[0], g_atoms.error));
        assert(enif_is_identical(elems[1], g_atoms.metal4_unsupported));
        assert(foreign_buf->deallocated == 0 && foreign_buf->backing == foreign_bk);
        assert(atomic_load_explicit(&g_m4_fallbacks, memory_order_relaxed) == 1);
    }

    /* 8C: Pre-encode DFM_M4_E_BOUNDS rolls back donated buffer losslessly AND replies {:error, :metal4_bounds_error}. */
    {
        atomic_store_explicit(&g_m4_last_exec_donated, 0, memory_order_release);
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_E_BOUNDS, memory_order_release);
        uint64_t sub_before = atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire);
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM empty = enif_make_list(env, 0);
        ERL_NIF_TERM ins = enif_make_list_cell(env, enif_make_resource(env, owned_buf), empty);
        ERL_NIF_TERM outs = enif_make_list_cell(env, enif_make_int64(env, 1024), empty);
        ERL_NIF_TERM dons = enif_make_list_cell(env, enif_make_int64(env, 0), empty);
        ERL_NIF_TERM argv[10] = {
            dev_t, plan_t, empty, ins, outs, enif_make_int64(env, 4096),
            g_atoms.device, dons, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_last_exec_donated, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 2);
        assert((ERL_NIF_TERM)atomic_load_explicit(&g_m4_reply_atom, memory_order_relaxed) == g_atoms.metal4_bounds_error);
        assert(owned_buf->deallocated == 0 && owned_buf->backing == owned_bk);
        assert(atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire) == sub_before);
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_OK, memory_order_release);
    }

    /* 8D: Pre-dispatch DFM_M4_E_ENCODE (did_encode=0) rolls back donated buffer without advancing submitted_seq. */
    {
        atomic_store_explicit(&g_m4_last_exec_donated, 0, memory_order_release);
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_E_ENCODE, memory_order_release);
        atomic_store_explicit(&g_m4_force_did_encode, 0, memory_order_release);
        uint64_t sub_before = atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire);
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM empty = enif_make_list(env, 0);
        ERL_NIF_TERM ins = enif_make_list_cell(env, enif_make_resource(env, owned_buf), empty);
        ERL_NIF_TERM outs = enif_make_list_cell(env, enif_make_int64(env, 1024), empty);
        ERL_NIF_TERM dons = enif_make_list_cell(env, enif_make_int64(env, 0), empty);
        ERL_NIF_TERM argv[10] = {
            dev_t, plan_t, empty, ins, outs, enif_make_int64(env, 4096),
            g_atoms.device, dons, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_last_exec_donated, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_ENCODE);
        assert(owned_buf->deallocated == 0 && owned_buf->backing == owned_bk);
        assert(atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire) == sub_before);
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_OK, memory_order_release);
        atomic_store_explicit(&g_m4_force_did_encode, 1, memory_order_release);
    }

    /* 8E: Idle-drain flush, partial wait_seq, validate-before-queue-switch, and separate Mojo/M4 scratch growth. */
    {
        uint64_t flushes_before = atomic_load_explicit(&g_m4_flushes, memory_order_acquire);
        uint64_t syncs_before = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        uint64_t switches_before = atomic_load_explicit(&g_m4_switches, memory_order_acquire);
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);

        ERL_NIF_TERM empty = enif_make_list(env, 0);
        ERL_NIF_TERM ins = enif_make_list_cell(env, enif_make_resource(env, owned_buf), empty);
        ERL_NIF_TERM outs = enif_make_list_cell(env, enif_make_int64(env, 1024), empty);
        ERL_NIF_TERM dons = empty;
        ERL_NIF_TERM argv[10] = {
            dev_t, plan_t, empty, ins, outs, enif_make_int64(env, 4096),
            g_atoms.device_async, dons, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        DfmGpuBuf *async_out1 = take_captured_m4_out_buf();
        assert(async_out1 != NULL);

        /* Enqueue a second async M4 job so submitted_seq == 2 while async_out1 has writer_seq == 1. */
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *async_out2 = take_captured_m4_out_buf();
        assert(async_out2 != NULL);

        /* Wait up to 500ms for worker 75us idle-drain flush before sleeping. */
        int64_t deadline = dfm_monotonic_ns() + 500LL * 1000000LL;
        while (atomic_load_explicit(&g_m4_flushes, memory_order_acquire) == flushes_before &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(atomic_load_explicit(&g_m4_flushes, memory_order_acquire) > flushes_before);

        /* Partial wait_seq on async_out1 (writer_seq=1 < submitted_seq=2, all_idle=0):
         * must advance completed_seq to 1 without draining job 2 or calling full stream_sync! */
        uint64_t waits_before = atomic_load_explicit(&g_m4_waits, memory_order_acquire);
        uint64_t syncs_before_partial = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        atomic_store_explicit(&g_m4_force_wait_partial, 1, memory_order_release);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM to_bin_argv[3] = {
            enif_make_resource(env, async_out1), enif_make_int64(env, 1024), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM tb_rep = nif_gpu_to_binary_async(env, 3, to_bin_argv);
        assert(enif_is_identical(tb_rep, g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_waits, memory_order_acquire) == waits_before + 1);
        assert(atomic_load_explicit(&g_m4_syncs, memory_order_acquire) == syncs_before_partial);
        assert(atomic_load_explicit(&d->streams[0]->completed_seq, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire) == 2);
        atomic_store_explicit(&g_m4_force_wait_partial, 0, memory_order_release);

        /* Now run an async Mojo kernel with Mojo scratch (8192) -> MUST call full M4 stream_sync & preserve m4_scratch! */
        syncs_before = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
        memset(k, 0, sizeof(*k));
        enif_keep_resource(d);
        k->dev = d;
        k->state_addr = 888;
        k->exec_fn = mock_gpu_exec;
        k->destroy_fn = NULL;
        k->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));

        uint64_t mojo_send_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM k_t = enif_make_resource(env, k);
        ERL_NIF_TERM empty_list = enif_make_list(env, 0);
        ERL_NIF_TERM empty_tup = enif_make_tuple(env, 0);
        ERL_NIF_TERM iargv[9] = {
            k_t, empty_list, empty_list, enif_make_int64(env, 8192), empty_tup,
            g_atoms.device_async, empty_list, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM irep = nif_gpu_invoke_async(env, 9, iargv);
        assert(enif_is_identical(irep, g_atoms.pending));
        assert(wait_for_send_count_gt(mojo_send_before, 2000));
        assert(atomic_load_explicit(&g_m4_syncs, memory_order_acquire) == syncs_before + 1);
        assert(atomic_load_explicit(&g_m4_switches, memory_order_acquire) == switches_before + 1);
        /* Separate scratch growth: Mojo scratch growth MUST NOT have destroyed m4_scratch! */
        assert(atomic_load_explicit(&d->streams[0]->scratch_bytes_atomic, memory_order_acquire) == 4096 + 8192);

        /* Validate-before-queue-switch: invalid Metal 4 plan while DFM_Q_MOJO is active
         * MUST reject via validate_plan WITHOUT calling mock_ctx_sync to drain Mojo! */
        atomic_store_explicit(&g_m4_force_validate_rc, DFM_M4_E_BOUNDS, memory_order_release);
        uint64_t mojo_syncs_before = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed);
        uint64_t val_before = atomic_load_explicit(&g_m4_validates, memory_order_relaxed);
        uint64_t m4_send_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(m4_send_before, 2000));
        assert(atomic_load_explicit(&g_m4_validates, memory_order_relaxed) == val_before + 1);
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == mojo_syncs_before);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 2);
        assert((ERL_NIF_TERM)atomic_load_explicit(&g_m4_reply_atom, memory_order_relaxed) == g_atoms.metal4_bounds_error);

        /* Pre-switch validate_plan returning DFM_M4_E_ENCODE (e.g. M4RangeSet growth OOM)
         * MUST also abort BEFORE syncing or switching away from DFM_Q_MOJO! */
        atomic_store_explicit(&g_m4_force_validate_rc, DFM_M4_E_ENCODE, memory_order_release);
        uint64_t sw_before_oom = atomic_load_explicit(&g_m4_switches, memory_order_acquire);
        val_before = atomic_load_explicit(&g_m4_validates, memory_order_relaxed);
        m4_send_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(m4_send_before, 2000));
        assert(atomic_load_explicit(&g_m4_validates, memory_order_relaxed) == val_before + 1);
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) == mojo_syncs_before);
        assert(atomic_load_explicit(&g_m4_switches, memory_order_acquire) == sw_before_oom);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_ENCODE);
        atomic_store_explicit(&g_m4_force_validate_rc, DFM_M4_OK, memory_order_release);

        /* Valid switch back to Metal 4 (sync, growing m4_scratch to 16384) -> drains Mojo & preserves Mojo scratch! */
        m4_send_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        argv[5] = enif_make_int64(env, 16384);
        argv[6] = g_atoms.device;
        rep = nif_gpu_exec_metal4_async(env, 10, argv);
        assert(enif_is_identical(rep, g_atoms.pending));
        assert(wait_for_send_count_gt(m4_send_before, 2000));
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_relaxed) > mojo_syncs_before);
        assert(atomic_load_explicit(&d->streams[0]->scratch_bytes_atomic, memory_order_acquire) == 8192 + 16384);
        DfmGpuBuf *sync_out = take_captured_m4_out_buf();
        if (sync_out != NULL) enif_release_resource(sync_out);

        enif_release_resource(async_out1);
        enif_release_resource(async_out2);
        enif_release_resource(k);
    }

    /* 8F: Ring-capacity internal wait during async stream_exec advances completed_seq & drains pending_retire. */
    {
        unsigned char raw_in[256];
        memset(raw_in, 0x5A, sizeof(raw_in));
        ERL_NIF_TERM bin_in = make_test_bin_bytes(env, raw_in, sizeof(raw_in));
        ERL_NIF_TERM empty = enif_make_list(env, 0);
        ERL_NIF_TERM ins = enif_make_list_cell(env, bin_in, empty);
        ERL_NIF_TERM outs = enif_make_list_cell(env, enif_make_int64(env, 256), empty);
        ERL_NIF_TERM argv[10] = {
            dev_t, plan_t, empty, ins, outs, enif_make_int64(env, 0),
            g_atoms.device_async, empty, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
        };
        /* Job A creates a temp binary input that enters s->pending_retire at ticket = sub_a. */
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(env, 10, argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *out_a = take_captured_m4_out_buf();
        uint64_t seq_a = atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire);
        assert(atomic_load_explicit(&d->pending_retire_bytes, memory_order_acquire) > 0);

        /* Job B simulates an internal ring-capacity wait retiring seq_a: MUST drain pending_retire! */
        atomic_store_explicit(&g_m4_force_exec_comp_seq, seq_a, memory_order_release);
        ERL_NIF_TERM owned_ins = enif_make_list_cell(env, enif_make_resource(env, owned_buf), empty);
        argv[3] = owned_ins;
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(env, 10, argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *out_b = take_captured_m4_out_buf();
        assert(atomic_load_explicit(&d->streams[0]->completed_seq, memory_order_acquire) == seq_a);
        assert(atomic_load_explicit(&d->streams[0]->submitted_seq, memory_order_acquire) == seq_a + 1u);
        assert(atomic_load_explicit(&d->pending_retire_bytes, memory_order_acquire) == 0);
        atomic_store_explicit(&g_m4_force_exec_comp_seq, 0, memory_order_release);

        if (out_a != NULL) enif_release_resource(out_a);
        if (out_b != NULL) enif_release_resource(out_b);
    }

    /* 8G: Standalone pooled m4_buf reuse via nif_gpu_from_binary_dirty_cpu transfers m4_buf with ZERO leaks! */
    {
        /* Ensure pool caches a standalone 4096-byte buffer with a retained m4_buf. */
        atomic_store_explicit(&d->cache_limit, (int64_t)16 * 1024 * 1024, memory_order_release);
        void *pool_mem = NULL;
        assert(posix_memalign(&pool_mem, 4096, 4096) == 0 && pool_mem != NULL);
        void *cached_m4 = dfm_m4_call_wrap_host(d->m4_ctx, pool_mem, 4096);
        assert(cached_m4 != NULL);
        atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
        pool_push_idle_m4(d, mock_buf_alloc(0, 4096), pool_mem, NULL, 4096, cached_m4);

        unsigned char payload[1024];
        memset(payload, 0x3C, sizeof(payload));
        ERL_NIF_TERM pay_bin = make_test_bin_bytes(env, payload, sizeof(payload));
        ERL_NIF_TERM fb_argv[3] = { dev_t, pay_bin, mock_term(&g_mock_ref_node) };
        ERL_NIF_TERM fb_rep = nif_gpu_from_binary_dirty_cpu(env, 3, fb_argv);
        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        assert(enif_get_tuple(env, fb_rep, &arity, &elems) && arity == 2);
        assert(enif_is_identical(elems[0], g_atoms.ok));
        void *reused_ptr = NULL;
        assert(enif_get_resource(env, elems[1], DFM_GPU_BUF_TYPE, &reused_ptr) && reused_ptr != NULL);
        DfmGpuBuf *reused = (DfmGpuBuf *)reused_ptr;
        assert(reused->backing != NULL && reused->backing->m4_buf == cached_m4);
        assert(memcmp(reused->backing->host_mem, payload, sizeof(payload)) == 0);
        /* Releasing reused via env teardown will retire and unwrap cached_m4 cleanly! */
    }

    /* 8H: DFM_M4_NOWRAP sentinel caching prevents wrap retry storms; slab wrap unwraps on slab death. */
    {
        void *nowrap_mem = NULL;
        assert(posix_memalign(&nowrap_mem, 4096, 4096) == 0 && nowrap_mem != NULL);
        void *m4_slot = NULL;
        DfmM4BufBinding b;
        atomic_store_explicit(&g_m4_force_nowrap, 1, memory_order_release);
        uint64_t wraps_before = atomic_load_explicit(&g_m4_wraps, memory_order_relaxed);
        assert(dfm_m4_bind_owned_region(d, nowrap_mem, NULL, 4096, 4096, 1024, &m4_slot, &b) == 0);
        assert(m4_slot == DFM_M4_NOWRAP);
        /* Second call with NOWRAP cached MUST NOT retry wrap_host even after failure clears. */
        atomic_store_explicit(&g_m4_force_nowrap, 0, memory_order_release);
        assert(dfm_m4_bind_owned_region(d, nowrap_mem, NULL, 4096, 4096, 1024, &m4_slot, &b) == 0);
        assert(atomic_load_explicit(&g_m4_wraps, memory_order_relaxed) == wraps_before);
        free(nowrap_mem);

        /* Slab wrap + slab death teardown unwraps slab->m4_buf cleanly. */
        DfmMetalSlab *sl = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
        assert(posix_memalign(&sl->base_host, 4096, 8192) == 0 && sl->base_host != NULL);
        sl->slab_buf_addr = mock_buf_alloc(0, 8192);
        sl->capacity = 8192;
        sl->alloc_count = 1;
        pthread_mutex_lock(&d->pool_lock);
        sl->next = d->slabs;
        d->slabs = sl;
        d->slab_count++;
        d->slab_total_bytes += 8192;
        pthread_mutex_unlock(&d->pool_lock);

        void *unused_m4 = NULL;
        assert(dfm_m4_bind_owned_region(d, (uint8_t *)sl->base_host + 4096, sl, 4096, 0, 1024, &unused_m4, &b) == 1);
        assert(sl->m4_buf != NULL && b.mtl_buf == sl->m4_buf && b.base_offset == 4096);
        uint64_t unwraps_before = atomic_load_explicit(&g_m4_unwraps, memory_order_relaxed);
        slab_release_slice_unlocked(d, sl, sl->base_host, 8192);
        assert(atomic_load_explicit(&g_m4_unwraps, memory_order_relaxed) == unwraps_before + 1);

        /* Direct inflight m4 buffer retirement transfers m4_buf onto pending_retire and unwraps on drain. */
        void *ret_mem = NULL;
        assert(posix_memalign(&ret_mem, 4096, 4096) == 0 && ret_mem != NULL);
        void *ret_m4 = dfm_m4_call_wrap_host(d->m4_ctx, ret_mem, 4096);
        assert(ret_m4 != NULL);
        atomic_fetch_add_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
        atomic_fetch_add_explicit(&d->inflight_upload_bytes, 4096, memory_order_relaxed);
        /* Wait until worker is idle before directly touching stream pending_retire via a sync job. */
        ERL_NIF_TERM s_argv[2] = { dev_t, mock_term(&g_mock_ref_node) };
        (void)s_argv;
        DfmGpuStream *s0 = d->streams[0];
        uint64_t sync_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        DfmGpuJob *sj = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d);
        sj->kind = DFM_JOB_SYNC;
        sj->dev = d;
        sj->env = enif_alloc_env();
        sj->ref = mock_term(&g_mock_ref_node);
        sj->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(env, s0, sj), g_atoms.pending));
        assert(wait_for_send_count_gt(sync_send, 2000));
        /* Exercise retire_or_quarantine_inflight_buf_m4 on an isolated unstarted stream-like helper check:
         * defer via pool_push_idle_m4 when already quiescent, or run on a dedicated unpinned stream. */
        DfmGpuDevice *d_unp = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
        d_unp->m4_ctx = dfm_m4_call_ctx_create(d_unp->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        atomic_fetch_add_explicit(&d_unp->total_tracked_bytes, 4096, memory_order_release);
        atomic_fetch_add_explicit(&d_unp->inflight_upload_bytes, 4096, memory_order_relaxed);
        retire_or_quarantine_inflight_buf_m4(
            d_unp->streams[0], mock_buf_alloc(0, 4096), ret_mem, NULL, 4096, 0, ret_m4
        );
        assert(d_unp->streams[0]->pending_retire != NULL);
        assert(d_unp->streams[0]->pending_retire->m4_buf == ret_m4);
        /* Sync + drain retires ret_m4 cleanly with zero leaks. */
        uint64_t sub_u = atomic_load_explicit(&d_unp->streams[0]->submitted_seq, memory_order_relaxed);
        assert(sub_u == 1u);
        dfm_stream_set_completed_and_retired(d_unp->streams[0], sub_u);
        assert(drain_retired_stream_ex(d_unp->streams[0], 0, NULL) == 0);
        assert(d_unp->streams[0]->pending_retire == NULL);
        destroy_mock_device(d_unp);
        /* Balance the earlier accounting pre-add on d. */
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, 4096, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->total_tracked_bytes, 4096, memory_order_release);
    }

    /* 8I: Persistent weight eagerly attaches to residency set and detaches strictly BEFORE unwrap_buf. */
    {
        DfmGpuDevice *d_res = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
        d_res->m4_ctx = dfm_m4_call_ctx_create(d_res->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        assert(d_res->m4_ctx != NULL);
        uint64_t adds0 = atomic_load_explicit(&g_m4_residency_adds, memory_order_acquire);
        uint64_t rems0 = atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire);
        uint64_t unwraps0 = atomic_load_explicit(&g_m4_unwraps, memory_order_acquire);

        unsigned char pw_data[4096];
        memset(pw_data, 0x7A, sizeof(pw_data));
        ERL_NIF_TERM pw_bin = make_test_bin_bytes(env, pw_data, sizeof(pw_data));
        ERL_NIF_TERM res_dev_t = enif_make_resource(env, d_res);

        /* :default allocation MUST NOT register in persistent-weight residency set. */
        ERL_NIF_TERM def_argv[3] = { res_dev_t, pw_bin, mock_term(&g_mock_ref_node) };
        ERL_NIF_TERM def_rep = nif_gpu_from_binary_async(env, 3, def_argv);
        int a0 = 0;
        const ERL_NIF_TERM *e0 = NULL;
        assert(enif_get_tuple(env, def_rep, &a0, &e0) && a0 == 2 && enif_is_identical(e0[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_m4_residency_adds, memory_order_acquire) == adds0);
        ERL_NIF_TERM da_def[1] = { e0[1] };
        assert(enif_is_identical(nif_gpu_deallocate(env, 1, da_def), g_atoms.ok));
        (void)drain_retired_stream_ex(d_res->streams[0], 0, NULL);

        /* :persistent_weight allocation attaches eagerly and detaches BEFORE unwrap on deallocate+drain. */
        ERL_NIF_TERM pw_rep = nif_gpu_from_binary_persistent_async(env, 3, def_argv);
        assert(enif_get_tuple(env, pw_rep, &a0, &e0) && a0 == 2 && enif_is_identical(e0[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_m4_residency_adds, memory_order_acquire) == adds0 + 1u);
        assert(atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire) == rems0);
        uint64_t unwraps_pre_drain = atomic_load_explicit(&g_m4_unwraps, memory_order_acquire);
        ERL_NIF_TERM da_pw[1] = { e0[1] };
        assert(enif_is_identical(nif_gpu_deallocate(env, 1, da_pw), g_atoms.ok));
        (void)drain_retired_stream_ex(d_res->streams[0], 0, NULL);
        assert(atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire) == rems0 + 1u);
        assert(atomic_load_explicit(&g_m4_residency_remove_unwraps_seen, memory_order_acquire) == unwraps_pre_drain);
        assert(atomic_load_explicit(&g_m4_unwraps, memory_order_acquire) == unwraps_pre_drain + 1u);
        (void)unwraps0;
        destroy_mock_device(d_res);
    }

    enif_free_env(env);
    enif_release_resource(owned_buf);
    enif_release_resource(foreign_buf);
    destroy_mock_device(d);
    free(foreign_mem);

    /*
     * 8I + 8J: Mojo->Metal4 completion watermark preservation, sticky GPU fault across reads/exports
     * (including sync:false to_pointer and to_dlpack), physical retirement drain via retired_seq,
     * lossless Mojo queue-switch rollback preserving donations, and clean stream reset recovery.
     */
    {
        DfmGpuDevice *d_err = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        d_err->m4_ctx = dfm_m4_call_ctx_create(d_err->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        assert(d_err->m4_ctx != NULL);

        ErlNifEnv *eenv = enif_alloc_env();
        ERL_NIF_TERM edev_t = enif_make_resource(eenv, d_err);
        ERL_NIF_TERM eplan_t = make_test_bin_bytes(eenv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM empty = enif_make_list(eenv, 0);
        ERL_NIF_TERM empty_tup = enif_make_tuple(eenv, 0);

        DfmGpuKernel *ek = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
        memset(ek, 0, sizeof(*ek));
        enif_keep_resource(d_err);
        ek->dev = d_err;
        ek->state_addr = 777;
        ek->exec_fn = mock_gpu_exec;
        ek->destroy_fn = NULL;
        ek->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));
        ERL_NIF_TERM ek_t = enif_make_resource(eenv, ek);

        /* 1. Run async Mojo job (seq 1) producing valid mojo_buf. */
        ERL_NIF_TERM outs256 = enif_make_list_cell(eenv, enif_make_int64(eenv, 256), empty);
        ERL_NIF_TERM mojo_argv[9] = {
            ek_t, empty, outs256, enif_make_int64(eenv, 0), empty_tup,
            g_atoms.device_async, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mojo_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *mojo_buf = take_captured_m4_out_buf();
        assert(mojo_buf != NULL);
        assert(atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire) == 1);

        /* 2. Switch to async Metal 4 job (seq 2) with a temp binary input (enters pending_retire). */
        unsigned char tmp_payload[256];
        memset(tmp_payload, 0x42, sizeof(tmp_payload));
        ERL_NIF_TERM tmp_bin = make_test_bin_bytes(eenv, tmp_payload, sizeof(tmp_payload));
        ERL_NIF_TERM tmp_ins = enif_make_list_cell(eenv, tmp_bin, empty);
        ERL_NIF_TERM argv[10] = {
            edev_t, eplan_t, empty, tmp_ins, outs256, enif_make_int64(eenv, 0),
            g_atoms.device_async, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *fault_buf = take_captured_m4_out_buf();
        assert(fault_buf != NULL);
        /* Mojo->M4 switch MUST publish completed_seq == 1! */
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire) == 2);
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) > 0);

        /* 3. Inject GPU error on wait_seq for seq 2 while physically retiring seq 2. */
        atomic_store_explicit(&g_m4_force_wait_fail, 1, memory_order_release);
        atomic_store_explicit(&g_m4_force_retired_seq, 2, memory_order_release);
        ERL_NIF_TERM tb_argv[3] = {
            enif_make_resource(eenv, fault_buf), enif_make_int64(eenv, 256), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_to_binary_async(eenv, 3, tb_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&d_err->streams[0]->retired_seq, memory_order_acquire) == 2);

        /* Prior valid Mojo output (seq 1) MUST remain readable on the fast path!
         * Use a short-lived env so any zero-copy resource binary releases its backing ref
         * before 8J tests exclusive donation of mojo_buf. */
        int mar = 0;
        const ERL_NIF_TERM *me = NULL;
        {
            ErlNifEnv *tb_env = enif_alloc_env();
            ERL_NIF_TERM mojo_tb_argv[3] = {
                enif_make_resource(tb_env, mojo_buf), enif_make_int64(tb_env, 256), mock_term(&g_mock_ref_node)
            };
            ERL_NIF_TERM mojo_tb_rep = nif_gpu_to_binary_async(tb_env, 3, mojo_tb_argv);
            assert(enif_get_tuple(tb_env, mojo_tb_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.ok));
            enif_free_env(tb_env);
        }

        /* Clear mock wait_fail (ring physically drained): faulted seq 2 MUST stay rejected across ALL read/export APIs! */
        atomic_store_explicit(&g_m4_force_wait_fail, 0, memory_order_release);
        ERL_NIF_TERM tb2_rep = nif_gpu_to_binary_async(eenv, 3, tb_argv);
        assert(enif_get_tuple(eenv, tb2_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));

        /* Unsynchronized to_pointer(sync=false) and dlpack_from_gpu(sync=false) MUST reject faulted buffer! */
        ERL_NIF_TERM tp_argv[3] = {
            enif_make_resource(eenv, fault_buf), g_atoms.false_atom, mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM tp_rep = nif_gpu_to_pointer_async(eenv, 3, tp_argv);
        assert(enif_get_tuple(eenv, tp_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));

        ERL_NIF_TERM shape1_e = enif_make_int64(eenv, 64);
        ERL_NIF_TERM shape1 = enif_make_tuple_from_array(eenv, &shape1_e, 1);
        ERL_NIF_TERM dl_argv[7] = {
            enif_make_resource(eenv, fault_buf),
            enif_make_uint(eenv, kDLFloat),
            enif_make_uint(eenv, 32),
            shape1,
            g_atoms.false_atom,
            g_atoms.true_atom,
            mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM dl_rep = nif_dlpack_from_gpu_async(eenv, 7, dl_argv);
        assert(enif_get_tuple(eenv, dl_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));

        /* sync_to_seq on faulted seq 2 MUST reject immediately! */
        ERL_NIF_TERM sts_argv[4] = {
            edev_t, enif_make_int(eenv, 0), enif_make_uint64(eenv, 2), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM sts_rep = nif_gpu_sync_to_seq_async(eenv, 4, sts_argv);
        assert(enif_get_tuple(eenv, sts_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));

        /* Physical retirement drain via retired_seq MUST reclaim pending_retire_bytes even while faulted! */
        ERL_NIF_TERM trim_argv[4] = {
            edev_t, enif_make_int64(eenv, -1), enif_make_int64(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_set_limits_async(eenv, 4, trim_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) == 0);

        /* 4 (8J): Mojo invoke with donated input during M4 fault MUST fail queue switch losslessly! */
        DfmGpuBacking *saved_mojo_bk = mojo_buf->backing;
        assert(atomic_load_explicit(&saved_mojo_bk->refcount, memory_order_acquire) == 1);
        uint64_t sub_before_mojo = atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire);
        ERL_NIF_TERM mojo_don_ins = enif_make_list_cell(eenv, enif_make_resource(eenv, mojo_buf), empty);
        ERL_NIF_TERM mojo_dons = enif_make_list_cell(eenv, enif_make_int64(eenv, 0), empty);
        ERL_NIF_TERM mojo_don_argv[9] = {
            ek_t, mojo_don_ins, outs256, enif_make_int64(eenv, 0), empty_tup,
            g_atoms.device_async, mojo_dons, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mojo_don_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);
        /* Donated buffer MUST NOT be consumed and submitted_seq MUST NOT advance! */
        assert(mojo_buf->deallocated == 0 && mojo_buf->backing == saved_mojo_bk);
        assert(atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire) == sub_before_mojo);
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) == 0);

        /* 5. Failed bridge reset MUST NOT append a duplicate fault range, then recovery succeeds. */
        ERL_NIF_TERM rst_argv[3] = { edev_t, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node) };
        atomic_store_explicit(&g_m4_force_reset_rc, DFM_M4_E_ENCODE, memory_order_release);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_ENCODE);
        assert(d_err->streams[0]->fault_range_count == 0);
        atomic_store_explicit(&g_m4_force_reset_rc, DFM_M4_OK, memory_order_release);

        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_resets, memory_order_acquire) == 2);
        assert(d_err->streams[0]->fault_range_count == 1);
        /* Faulted reset consumes one ticket so sub_after > fault hi (fresh uploads are immediately readable). */
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&d_err->streams[0]->retired_seq, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire) == 3);

        /* Fresh worker-path upload immediately after faulted reset MUST be readable and usable as input! */
        unsigned char fresh_payload[1024];
        memset(fresh_payload, 0x5A, sizeof(fresh_payload));
        ERL_NIF_TERM fresh_bin = make_test_bin_bytes(eenv, fresh_payload, sizeof(fresh_payload));
        ERL_NIF_TERM fb_argv[3] = {
            edev_t, fresh_bin, mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM fb_ret = nif_gpu_from_binary_async(eenv, 3, fb_argv);
        DfmGpuBuf *fresh_up_buf = NULL;
        if (enif_is_identical(fb_ret, g_atoms.pending)) {
            assert(wait_for_send_count_gt(before_send, 2000));
            assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
            fresh_up_buf = take_captured_m4_out_buf();
        } else {
            int fba = 0;
            const ERL_NIF_TERM *fbe = NULL;
            void *fresh_ptr = NULL;
            assert(enif_get_tuple(eenv, fb_ret, &fba, &fbe) && fba == 2 &&
                   enif_is_identical(fbe[0], g_atoms.ok));
            assert(enif_get_resource(eenv, fbe[1], DFM_GPU_BUF_TYPE, &fresh_ptr) && fresh_ptr != NULL);
            fresh_up_buf = (DfmGpuBuf *)fresh_ptr;
            enif_keep_resource(fresh_up_buf);
        }
        assert(fresh_up_buf != NULL && fresh_up_buf->backing != NULL);
        assert(atomic_load_explicit(&fresh_up_buf->backing->writer_seq, memory_order_acquire) == 3);
        ERL_NIF_TERM fresh_tb_argv[3] = {
            enif_make_resource(eenv, fresh_up_buf), enif_make_int64(eenv, 1024), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM fresh_tb_rep = nif_gpu_to_binary_async(eenv, 3, fresh_tb_argv);
        assert(enif_get_tuple(eenv, fresh_tb_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.ok));
        enif_release_resource(fresh_up_buf);

        /* Faulted seq 2 MUST remain permanently unreadable even after stream reset! */
        ERL_NIF_TERM tb3_rep = nif_gpu_to_binary_async(eenv, 3, tb_argv);
        assert(enif_get_tuple(eenv, tb3_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));
        ERL_NIF_TERM tp2_rep = nif_gpu_to_pointer_async(eenv, 3, tp_argv);
        assert(enif_get_tuple(eenv, tp2_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));
        ERL_NIF_TERM sts2_rep = nif_gpu_sync_to_seq_async(eenv, 4, sts_argv);
        assert(enif_get_tuple(eenv, sts2_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));

        /* Post-reset: faulted buffer MUST be rejected as regular input AND donation on BOTH Metal 4 and Mojo! */
        ERL_NIF_TERM fault_ins = enif_make_list_cell(eenv, enif_make_resource(eenv, fault_buf), empty);
        ERL_NIF_TERM fault_dons = enif_make_list_cell(eenv, enif_make_int64(eenv, 0), empty);
        DfmGpuBacking *saved_fault_bk = fault_buf->backing;
        uint64_t saved_fault_wseq = atomic_load_explicit(&saved_fault_bk->writer_seq, memory_order_acquire);

        ERL_NIF_TERM m4_fin_argv[10] = {
            edev_t, eplan_t, empty, fault_ins, outs256, enif_make_int64(eenv, 0),
            g_atoms.device, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, m4_fin_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);

        ERL_NIF_TERM m4_fdon_argv[10] = {
            edev_t, eplan_t, empty, fault_ins, outs256, enif_make_int64(eenv, 0),
            g_atoms.device, fault_dons, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, m4_fdon_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);
        assert(fault_buf->deallocated == 0 && fault_buf->backing == saved_fault_bk);
        assert(atomic_load_explicit(&saved_fault_bk->writer_seq, memory_order_acquire) == saved_fault_wseq);

        ERL_NIF_TERM mj_fin_argv[9] = {
            ek_t, fault_ins, outs256, enif_make_int64(eenv, 0), empty_tup,
            g_atoms.device, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mj_fin_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);

        ERL_NIF_TERM mj_fdon_argv[9] = {
            ek_t, fault_ins, outs256, enif_make_int64(eenv, 0), empty_tup,
            g_atoms.device, fault_dons, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mj_fdon_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);
        assert(fault_buf->deallocated == 0 && fault_buf->backing == saved_fault_bk);
        assert(atomic_load_explicit(&saved_fault_bk->writer_seq, memory_order_acquire) == saved_fault_wseq);

        /* New Metal 4 work AND Mojo donated work BOTH succeed cleanly after reset! */
        ERL_NIF_TERM argv_ok[10] = {
            edev_t, eplan_t, empty, empty, outs256, enif_make_int64(eenv, 0),
            g_atoms.device, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, argv_ok), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        DfmGpuBuf *post_rst_buf = take_captured_m4_out_buf();
        assert(post_rst_buf != NULL);

        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mojo_don_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        DfmGpuBuf *mojo_post_buf = take_captured_m4_out_buf();
        assert(mojo_post_buf != NULL);
        /* Verify the post-reset Mojo invoke actually transferred the donated backing from mojo_buf! */
        assert(mojo_buf->deallocated == 1 && mojo_buf->backing == NULL);
        assert(mojo_post_buf->backing == saved_mojo_bk);

        /* 6 (8K): Linearizable donation rollback vs concurrent nif_gpu_deallocate under TSan! */
        atomic_store_explicit(&g_m4_concurrent_dealloc_done, 0, memory_order_release);
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_E_BOUNDS, memory_order_release);
        g_dfm_test_m4_post_donate_hook = mock_m4_post_donate_dealloc_hook;

        ERL_NIF_TERM race_ins = enif_make_list_cell(eenv, enif_make_resource(eenv, post_rst_buf), empty);
        ERL_NIF_TERM race_dons = enif_make_list_cell(eenv, enif_make_int64(eenv, 0), empty);
        ERL_NIF_TERM race_argv[10] = {
            edev_t, eplan_t, empty, race_ins, outs256, enif_make_int64(eenv, 0),
            g_atoms.device, race_dons, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, race_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        g_dfm_test_m4_post_donate_hook = NULL;
        atomic_store_explicit(&g_m4_force_rc, DFM_M4_OK, memory_order_release);
        assert(atomic_load_explicit(&g_m4_concurrent_dealloc_done, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 2);
        assert((ERL_NIF_TERM)atomic_load_explicit(&g_m4_reply_atom, memory_order_relaxed) == g_atoms.metal4_bounds_error);
        /* Concurrent deallocate won: rollback MUST NOT resurrect post_rst_buf! */
        assert(post_rst_buf->deallocated == 1 && post_rst_buf->backing == NULL && post_rst_buf->donation_pending == 0);

        /* Wait-seq returning below target_seq falls back cleanly to full stream sync. */
        uint64_t wb_waits_before = atomic_load_explicit(&g_m4_waits, memory_order_acquire);
        uint64_t wb_syncs_before = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        atomic_store_explicit(&g_m4_force_wait_below, 1, memory_order_release);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        ERL_NIF_TERM argv_async[10] = {
            edev_t, eplan_t, empty, empty, outs256, enif_make_int64(eenv, 0),
            g_atoms.device_async, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, argv_async), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *wb_buf = take_captured_m4_out_buf();
        assert(wb_buf != NULL);
        ERL_NIF_TERM wb_tb_argv[3] = {
            enif_make_resource(eenv, wb_buf), enif_make_int64(eenv, 256), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_to_binary_async(eenv, 3, wb_tb_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_waits, memory_order_acquire) == wb_waits_before + 1);
        assert(atomic_load_explicit(&g_m4_syncs, memory_order_acquire) == wb_syncs_before + 1);
        atomic_store_explicit(&g_m4_force_wait_below, 0, memory_order_release);

        /* 7: Reset as FIRST observer of an undiscovered Metal 4 fault MUST archive the fault range! */
        uint64_t comp_before_fo = atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, argv_async), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *fo_buf = take_captured_m4_out_buf();
        assert(fo_buf != NULL);
        uint64_t fo_seq = atomic_load_explicit(&fo_buf->backing->writer_seq, memory_order_acquire);
        assert(fo_seq == comp_before_fo + 1u);
        assert(d_err->streams[0]->m4_failed_seq == 0);

        /* Force bridge sync inside reset to discover GPU fault at fo_seq (m4_comp = comp_before_fo). */
        atomic_store_explicit(&g_m4_force_sync_comp_seq, comp_before_fo, memory_order_release);
        atomic_store_explicit(&g_m4_force_retired_seq, fo_seq, memory_order_release);
        atomic_store_explicit(&g_m4_force_wait_fail, 1, memory_order_release);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        atomic_store_explicit(&g_m4_force_wait_fail, 0, memory_order_release);
        atomic_store_explicit(&g_m4_force_sync_comp_seq, 0, memory_order_release);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == fo_seq + 1u);
        assert(atomic_load_explicit(&d_err->streams[0]->retired_seq, memory_order_acquire) == fo_seq + 1u);
        assert(atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire) == fo_seq + 1u);
        /* fo_buf MUST be permanently faulted even though reset was the first observer! */
        ERL_NIF_TERM fo_tb_argv[3] = {
            enif_make_resource(eenv, fo_buf), enif_make_int64(eenv, 256), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM fo_tb_rep = nif_gpu_to_binary_async(eenv, 3, fo_tb_argv);
        assert(enif_get_tuple(eenv, fo_tb_rep, &mar, &me) && mar == 2 && enif_is_identical(me[0], g_atoms.error));
        enif_release_resource(fo_buf);

        /* 8: Reset while Mojo async work is in flight MUST sync Mojo first and fail if Mojo sync fails! */
        ERL_NIF_TERM mojo_tmp_argv[9] = {
            ek_t, tmp_ins, outs256, enif_make_int64(eenv, 0), empty_tup,
            g_atoms.device_async, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_invoke_async(eenv, 9, mojo_tmp_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *mj_inf_buf = take_captured_m4_out_buf();
        assert(mj_inf_buf != NULL);
        uint64_t mj_sub = atomic_load_explicit(&d_err->streams[0]->submitted_seq, memory_order_acquire);
        uint64_t mj_comp_before = atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire);
        assert(mj_comp_before < mj_sub);
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) > 0);

        uint64_t ctx_syncs_before = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire);
        uint64_t m4_syncs_before = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        uint64_t resets_before = atomic_load_explicit(&g_m4_resets, memory_order_acquire);
        atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire) == ctx_syncs_before + 1);
        /* Failed Mojo sync MUST NOT proceed to m4_stream_sync or m4_stream_reset! */
        assert(atomic_load_explicit(&g_m4_syncs, memory_order_acquire) == m4_syncs_before);
        assert(atomic_load_explicit(&g_m4_resets, memory_order_acquire) == resets_before);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        /* Failed Mojo sync MUST NOT publish completion or retire pending Mojo buffers! */
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == mj_comp_before);
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) > 0);

        /* Succeeding Mojo sync inside reset runs Mojo sync -> M4 sync -> M4 reset in strict order. */
        uint64_t ctx_syncs_ok_before = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire);
        uint64_t m4_syncs_ok_before = atomic_load_explicit(&g_m4_syncs, memory_order_acquire);
        uint64_t resets_ok_before = atomic_load_explicit(&g_m4_resets, memory_order_acquire);
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&g_m4_resets, memory_order_acquire) == resets_ok_before + 1);
        assert(atomic_load_explicit(&g_m4_reset_saw_ctx_syncs, memory_order_acquire) == ctx_syncs_ok_before + 1);
        assert(atomic_load_explicit(&g_m4_reset_saw_m4_syncs, memory_order_acquire) == m4_syncs_ok_before + 1);
        assert(atomic_load_explicit(&d_err->streams[0]->completed_seq, memory_order_acquire) == mj_sub);
        assert(atomic_load_explicit(&d_err->streams[0]->retired_seq, memory_order_acquire) == mj_sub);
        assert(atomic_load_explicit(&d_err->pending_retire_bytes, memory_order_acquire) == 0);
        enif_release_resource(mj_inf_buf);

        /* 9: Metal 4 scratch growth sync failure propagates -DFM_M4_E_GPU (NOT OOM). */
        ERL_NIF_TERM scr8k_argv[10] = {
            edev_t, eplan_t, empty, empty, outs256, enif_make_int64(eenv, 8192),
            g_atoms.device_async, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, scr8k_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        DfmGpuBuf *scr8k_buf = take_captured_m4_out_buf();
        assert(scr8k_buf != NULL);

        atomic_store_explicit(&g_m4_force_wait_fail, 1, memory_order_release);
        ERL_NIF_TERM scr16k_argv[10] = {
            edev_t, eplan_t, empty, empty, outs256, enif_make_int64(eenv, 16384),
            g_atoms.device, empty, enif_make_int(eenv, 0), mock_term(&g_mock_ref_node)
        };
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(eenv, 10, scr16k_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 3);
        assert(atomic_load_explicit(&g_m4_reply_code, memory_order_relaxed) == -DFM_M4_E_GPU);
        atomic_store_explicit(&g_m4_force_wait_fail, 0, memory_order_release);

        /* Recover cleanly before teardown. */
        before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_reset_metal4_stream_async(eenv, 3, rst_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        enif_release_resource(scr8k_buf);

        enif_free_env(eenv);
        enif_release_resource(ek);
        enif_release_resource(mojo_buf);
        enif_release_resource(fault_buf);
        enif_release_resource(post_rst_buf);
        enif_release_resource(mojo_post_buf);
        enif_release_resource(wb_buf);
        destroy_mock_device(d_err);
    }

    /*
     * 8L: Donation fallback shrinking oversized m4_scratch MUST re-ensure and re-bind live
     * scratch before encoding (zero UAF on scr_bind.mtl_buf under ASan+TSan).
     */
    {
        DfmGpuDevice *d_scr = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        d_scr->m4_ctx = dfm_m4_call_ctx_create(d_scr->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        assert(d_scr->m4_ctx != NULL);
        int64_t pg = (d_scr->page_size > 0) ? d_scr->page_size : 4096;
        int64_t big_scr = pg * 4;
        atomic_store_explicit(&d_scr->cache_limit, 0, memory_order_release);
        atomic_store_explicit(&d_scr->memory_limit, big_scr + pg, memory_order_release);

        ErlNifEnv *senv = enif_alloc_env();
        ERL_NIF_TERM sdev_t = enif_make_resource(senv, d_scr);
        ERL_NIF_TERM splan_t = make_test_bin_bytes(senv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM empty = enif_make_list(senv, 0);

        /* 1. Allocate 4-page m4_scratch on stream 0. */
        ERL_NIF_TERM init_scr_argv[10] = {
            sdev_t, splan_t, empty, empty, empty, enif_make_int64(senv, big_scr),
            g_atoms.device, empty, enif_make_int(senv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t before_send = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(senv, 10, init_scr_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(before_send, 2000));
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        uintptr_t old_scr_ptr = atomic_load_explicit(&g_m4_last_scr_ptr, memory_order_acquire);
        assert(old_scr_ptr != 0);
        assert(atomic_load_explicit(&g_m4_last_scr_cap, memory_order_acquire) == (uint64_t)big_scr);

        /* 2. Create a 1-page owned input buffer -> total_tracked = 5 pages == memory_limit. */
        void *don_mem = NULL;
        assert(posix_memalign(&don_mem, (size_t)pg, (size_t)pg) == 0 && don_mem != NULL);
        memset(don_mem, 0x22, (size_t)pg);
        DfmGpuBacking *don_bk = make_backing(d_scr, mock_buf_alloc(0, (size_t)pg), don_mem, NULL, pg, -1, 0);
        atomic_fetch_add_explicit(&d_scr->total_tracked_bytes, pg, memory_order_release);
        commit_backing_telemetry(d_scr, pg);
        DfmGpuBuf *don_buf = dfm_alloc_gpu_buf_res();
        enif_keep_resource(d_scr);
        don_buf->dev = d_scr;
        don_buf->backing = don_bk;
        don_buf->nbytes = pg;
        don_buf->deallocated = 0;

        /* 3. Pause worker inside a barrier job so Job 2 (don_est=1) & Job 3 (extra pin) queue atomically. */
        pthread_mutex_lock(&g_m4_pause_lock);
        g_m4_pause_armed = 1;
        g_m4_paused_now = 0;
        g_m4_pause_release = 0;
        pthread_mutex_unlock(&g_m4_pause_lock);

        ERL_NIF_TERM barrier_argv[10] = {
            sdev_t, splan_t, empty, empty, empty, enif_make_int64(senv, 0),
            g_atoms.device, empty, enif_make_int(senv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t sends_base = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(senv, 10, barrier_argv), g_atoms.pending));

        pthread_mutex_lock(&g_m4_pause_lock);
        while (!g_m4_paused_now) {
            pthread_cond_wait(&g_m4_pause_cv, &g_m4_pause_lock);
        }
        pthread_mutex_unlock(&g_m4_pause_lock);

        /* Job 2 sees refcount == 2 -> don_est[0] = 1, requests 1-page output & 1-page scratch. */
        uint64_t scr_unwraps_before = atomic_load_explicit(&g_m4_unwraps, memory_order_acquire);
        uint64_t scr_execs_before = atomic_load_explicit(&g_m4_execs, memory_order_acquire);
        ERL_NIF_TERM don_ins = enif_make_list_cell(senv, enif_make_resource(senv, don_buf), empty);
        ERL_NIF_TERM don_outs = enif_make_list_cell(senv, enif_make_int64(senv, pg), empty);
        ERL_NIF_TERM don_slots = enif_make_list_cell(senv, enif_make_int64(senv, 0), empty);
        ERL_NIF_TERM job2_argv[10] = {
            sdev_t, splan_t, empty, don_ins, don_outs, enif_make_int64(senv, pg),
            g_atoms.device, don_slots, enif_make_int(senv, 0), mock_term(&g_mock_ref_node)
        };
        assert(enif_is_identical(nif_gpu_exec_metal4_async(senv, 10, job2_argv), g_atoms.pending));

        /* Job 3 pins don_buf again (refcount == 3), forcing Job 2 into donation fallback + m4_scratch shrink! */
        ERL_NIF_TERM job3_argv[10] = {
            sdev_t, splan_t, empty, don_ins, empty, enif_make_int64(senv, 0),
            g_atoms.device, empty, enif_make_int(senv, 0), mock_term(&g_mock_ref_node)
        };
        assert(enif_is_identical(nif_gpu_exec_metal4_async(senv, 10, job3_argv), g_atoms.pending));

        /* Release barrier and wait for all 3 jobs (barrier, job2, job3) to finish cleanly. */
        pthread_mutex_lock(&g_m4_pause_lock);
        g_m4_pause_release = 1;
        pthread_cond_broadcast(&g_m4_pause_cv);
        pthread_mutex_unlock(&g_m4_pause_lock);

        assert(wait_for_send_count_gt(sends_base + 2u, 2000));
        assert(atomic_load_explicit(&g_m4_execs, memory_order_acquire) == scr_execs_before + 3u);
        assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);
        /* Job 2 MUST have shrunk/re-allocated live 1-page scratch and never UAF'd old_scr_ptr! */
        assert(atomic_load_explicit(&g_m4_unwraps, memory_order_acquire) > scr_unwraps_before);
        assert(atomic_load_explicit(&g_m4_last_scr_ptr, memory_order_acquire) == (uintptr_t)d_scr->streams[0]->m4_scratch);
        assert(atomic_load_explicit(&g_m4_last_scr_cap, memory_order_acquire) == (uint64_t)pg);
        assert(d_scr->streams[0]->m4_scratch_bytes == pg);
        assert(don_buf->deallocated == 0 && don_buf->backing == don_bk);
        (void)old_scr_ptr;

        DfmGpuBuf *scr_out = take_captured_m4_out_buf();
        if (scr_out != NULL) enif_release_resource(scr_out);
        enif_free_env(senv);
        enif_release_resource(don_buf);
        destroy_mock_device(d_scr);
    }

    /*
     * 8M: residency_cap_bytes fail-soft overflow keeps excess persistent buffers non-persistent
     * (persistent=0 -> transient_rset per CB) without error, and retirement never double-removes.
     */
    {
        DfmGpuDevice *d_cap = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        d_cap->m4_ctx = dfm_m4_call_ctx_create(d_cap->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        assert(d_cap->m4_ctx != NULL);
        int64_t pg = (d_cap->page_size > 0) ? d_cap->page_size : 4096;
        atomic_store_explicit(&g_m4_res_bytes, 0, memory_order_release);
        atomic_store_explicit(&g_m4_res_cap_bytes, 0, memory_order_release);
        atomic_store_explicit(&g_m4_res_overflows, 0, memory_order_release);

        ErlNifEnv *cenv = enif_alloc_env();
        ERL_NIF_TERM cdev_t = enif_make_resource(cenv, d_cap);
        ERL_NIF_TERM cplan_t = make_test_bin_bytes(cenv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM empty = enif_make_list(cenv, 0);

        /* Set residency_cap = 1 page via NIF setter. */
        ERL_NIF_TERM set_cap_argv[2] = { cdev_t, enif_make_int64(cenv, pg) };
        assert(enif_is_identical(nif_gpu_set_residency_cap(cenv, 2, set_cap_argv), g_atoms.ok));
        assert(atomic_load_explicit(&d_cap->residency_cap_bytes, memory_order_acquire) == pg);
        assert(atomic_load_explicit(&g_m4_res_cap_bytes, memory_order_acquire) == (uint64_t)pg);

        void *p1_mem = NULL, *p2_mem = NULL;
        assert(posix_memalign(&p1_mem, (size_t)pg, (size_t)pg) == 0 && p1_mem != NULL);
        assert(posix_memalign(&p2_mem, (size_t)pg, (size_t)pg) == 0 && p2_mem != NULL);
        memset(p1_mem, 0x11, (size_t)pg);
        memset(p2_mem, 0x22, (size_t)pg);

        DfmGpuBacking *bk1 = make_backing_ex(d_cap, mock_buf_alloc(0, (size_t)pg), p1_mem, NULL, pg, DFM_BACKING_OWNED, 0, NULL, 0, -1, 0);
        DfmGpuBacking *bk2 = make_backing_ex(d_cap, mock_buf_alloc(0, (size_t)pg), p2_mem, NULL, pg, DFM_BACKING_OWNED, 0, NULL, 0, -1, 0);
        bk1->alloc_flags = DFM_ALLOC_PERSISTENT_WEIGHT;
        bk2->alloc_flags = DFM_ALLOC_PERSISTENT_WEIGHT;
        atomic_fetch_add_explicit(&d_cap->total_tracked_bytes, 2 * pg, memory_order_release);
        commit_backing_telemetry(d_cap, pg);
        commit_backing_telemetry(d_cap, pg);

        dfm_persistent_backing_attach_m4(d_cap, bk1);
        dfm_persistent_backing_attach_m4(d_cap, bk2);
        assert(bk1->m4_resident == 1 && bk2->m4_resident == 0);
        assert(atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire) == (uint64_t)pg);
        assert(atomic_load_explicit(&g_m4_res_overflows, memory_order_acquire) == 1u);

        DfmGpuBuf *b1 = dfm_alloc_gpu_buf_res();
        DfmGpuBuf *b2 = dfm_alloc_gpu_buf_res();
        enif_keep_resource(d_cap);
        enif_keep_resource(d_cap);
        b1->dev = d_cap; b1->backing = bk1; b1->nbytes = pg; b1->deallocated = 0;
        b2->dev = d_cap; b2->backing = bk2; b2->nbytes = pg; b2->deallocated = 0;

        /* Executing with b1 passes persistent=1; executing with overflowed b2 passes persistent=0. */
        ERL_NIF_TERM in1 = enif_make_list_cell(cenv, enif_make_resource(cenv, b1), empty);
        ERL_NIF_TERM argv1[10] = {
            cdev_t, cplan_t, empty, in1, empty, enif_make_int64(cenv, 0),
            g_atoms.device, empty, enif_make_int(cenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t s0 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(cenv, 10, argv1), g_atoms.pending));
        assert(wait_for_send_count_gt(s0, 2000));
        assert(atomic_load_explicit(&g_m4_last_in0_persistent, memory_order_acquire) == 1);

        ERL_NIF_TERM in2 = enif_make_list_cell(cenv, enif_make_resource(cenv, b2), empty);
        ERL_NIF_TERM argv2[10] = {
            cdev_t, cplan_t, empty, in2, empty, enif_make_int64(cenv, 0),
            g_atoms.device, empty, enif_make_int(cenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t s1 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(cenv, 10, argv2), g_atoms.pending));
        assert(wait_for_send_count_gt(s1, 2000));
        assert(atomic_load_explicit(&g_m4_last_in0_persistent, memory_order_acquire) == 0);

        /* Retiring overflowed b2 must NOT invoke residency_remove or drop res_bytes. */
        uint64_t rem_before_b2 = atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire);
        ERL_NIF_TERM b2_t = enif_make_resource(cenv, b2);
        assert(enif_is_identical(nif_gpu_deallocate(cenv, 1, &b2_t), g_atoms.ok));
        ERL_NIF_TERM sync_argv[4] = { cdev_t, enif_make_int(cenv, 0), enif_make_uint64(cenv, 0), mock_term(&g_mock_ref_node) };
        uint64_t s2 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_sync_to_seq_async(cenv, 4, sync_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s2, 2000));
        assert(atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire) == rem_before_b2);
        assert(atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire) == (uint64_t)pg);

        /* Retiring resident b1 removes it cleanly and drops res_bytes to 0. */
        ERL_NIF_TERM b1_t = enif_make_resource(cenv, b1);
        assert(enif_is_identical(nif_gpu_deallocate(cenv, 1, &b1_t), g_atoms.ok));
        uint64_t s3 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_sync_to_seq_async(cenv, 4, sync_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s3, 2000));
        assert(atomic_load_explicit(&g_m4_residency_removes, memory_order_acquire) == rem_before_b2 + 1u);
        assert(atomic_load_explicit(&g_m4_res_bytes, memory_order_acquire) == 0u);

        enif_free_env(cenv);
        enif_release_resource(b1);
        enif_release_resource(b2);
        destroy_mock_device(d_cap);
        atomic_store_explicit(&g_m4_res_cap_bytes, 0, memory_order_release);
    }

    /*
     * 8N: scratch_cap_bytes trims oversized m4_scratch cleanly after sync completion, defers trim
     * until sync on async launches (zero UAF), and trims idle oversized scratch when lowered.
     */
    {
        DfmGpuDevice *d_sc = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        d_sc->m4_ctx = dfm_m4_call_ctx_create(d_sc->device_name, &get_rt()->m4_counters, m4_reason, sizeof(m4_reason));
        assert(d_sc->m4_ctx != NULL);
        int64_t pg = (d_sc->page_size > 0) ? d_sc->page_size : 4096;

        ErlNifEnv *scenv = enif_alloc_env();
        ERL_NIF_TERM scdev_t = enif_make_resource(scenv, d_sc);
        ERL_NIF_TERM scplan_t = make_test_bin_bytes(scenv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM empty = enif_make_list(scenv, 0);

        /* Set scratch_cap = 2 pages. */
        ERL_NIF_TERM cap_argv[3] = { scdev_t, enif_make_int64(scenv, 2 * pg), mock_term(&g_mock_ref_node) };
        assert(enif_is_identical(nif_gpu_set_scratch_cap_async(scenv, 3, cap_argv), g_atoms.ok));
        assert(atomic_load_explicit(&d_sc->scratch_cap_bytes, memory_order_acquire) == 2 * pg);

        /* 1-page sync exec stays retained (<= cap). */
        ERL_NIF_TERM sm_argv[10] = {
            scdev_t, scplan_t, empty, empty, empty, enif_make_int64(scenv, pg),
            g_atoms.device, empty, enif_make_int(scenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t s0 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(scenv, 10, sm_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s0, 2000));
        assert(d_sc->streams[0]->m4_scratch != NULL && d_sc->streams[0]->m4_scratch_bytes == pg);
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == pg);

        /* 4-page sync exec (> cap) succeeds and trims m4_scratch back to 0 immediately after completion. */
        ERL_NIF_TERM big_sync_argv[10] = {
            scdev_t, scplan_t, empty, empty, empty, enif_make_int64(scenv, 4 * pg),
            g_atoms.device, empty, enif_make_int(scenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t s1 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(scenv, 10, big_sync_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s1, 2000));
        assert(d_sc->streams[0]->m4_scratch == NULL && d_sc->streams[0]->m4_scratch_bytes == 0);
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == 0);

        /* 4-page async exec retains scratch while in-flight, then trims upon DFM_JOB_SYNC. */
        ERL_NIF_TERM big_async_argv[10] = {
            scdev_t, scplan_t, empty, empty, empty, enif_make_int64(scenv, 4 * pg),
            g_atoms.device_async, empty, enif_make_int(scenv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t s2 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(scenv, 10, big_async_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s2, 2000));
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == 4 * pg);

        ERL_NIF_TERM sync_argv[4] = { scdev_t, enif_make_int(scenv, 0), enif_make_uint64(scenv, 0), mock_term(&g_mock_ref_node) };
        uint64_t s3 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_sync_to_seq_async(scenv, 4, sync_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s3, 2000));
        assert(d_sc->streams[0]->m4_scratch == NULL && d_sc->streams[0]->m4_scratch_bytes == 0);
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == 0);

        /* Uncapped 4-page exec retains scratch; lowering cap to 2 pages trims it immediately via NIF. */
        ERL_NIF_TERM uncap_argv[3] = { scdev_t, enif_make_int64(scenv, 0), mock_term(&g_mock_ref_node) };
        assert(enif_is_identical(nif_gpu_set_scratch_cap_async(scenv, 3, uncap_argv), g_atoms.ok));
        uint64_t s4 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(scenv, 10, big_sync_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s4, 2000));
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == 4 * pg);

        uint64_t s5 = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_set_scratch_cap_async(scenv, 3, cap_argv), g_atoms.pending));
        assert(wait_for_send_count_gt(s5, 2000));
        assert(d_sc->streams[0]->m4_scratch == NULL && d_sc->streams[0]->m4_scratch_bytes == 0);
        assert(atomic_load_explicit(&d_sc->m4_scratch_bytes, memory_order_acquire) == 0);

        enif_free_env(scenv);
        destroy_mock_device(d_sc);
    }

    DfmGpuBuf *leftover = take_captured_m4_out_buf();
    if (leftover != NULL) enif_release_resource(leftover);
    g_mock_send_hook = NULL;

    /* Every wrapped MTLBuffer / m4_scratch allocation MUST be cleanly unwrapped (zero leaks!). */
    assert(atomic_load_explicit(&g_m4_wraps, memory_order_acquire) > 0);
    assert(atomic_load_explicit(&g_m4_wraps, memory_order_acquire) ==
           atomic_load_explicit(&g_m4_unwraps, memory_order_acquire));

    memset(&g_dfm_m4_test_ops, 0, sizeof(g_dfm_m4_test_ops));
    printf("PASS: test_metal4_bridge_queue_and_lifecycle_safety\n");
}

static int32_t mock_cuda_ctx_info(
    uint64_t ctx,
    char *name_buf,
    int64_t name_cap,
    char *api_buf,
    int64_t api_cap,
    int32_t *out_dev_id
) {
    (void)ctx;
    snprintf(name_buf, (size_t)name_cap, "Mock CUDA UMA GPU");
    snprintf(api_buf, (size_t)api_cap, "cuda");
    *out_dev_id = 0;
    return 0;
}

static void noop_dlpack_deleter(DLManagedTensor *self) {
    if (self != NULL) {
        free(self->dl_tensor.data);
        free(self->dl_tensor.shape);
        free(self->dl_tensor.strides);
        free(self);
    }
}

static void test_cuda_uma_without_host_wrap(void) {
    /*
     * CUDA UMA SoC model: physical unified_mem = 1, operational supports_host_wrap = 0.
     * Verifies:
     *   1. gpu_is_unified/1 == true while gpu_supports_host_wrap/1 == false.
     *   2. gpu_mode_conflicts allows :discrete and rejects :unified.
     *   3. Large (> 1 MiB) from_binary takes native device upload (never :use_dirty_cpu,
     *      never calls buf_wrap_host, backing has host_mem == NULL).
     *   4. DLPack GPU export (both non-empty and 0-byte) produces kDLCUDA (2), NEVER kDLCPU (1).
     *   5. kDLCPU -> GPU DLPack import requires copy_if_host: true and uploads via device path.
     *   6. Unaligned GPU device pointer from_pointer uses buf_wrap_device (never page-alignment error).
     *   7. nif_gpu_init_runtime(:auto_unified) on CUDA sets unified_mem=1, supports_host_wrap=0
     *      without ever calling buf_wrap_host, while :unified fails closed.
     */
    DfmGpuDevice *d = make_mock_device_ex(
        /*pinned=*/0, /*max_streams=*/1, /*unified_mem=*/1, /*supports_host_wrap=*/0
    );
    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM dev_term = enif_make_resource(env, d);

    /* 1. Capability queries */
    ERL_NIF_TERM q_argv[1] = { dev_term };
    assert(enif_is_identical(nif_gpu_is_unified(env, 1, q_argv), g_atoms.true_atom));
    assert(enif_is_identical(nif_gpu_supports_host_wrap(env, 1, q_argv), g_atoms.false_atom));

    /* 2. Mode conflicts follow host-wrap, not physical unified_mem */
    assert(gpu_mode_conflicts(d, DFM_MEM_MODE_DISCRETE) == 0);
    assert(gpu_mode_conflicts(d, DFM_MEM_MODE_UNIFIED) == 1);
    assert(gpu_mode_conflicts(d, DFM_MEM_MODE_AUTO) == 0);
    assert(gpu_mode_conflicts(d, DFM_MEM_MODE_AUTO_UNIFIED) == 0);

    /* 3. Large binary upload (> 1 MiB) stays on discrete path without buf_wrap_host */
    uint64_t wh_before = atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire);
    uint64_t ul_before = atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire);
    uint64_t ulo_before = atomic_load_explicit(&g_mock_buf_upload_offset_calls, memory_order_acquire);
    uint64_t ulb_before = atomic_load_explicit(&g_mock_buf_upload_bytes, memory_order_acquire);
    uint64_t ulob_before = atomic_load_explicit(&g_mock_buf_upload_offset_bytes, memory_order_acquire);
    size_t big_sz = (size_t)(DFM_LARGE_UNIFIED_BYTES + 4096);
    ERL_NIF_TERM big_bin_term = 0;
    unsigned char *big_ptr = enif_make_new_binary(env, big_sz, &big_bin_term);
    assert(big_ptr != NULL);
    memset(big_ptr, 0x5A, big_sz);
    ERL_NIF_TERM fb_argv[3] = { dev_term, big_bin_term, mock_term(&g_mock_ref_node) };
    ERL_NIF_TERM fb_rep = nif_gpu_from_binary_async(env, 3, fb_argv);
    assert(!enif_is_identical(fb_rep, g_atoms.use_dirty_cpu));
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    assert(enif_get_tuple(env, fb_rep, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    DfmGpuBuf *big_buf = NULL;
    assert(enif_get_resource(env, elems[1], DFM_GPU_BUF_TYPE, (void **)&big_buf) && big_buf != NULL);
    assert(big_buf->backing != NULL && big_buf->backing->host_mem == NULL);
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before);
    uint64_t ul_after = atomic_load_explicit(&g_mock_buf_upload_calls, memory_order_acquire);
    uint64_t ulo_after = atomic_load_explicit(&g_mock_buf_upload_offset_calls, memory_order_acquire);
    uint64_t ulb_after = atomic_load_explicit(&g_mock_buf_upload_bytes, memory_order_acquire);
    uint64_t ulob_after = atomic_load_explicit(&g_mock_buf_upload_offset_bytes, memory_order_acquire);
    assert((ul_after + ulo_after) > (ul_before + ulo_before));
    assert((ulb_after - ulb_before) + (ulob_after - ulob_before) == (uint64_t)big_sz);

    /* 4a. Non-empty DLPack export produces kDLCUDA (2) */
    ERL_NIF_TERM shape1_dim = enif_make_int64(env, (int64_t)(big_sz / 4));
    ERL_NIF_TERM shape1 = enif_make_tuple_from_array(env, &shape1_dim, 1);
    ERL_NIF_TERM dl_argv[7] = {
        elems[1], enif_make_uint(env, 2), enif_make_uint(env, 32), shape1,
        g_atoms.true_atom, g_atoms.false_atom, mock_term(&g_mock_ref_node)
    };
    ERL_NIF_TERM dl_rep = nif_dlpack_from_gpu_async(env, 7, dl_argv);
    assert(enif_get_tuple(env, dl_rep, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    DfmDlpackCapsule *cap = NULL;
    assert(enif_get_resource(env, elems[1], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL);
    DLManagedTensor *exp_dlm = (DLManagedTensor *)cap->ptr;
    assert(exp_dlm != NULL);
    assert(exp_dlm->dl_tensor.device.device_type == kDLCUDA);
    assert(exp_dlm->dl_tensor.device.device_id == 0);
    /* Drop capsule so deleter runs cleanly before teardown */
    if (exp_dlm->deleter) exp_dlm->deleter(exp_dlm);
    cap->ptr = NULL;
    atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);

    /* 4b. 0-byte DLPack export also produces kDLCUDA (2) */
    ERL_NIF_TERM empty_bin = make_bin_len(env, "", 0);
    ERL_NIF_TERM fb0_argv[3] = { dev_term, empty_bin, mock_term(&g_mock_ref_node) };
    ERL_NIF_TERM fb0_rep = nif_gpu_from_binary_async(env, 3, fb0_argv);
    assert(enif_get_tuple(env, fb0_rep, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    ERL_NIF_TERM shape0_dim = enif_make_int64(env, 0);
    ERL_NIF_TERM shape0 = enif_make_tuple_from_array(env, &shape0_dim, 1);
    ERL_NIF_TERM dl0_argv[7] = {
        elems[1], enif_make_uint(env, 2), enif_make_uint(env, 32), shape0,
        g_atoms.true_atom, g_atoms.false_atom, mock_term(&g_mock_ref_node)
    };
    ERL_NIF_TERM dl0_rep = nif_dlpack_from_gpu_async(env, 7, dl0_argv);
    assert(enif_get_tuple(env, dl0_rep, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    DfmDlpackCapsule *cap0 = NULL;
    assert(enif_get_resource(env, elems[1], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap0) && cap0 != NULL);
    DLManagedTensor *exp0_dlm = (DLManagedTensor *)cap0->ptr;
    assert(exp0_dlm != NULL && exp0_dlm->dl_tensor.device.device_type == kDLCUDA);
    if (exp0_dlm->deleter) exp0_dlm->deleter(exp0_dlm);
    cap0->ptr = NULL;
    atomic_store_explicit(&cap0->state, DFM_CAP_CONSUMED, memory_order_release);

    /* 5. kDLCPU import requires copy_if_host: true (never tries host-wrap) */
    DLManagedTensor *cpu_dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
    cpu_dlm->dl_tensor.data = calloc(4, sizeof(float));
    cpu_dlm->dl_tensor.device.device_type = kDLCPU;
    cpu_dlm->dl_tensor.device.device_id = 0;
    cpu_dlm->dl_tensor.ndim = 1;
    cpu_dlm->dl_tensor.dtype.code = 2;
    cpu_dlm->dl_tensor.dtype.bits = 32;
    cpu_dlm->dl_tensor.dtype.lanes = 1;
    cpu_dlm->dl_tensor.shape = (int64_t *)calloc(1, sizeof(int64_t));
    cpu_dlm->dl_tensor.shape[0] = 4;
    cpu_dlm->dl_tensor.strides = (int64_t *)calloc(1, sizeof(int64_t));
    cpu_dlm->dl_tensor.strides[0] = 1;
    cpu_dlm->deleter = noop_dlpack_deleter;

    ERL_NIF_TERM imp_no_copy_argv[6] = {
        dev_term, enif_make_uint64(env, (uint64_t)(uintptr_t)cpu_dlm),
        g_atoms.false_atom, g_atoms.false_atom, g_atoms.false_atom, mock_term(&g_mock_ref_node)
    };
    ERL_NIF_TERM imp_no_copy_rep = nif_dlpack_import_gpu_async(env, 6, imp_no_copy_argv);
    assert(enif_get_tuple(env, imp_no_copy_rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error) &&
           enif_is_identical(elems[1], g_atoms.host_to_discrete_copy_required));

    ERL_NIF_TERM imp_copy_argv[6] = {
        dev_term, enif_make_uint64(env, (uint64_t)(uintptr_t)cpu_dlm),
        g_atoms.false_atom, g_atoms.false_atom, g_atoms.true_atom, mock_term(&g_mock_ref_node)
    };
    ERL_NIF_TERM imp_copy_rep = nif_dlpack_import_gpu_async(env, 6, imp_copy_argv);
    assert(enif_get_tuple(env, imp_copy_rep, &arity, &elems) && arity == 5 &&
           enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before);

    /* 6. Unaligned CUDA device pointer uses buf_wrap_device (no Metal page alignment error) */
    uint64_t wd_before = atomic_load_explicit(&g_mock_buf_wrap_device_calls, memory_order_acquire);
    ERL_NIF_TERM fp_argv[6] = {
        dev_term, enif_make_uint64(env, 0x1000010ULL), enif_make_int64(env, 256),
        g_atoms.false_atom, g_atoms.false_atom, mock_term(&g_mock_ref_node)
    };
    ERL_NIF_TERM fp_rep = nif_gpu_from_pointer_async(env, 6, fp_argv);
    assert(enif_get_tuple(env, fp_rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&g_mock_buf_wrap_device_calls, memory_order_acquire) == wd_before + 1);
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before);

    /* Release resources created in env before teardown */
    enif_free_env(env);
    destroy_mock_device(d);

    /* 7. nif_gpu_init_runtime on CUDA: :unified fails closed, :auto_unified sets unified_mem=1, host_wrap=0 */
    DfmRuntime *rt = (DfmRuntime *)enif_alloc_resource(DFM_RUNTIME_TYPE, sizeof(DfmRuntime));
    assert(rt != NULL);
    memset(rt, 0, sizeof(*rt));
    rt->gpu_ctx_create = mock_ctx_create;
    rt->gpu_ctx_destroy = mock_ctx_destroy;
    rt->gpu_ctx_sync = mock_ctx_sync;
    rt->gpu_ctx_info = mock_cuda_ctx_info;
    rt->gpu_mem_info = mock_mem_info;
    rt->gpu_buf_alloc = mock_buf_alloc;
    rt->gpu_buf_wrap_host = mock_buf_wrap_host;
    rt->gpu_buf_wrap_device = mock_buf_wrap_device;
    rt->gpu_buf_device_ptr = mock_buf_device_ptr;
    rt->gpu_buf_upload = mock_buf_upload;
    rt->gpu_buf_to_host = mock_buf_to_host;
    rt->gpu_buf_destroy = mock_buf_destroy;
    rt->gpu_host_buf_alloc = mock_host_buf_alloc;
    rt->gpu_host_buf_destroy = mock_host_buf_destroy;
    rt->gpu_buf_upload_offset = mock_buf_upload_offset;
    rt->gpu_buf_to_host_offset = mock_buf_to_host_offset;

    ErlNifEnv *renv = enif_alloc_env();
    ERL_NIF_TERM rt_term = enif_make_resource(renv, rt);
    uint64_t wh_init0 = atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire);

    /* Explicit :unified on CUDA must fail closed without probing gpu_buf_wrap_host */
    ERL_NIF_TERM init_unif_argv[3] = { rt_term, enif_make_int(renv, 77), g_atoms.unified };
    ERL_NIF_TERM init_unif_rep = nif_gpu_init_runtime(renv, 3, init_unif_argv);
    assert(enif_get_tuple(renv, init_unif_rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error));
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_init0);

    /* :auto_unified on CUDA succeeds with unified_mem=1 and supports_host_wrap=0 (no wrap_host probe) */
    g_dfm_priv.pinned = 0;
    ERL_NIF_TERM init_au_argv[3] = { rt_term, enif_make_int(renv, 77), g_atoms.auto_unified };
    ERL_NIF_TERM init_au_rep = nif_gpu_init_runtime(renv, 3, init_au_argv);
    assert(enif_get_tuple(renv, init_au_rep, &arity, &elems) && arity == 3 &&
           enif_is_identical(elems[0], g_atoms.ok));
    DfmGpuDevice *cuda_uma_dev = NULL;
    assert(enif_get_resource(renv, elems[1], DFM_GPU_CTX_TYPE, (void **)&cuda_uma_dev) && cuda_uma_dev != NULL);
    assert(cuda_uma_dev->unified_mem == 1);
    assert(cuda_uma_dev->supports_host_wrap == 0);
    assert(cuda_uma_dev->use_metal_slabs == 0);
    assert(cuda_uma_dev->m4_ctx == NULL);
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_init0);

    /* Remove pinned entry for device_id=77 and tear down cleanly */
    DfmRtState *rts = get_rt();
    pthread_mutex_lock(&rts->lock);
    for (size_t i = 0; i < rts->gpu_ctx_count; i++) {
        if (rts->gpu_ctxs[i].dev == cuda_uma_dev) {
            rts->gpu_ctxs[i] = rts->gpu_ctxs[rts->gpu_ctx_count - 1];
            rts->gpu_ctx_count--;
            break;
        }
    }
    pthread_mutex_unlock(&rts->lock);
    enif_free_env(renv);
    enif_release_resource(rt);
    destroy_mock_device(cuda_uma_dev);

    printf("PASS: test_cuda_uma_without_host_wrap\n");
}

static int32_t mock_metal_ctx_info(
    uint64_t ctx, char *name_buf, int64_t name_cap, char *api_buf, int64_t api_cap, int32_t *out_dev_id
) {
    (void)ctx;
    snprintf(name_buf, (size_t)name_cap, "Mock Metal Unified GPU");
    snprintf(api_buf, (size_t)api_cap, "metal");
    *out_dev_id = 0;
    return 0;
}

static void test_metal_host_wrap_probe(void) {
    DfmRuntime *rt = (DfmRuntime *)enif_alloc_resource(DFM_RUNTIME_TYPE, sizeof(DfmRuntime));
    assert(rt != NULL);
    memset(rt, 0, sizeof(*rt));
    rt->gpu_ctx_create = mock_ctx_create;
    rt->gpu_ctx_destroy = mock_ctx_destroy;
    rt->gpu_ctx_sync = mock_ctx_sync;
    rt->gpu_ctx_info = mock_metal_ctx_info;
    rt->gpu_mem_info = mock_mem_info;
    rt->gpu_buf_alloc = mock_buf_alloc;
    rt->gpu_buf_wrap_host = mock_buf_wrap_host;
    rt->gpu_buf_subview = mock_buf_subview;
    rt->gpu_buf_wrap_device = mock_buf_wrap_device;
    rt->gpu_buf_device_ptr = mock_buf_device_ptr;
    rt->gpu_buf_upload = mock_buf_upload;
    rt->gpu_buf_to_host = mock_buf_to_host;
    rt->gpu_buf_destroy = mock_buf_destroy;
    rt->gpu_host_buf_alloc = mock_host_buf_alloc;
    rt->gpu_host_buf_destroy = mock_host_buf_destroy;
    rt->gpu_buf_upload_offset = mock_buf_upload_offset;
    rt->gpu_buf_to_host_offset = mock_buf_to_host_offset;

    ErlNifEnv *renv = enif_alloc_env();
    ERL_NIF_TERM rt_term = enif_make_resource(renv, rt);
    uint64_t wh_before = atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire);

    /* Cold Metal device_info must report host_wrap from symbol presence without creating a temp wrapped buffer */
    ERL_NIF_TERM info_ref = enif_make_ref(renv);
    ERL_NIF_TERM info_argv[3] = { rt_term, enif_make_int(renv, 78), info_ref };
    ERL_NIF_TERM cold_rep = nif_gpu_device_info_async(renv, 3, info_argv);
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    assert(enif_get_tuple(renv, cold_rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.ok));
    ERL_NIF_TERM hw_val = 0, um_val = 0;
    assert(enif_get_map_value(renv, elems[1], g_atoms.k_host_wrap, &hw_val) &&
           enif_is_identical(hw_val, g_atoms.true_atom));
    assert(enif_get_map_value(renv, elems[1], g_atoms.k_unified_memory, &um_val) &&
           enif_is_identical(um_val, g_atoms.true_atom));
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before);

    /* Without gpu_buf_wrap_host symbol, cold Metal device_info reports host_wrap=false */
    rt->gpu_buf_wrap_host = NULL;
    ERL_NIF_TERM cold_nowrap = nif_gpu_device_info_async(renv, 3, info_argv);
    assert(enif_get_tuple(renv, cold_nowrap, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.ok));
    assert(enif_get_map_value(renv, elems[1], g_atoms.k_host_wrap, &hw_val) &&
           enif_is_identical(hw_val, g_atoms.false_atom));
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before);
    rt->gpu_buf_wrap_host = mock_buf_wrap_host;

    g_dfm_priv.pinned = 0;
    ERL_NIF_TERM init_argv[3] = { rt_term, enif_make_int(renv, 78), g_atoms.auto_atom };
    ERL_NIF_TERM init_rep = nif_gpu_init_runtime(renv, 3, init_argv);
    assert(enif_get_tuple(renv, init_rep, &arity, &elems) && arity == 3 &&
           enif_is_identical(elems[0], g_atoms.ok));
    DfmGpuDevice *metal_dev = NULL;
    assert(enif_get_resource(renv, elems[1], DFM_GPU_CTX_TYPE, (void **)&metal_dev) && metal_dev != NULL);
    assert(metal_dev->supports_host_wrap == 1);
    assert(metal_dev->unified_mem == 1);
    assert(metal_dev->use_metal_slabs == 1);
    assert(atomic_load_explicit(&g_mock_buf_wrap_host_calls, memory_order_acquire) == wh_before + 1);

    ERL_NIF_TERM q_argv[1] = { elems[1] };
    assert(enif_is_identical(nif_gpu_is_unified(renv, 1, q_argv), g_atoms.true_atom));
    assert(enif_is_identical(nif_gpu_supports_host_wrap(renv, 1, q_argv), g_atoms.true_atom));

    /* Remove pinned entry for device_id=78 and tear down cleanly */
    DfmRtState *rts = get_rt();
    pthread_mutex_lock(&rts->lock);
    for (size_t i = 0; i < rts->gpu_ctx_count; i++) {
        if (rts->gpu_ctxs[i].dev == metal_dev) {
            rts->gpu_ctxs[i] = rts->gpu_ctxs[rts->gpu_ctx_count - 1];
            rts->gpu_ctx_count--;
            break;
        }
    }
    pthread_mutex_unlock(&rts->lock);
    enif_free_env(renv);
    enif_release_resource(rt);
    destroy_mock_device(metal_dev);

    printf("PASS: test_metal_host_wrap_probe\n");
}

static _Atomic uint64_t g_mock_jit_compiles = 0;
static _Atomic uint64_t g_mock_jit_releases = 0;
static _Atomic int32_t g_mock_jit_force_rc = DFM_M4_OK;
static _Atomic uint32_t g_mock_jit_force_archive = 0u;
static _Atomic int g_mock_jit_ok = 1;
static _Atomic int g_mock_shader_validation = 0;
static _Atomic uint64_t g_mock_kdestroy_calls = 0;
static _Atomic uint64_t g_mock_flush_adv_seq = 0;
static _Atomic int g_mock_last_arch_read_null = 0;

static int mock_m4_ctx_jit_ok(const DfmM4Ctx *ctx) {
    return (ctx != NULL && atomic_load_explicit(&g_mock_jit_ok, memory_order_acquire) != 0) ? 1 : 0;
}

static uint32_t mock_m4_ctx_jit_lang(const DfmM4Ctx *ctx) {
    return (ctx != NULL) ? 410u : 0u;
}

static int mock_m4_ctx_shader_validation(const DfmM4Ctx *ctx) {
    return (ctx != NULL && atomic_load_explicit(&g_mock_shader_validation, memory_order_acquire) != 0) ? 1 : 0;
}

static void mock_m4_ctx_identity(
    const DfmM4Ctx *ctx,
    uint64_t *out_registry_id,
    char *out_device_name, size_t device_name_cap,
    char *out_gpu_arch, size_t gpu_arch_cap,
    char *out_os_build, size_t os_build_cap
) {
    if (!ctx) return;
    if (out_registry_id) *out_registry_id = 0x10004242ULL;
    if (out_device_name && device_name_cap > 0) snprintf(out_device_name, device_name_cap, "Mock Metal GPU");
    if (out_gpu_arch && gpu_arch_cap > 0) snprintf(out_gpu_arch, gpu_arch_cap, "applegpu_test");
    if (out_os_build && os_build_cap > 0) snprintf(out_os_build, os_build_cap, "26A000");
}

static const void *mock_m4_ctx_device_ptr(const DfmM4Ctx *ctx) {
    return (const void *)ctx;
}

static int32_t mock_m4_jit_compile(
    DfmM4Ctx *ctx,
    const char *src, size_t src_len,
    const char *entry, const char *entry_inplace,
    const DfmM4JitKernelDesc *desc,
    const char *archive_read_path, const char *archive_write_path,
    const char *archive_tmp_path,
    void **out_pso, void **out_pso_inplace,
    DfmM4JitCompileInfo *out_info,
    char *err, size_t err_cap
) {
    (void)ctx; (void)src; (void)src_len; (void)entry; (void)desc;
    (void)archive_write_path; (void)archive_tmp_path;
    atomic_store_explicit(&g_mock_last_arch_read_null, archive_read_path == NULL ? 1 : 0, memory_order_release);
    int32_t frc = atomic_load_explicit(&g_mock_jit_force_rc, memory_order_acquire);
    if (frc != DFM_M4_OK) {
        if (err && err_cap > 0) snprintf(err, err_cap, "mock jit compile error");
        return frc;
    }
    void *pso = calloc(1, 32);
    void *pso_ip = (entry_inplace != NULL) ? calloc(1, 32) : NULL;
    assert(pso != NULL);
    if (entry_inplace != NULL) assert(pso_ip != NULL);
    atomic_fetch_add_explicit(&g_mock_jit_compiles, entry_inplace ? 2u : 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&get_rt()->m4_counters.jit_live_kernels, 1u, memory_order_relaxed);
    if (out_pso) *out_pso = pso;
    if (out_pso_inplace) *out_pso_inplace = pso_ip;
    if (out_info) {
        out_info->archive = atomic_load_explicit(&g_mock_jit_force_archive, memory_order_acquire);
        out_info->lang_version = 410u;
        out_info->lib_ns = 1234u;
        out_info->pso_ns = 5678u;
        out_info->max_tg = 256u;
        out_info->max_tg_inplace = entry_inplace ? 256u : 0u;
    }
    return DFM_M4_OK;
}

static void mock_m4_jit_release(void *pso) {
    if (pso != NULL) {
        atomic_fetch_add_explicit(&g_mock_jit_releases, 1u, memory_order_relaxed);
        free(pso);
    }
}

static int32_t mock_m4_stream_flush_advancing(DfmM4Stream *st, uint64_t *out_comp) {
    (void)st;
    uint64_t adv = atomic_load_explicit(&g_mock_flush_adv_seq, memory_order_acquire);
    if (adv > atomic_load_explicit(&g_m4_mock_retired_seq, memory_order_relaxed)) {
        atomic_store_explicit(&g_m4_mock_retired_seq, adv, memory_order_release);
    }
    if (out_comp) *out_comp = adv;
    atomic_fetch_add_explicit(&g_m4_flushes, 1u, memory_order_release);
    return DFM_M4_OK;
}

static int32_t mock_kdestroy_fn(uint64_t state_addr) {
    (void)state_addr;
    atomic_fetch_add_explicit(&g_mock_kdestroy_calls, 1u, memory_order_release);
    return 0;
}

static DfmM4JitKernelDesc make_valid_test_jit_desc(uint32_t key_tag, int with_inplace) {
    DfmM4JitKernelDesc d;
    memset(&d, 0, sizeof(d));
    d.desc_abi = DFM_M4_JIT_DESC_ABI;
    d.nargs = 2u;
    d.params_len = 4u;
    d.alias_a = with_inplace ? 0u : 0xFFu;
    d.alias_b = with_inplace ? 1u : 0xFFu;
    d.read_mask = 1u;
    d.write_mask = 2u;
    d.full_write_mask = 2u;
    d.tg_multiple = 32u;
    d.tg_max = 256u;
    d.flags = DFM_M4_JIT_F_GRID_STRIDE | DFM_M4_JIT_F_IDX32;
    d.key_tag = key_tag;
    for (uint32_t i = 0; i < 2u; i++) {
        d.args[i].const_elems = 1u;
        d.args[i].access = (i == 0u) ? DFM_M4_ARG_READ : DFM_M4_ARG_WRITE;
        d.args[i].full_write = (i == 1u) ? 1u : 0u;
        d.args[i].elem_bytes = 4u;
        d.args[i].align = 4u;
        d.args[i].ndyn = 1u;
        d.args[i].dyn_word[0] = 0u;
        d.args[i].dyn_word[1] = 0xFFu;
        d.args[i].dyn_word[2] = 0xFFu;
        d.args[i].dyn_word[3] = 0xFFu;
    }
    return d;
}

static void test_metal4_jit_compile_and_lifecycle_safety(void) {
    atomic_store_explicit(&g_mock_jit_compiles, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mock_jit_releases, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mock_jit_force_rc, DFM_M4_OK, memory_order_relaxed);
    atomic_store_explicit(&g_mock_jit_force_archive, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mock_jit_ok, 1, memory_order_relaxed);
    atomic_store_explicit(&g_mock_kdestroy_calls, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_mock_flush_adv_seq, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_m4_mock_retired_seq, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_retired_seq, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_rc, DFM_M4_OK, memory_order_relaxed);
    atomic_store_explicit(&g_m4_force_did_encode, 1, memory_order_relaxed);
    atomic_store_explicit(&g_m4_flushes, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_m4_fallbacks, 0u, memory_order_relaxed);

    memset(&g_dfm_m4_test_ops, 0, sizeof(g_dfm_m4_test_ops));
    g_dfm_m4_test_ops.global_info = mock_m4_global_info;
    g_dfm_m4_test_ops.ctx_create = mock_m4_ctx_create;
    g_dfm_m4_test_ops.ctx_destroy = mock_m4_ctx_destroy;
    g_dfm_m4_test_ops.ctx_fast_nax_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.ctx_staged_w4_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.ctx_prefill_nax_ok = mock_m4_ctx_fast_nax_ok;
    g_dfm_m4_test_ops.ctx_jit_ok = mock_m4_ctx_jit_ok;
    g_dfm_m4_test_ops.ctx_jit_lang = mock_m4_ctx_jit_lang;
    g_dfm_m4_test_ops.ctx_shader_validation = mock_m4_ctx_shader_validation;
    g_dfm_m4_test_ops.ctx_identity = mock_m4_ctx_identity;
    g_dfm_m4_test_ops.ctx_device_ptr = mock_m4_ctx_device_ptr;
    g_dfm_m4_test_ops.jit_compile = mock_m4_jit_compile;
    g_dfm_m4_test_ops.jit_release = mock_m4_jit_release;
    g_dfm_m4_test_ops.wrap_host = mock_m4_wrap_host;
    g_dfm_m4_test_ops.unwrap_buf = mock_m4_unwrap_buf;
    g_dfm_m4_test_ops.residency_add = mock_m4_residency_add;
    g_dfm_m4_test_ops.residency_remove = mock_m4_residency_remove;
    g_dfm_m4_test_ops.residency_set_cap = mock_m4_residency_set_cap;
    g_dfm_m4_test_ops.residency_stats = mock_m4_residency_stats;
    g_dfm_m4_test_ops.alloc_buf = mock_m4_alloc_buf;
    g_dfm_m4_test_ops.stream_create = mock_m4_stream_create;
    g_dfm_m4_test_ops.stream_destroy = mock_m4_stream_destroy;
    g_dfm_m4_test_ops.validate_plan = mock_m4_validate_plan;
    g_dfm_m4_test_ops.stream_exec = mock_m4_stream_exec;
    g_dfm_m4_test_ops.stream_flush = mock_m4_stream_flush_advancing;
    g_dfm_m4_test_ops.stream_wait_seq = mock_m4_stream_wait_seq;
    g_dfm_m4_test_ops.stream_sync = mock_m4_stream_sync;
    g_dfm_m4_test_ops.stream_retired_seq = mock_m4_stream_retired_seq;
    g_dfm_m4_test_ops.stream_reset = mock_m4_stream_reset;
    g_dfm_m4_test_ops.record_fallback = mock_m4_record_fallback;
    g_dfm_m4_test_ops.record_queue_switch = mock_m4_record_queue_switch;
    g_mock_send_hook = mock_m4_send_hook;

    uint64_t live_base = atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_relaxed);
    DfmGpuDevice *d1 = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    DfmGpuDevice *d2 = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    char reason[128] = {0};
    d1->m4_ctx = dfm_m4_call_ctx_create(d1->device_name, &get_rt()->m4_counters, reason, sizeof(reason));
    d2->m4_ctx = dfm_m4_call_ctx_create(d2->device_name, &get_rt()->m4_counters, reason, sizeof(reason));
    assert(d1->m4_ctx != NULL && d2->m4_ctx != NULL && d1->m4_ctx != d2->m4_ctx);

    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM d1_t = enif_make_resource(env, d1);
    ERL_NIF_TERM d2_t = enif_make_resource(env, d2);
    ERL_NIF_TERM src_t = make_cstr_binary(env, "kernel void k() {}");
    ERL_NIF_TERM entry_t = make_cstr_binary(env, "k");
    ERL_NIF_TERM entry_ip_t = make_cstr_binary(env, "k_ip");
    ERL_NIF_TERM entries_only = enif_make_tuple2(env, entry_t, g_atoms.nil);
    ERL_NIF_TERM entries_both = enif_make_tuple2(env, entry_t, entry_ip_t);
    DfmM4JitKernelDesc desc = make_valid_test_jit_desc(0xCAFEBABEu, 1);
    ERL_NIF_TERM desc_t = make_test_bin_bytes(env, (const unsigned char *)&desc, sizeof(desc));

    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;

    /* 1. Wrong desc size -> {:error, :desc_invalid}; embedded NUL -> badarg. */
    ERL_NIF_TERM bad_desc_t = make_cstr_binary(env, "short");
    ERL_NIF_TERM c_bad_desc[5] = { d1_t, src_t, entries_only, bad_desc_t, g_atoms.nil };
    ERL_NIF_TERM rep = nif_gpu_jit_compile(env, 5, c_bad_desc);
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error) &&
           enif_is_identical(elems[1], g_atoms.desc_invalid));

    unsigned char nul_src[4] = { 'a', '\0', 'b', 'c' };
    ERL_NIF_TERM nul_src_t = make_test_bin_bytes(env, nul_src, sizeof(nul_src));
    ERL_NIF_TERM c_nul[5] = { d1_t, nul_src_t, entries_only, desc_t, g_atoms.nil };
    assert(mock_node(nif_gpu_jit_compile(env, 5, c_nul))->kind == MOCK_TERM_BADARG);

    /* 2. Bridge DFM_M4_E_ENCODE -> {:error, {:compile, msg}}; ctx_jit_ok=0 -> :metal4_unavailable. */
    atomic_store_explicit(&g_mock_jit_force_rc, DFM_M4_E_ENCODE, memory_order_release);
    ERL_NIF_TERM c_ok_args[5] = { d1_t, src_t, entries_both, desc_t, g_atoms.nil };
    rep = nif_gpu_jit_compile(env, 5, c_ok_args);
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error));
    int ea = 0;
    const ERL_NIF_TERM *ee = NULL;
    assert(enif_get_tuple(env, elems[1], &ea, &ee) && ea == 2 &&
           enif_is_identical(ee[0], g_atoms.compile));
    atomic_store_explicit(&g_mock_jit_force_rc, DFM_M4_OK, memory_order_release);

    atomic_store_explicit(&g_mock_jit_ok, 0, memory_order_release);
    rep = nif_gpu_jit_compile(env, 5, c_ok_args);
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error) &&
           enif_is_identical(elems[1], g_atoms.metal4_unavailable));
    atomic_store_explicit(&g_mock_jit_ok, 1, memory_order_release);

    /* 2b. Bridge DFM_M4_E_GPU -> {:error, binary} (transient, not {:compile, _});
     * 3-tuple archive {nil, final, tmp} passes NULL archive_read_path. */
    atomic_store_explicit(&g_mock_jit_force_rc, DFM_M4_E_GPU, memory_order_release);
    rep = nif_gpu_jit_compile(env, 5, c_ok_args);
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error));
    ErlNifBinary trans_msg = {0};
    assert(enif_inspect_binary(env, elems[1], &trans_msg) && trans_msg.size > 0);
    atomic_store_explicit(&g_mock_jit_force_rc, DFM_M4_OK, memory_order_release);

    {
        ErlNifEnv *ov_env = enif_alloc_env();
        ERL_NIF_TERM ov_arch = enif_make_tuple3(
            ov_env, g_atoms.nil, make_cstr_binary(ov_env, "/tmp/b.bin"), make_cstr_binary(ov_env, "/tmp/b.tmp")
        );
        ERL_NIF_TERM ov_args[5] = {
            enif_make_resource(ov_env, d1),
            make_cstr_binary(ov_env, "kernel void k() {}"),
            enif_make_tuple2(ov_env, make_cstr_binary(ov_env, "k"), g_atoms.nil),
            make_test_bin_bytes(ov_env, (const unsigned char *)&desc, sizeof(desc)),
            ov_arch
        };
        atomic_store_explicit(&g_mock_last_arch_read_null, 0, memory_order_release);
        ERL_NIF_TERM ov_rep = nif_gpu_jit_compile(ov_env, 5, ov_args);
        assert(enif_get_tuple(ov_env, ov_rep, &arity, &elems) && arity == 3 &&
               enif_is_identical(elems[0], g_atoms.ok));
        assert(atomic_load_explicit(&g_mock_last_arch_read_null, memory_order_acquire) == 1);
        enif_free_env(ov_env);
    }

    /* 2c. Bounded jit_refs cap rejects > DFM_M4_MAX_JIT_KERNELS with :metal4_bounds_error. */
    {
        ErlNifEnv *cap_env = enif_alloc_env();
        ERL_NIF_TERM big_list = enif_make_list(cap_env, 0);
        for (unsigned int i = 0; i < DFM_M4_MAX_JIT_KERNELS + 1u; i++) {
            big_list = enif_make_list_cell(cap_env, g_atoms.nil, big_list);
        }
        DfmM4PlanHdr chdr;
        memset(&chdr, 0, sizeof(chdr));
        chdr.magic = DFM_M4_PLAN_MAGIC;
        chdr.plan_abi = DFM_M4_PLAN_ABI;
        ERL_NIF_TERM c_empty = enif_make_list(cap_env, 0);
        ERL_NIF_TERM cap_argv[10] = {
            enif_make_resource(cap_env, d1),
            make_test_bin_bytes(cap_env, (const unsigned char *)&chdr, sizeof(chdr)),
            big_list, c_empty, c_empty, enif_make_int64(cap_env, 0),
            g_atoms.device, c_empty, enif_make_int(cap_env, 0), mock_term(&g_mock_ref_node)
        };
        ERL_NIF_TERM cap_rep = nif_gpu_exec_metal4_async(cap_env, 10, cap_argv);
        assert(enif_get_tuple(cap_env, cap_rep, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) &&
               enif_is_identical(elems[1], g_atoms.metal4_bounds_error));
        enif_free_env(cap_env);
    }

    /* 2d. Bridge info propagates bound context shader_validation and device identity. */
    {
        DfmRtState *rt = get_rt();
        pthread_mutex_lock(&rt->lock);
        int saved_state = rt->m4_ctx_state;
        int saved_sv = rt->m4_shader_validation;
        uint64_t saved_reg = rt->m4_registry_id;
        char saved_dn[128], saved_ga[64], saved_ob[32];
        snprintf(saved_dn, sizeof(saved_dn), "%s", rt->m4_device_name);
        snprintf(saved_ga, sizeof(saved_ga), "%s", rt->m4_gpu_arch);
        snprintf(saved_ob, sizeof(saved_ob), "%s", rt->m4_os_build);
        rt->m4_ctx_state = 1;
        rt->m4_shader_validation = 1;
        rt->m4_registry_id = 0x10004242ULL;
        snprintf(rt->m4_device_name, sizeof(rt->m4_device_name), "Mock Metal GPU");
        snprintf(rt->m4_gpu_arch, sizeof(rt->m4_gpu_arch), "applegpu_test");
        snprintf(rt->m4_os_build, sizeof(rt->m4_os_build), "26A000");
        pthread_mutex_unlock(&rt->lock);

        ErlNifEnv *ienv = enif_alloc_env();
        ERL_NIF_TERM info_map = nif_gpu_metal4_bridge_info(ienv, 0, NULL);
        ERL_NIF_TERM sv_val = 0, reg_val = 0;
        assert(enif_get_map_value(ienv, info_map, g_atoms.k_shader_validation, &sv_val) &&
               enif_is_identical(sv_val, g_atoms.true_atom));
        ErlNifUInt64 reg_u64 = 0;
        assert(enif_get_map_value(ienv, info_map, g_atoms.k_registry_id, &reg_val) &&
               enif_get_uint64(ienv, reg_val, &reg_u64) && reg_u64 == 0x10004242ULL);
        enif_free_env(ienv);

        pthread_mutex_lock(&rt->lock);
        rt->m4_ctx_state = saved_state;
        rt->m4_shader_validation = saved_sv;
        rt->m4_registry_id = saved_reg;
        snprintf(rt->m4_device_name, sizeof(rt->m4_device_name), "%s", saved_dn);
        snprintf(rt->m4_gpu_arch, sizeof(rt->m4_gpu_arch), "%s", saved_ga);
        snprintf(rt->m4_os_build, sizeof(rt->m4_os_build), "%s", saved_ob);
        pthread_mutex_unlock(&rt->lock);
    }

    /* 3. enif_alloc_resource OOM releases compiled PSO(s) and restores jit_live_kernels. */
    g_mock_fail_res_type = DFM_GPU_JIT_KERNEL_TYPE;
    g_mock_fail_res_next = 1;
    rep = nif_gpu_jit_compile(env, 5, c_ok_args);
    g_mock_fail_res_type = NULL;
    g_mock_fail_res_next = 0;
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error));
    assert(atomic_load_explicit(&g_mock_jit_compiles, memory_order_acquire) ==
           atomic_load_explicit(&g_mock_jit_releases, memory_order_acquire));
    assert(atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_relaxed) == live_base);

    /* 4. Successful compile with in-place + archive hit status + metadata map verification. */
    atomic_store_explicit(&g_mock_jit_force_archive, 1u, memory_order_release);
    ERL_NIF_TERM arch_tup = enif_make_tuple2(env, make_cstr_binary(env, "/tmp/a.bin"), make_cstr_binary(env, "/tmp/a.tmp"));
    ERL_NIF_TERM c_arch_args[5] = { d1_t, src_t, entries_both, desc_t, arch_tup };
    ErlNifEnv *k_env = enif_alloc_env();
    ERL_NIF_TERM k_d1_t = enif_make_resource(k_env, d1);
    ERL_NIF_TERM k_src_t = make_cstr_binary(k_env, "kernel void k() {}");
    ERL_NIF_TERM k_entries_both = enif_make_tuple2(k_env, make_cstr_binary(k_env, "k"), make_cstr_binary(k_env, "k_ip"));
    ERL_NIF_TERM k_desc_t = make_test_bin_bytes(k_env, (const unsigned char *)&desc, sizeof(desc));
    ERL_NIF_TERM k_arch_tup = enif_make_tuple2(k_env, make_cstr_binary(k_env, "/tmp/a.bin"), make_cstr_binary(k_env, "/tmp/a.tmp"));
    (void)c_arch_args; (void)arch_tup;
    ERL_NIF_TERM k_args[5] = { k_d1_t, k_src_t, k_entries_both, k_desc_t, k_arch_tup };
    rep = nif_gpu_jit_compile(k_env, 5, k_args);
    assert(enif_get_tuple(k_env, rep, &arity, &elems) && arity == 3 &&
           enif_is_identical(elems[0], g_atoms.ok));
    DfmGpuJitKernel *jk = NULL;
    assert(enif_get_resource(k_env, elems[1], DFM_GPU_JIT_KERNEL_TYPE, (void **)&jk) && jk != NULL);
    assert(jk->magic == DFM_GPU_JIT_MAGIC && jk->backend == 1u);
    assert(jk->handle != NULL && jk->handle_inplace != NULL);
    assert(atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_relaxed) == live_base + 1u);
    ERL_NIF_TERM mval = 0;
    assert(enif_get_map_value(k_env, elems[2], g_atoms.k_archive, &mval) && enif_is_identical(mval, g_atoms.hit));

    /* 5. Cross-device mismatch on gpu_exec_metal4_async/10 -> {:error, :metal4_unsupported}. */
    DfmM4PlanHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = DFM_M4_PLAN_MAGIC;
    hdr.plan_abi = DFM_M4_PLAN_ABI;
    hdr.ncmd = 0;
    ERL_NIF_TERM plan_t = make_test_bin_bytes(env, (const unsigned char *)&hdr, sizeof(hdr));
    ERL_NIF_TERM empty = enif_make_list(env, 0);
    ERL_NIF_TERM jit_list = enif_make_list_cell(env, enif_make_resource(env, jk), empty);
    uint64_t fb_before = atomic_load_explicit(&g_m4_fallbacks, memory_order_relaxed);
    ERL_NIF_TERM cross_argv[10] = {
        d2_t, plan_t, jit_list, empty, empty, enif_make_int64(env, 0),
        g_atoms.device, empty, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
    };
    rep = nif_gpu_exec_metal4_async(env, 10, cross_argv);
    assert(enif_get_tuple(env, rep, &arity, &elems) && arity == 2 &&
           enif_is_identical(elems[0], g_atoms.error) &&
           enif_is_identical(elems[1], g_atoms.metal4_unsupported));
    assert(atomic_load_explicit(&g_m4_fallbacks, memory_order_relaxed) == fb_before + 1u);

    /* 6. Mid-flight BEAM GC drop: drop caller ref while worker is paused BEFORE JIT job executes! */
    pthread_mutex_lock(&g_m4_pause_lock);
    g_m4_pause_armed = 1;
    g_m4_paused_now = 0;
    g_m4_pause_release = 0;
    pthread_mutex_unlock(&g_m4_pause_lock);

    ERL_NIF_TERM barrier_argv[10] = {
        d1_t, plan_t, empty, empty, empty, enif_make_int64(env, 0),
        g_atoms.device, empty, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
    };
    uint64_t sends_base = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
    assert(enif_is_identical(nif_gpu_exec_metal4_async(env, 10, barrier_argv), g_atoms.pending));

    pthread_mutex_lock(&g_m4_pause_lock);
    while (!g_m4_paused_now) {
        pthread_cond_wait(&g_m4_pause_cv, &g_m4_pause_lock);
    }
    pthread_mutex_unlock(&g_m4_pause_lock);

    /* Enqueue JIT job with [jk] while worker is paused, then free k_env + env (dropping all caller refs!). */
    ERL_NIF_TERM jit_argv[10] = {
        d1_t, plan_t, jit_list, empty, empty, enif_make_int64(env, 0),
        g_atoms.device, empty, enif_make_int(env, 0), mock_term(&g_mock_ref_node)
    };
    assert(enif_is_identical(nif_gpu_exec_metal4_async(env, 10, jit_argv), g_atoms.pending));
    enif_free_env(k_env);
    enif_free_env(env);
    /* Caller refs are now GONE, yet jk MUST remain alive until the queued worker job finishes! */
    assert(atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_relaxed) == live_base + 1u);

    pthread_mutex_lock(&g_m4_pause_lock);
    g_m4_pause_release = 1;
    pthread_cond_broadcast(&g_m4_pause_cv);
    pthread_mutex_unlock(&g_m4_pause_lock);

    assert(wait_for_send_count_gt(sends_base + 1u, 2000));
    /* Wait briefly for worker finish: to release jk after enif_send(). */
    {
        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_acquire) != live_base &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
    }
    assert(atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_acquire) == live_base);
    assert(atomic_load_explicit(&g_mock_jit_compiles, memory_order_acquire) ==
           atomic_load_explicit(&g_mock_jit_releases, memory_order_acquire));

    /* 7. Dead-caller job drop with jit_refs releases jit_res cleanly (zero leaks). */
    ErlNifEnv *denv = enif_alloc_env();
    ERL_NIF_TERM d1_t2 = enif_make_resource(denv, d1);
    ERL_NIF_TERM d_src = make_cstr_binary(denv, "kernel void k2() {}");
    ERL_NIF_TERM d_ent = enif_make_tuple2(denv, make_cstr_binary(denv, "k2"), g_atoms.nil);
    ERL_NIF_TERM d_desc = make_test_bin_bytes(denv, (const unsigned char *)&desc, sizeof(desc));
    ERL_NIF_TERM d_cargs[5] = { d1_t2, d_src, d_ent, d_desc, g_atoms.nil };
    rep = nif_gpu_jit_compile(denv, 5, d_cargs);
    assert(enif_get_tuple(denv, rep, &arity, &elems) && arity == 3 && enif_is_identical(elems[0], g_atoms.ok));
    ERL_NIF_TERM d_plan = make_test_bin_bytes(denv, (const unsigned char *)&hdr, sizeof(hdr));
    ERL_NIF_TERM d_empty = enif_make_list(denv, 0);
    ERL_NIF_TERM d_jits = enif_make_list_cell(denv, elems[1], d_empty);

    pthread_mutex_lock(&g_m4_pause_lock);
    g_m4_pause_armed = 1;
    g_m4_paused_now = 0;
    g_m4_pause_release = 0;
    pthread_mutex_unlock(&g_m4_pause_lock);

    ERL_NIF_TERM b2[10] = {
        d1_t2, d_plan, d_empty, d_empty, d_empty, enif_make_int64(denv, 0),
        g_atoms.device, d_empty, enif_make_int(denv, 0), mock_term(&g_mock_ref_node)
    };
    sends_base = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
    assert(enif_is_identical(nif_gpu_exec_metal4_async(denv, 10, b2), g_atoms.pending));
    pthread_mutex_lock(&g_m4_pause_lock);
    while (!g_m4_paused_now) {
        pthread_cond_wait(&g_m4_pause_cv, &g_m4_pause_lock);
    }
    pthread_mutex_unlock(&g_m4_pause_lock);

    ERL_NIF_TERM dead_argv[10] = {
        d1_t2, d_plan, d_jits, d_empty, d_empty, enif_make_int64(denv, 0),
        g_atoms.device, d_empty, enif_make_int(denv, 0), mock_term(&g_mock_ref_node)
    };
    assert(enif_is_identical(nif_gpu_exec_metal4_async(denv, 10, dead_argv), g_atoms.pending));
    atomic_store_explicit(&g_mock_process_alive, 0, memory_order_release);
    enif_free_env(denv);

    pthread_mutex_lock(&g_m4_pause_lock);
    g_m4_pause_release = 1;
    pthread_cond_broadcast(&g_m4_pause_cv);
    pthread_mutex_unlock(&g_m4_pause_lock);

    {
        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_acquire) != live_base &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
    }
    atomic_store_explicit(&g_mock_process_alive, 1, memory_order_release);
    assert(atomic_load_explicit(&get_rt()->m4_counters.jit_live_kernels, memory_order_acquire) == live_base);
    assert(atomic_load_explicit(&g_mock_jit_compiles, memory_order_acquire) ==
           atomic_load_explicit(&g_mock_jit_releases, memory_order_acquire));

    /* 8. Kernel-only retirement drain on idle Metal 4 flush (no pending_retire buffers). */
    {
        ErlNifEnv *renv = enif_alloc_env();
        ERL_NIF_TERM r_d1 = enif_make_resource(renv, d1);
        ERL_NIF_TERM r_plan = make_test_bin_bytes(renv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM r_empty = enif_make_list(renv, 0);
        ERL_NIF_TERM r_async[10] = {
            r_d1, r_plan, r_empty, r_empty, r_empty, enif_make_int64(renv, 0),
            g_atoms.device_async, r_empty, enif_make_int(renv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t sub_before = atomic_load_explicit(&d1->streams[0]->submitted_seq, memory_order_acquire);
        atomic_store_explicit(&g_mock_flush_adv_seq, sub_before + 1u, memory_order_release);

        /* Retire a DfmGpuKernel BEFORE enqueueing the async M4 job so it enters s->pending_retire_kernels
         * with used_seq[0] == sub_before + 1 and ZERO retired buffers; only the idle flush advances retired_seq! */
        DfmGpuKernel *rk = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
        memset(rk, 0, sizeof(*rk));
        enif_keep_resource(d1);
        rk->dev = d1;
        rk->state_addr = 0x1234u;
        rk->exec_fn = mock_gpu_exec;
        rk->destroy_fn = mock_kdestroy_fn;
        rk->retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));
        atomic_init(&rk->used_seq[0], sub_before + 1u);
        enif_release_resource(rk);

        sends_base = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(renv, 10, r_async), g_atoms.pending));
        assert(wait_for_send_count_gt(sends_base, 2000));

        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&g_mock_kdestroy_calls, memory_order_acquire) == 0u &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(atomic_load_explicit(&g_mock_kdestroy_calls, memory_order_acquire) == 1u);
        enif_free_env(renv);
    }

    /* 9. Atomic d->retired_count drains GC'd DLPack backing (alloc_bytes==0) on idle M4 flush. */
    {
        atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_release);
        ErlNifEnv *benv = enif_alloc_env();
        ERL_NIF_TERM b_d1 = enif_make_resource(benv, d1);
        ERL_NIF_TERM b_plan = make_test_bin_bytes(benv, (const unsigned char *)&hdr, sizeof(hdr));
        ERL_NIF_TERM b_empty = enif_make_list(benv, 0);
        ERL_NIF_TERM b_async[10] = {
            b_d1, b_plan, b_empty, b_empty, b_empty, enif_make_int64(benv, 0),
            g_atoms.device_async, b_empty, enif_make_int(benv, 0), mock_term(&g_mock_ref_node)
        };
        uint64_t sub_before = atomic_load_explicit(&d1->streams[0]->submitted_seq, memory_order_acquire);
        atomic_store_explicit(&g_mock_flush_adv_seq, sub_before + 1u, memory_order_release);

        DLManagedTensor *dlm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm->deleter = counting_dlpack_deleter;
        DfmGpuBacking *dbk = (DfmGpuBacking *)calloc(1, sizeof(DfmGpuBacking));
        dbk->dev = d1;
        dbk->origin = DFM_BACKING_DLPACK;
        dbk->dlpack_managed = dlm;
        dbk->dlpack_versioned = 0;
        atomic_init(&dbk->refcount, 1);
        atomic_init(&dbk->writer_stream, -1);
        atomic_init(&dbk->used_seq[0], sub_before + 1u);

        /* Pause worker inside mock_m4_stream_exec (AFTER pre-job drain_retired_stream_ex) so
         * s->pending_retire is NULL and dbk is solely on d->retired when idle flush runs! */
        pthread_mutex_lock(&g_m4_pause_lock);
        g_m4_pause_armed = 1;
        g_m4_paused_now = 0;
        g_m4_pause_release = 0;
        pthread_mutex_unlock(&g_m4_pause_lock);

        sends_base = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        assert(enif_is_identical(nif_gpu_exec_metal4_async(benv, 10, b_async), g_atoms.pending));

        pthread_mutex_lock(&g_m4_pause_lock);
        while (!g_m4_paused_now) {
            pthread_cond_wait(&g_m4_pause_cv, &g_m4_pause_lock);
        }
        pthread_mutex_unlock(&g_m4_pause_lock);

        /* Retire dbk while worker is paused inside stream_exec (s->pending_retire == NULL). */
        pthread_mutex_lock(&d1->retire_lock);
        backing_unref_locked(d1, dbk);
        pthread_mutex_unlock(&d1->retire_lock);
        assert(atomic_load_explicit(&d1->retired_count, memory_order_acquire) >= 1u);

        pthread_mutex_lock(&g_m4_pause_lock);
        g_m4_pause_release = 1;
        pthread_cond_broadcast(&g_m4_pause_cv);
        pthread_mutex_unlock(&g_m4_pause_lock);

        assert(wait_for_send_count_gt(sends_base, 2000));

        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&g_dlpack_test_deleters, memory_order_acquire) == 0 &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_acquire) == 1);
        assert(atomic_load_explicit(&d1->retired_count, memory_order_acquire) == 0u);
        enif_free_env(benv);
    }

    /* 10. atexit drain skips foreign DLPack deleters and queued jobs; normal worker stop drains both cleanly. */
    {
        g_mock_send_hook = NULL;

        /* 10a. Idle stream with retired foreign DLPack backing: atexit stop skips DLPack deleter. */
        DfmGpuDevice *d_exit = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_release);

        DLManagedTensor *dlm_ex = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm_ex->deleter = counting_dlpack_deleter;
        DfmGpuBacking *bk_ex = (DfmGpuBacking *)calloc(1, sizeof(DfmGpuBacking));
        bk_ex->dev = d_exit;
        bk_ex->origin = DFM_BACKING_DLPACK;
        bk_ex->dlpack_managed = dlm_ex;
        atomic_init(&bk_ex->refcount, 1);
        atomic_init(&bk_ex->writer_stream, -1);

        pthread_mutex_lock(&d_exit->retire_lock);
        backing_unref_locked(d_exit, bk_ex);
        pthread_mutex_unlock(&d_exit->retire_lock);

        dfm_gpu_stream_request_stop_ex(d_exit->streams[0], 1);
        assert(dfm_gpu_stream_wait_stop_ms(d_exit->streams[0], 2000) == 1);
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_acquire) == 0);

        /* Test teardown subsequently drains bk_ex cleanly with zero leaks. */
        destroy_mock_device(d_exit);
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_acquire) == 1);

        /* 10b. Busy stream with queued job2 behind stalled job1: atexit stop exits without running job2! */
        DfmGpuDevice *d_exit_q = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        pthread_mutex_lock(&g_stall_lock);
        g_stall_target_ctx = 0;
        g_stall_active = 1;
        g_stall_entered = 0;
        pthread_mutex_unlock(&g_stall_lock);

        ErlNifEnv *ex_env = enif_alloc_env();
        DfmGpuJob *ex_j1 = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d_exit_q);
        ex_j1->kind = DFM_JOB_SYNC;
        ex_j1->dev = d_exit_q;
        ex_j1->env = enif_alloc_env();
        ex_j1->ref = mock_term(&g_mock_ref_node);
        ex_j1->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(ex_env, d_exit_q->streams[0], ex_j1), g_atoms.pending));
        assert(wait_for_stall_entered(5000) == 1);

        uint64_t ex_syncs_after_j1 = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire);
        DfmGpuJob *ex_j2 = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d_exit_q);
        ex_j2->kind = DFM_JOB_SYNC;
        ex_j2->dev = d_exit_q;
        ex_j2->env = enif_alloc_env();
        ex_j2->ref = mock_term(&g_mock_ref_node);
        ex_j2->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(ex_env, d_exit_q->streams[0], ex_j2), g_atoms.pending));

        dfm_gpu_stream_request_stop_ex(d_exit_q->streams[0], 1);
        pthread_mutex_lock(&g_stall_lock);
        g_stall_active = 0;
        pthread_cond_broadcast(&g_stall_cond);
        pthread_mutex_unlock(&g_stall_lock);

        assert(dfm_gpu_stream_wait_stop_ms(d_exit_q->streams[0], 2000) == 1);
        assert(d_exit_q->streams[0]->head == ex_j2);
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire) == ex_syncs_after_j1);

        /* Release skipped queued job2 cleanly so leak checks pass with zero leaks. */
        d_exit_q->streams[0]->head = NULL;
        d_exit_q->streams[0]->tail = NULL;
        atomic_store_explicit(&d_exit_q->streams[0]->queued_count, 0, memory_order_release);
        enif_free_env(ex_j2->env);
        enif_release_resource(ex_j2->dev);
        free(ex_j2);
        enif_free_env(ex_env);
        destroy_mock_device(d_exit_q);

        /* 10c. Normal stop: worker DOES drain queued job2 and retired DLPack backing on exit! */
        DfmGpuDevice *d_norm = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
        atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_release);

        DLManagedTensor *dlm_nm = (DLManagedTensor *)calloc(1, sizeof(DLManagedTensor));
        dlm_nm->deleter = counting_dlpack_deleter;
        DfmGpuBacking *bk_nm = (DfmGpuBacking *)calloc(1, sizeof(DfmGpuBacking));
        bk_nm->dev = d_norm;
        bk_nm->origin = DFM_BACKING_DLPACK;
        bk_nm->dlpack_managed = dlm_nm;
        atomic_init(&bk_nm->refcount, 1);
        atomic_init(&bk_nm->writer_stream, -1);

        pthread_mutex_lock(&d_norm->retire_lock);
        backing_unref_locked(d_norm, bk_nm);
        pthread_mutex_unlock(&d_norm->retire_lock);

        pthread_mutex_lock(&g_stall_lock);
        g_stall_target_ctx = 0;
        g_stall_active = 1;
        g_stall_entered = 0;
        pthread_mutex_unlock(&g_stall_lock);

        ErlNifEnv *nm_env = enif_alloc_env();
        DfmGpuJob *nm_j1 = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d_norm);
        nm_j1->kind = DFM_JOB_SYNC;
        nm_j1->dev = d_norm;
        nm_j1->env = enif_alloc_env();
        nm_j1->ref = mock_term(&g_mock_ref_node);
        nm_j1->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(nm_env, d_norm->streams[0], nm_j1), g_atoms.pending));
        assert(wait_for_stall_entered(5000) == 1);

        uint64_t nm_syncs_after_j1 = atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire);
        DfmGpuJob *nm_j2 = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        enif_keep_resource(d_norm);
        nm_j2->kind = DFM_JOB_SYNC;
        nm_j2->dev = d_norm;
        nm_j2->env = enif_alloc_env();
        nm_j2->ref = mock_term(&g_mock_ref_node);
        nm_j2->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(nm_env, d_norm->streams[0], nm_j2), g_atoms.pending));

        dfm_gpu_stream_request_stop(d_norm->streams[0]);
        pthread_mutex_lock(&g_stall_lock);
        g_stall_active = 0;
        pthread_cond_broadcast(&g_stall_cond);
        pthread_mutex_unlock(&g_stall_lock);

        assert(dfm_gpu_stream_wait_stop_ms(d_norm->streams[0], 2000) == 1);
        assert(d_norm->streams[0]->head == NULL);
        assert(atomic_load_explicit(&g_mock_ctx_sync_calls, memory_order_acquire) == nm_syncs_after_j1 + 1);
        assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_acquire) == 1);
        enif_free_env(nm_env);
        destroy_mock_device(d_norm);
    }

    DfmGpuBuf *leftover = take_captured_m4_out_buf();
    if (leftover != NULL) enif_release_resource(leftover);
    g_mock_send_hook = NULL;
    destroy_mock_device(d1);
    destroy_mock_device(d2);
    memset(&g_dfm_m4_test_ops, 0, sizeof(g_dfm_m4_test_ops));
    printf("PASS: test_metal4_jit_compile_and_lifecycle_safety\n");
}

/* ---------------- Test 12: Persistent Weight Page Alignment & Direct File-Range Loader ---------------- */

static void test_persistent_weight_and_file_loader_safety(void) {
    char tmp_dir[] = "/tmp/dfm_fl_test.XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);

    char file_a[PATH_MAX];
    char file_b[PATH_MAX];
    char sym_a[PATH_MAX];
    char fifo_a[PATH_MAX];
    snprintf(file_a, sizeof(file_a), "%s/shard_a.bin", tmp_dir);
    snprintf(file_b, sizeof(file_b), "%s/shard_b.bin", tmp_dir);
    snprintf(sym_a, sizeof(sym_a), "%s/symlink_a.bin", tmp_dir);
    snprintf(fifo_a, sizeof(fifo_a), "%s/pipe_a.fifo", tmp_dir);

    /* Create two deterministic binary files with odd unaligned prefix (2903 bytes). */
    const size_t odd_base = 2903u;
    const size_t len_a = odd_base + 128u * 1024u;
    const size_t len_b = 64u * 1024u;
    uint8_t *data_a = (uint8_t *)malloc(len_a);
    uint8_t *data_b = (uint8_t *)malloc(len_b);
    assert(data_a != NULL && data_b != NULL);
    for (size_t i = 0; i < len_a; i++) {
        data_a[i] = (uint8_t)(((i % 251u) * 31u + (i >> 8) * 13u + 7u) & 0xFFu);
    }
    for (size_t i = 0; i < len_b; i++) {
        data_b[i] = (uint8_t)(((i % 241u) * 17u + (i >> 8) * 29u + 131u) & 0xFFu);
    }
    /* Verify expert rows (row_bytes=2048) have distinct byte contents so row swaps are caught. */
    assert(memcmp(data_a + odd_base, data_a + odd_base + 2048u, 2048u) != 0);
    assert(memcmp(data_b + 517u, data_b + 517u + 2048u, 2048u) != 0);

    int fa = open(file_a, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(fa >= 0);
    assert(write(fa, data_a, len_a) == (ssize_t)len_a);
    close(fa);

    int fb = open(file_b, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(fb >= 0);
    assert(write(fb, data_b, len_b) == (ssize_t)len_b);
    close(fb);

    assert(symlink(file_a, sym_a) == 0);
    assert(mkfifo(fifo_a, 0600) == 0);

    /* 12A: Unified host-wrap device with persistent weight page rounding + non-pooling + non-donation. */
    DfmGpuDevice *du = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    du->supports_host_wrap = 1;
    du->unified_mem = 1;
    du->use_metal_slabs = 1;
    du->buf_subview = mock_buf_subview;
    du->slab_max_bytes = 256LL * 1024 * 1024;
    atomic_store_explicit(&du->cache_limit, 64LL * 1024 * 1024, memory_order_release);

    /* Prove persistent_weight_alloc_bytes rounds strictly to OS page size, never 1/8-pow2 classes. */
    int64_t sample_sz = 640001216LL;
    int64_t expected_pw = align_up_i64(sample_sz, du->page_size);
    int64_t quantized_sz = quantize_alloc_bytes(du, sample_sz);
    assert(persistent_weight_alloc_bytes(du, sample_sz) == expected_pw);
    assert(expected_pw < quantized_sz);
    assert(expected_pw - sample_sz < du->page_size);

    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM du_term = enif_make_resource(env, du);
    ERL_NIF_TERM ref_term = mock_term(&g_mock_ref_node);

    /* 12A-1: 3D strided [E=4, 2*I, K] interleave from odd unaligned file offset 2903 across two files. */
    const uint64_t experts = 4u;
    const uint64_t row_bytes = 2048u;
    const uint64_t dst_stride = 4096u;
    const uint64_t total_3d = experts * dst_stride; /* 16384 B; add 123 B padding test via 16507 B */
    const uint64_t total_unaligned = total_3d + 123u;
    ERL_NIF_TERM r0_elems[6] = {
        make_test_bin(env, file_a),
        enif_make_uint64(env, odd_base),
        enif_make_uint64(env, 0u),
        enif_make_uint64(env, row_bytes),
        enif_make_uint64(env, dst_stride),
        enif_make_uint64(env, experts)
    };
    ERL_NIF_TERM r0 = enif_make_tuple_from_array(env, r0_elems, 6);
    ERL_NIF_TERM r1_elems[6] = {
        make_test_bin(env, file_b),
        enif_make_uint64(env, 517u),
        enif_make_uint64(env, row_bytes),
        enif_make_uint64(env, row_bytes),
        enif_make_uint64(env, dst_stride),
        enif_make_uint64(env, experts)
    };
    ERL_NIF_TERM r1 = enif_make_tuple_from_array(env, r1_elems, 6);
    ERL_NIF_TERM range_arr[2] = { r0, r1 };
    ERL_NIF_TERM argv5[5] = {
        du_term,
        enif_make_int64(env, (ErlNifSInt64)total_unaligned),
        enif_make_list_from_array(env, range_arr, 2),
        g_atoms.persistent_weight,
        ref_term
    };
    uint64_t bd_before = atomic_load_explicit(&g_mock_buf_destroys, memory_order_acquire);
    ERL_NIF_TERM res = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, argv5);
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    assert(enif_get_tuple(env, res, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    DfmGpuBuf *buf = NULL;
    assert(enif_get_resource(env, elems[1], DFM_GPU_BUF_TYPE, (void **)&buf) && buf != NULL && buf->backing != NULL);
    assert(buf->nbytes == (int64_t)total_unaligned);
    assert(buf->backing->origin == DFM_BACKING_OWNED);
    assert(buf->backing->slab == NULL);
    assert(buf->backing->writable == 0);
    assert((buf->backing->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
    int64_t exp_ab = persistent_weight_alloc_bytes(du, (int64_t)total_unaligned);
    assert(buf->backing->alloc_bytes == exp_ab);
    assert(buf->backing->host_cap == exp_ab);
    assert(backing_can_donate(buf->backing, buf->nbytes, buf->nbytes, exp_ab) == 0);
    assert(atomic_load_explicit(&du->live_bytes, memory_order_acquire) == exp_ab);
    assert(atomic_load_explicit(&du->alloc_seq, memory_order_acquire) == 1u);

    /* Verify exact byte contents + zero-filled tail [total_3d, exp_ab). */
    const uint8_t *hm = (const uint8_t *)buf->backing->host_mem;
    assert(hm != NULL);
    for (uint64_t e = 0; e < experts; e++) {
        assert(memcmp(hm + e * dst_stride, data_a + odd_base + e * row_bytes, row_bytes) == 0);
        assert(memcmp(hm + e * dst_stride + row_bytes, data_b + 517u + e * row_bytes, row_bytes) == 0);
    }
    for (uint64_t i = total_3d; i < (uint64_t)exp_ab; i++) {
        assert(hm[i] == 0u);
    }

    /* Deallocate and drain: persistent weight MUST bypass reuse pool and destroy directly! */
    ERL_NIF_TERM da_argv[1] = { elems[1] };
    assert(enif_is_identical(nif_gpu_deallocate(env, 1, da_argv), g_atoms.ok));
    (void)drain_retired_stream_ex(du->streams[0], 0, NULL);
    pthread_mutex_lock(&du->pool_lock);
    assert(du->pool_count == 0 && du->pool_bytes == 0);
    pthread_mutex_unlock(&du->pool_lock);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_acquire) == bd_before + 1u);
    assert(atomic_load_explicit(&du->live_bytes, memory_order_acquire) == 0);
    assert_accounting_balanced(du);

    /* 12A-2: Security and validation rejections (symlink, directory, OOB, overflow, bad stride, OOM). */
    {
        ERL_NIF_TERM sym_e[4] = {
            make_test_bin(env, sym_a), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, 64u)
        };
        ERL_NIF_TERM sym_r = enif_make_tuple_from_array(env, sym_e, 4);
        ERL_NIF_TERM a_sym[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &sym_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_sym = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_sym);
        assert(enif_get_tuple(env, r_sym, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.symlink_not_allowed));

        ERL_NIF_TERM dir_e[4] = {
            make_test_bin(env, tmp_dir), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, 0u)
        };
        ERL_NIF_TERM dir_r = enif_make_tuple_from_array(env, dir_e, 4);
        ERL_NIF_TERM a_dir[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &dir_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_dir = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_dir);
        assert(enif_get_tuple(env, r_dir, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.not_regular_file));

        /* FIFO must fail immediately via O_NONBLOCK instead of blocking DirtyIO. */
        ERL_NIF_TERM fifo_e[4] = {
            make_test_bin(env, fifo_a), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, 16u)
        };
        ERL_NIF_TERM fifo_r = enif_make_tuple_from_array(env, fifo_e, 4);
        ERL_NIF_TERM a_fifo[5] = { du_term, enif_make_int64(env, 16), enif_make_list_from_array(env, &fifo_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_fifo = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_fifo);
        assert(enif_get_tuple(env, r_fifo, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.not_regular_file));

        /* Small :default load on slab-enabled unified device MUST use slabs (never 16 KiB host-wrap). */
        ERL_NIF_TERM sm_e[4] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, 1u)
        };
        ERL_NIF_TERM sm_r = enif_make_tuple_from_array(env, sm_e, 4);
        ERL_NIF_TERM a_sm[5] = { du_term, enif_make_int64(env, 1), enif_make_list_from_array(env, &sm_r, 1), g_atoms.default_atom, ref_term };
        ERL_NIF_TERM r_sm = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_sm);
        assert(enif_get_tuple(env, r_sm, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
        DfmGpuBuf *sm_buf = NULL;
        assert(enif_get_resource(env, elems[1], DFM_GPU_BUF_TYPE, (void **)&sm_buf) && sm_buf != NULL && sm_buf->backing != NULL);
        assert(sm_buf->backing->slab != NULL);
        assert(sm_buf->backing->alloc_bytes == quantize_alloc_bytes(du, 1));
        assert(((const uint8_t *)sm_buf->backing->host_mem)[0] == data_a[0]);
        ERL_NIF_TERM sm_da[1] = { elems[1] };
        assert(enif_is_identical(nif_gpu_deallocate(env, 1, sm_da), g_atoms.ok));
        (void)drain_retired_stream_ex(du->streams[0], 0, NULL);
        assert_accounting_balanced(du);

        /* Source dfm_fl_add_u64 overflow with valid file_off <= fsize (16 + (UINT64_MAX - 8)) */
        ERL_NIF_TERM ovf_add_e[4] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 16u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, UINT64_MAX - 8u)
        };
        ERL_NIF_TERM ovf_add_r = enif_make_tuple_from_array(env, ovf_add_e, 4);
        ERL_NIF_TERM a_ovf_add[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &ovf_add_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_ovf_add = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_ovf_add);
        assert(enif_get_tuple(env, r_ovf_add, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Source dfm_fl_mul_u64 overflow with valid file_off == 0 <= fsize ((1<<33) * (1<<32)) */
        ERL_NIF_TERM ovf_mul_e[6] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 1ULL << 33), enif_make_uint64(env, 1ULL << 33), enif_make_uint64(env, 1ULL << 32)
        };
        ERL_NIF_TERM ovf_mul_r = enif_make_tuple_from_array(env, ovf_mul_e, 6);
        ERL_NIF_TERM a_ovf_mul[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &ovf_mul_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_ovf_mul = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_ovf_mul);
        assert(enif_get_tuple(env, r_ovf_mul, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Destination dfm_fl_mul_u64 overflow with valid source extent (3 * (UINT64_MAX/2 + 16)) */
        ERL_NIF_TERM ovf_dmul_e[6] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 16u), enif_make_uint64(env, (UINT64_MAX / 2u) + 16u), enif_make_uint64(env, 4u)
        };
        ERL_NIF_TERM ovf_dmul_r = enif_make_tuple_from_array(env, ovf_dmul_e, 6);
        ERL_NIF_TERM a_ovf_dmul[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &ovf_dmul_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_ovf_dmul = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_ovf_dmul);
        assert(enif_get_tuple(env, r_ovf_dmul, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Destination dfm_fl_add_u64(stride_span, row_bytes) overflow (UINT64_MAX - 8 + 16) */
        ERL_NIF_TERM ovf_dadd1_e[6] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 16u), enif_make_uint64(env, UINT64_MAX - 8u), enif_make_uint64(env, 2u)
        };
        ERL_NIF_TERM ovf_dadd1_r = enif_make_tuple_from_array(env, ovf_dadd1_e, 6);
        ERL_NIF_TERM a_ovf_dadd1[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &ovf_dadd1_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_ovf_dadd1 = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_ovf_dadd1);
        assert(enif_get_tuple(env, r_ovf_dadd1, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Destination dfm_fl_add_u64(dst_off, last_span) overflow (16 + (UINT64_MAX - 8)) */
        ERL_NIF_TERM ovf_dadd2_e[6] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u), enif_make_uint64(env, 16u),
            enif_make_uint64(env, 16u), enif_make_uint64(env, UINT64_MAX - 24u), enif_make_uint64(env, 2u)
        };
        ERL_NIF_TERM ovf_dadd2_r = enif_make_tuple_from_array(env, ovf_dadd2_e, 6);
        ERL_NIF_TERM a_ovf_dadd2[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &ovf_dadd2_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_ovf_dadd2 = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_ovf_dadd2);
        assert(enif_get_tuple(env, r_ovf_dadd2, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Strided dst_stride < row_bytes */
        ERL_NIF_TERM bad_st_e[6] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 128u), enif_make_uint64(env, 64u), enif_make_uint64(env, 2u)
        };
        ERL_NIF_TERM bad_st = enif_make_tuple_from_array(env, bad_st_e, 6);
        ERL_NIF_TERM a_st[5] = { du_term, enif_make_int64(env, 512), enif_make_list_from_array(env, &bad_st, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_st = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_st);
        assert(enif_get_tuple(env, r_st, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Destination out of bounds */
        ERL_NIF_TERM oob_e[4] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 60u), enif_make_uint64(env, 16u)
        };
        ERL_NIF_TERM oob_dst = enif_make_tuple_from_array(env, oob_e, 4);
        ERL_NIF_TERM a_oob[5] = { du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &oob_dst, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_oob = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_oob);
        assert(enif_get_tuple(env, r_oob, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error) && enif_is_identical(elems[1], g_atoms.invalid_range));

        /* Hard OOM check against memory_limit */
        atomic_store_explicit(&du->memory_limit, 4096, memory_order_release);
        ERL_NIF_TERM big_e[4] = {
            make_test_bin(env, file_a), enif_make_uint64(env, 0u),
            enif_make_uint64(env, 0u), enif_make_uint64(env, 32768u)
        };
        ERL_NIF_TERM big_r = enif_make_tuple_from_array(env, big_e, 4);
        ERL_NIF_TERM a_oom[5] = { du_term, enif_make_int64(env, 32768), enif_make_list_from_array(env, &big_r, 1), g_atoms.persistent_weight, ref_term };
        ERL_NIF_TERM r_oom = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_oom);
        assert(enif_get_tuple(env, r_oom, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.error));
        atomic_store_explicit(&du->memory_limit, 0, memory_order_release);
        assert_accounting_balanced(du);

        /* 12A-3: Reusable aligned bounce buffer caching, boundary offsets, and EOF detection. */
        void *cached_bounce = atomic_load_explicit(&du->io_bounce_buf, memory_order_acquire);
        assert(cached_bounce != NULL);
        assert((((uintptr_t)cached_bounce) & ((uintptr_t)du->page_size - 1u)) == 0u);
        int fd_chk = open(file_a, O_RDONLY);
        assert(fd_chk >= 0);
        uint8_t scratch_io[4096 + 37];
        int p_err = 0, p_eof = 0;
        const uint64_t odd_offs[4] = { 0u, 1u, (uint64_t)du->page_size - 1u, (uint64_t)du->page_size + 1u };
        for (int oi = 0; oi < 4; oi++) {
            uint64_t off_k = odd_offs[oi];
            uint64_t len_k = (oi == 0) ? 1u : (uint64_t)(du->page_size + 13);
            assert(dfm_pread_exact(du, fd_chk, scratch_io + 3, len_k, off_k, &p_err, &p_eof) == 1);
            assert(p_err == 0 && p_eof == 0);
            assert(memcmp(scratch_io + 3, data_a + off_k, (size_t)len_k) == 0);
        }
        /* Exact EOF tail read succeeds; reading 1 byte past EOF triggers unexpected_eof cleanly. */
        assert(dfm_pread_exact(du, fd_chk, scratch_io + 1, 7u, len_a - 7u, &p_err, &p_eof) == 1);
        assert(p_err == 0 && p_eof == 0 && memcmp(scratch_io + 1, data_a + len_a - 7u, 7u) == 0);
        assert(dfm_pread_exact(du, fd_chk, scratch_io + 1, 8u, len_a - 7u, &p_err, &p_eof) == 0);
        assert(p_err == 0 && p_eof == 1);
        assert(dfm_pread_exact(du, fd_chk, scratch_io, 0u, len_a, &p_err, &p_eof) == 1);
        assert(atomic_load_explicit(&du->io_bounce_buf, memory_order_acquire) == cached_bounce);
        close(fd_chk);

#if defined(__APPLE__)
        /* 12A-4: macOS HOST_VM_INFO64 persistent-weight pressure gate (reject vs bypass). */
        const char *prev_vm_env = getenv("DFM_VM_PRESSURE_RESERVE_MB");
        char *saved_vm_env = prev_vm_env ? strdup(prev_vm_env) : NULL;
        assert(setenv("DFM_VM_PRESSURE_RESERVE_MB", "99999999", 1) == 0);
        int64_t vm_avail = 0;
        assert(dfm_host_vm_pressure_rejects(4096, &vm_avail) == 1 && vm_avail > 0);
        ERL_NIF_TERM r_vm_oom = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_oom);
        assert(enif_get_tuple(env, r_vm_oom, &arity, &elems) && arity == 2 &&
               enif_is_identical(elems[0], g_atoms.error));
        ERL_NIF_TERM a_def_ok[5] = {
            du_term, enif_make_int64(env, 64), enif_make_list_from_array(env, &sm_r, 1),
            g_atoms.default_atom, ref_term
        };
        ERL_NIF_TERM r_def_ok = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_def_ok);
        assert(enif_get_tuple(env, r_def_ok, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
        ERL_NIF_TERM def_da[1] = { elems[1] };
        assert(enif_is_identical(nif_gpu_deallocate(env, 1, def_da), g_atoms.ok));
        (void)drain_retired_stream_ex(du->streams[0], 0, NULL);

        assert(setenv("DFM_VM_PRESSURE_RESERVE_MB", "0", 1) == 0);
        assert(dfm_host_vm_pressure_rejects(4096, NULL) == 0);
        ERL_NIF_TERM r_vm_pass = nif_gpu_buf_from_file_ranges_dirty_io(env, 5, a_oom);
        assert(enif_get_tuple(env, r_vm_pass, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
        ERL_NIF_TERM pass_da[1] = { elems[1] };
        assert(enif_is_identical(nif_gpu_deallocate(env, 1, pass_da), g_atoms.ok));
        (void)drain_retired_stream_ex(du->streams[0], 0, NULL);
        if (saved_vm_env != NULL) {
            assert(setenv("DFM_VM_PRESSURE_RESERVE_MB", saved_vm_env, 1) == 0);
            free(saved_vm_env);
        } else {
            assert(unsetenv("DFM_VM_PRESSURE_RESERVE_MB") == 0);
        }
        assert_accounting_balanced(du);
#endif
    }

    enif_free_env(env);
    destroy_mock_device(du);

    /* 12B: Discrete device path (pinned=1, >4 MiB bounded chunk streaming via buf_upload_offset,
     *      exact dev_off/host_addr byte verification, and dead-caller cleanup). */
    char file_big[PATH_MAX];
    snprintf(file_big, sizeof(file_big), "%s/shard_big.bin", tmp_dir);
    const size_t odd_big_off = 137u;
    const size_t r0_big_len = (size_t)DFM_FILE_LOAD_CHUNK_BYTES + 512u * 1024u; /* 4.5 MiB */
    const size_t gap_len = 4096u;
    const size_t r1_big_len = 4096u;
    const size_t total_big = r0_big_len + gap_len + r1_big_len;
    const size_t len_big_file = odd_big_off + r0_big_len + 256u;
    uint8_t *data_big = (uint8_t *)malloc(len_big_file);
    uint8_t *capture_big = (uint8_t *)malloc(total_big);
    assert(data_big != NULL && capture_big != NULL);
    for (size_t i = 0; i < len_big_file; i++) {
        data_big[i] = (uint8_t)(((i % 239u) * 37u + (i >> 12) * 19u + 53u) & 0xFFu);
    }
    memset(capture_big, 0xA5, total_big);

    int fbig = open(file_big, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    assert(fbig >= 0);
    {
        size_t written = 0;
        while (written < len_big_file) {
            ssize_t w = write(fbig, data_big + written, len_big_file - written);
            assert(w > 0);
            written += (size_t)w;
        }
    }
    close(fbig);

    DfmGpuDevice *dd = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    dd->supports_host_wrap = 0;
    dd->unified_mem = 0;
    dd->use_metal_slabs = 0;

    pthread_mutex_lock(&g_mock_upload_capture_lock);
    g_mock_upload_capture_buf = capture_big;
    g_mock_upload_capture_cap = (int64_t)total_big;
    g_mock_upload_capture_max_chunk = 0;
    g_mock_upload_capture_calls = 0;
    pthread_mutex_unlock(&g_mock_upload_capture_lock);

    DfmGpuBuf *prev_cap = take_captured_m4_out_buf();
    if (prev_cap != NULL) enif_release_resource(prev_cap);
    atomic_store_explicit(&g_m4_reply_kind, 0, memory_order_release);
    g_mock_send_hook = mock_m4_send_hook;

    ErlNifEnv *denv = enif_alloc_env();
    ERL_NIF_TERM dd_term = enif_make_resource(denv, dd);
    ERL_NIF_TERM d_ref = mock_term(&g_mock_ref_node);
    uint64_t sends_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
    uint64_t up_off_before = atomic_load_explicit(&g_mock_buf_upload_offset_bytes, memory_order_acquire);

    ERL_NIF_TERM d_r0_e[4] = {
        make_test_bin(denv, file_big), enif_make_uint64(denv, odd_big_off),
        enif_make_uint64(denv, 0u), enif_make_uint64(denv, r0_big_len)
    };
    ERL_NIF_TERM d_r0 = enif_make_tuple_from_array(denv, d_r0_e, 4);
    ERL_NIF_TERM d_r1_e[4] = {
        make_test_bin(denv, file_b), enif_make_uint64(denv, 13u),
        enif_make_uint64(denv, r0_big_len + gap_len), enif_make_uint64(denv, r1_big_len)
    };
    ERL_NIF_TERM d_r1 = enif_make_tuple_from_array(denv, d_r1_e, 4);
    ERL_NIF_TERM d_arr[2] = { d_r0, d_r1 };
    ERL_NIF_TERM d_argv[5] = {
        dd_term, enif_make_int64(denv, (ErlNifSInt64)total_big), enif_make_list_from_array(denv, d_arr, 2),
        g_atoms.persistent_weight, d_ref
    };
    ERL_NIF_TERM d_res = nif_gpu_buf_from_file_ranges_dirty_io(denv, 5, d_argv);
    assert(enif_is_identical(d_res, g_atoms.pending));

    {
        int64_t deadline = dfm_monotonic_ns() + 5000LL * 1000000LL;
        while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == sends_before &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
    }
    assert(atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == sends_before + 1u);
    assert(atomic_load_explicit(&g_m4_reply_kind, memory_order_acquire) == 1);

    pthread_mutex_lock(&g_mock_upload_capture_lock);
    uint64_t cap_calls = g_mock_upload_capture_calls;
    int64_t cap_max_chunk = g_mock_upload_capture_max_chunk;
    g_mock_upload_capture_buf = NULL;
    g_mock_upload_capture_cap = 0;
    pthread_mutex_unlock(&g_mock_upload_capture_lock);

    /* Non-covered 4.5 MiB + 4 KiB gap + 4 KiB range:
     * 2 zero-fill chunks (4 MiB + 520 KiB) + 2 r0 chunks (4 MiB + 512 KiB) + 1 r1 chunk (4 KiB) = 5 calls. */
    assert(cap_calls == 5u);
    assert(cap_max_chunk == (int64_t)DFM_FILE_LOAD_CHUNK_BYTES);
    assert(atomic_load_explicit(&g_mock_buf_upload_offset_bytes, memory_order_acquire) ==
           up_off_before + (uint64_t)total_big + (uint64_t)r0_big_len + (uint64_t)r1_big_len);
    assert(memcmp(capture_big, data_big + odd_big_off, r0_big_len) == 0);
    for (size_t i = 0; i < gap_len; i++) {
        assert(capture_big[r0_big_len + i] == 0u);
    }
    assert(memcmp(capture_big + r0_big_len + gap_len, data_b + 13u, r1_big_len) == 0);

    DfmGpuBuf *dbuf = take_captured_m4_out_buf();
    assert(dbuf != NULL && dbuf->backing != NULL);
    assert((dbuf->backing->alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
    assert(dbuf->backing->writable == 0);
    ERL_NIF_TERM dbuf_term = enif_make_resource(denv, dbuf);
    enif_release_resource(dbuf);
    ERL_NIF_TERM d_da[1] = { dbuf_term };
    assert(enif_is_identical(nif_gpu_deallocate(denv, 1, d_da), g_atoms.ok));
    {
        /* Sync pinned stream so retired persistent buffer is drained before checking accounting. */
        uint64_t sync_sends = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        DfmGpuJob *sj = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        assert(sj != NULL);
        enif_keep_resource(dd);
        sj->kind = DFM_JOB_SYNC;
        sj->dev = dd;
        sj->env = enif_alloc_env();
        sj->ref = mock_term(&g_mock_ref_node);
        sj->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(denv, dd->streams[0], sj), g_atoms.pending));
        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == sync_sends &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == sync_sends + 1u);
    }
    assert(atomic_load_explicit(&dd->live_bytes, memory_order_acquire) == 0);
    assert_accounting_balanced(dd);

    /* Dead-caller cleanup on pinned stream: queued DFM_JOB_FROM_FILE_RANGES must drop cleanly
     * without invoking buf_upload_offset or leaking fds, ranges, or GPU memory. */
    {
        pthread_mutex_lock(&g_stall_lock);
        g_stall_target_ctx = 0;
        g_stall_active = 1;
        g_stall_entered = 0;
        pthread_mutex_unlock(&g_stall_lock);

        uint64_t stall_sends = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        DfmGpuJob *stall_j = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        assert(stall_j != NULL);
        enif_keep_resource(dd);
        stall_j->kind = DFM_JOB_SYNC;
        stall_j->dev = dd;
        stall_j->env = enif_alloc_env();
        stall_j->ref = mock_term(&g_mock_ref_node);
        stall_j->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(denv, dd->streams[0], stall_j), g_atoms.pending));
        assert(wait_for_stall_entered(5000) == 1);

        uint64_t calls_before_dead =
            atomic_load_explicit(&g_mock_buf_upload_offset_calls, memory_order_acquire);
        ERL_NIF_TERM dead_res = nif_gpu_buf_from_file_ranges_dirty_io(denv, 5, d_argv);
        assert(enif_is_identical(dead_res, g_atoms.pending));

        atomic_store_explicit(&g_mock_process_alive, 0, memory_order_release);

        pthread_mutex_lock(&g_stall_lock);
        g_stall_active = 0;
        pthread_cond_broadcast(&g_stall_cond);
        pthread_mutex_unlock(&g_stall_lock);

        int64_t deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        int idle = 0;
        while (dfm_monotonic_ns() < deadline) {
            pthread_mutex_lock(&dd->streams[0]->queue_lock);
            idle = (dd->streams[0]->head == NULL && dd->streams[0]->worker_sleeping != 0);
            pthread_mutex_unlock(&dd->streams[0]->queue_lock);
            if (idle && atomic_load_explicit(&g_mock_send_count, memory_order_acquire) > stall_sends) {
                break;
            }
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(idle == 1);
        atomic_store_explicit(&g_mock_process_alive, 1, memory_order_release);

        /* Follow-up live sync guarantees the worker finished dropping the dead-caller job. */
        uint64_t fence_sends = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
        DfmGpuJob *fence_j = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        assert(fence_j != NULL);
        enif_keep_resource(dd);
        fence_j->kind = DFM_JOB_SYNC;
        fence_j->dev = dd;
        fence_j->env = enif_alloc_env();
        fence_j->ref = mock_term(&g_mock_ref_node);
        fence_j->u.sync.target_seq = 0;
        assert(enif_is_identical(dfm_gpu_submit_job(denv, dd->streams[0], fence_j), g_atoms.pending));
        deadline = dfm_monotonic_ns() + 2000LL * 1000000LL;
        while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == fence_sends &&
               dfm_monotonic_ns() < deadline) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
        assert(atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == fence_sends + 1u);
        assert(atomic_load_explicit(&g_mock_buf_upload_offset_calls, memory_order_acquire) ==
               calls_before_dead);
        assert(atomic_load_explicit(&dd->live_bytes, memory_order_acquire) == 0);
        assert_accounting_balanced(dd);
    }

    DfmGpuBuf *leftover_12 = take_captured_m4_out_buf();
    if (leftover_12 != NULL) enif_release_resource(leftover_12);
    g_mock_send_hook = NULL;
    enif_free_env(denv);
    destroy_mock_device(dd);
    free(capture_big);
    free(data_big);
    free(data_a);
    free(data_b);
    unlink(file_big);
    unlink(fifo_a);
    unlink(sym_a);
    unlink(file_a);
    unlink(file_b);
    rmdir(tmp_dir);
    printf("PASS: test_persistent_weight_and_file_loader_safety\n");
}

typedef struct {
    DfmTieredTable *tbl;
    uint32_t rows;
    int worker_id;
    _Atomic int *stop_flag;
} DfmTtWorkerArg;

static void *dfm_tt_concurrent_gather_worker(void *arg) {
    DfmTtWorkerArg *wa = (DfmTtWorkerArg *)arg;
    ErlNifEnv *env = enif_alloc_env();
    assert(env != NULL);
    ERL_NIF_TERM handle_term = enif_make_resource(env, wa->tbl);
    assert(handle_term != 0);

    for (uint32_t iter = 0; iter < 32u; iter++) {
        if (atomic_load_explicit(wa->stop_flag, memory_order_acquire)) break;
        const uint32_t n_tok = 8u;
        ERL_NIF_TERM idx_term = 0;
        unsigned char *idx_raw = enif_make_new_binary(env, (size_t)n_tok * 2u * 8u, &idx_term);
        assert(idx_raw != NULL);
        for (uint32_t tk = 0; tk < n_tok; tk++) {
            int64_t r0 = (int64_t)(((iter * 8u + tk) * 241u + (uint32_t)wa->worker_id * 11u) % wa->rows);
            int64_t r1 = ((iter + tk) % 7u == 0u) ? -1LL : (int64_t)(((iter * 8u + tk) * 97u) % wa->rows);
            memcpy(idx_raw + (size_t)(tk * 2u) * 8u, &r0, 8u);
            memcpy(idx_raw + (size_t)(tk * 2u + 1u) * 8u, &r1, 8u);
        }

        ERL_NIF_TERM argv[4] = { handle_term, idx_term, g_atoms.s64, g_atoms.true_atom };
        ERL_NIF_TERM res = nif_tiered_table_gather_rows(env, 4, argv);
        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        assert(enif_get_tuple(env, res, &arity, &elems) && arity == 2);
        if (enif_is_identical(elems[0], g_atoms.error)) {
            assert(enif_is_identical(elems[1], g_atoms.closed));
            break;
        }
        assert(enif_is_identical(elems[0], g_atoms.ok));
        ErlNifBinary out_bin;
        assert(enif_inspect_binary(env, elems[1], &out_bin));
        assert(out_bin.size == (size_t)n_tok * 128u * 2u);

        /* Concurrent lock-free stats read on normal-scheduler path. */
        ERL_NIF_TERM st_argv[1] = { handle_term };
        ERL_NIF_TERM st_map = nif_tiered_table_stats(env, 1, st_argv);
        ERL_NIF_TERM v_cap = 0;
        assert(enif_get_map_value(env, st_map, g_atoms.k_capacity_bytes, &v_cap));
    }

    enif_free_env(env);
    return NULL;
}

static ERL_NIF_TERM dfm_tt_make_spec_tuple(
    ErlNifEnv *env,
    const char *w_path,
    uint64_t w_off,
    const char *s_path,
    uint64_t s_off,
    const char *b_path,
    uint64_t b_off,
    uint64_t rows,
    uint32_t dim,
    uint32_t bits,
    uint32_t gs,
    ERL_NIF_TERM mode_atom,
    ERL_NIF_TERM type_atom
) {
    ERL_NIF_TERM arr[12];
    arr[0] = make_cstr_binary(env, w_path);
    arr[1] = enif_make_uint64(env, w_off);
    arr[2] = make_cstr_binary(env, s_path);
    arr[3] = enif_make_uint64(env, s_off);
    if (b_path != NULL) {
        arr[4] = make_cstr_binary(env, b_path);
        arr[5] = enif_make_uint64(env, b_off);
    } else {
        arr[4] = g_atoms.nil;
        arr[5] = g_atoms.nil;
    }
    arr[6] = enif_make_uint64(env, rows);
    arr[7] = enif_make_uint(env, dim);
    arr[8] = enif_make_uint(env, bits);
    arr[9] = enif_make_uint(env, gs);
    arr[10] = mode_atom;
    arr[11] = type_atom;
    return enif_make_tuple_from_array(env, arr, 12u);
}

static void test_tiered_table_safety(void) {
    char tmp_dir[] = "/tmp/dfm_tt_san_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);

    char data_path[512];
    char sym_path[512];
    snprintf(data_path, sizeof(data_path), "%s/table.bin", tmp_dir);
    snprintf(sym_path, sizeof(sym_path), "%s/table.sym", tmp_dir);

    /* Create a > 2 MiB backing file to force bounded 1 MiB LRU evictions across > 128 pages.
     * Table 0: 4-bit affine, dim=64, group_size=64, rows=40000 (w=1,280,000 B, s=80,000 B, b=80,000 B)
     * Table 1: 8-bit symmetric, dim=64, group_size=32, rows=16000 (w=1,024,000 B, s=64,000 B)
     * Start Table 0 at odd offset +512 to exercise page-boundary straddling & F_NOCACHE alignment.
     */
    const uint64_t t0_rows = 40000u;
    const uint64_t t0_w_off = 512u;
    const uint64_t t0_w_len = t0_rows * 32u;
    const uint64_t t0_s_off = t0_w_off + t0_w_len;
    const uint64_t t0_s_len = t0_rows * 2u;
    const uint64_t t0_b_off = t0_s_off + t0_s_len;
    const uint64_t t0_b_len = t0_rows * 2u;

    const uint64_t t1_rows = 16000u;
    const uint64_t t1_w_off = t0_b_off + t0_b_len + 17u;
    const uint64_t t1_w_len = t1_rows * 64u;
    const uint64_t t1_s_off = t1_w_off + t1_w_len;
    const uint64_t t1_s_len = t1_rows * 4u;
    const uint64_t total_file_size = t1_s_off + t1_s_len + 333u;

    uint8_t *file_buf = (uint8_t *)calloc(1, (size_t)total_file_size);
    assert(file_buf != NULL);

    /* Populate deterministic weights/scales/biases (bf16 1.0 = 0x3F80, 0.5 = 0x3F00, -1.0 = 0xBF80). */
    for (uint64_t r = 0; r < t0_rows; r++) {
        uint32_t w_pat = (uint32_t)((r & 0xFu) * 0x11111111u);
        for (uint32_t wi = 0; wi < 8u; wi++) {
            memcpy(file_buf + t0_w_off + r * 32u + wi * 4u, &w_pat, 4u);
        }
        uint16_t sc = 0x3F00u; /* 0.5 */
        uint16_t bi = 0xBF80u; /* -1.0 */
        memcpy(file_buf + t0_s_off + r * 2u, &sc, 2u);
        memcpy(file_buf + t0_b_off + r * 2u, &bi, 2u);
    }
    for (uint64_t r = 0; r < t1_rows; r++) {
        uint8_t qv = (uint8_t)(128u + (r % 17u) - 8u);
        memset(file_buf + t1_w_off + r * 64u, qv, 64u);
        uint16_t sc = 0x3E80u; /* 0.25 */
        memcpy(file_buf + t1_s_off + r * 4u, &sc, 2u);
        memcpy(file_buf + t1_s_off + r * 4u + 2u, &sc, 2u);
    }

    int fd = open(data_path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    assert(fd >= 0);
    size_t written = 0u;
    while (written < (size_t)total_file_size) {
        ssize_t nw = write(fd, file_buf + written, (size_t)total_file_size - written);
        assert(nw > 0);
        written += (size_t)nw;
    }
    assert(close(fd) == 0);
    assert(symlink(data_path, sym_path) == 0);

    ErlNifEnv *env = enif_alloc_env();
    assert(env != NULL);

    /* Symlink rejection & OOB range rejection */
    {
        ERL_NIF_TERM sym_spec = dfm_tt_make_spec_tuple(
            env, sym_path, t0_w_off, sym_path, t0_s_off, sym_path, t0_b_off,
            t0_rows, 64u, 4u, 64u, g_atoms.affine, g_atoms.bf16
        );
        ERL_NIF_TERM lst = enif_make_list_from_array(env, &sym_spec, 1u);
        ERL_NIF_TERM o_argv[3] = { lst, enif_make_uint64(env, 1u), g_atoms.true_atom };
        ERL_NIF_TERM r_sym = nif_tiered_table_open(env, 3, o_argv);
        int ar = 0;
        const ERL_NIF_TERM *el = NULL;
        assert(enif_get_tuple(env, r_sym, &ar, &el) && ar == 2);
        assert(enif_is_identical(el[0], g_atoms.error));
        assert(enif_is_identical(el[1], g_atoms.symlink_not_allowed));

        ERL_NIF_TERM oob_spec = dfm_tt_make_spec_tuple(
            env, data_path, total_file_size, data_path, t0_s_off, data_path, t0_b_off,
            10u, 64u, 4u, 64u, g_atoms.affine, g_atoms.bf16
        );
        ERL_NIF_TERM lst2 = enif_make_list_from_array(env, &oob_spec, 1u);
        ERL_NIF_TERM o2_argv[3] = { lst2, enif_make_uint64(env, 1u), g_atoms.true_atom };
        ERL_NIF_TERM r_oob = nif_tiered_table_open(env, 3, o2_argv);
        assert(enif_get_tuple(env, r_oob, &ar, &el) && ar == 2);
        assert(enif_is_identical(el[0], g_atoms.error));
        assert(enif_is_identical(el[1], g_atoms.invalid_range));
    }

    /* Open 2 tables sharing 1 deduplicated fd with 1 MiB LRU (64 pages) and verify eviction + parity vs cache_mib=0. */
    ERL_NIF_TERM specs[2];
    specs[0] = dfm_tt_make_spec_tuple(
        env, data_path, t0_w_off, data_path, t0_s_off, data_path, t0_b_off,
        t0_rows, 64u, 4u, 64u, g_atoms.affine, g_atoms.bf16
    );
    specs[1] = dfm_tt_make_spec_tuple(
        env, data_path, t1_w_off, data_path, t1_s_off, NULL, 0u,
        t1_rows, 64u, 8u, 32u, g_atoms.symmetric, g_atoms.bf16
    );
    ERL_NIF_TERM spec_list = enif_make_list_from_array(env, specs, 2u);

    ERL_NIF_TERM open_cached_argv[3] = { spec_list, enif_make_uint64(env, 1u), g_atoms.true_atom };
    ERL_NIF_TERM res_cached = nif_tiered_table_open(env, 3, open_cached_argv);
    int ar = 0;
    const ERL_NIF_TERM *el = NULL;
    assert(enif_get_tuple(env, res_cached, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_cached = el[1];

    /* Explicit {nocache, io_threads} tuple option: serial (1), parallel (8), and clamped (32 -> 16). */
    ERL_NIF_TERM opt_s1 = enif_make_tuple2(env, g_atoms.true_atom, enif_make_uint64(env, 1u));
    ERL_NIF_TERM opt_p8 = enif_make_tuple2(env, g_atoms.true_atom, enif_make_uint64(env, 8u));
    ERL_NIF_TERM opt_c32 = enif_make_tuple2(env, g_atoms.true_atom, enif_make_uint64(env, 32u));

    ERL_NIF_TERM open_s1_argv[3] = { spec_list, enif_make_uint64(env, 1u), opt_s1 };
    ERL_NIF_TERM res_s1 = nif_tiered_table_open(env, 3, open_s1_argv);
    assert(enif_get_tuple(env, res_s1, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_cached_s1 = el[1];

    ERL_NIF_TERM open_p8_argv[3] = { spec_list, enif_make_uint64(env, 1u), opt_p8 };
    ERL_NIF_TERM res_p8 = nif_tiered_table_open(env, 3, open_p8_argv);
    assert(enif_get_tuple(env, res_p8, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_cached_p8 = el[1];

    ERL_NIF_TERM open_c32_argv[3] = { spec_list, enif_make_uint64(env, 1u), opt_c32 };
    ERL_NIF_TERM res_c32 = nif_tiered_table_open(env, 3, open_c32_argv);
    assert(enif_get_tuple(env, res_c32, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_clamped = el[1];
    {
        DfmTieredTable *cl_ptr = NULL;
        assert(enif_get_resource(env, h_clamped, DFM_TIERED_TABLE_TYPE, (void **)&cl_ptr) && cl_ptr != NULL);
        assert(cl_ptr->io_threads == DFM_TT_MAX_IO_THREADS);
        assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_clamped), g_atoms.ok));
    }

    ERL_NIF_TERM open_uncached_argv[3] = { spec_list, enif_make_uint64(env, 0u), opt_p8 };
    ERL_NIF_TERM res_uncached = nif_tiered_table_open(env, 3, open_uncached_argv);
    assert(enif_get_tuple(env, res_uncached, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_uncached = el[1];

    ERL_NIF_TERM open_uncached_s1_argv[3] = { spec_list, enif_make_uint64(env, 0u), opt_s1 };
    ERL_NIF_TERM res_uncached_s1 = nif_tiered_table_open(env, 3, open_uncached_s1_argv);
    assert(enif_get_tuple(env, res_uncached_s1, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ERL_NIF_TERM h_uncached_s1 = el[1];

    /* Verify lazy zero-thread-spawn invariant on a small call (< 4 unique misses). */
    {
        ERL_NIF_TERM small_idx = 0;
        unsigned char *small_raw = enif_make_new_binary(env, 2u * 8u, &small_idx);
        assert(small_raw != NULL);
        int64_t r0 = 0, r1 = -1; /* only table 0 read -> 3 unique pages (< 4) */
        memcpy(small_raw, &r0, 8u);
        memcpy(small_raw + 8u, &r1, 8u);
        ERL_NIF_TERM sm_argv[4] = { h_cached_p8, small_idx, g_atoms.s64, g_atoms.true_atom };
        ERL_NIF_TERM sm_res = nif_tiered_table_gather_rows(env, 4, sm_argv);
        assert(enif_get_tuple(env, sm_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
        DfmTieredTable *p8_ptr = NULL;
        assert(enif_get_resource(env, h_cached_p8, DFM_TIERED_TABLE_TYPE, (void **)&p8_ptr) && p8_ptr != NULL);
        assert(p8_ptr->pool.num_workers == 0u && p8_ptr->pool.init_attempted == 0);
    }

    /* Verify fd deduplication (open_fds == 1). */
    {
        ERL_NIF_TERM st = nif_tiered_table_stats(env, 1, &h_cached);
        ERL_NIF_TERM v_fds = 0;
        ErlNifUInt64 fds_u = 0;
        assert(enif_get_map_value(env, st, g_atoms.k_open_fds, &v_fds));
        assert(enif_get_uint64(env, v_fds, &fds_u) && fds_u == 1u);
    }

    /* Sweep > 120 distinct pages to trigger heavy open-addressed hash table backward-shift eviction. */
    const uint32_t sweep_n = 160u;
    ERL_NIF_TERM idx_term = 0;
    unsigned char *idx_raw = enif_make_new_binary(env, (size_t)sweep_n * 2u * 8u, &idx_term);
    assert(idx_raw != NULL);
    for (uint32_t i = 0; i < sweep_n; i++) {
        int64_t r0 = (int64_t)((i * 241u) % t0_rows);
        int64_t r1 = (i == 5u) ? -3LL : ((i == 6u) ? (int64_t)t1_rows : (int64_t)((i * 97u) % t1_rows));
        memcpy(idx_raw + (size_t)(i * 2u) * 8u, &r0, 8u);
        memcpy(idx_raw + (size_t)(i * 2u + 1u) * 8u, &r1, 8u);
    }

    ERL_NIF_TERM g_cached_argv[4] = { h_cached, idx_term, g_atoms.s64, g_atoms.true_atom };
    ERL_NIF_TERM g_cached_res = nif_tiered_table_gather_rows(env, 4, g_cached_argv);
    assert(enif_get_tuple(env, g_cached_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ErlNifBinary out_cached;
    assert(enif_inspect_binary(env, el[1], &out_cached));

    ERL_NIF_TERM g_uncached_argv[4] = { h_uncached, idx_term, g_atoms.s64, g_atoms.true_atom };
    ERL_NIF_TERM g_uncached_res = nif_tiered_table_gather_rows(env, 4, g_uncached_argv);
    assert(enif_get_tuple(env, g_uncached_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ErlNifBinary out_uncached;
    assert(enif_inspect_binary(env, el[1], &out_uncached));

    ERL_NIF_TERM g_cached_s1_argv[4] = { h_cached_s1, idx_term, g_atoms.s64, g_atoms.true_atom };
    ERL_NIF_TERM g_cached_s1_res = nif_tiered_table_gather_rows(env, 4, g_cached_s1_argv);
    assert(enif_get_tuple(env, g_cached_s1_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ErlNifBinary out_cached_s1;
    assert(enif_inspect_binary(env, el[1], &out_cached_s1));

    ERL_NIF_TERM g_cached_p8_argv[4] = { h_cached_p8, idx_term, g_atoms.s64, g_atoms.true_atom };
    ERL_NIF_TERM g_cached_p8_res = nif_tiered_table_gather_rows(env, 4, g_cached_p8_argv);
    assert(enif_get_tuple(env, g_cached_p8_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ErlNifBinary out_cached_p8;
    assert(enif_inspect_binary(env, el[1], &out_cached_p8));

    ERL_NIF_TERM g_uncached_s1_argv[4] = { h_uncached_s1, idx_term, g_atoms.s64, g_atoms.true_atom };
    ERL_NIF_TERM g_uncached_s1_res = nif_tiered_table_gather_rows(env, 4, g_uncached_s1_argv);
    assert(enif_get_tuple(env, g_uncached_s1_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));
    ErlNifBinary out_uncached_s1;
    assert(enif_inspect_binary(env, el[1], &out_uncached_s1));

    assert(out_cached.size == (size_t)sweep_n * 128u * 2u);
    assert(out_uncached.size == out_cached.size);
    assert(out_cached_s1.size == out_cached.size);
    assert(out_cached_p8.size == out_cached.size);
    assert(out_uncached_s1.size == out_cached.size);
    assert(memcmp(out_cached.data, out_uncached.data, out_cached.size) == 0);
    assert(memcmp(out_cached.data, out_cached_s1.data, out_cached.size) == 0);
    assert(memcmp(out_cached.data, out_cached_p8.data, out_cached.size) == 0);
    assert(memcmp(out_cached.data, out_uncached_s1.data, out_cached.size) == 0);

    /* Confirm parallel worker pool spawned lazily on p8 handles (or io_uring handled Linux batching)
     * and stayed absent on s1 handles. */
    {
        DfmTieredTable *s1_ptr = NULL, *p8_ptr = NULL, *nc_p8_ptr = NULL;
        assert(enif_get_resource(env, h_cached_s1, DFM_TIERED_TABLE_TYPE, (void **)&s1_ptr) && s1_ptr != NULL);
        assert(enif_get_resource(env, h_cached_p8, DFM_TIERED_TABLE_TYPE, (void **)&p8_ptr) && p8_ptr != NULL);
        assert(enif_get_resource(env, h_uncached, DFM_TIERED_TABLE_TYPE, (void **)&nc_p8_ptr) && nc_p8_ptr != NULL);
        assert(s1_ptr->pool.num_workers == 0u);
#ifdef DFM_TT_HAS_IO_URING
        if (!p8_ptr->uring.active) {
            assert(p8_ptr->pool.num_workers == 7u);
        }
        if (!nc_p8_ptr->uring.active) {
            assert(nc_p8_ptr->pool.num_workers == 7u);
        }
#else
        assert(p8_ptr->pool.num_workers == 7u);
        assert(nc_p8_ptr->pool.num_workers == 7u);
#endif
        assert(nc_p8_ptr->bounce_pool != NULL);
    }

    /* Verify io_uring_enabled and io_uring_reads keys in stats map. */
    {
        ERL_NIF_TERM st = nif_tiered_table_stats(env, 1, &h_cached_p8);
        ERL_NIF_TERM v_en = 0, v_rd = 0;
        ErlNifUInt64 rd = 0;
        assert(enif_get_map_value(env, st, g_atoms.k_io_uring_enabled, &v_en));
        assert(enif_is_identical(v_en, g_atoms.true_atom) || enif_is_identical(v_en, g_atoms.false_atom));
        assert(enif_get_map_value(env, st, g_atoms.k_io_uring_reads, &v_rd));
        assert(enif_get_uint64(env, v_rd, &rd));
#ifdef DFM_TT_HAS_IO_URING
        if (enif_is_identical(v_en, g_atoms.true_atom)) {
            assert(rd > 0u);
        }
#else
        assert(enif_is_identical(v_en, g_atoms.false_atom));
        assert(rd == 0u);
#endif
    }

    /* Exercise tiered_table_gather_slabs and tiered_table_prefetch_slabs (including f32 + OOB + uncached parity). */
    {
        /* Table 0 has 40,000 rows -> 100 experts x 400 rows/expert (w_slab=12800 B, sb_slab=800 B). */
        const uint64_t slab_rows = 400u;
        ERL_NIF_TERM s_idx = 0;
        unsigned char *s_raw = enif_make_new_binary(env, 5u * 8u, &s_idx);
        assert(s_raw != NULL);
        int64_t eids[5] = { 0, -1, 47, 99, 100 };
        memcpy(s_raw, eids, sizeof(eids));

        ERL_NIF_TERM pf_argv[6] = {
            h_cached_p8, enif_make_uint(env, 0u), s_idx, g_atoms.s64,
            enif_make_uint64(env, slab_rows), g_atoms.true_atom
        };
        ERL_NIF_TERM pf_res = nif_tiered_table_prefetch_slabs(env, 6, pf_argv);
        assert(enif_get_tuple(env, pf_res, &ar, &el) && ar == 2 && enif_is_identical(el[0], g_atoms.ok));

        ERL_NIF_TERM gs_c_argv[6] = {
            h_cached_p8, enif_make_uint(env, 0u), s_idx, g_atoms.s64,
            enif_make_uint64(env, slab_rows), g_atoms.true_atom
        };
        ERL_NIF_TERM gs_u_argv[6] = {
            h_uncached, enif_make_uint(env, 0u), s_idx, g_atoms.s64,
            enif_make_uint64(env, slab_rows), g_atoms.true_atom
        };
        ERL_NIF_TERM gs_c = nif_tiered_table_gather_slabs(env, 6, gs_c_argv);
        ERL_NIF_TERM gs_u = nif_tiered_table_gather_slabs(env, 6, gs_u_argv);
        const ERL_NIF_TERM *c_el = NULL, *u_el = NULL;
        const ERL_NIF_TERM *c_tr = NULL, *u_tr = NULL;
        int c_ar = 0, u_ar = 0;
        assert(enif_get_tuple(env, gs_c, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
        assert(enif_get_tuple(env, gs_u, &u_ar, &u_el) && u_ar == 2 && enif_is_identical(u_el[0], g_atoms.ok));
        assert(enif_get_tuple(env, c_el[1], &c_ar, &c_tr) && c_ar == 3);
        assert(enif_get_tuple(env, u_el[1], &u_ar, &u_tr) && u_ar == 3);
        for (int ci = 0; ci < 3; ci++) {
            ErlNifBinary cb, ub;
            assert(enif_inspect_binary(env, c_tr[ci], &cb) && enif_inspect_binary(env, u_tr[ci], &ub));
            assert(cb.size == ub.size && memcmp(cb.data, ub.data, cb.size) == 0);
        }
        /* Symmetric table 1 (16,000 rows -> 64 experts x 250 rows): biases must be nil. */
        ERL_NIF_TERM gs_sym_argv[6] = {
            h_cached_p8, enif_make_uint(env, 1u), s_idx, g_atoms.s64,
            enif_make_uint64(env, 250u), g_atoms.true_atom
        };
        ERL_NIF_TERM gs_sym = nif_tiered_table_gather_slabs(env, 6, gs_sym_argv);
        assert(enif_get_tuple(env, gs_sym, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
        assert(enif_get_tuple(env, c_el[1], &c_ar, &c_tr) && c_ar == 3 && enif_is_identical(c_tr[2], g_atoms.nil));

        /* Exercise classify_slabs + direct-to-GPU async slab gather + shared event signaling under ASan/TSan. */
        {
            ErlNifEnv *ga_env = enif_alloc_env();
            assert(ga_env != NULL);
            DfmGpuDevice *mock_dev = (DfmGpuDevice *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuDevice));
            assert(mock_dev != NULL);
            memset(mock_dev, 0, sizeof(*mock_dev));
            assert(pthread_mutex_init(&mock_dev->retire_lock, NULL) == 0);
            assert(pthread_mutex_init(&mock_dev->pool_lock, NULL) == 0);
            assert(pthread_mutex_init(&mock_dev->stream_init_lock, NULL) == 0);
            mock_dev->locks_initialized = 1;
            ERL_NIF_TERM mock_dev_term = enif_make_resource(ga_env, mock_dev);
            enif_release_resource(mock_dev);

            ERL_NIF_TERM ev_res = nif_gpu_event_create(ga_env, 1, &mock_dev_term);
            assert(enif_get_tuple(ga_env, ev_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            ERL_NIF_TERM ev_term = c_el[1];
            ErlNifUInt64 ev_val0 = 99u;
            assert(enif_get_uint64(ga_env, nif_gpu_event_value(ga_env, 1, &ev_term), &ev_val0) && ev_val0 == 0u);

            ERL_NIF_TERM tbl_bin_t = 0, rows_bin_t = 0;
            unsigned char *tb = enif_make_new_binary(ga_env, 4u, &tbl_bin_t);
            unsigned char *rb = enif_make_new_binary(ga_env, 8u, &rows_bin_t);
            uint32_t t0_id = 0u;
            uint64_t t0_sr = slab_rows;
            memcpy(tb, &t0_id, 4u);
            memcpy(rb, &t0_sr, 8u);

            ERL_NIF_TERM cls_argv[4] = { h_cached_p8, tbl_bin_t, s_idx, rows_bin_t };
            ERL_NIF_TERM cls_res = nif_tiered_table_classify_slabs(ga_env, 4, cls_argv);
            assert(enif_get_tuple(ga_env, cls_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            ErlNifBinary mask_b;
            assert(enif_inspect_binary(ga_env, c_el[1], &mask_b) && mask_b.size == 5u);
            assert(mask_b.data[1] == 1u && mask_b.data[4] == 1u); /* OOB sentinels classified resident */

            /* Allocate 3 page-aligned mock unified DfmGpuBufs for table 0 (w, s, b). */
            const size_t w_sz = 5u * (size_t)slab_rows * 32u;
            const size_t sb_sz = 5u * (size_t)slab_rows * 2u;
            void *w_mem = NULL, *s_mem = NULL, *b_mem = NULL;
            assert(posix_memalign(&w_mem, 16384u, (w_sz + 16383u) & ~16383u) == 0);
            assert(posix_memalign(&s_mem, 16384u, (sb_sz + 16383u) & ~16383u) == 0);
            assert(posix_memalign(&b_mem, 16384u, (sb_sz + 16383u) & ~16383u) == 0);
            memset(w_mem, 0, w_sz);
            memset(s_mem, 0, sb_sz);
            memset(b_mem, 0, sb_sz);

            DfmGpuBacking bk_w = { .dev = mock_dev, .host_mem = w_mem, .alloc_bytes = (int64_t)w_sz, .origin = DFM_BACKING_OWNED, .writable = 1 };
            DfmGpuBacking bk_s = { .dev = mock_dev, .host_mem = s_mem, .alloc_bytes = (int64_t)sb_sz, .origin = DFM_BACKING_OWNED, .writable = 1 };
            DfmGpuBacking bk_b = { .dev = mock_dev, .host_mem = b_mem, .alloc_bytes = (int64_t)sb_sz, .origin = DFM_BACKING_OWNED, .writable = 1 };
            atomic_init(&bk_w.refcount, 1);
            atomic_init(&bk_s.refcount, 1);
            atomic_init(&bk_b.refcount, 1);

            DfmGpuBuf *gb_w = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
            DfmGpuBuf *gb_s = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
            DfmGpuBuf *gb_b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
            assert(gb_w && gb_s && gb_b);
            memset(gb_w, 0, sizeof(*gb_w));
            memset(gb_s, 0, sizeof(*gb_s));
            memset(gb_b, 0, sizeof(*gb_b));
            gb_w->dev = mock_dev; gb_w->backing = &bk_w; gb_w->nbytes = (int64_t)w_sz;
            gb_s->dev = mock_dev; gb_s->backing = &bk_s; gb_s->nbytes = (int64_t)sb_sz;
            gb_b->dev = mock_dev; gb_b->backing = &bk_b; gb_b->nbytes = (int64_t)sb_sz;
            ERL_NIF_TERM tw = enif_make_resource(ga_env, gb_w); enif_release_resource(gb_w);
            ERL_NIF_TERM ts_t = enif_make_resource(ga_env, gb_s); enif_release_resource(gb_s);
            ERL_NIF_TERM tb_t = enif_make_resource(ga_env, gb_b); enif_release_resource(gb_b);
            ERL_NIF_TERM dst_tup = enif_make_tuple3(ga_env, tw, ts_t, tb_t);
            ERL_NIF_TERM dst_list = enif_make_list_from_array(ga_env, &dst_tup, 1u);

            ERL_NIF_TERM ga_argv[7] = {
                h_uncached, tbl_bin_t, s_idx, rows_bin_t, dst_list, ev_term, enif_make_uint64(ga_env, 7u)
            };
            ERL_NIF_TERM ga_res = nif_tiered_table_gather_slabs_gpu_async(ga_env, 7, ga_argv);
            assert(enif_get_tuple(ga_env, ga_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            ERL_NIF_TERM tk_term = c_el[1];
            assert(enif_is_identical(nif_tiered_table_async_wait(ga_env, 1, &tk_term), g_atoms.ok));
            assert(enif_is_identical(nif_tiered_table_async_done(ga_env, 1, &tk_term), g_atoms.true_atom));
            ErlNifUInt64 ev_val1 = 0u;
            assert(enif_get_uint64(ga_env, nif_gpu_event_value(ga_env, 1, &ev_term), &ev_val1) && ev_val1 == 7u);

            /* Verify exact bitwise match against synchronous tiered_table_gather_slabs output. */
            assert(enif_get_tuple(env, gs_u, &u_ar, &u_el) && u_ar == 2);
            assert(enif_get_tuple(env, u_el[1], &u_ar, &u_tr) && u_ar == 3);
            ErlNifBinary ref_w, ref_s, ref_b;
            assert(enif_inspect_binary(env, u_tr[0], &ref_w));
            assert(enif_inspect_binary(env, u_tr[1], &ref_s));
            assert(enif_inspect_binary(env, u_tr[2], &ref_b));
            assert(ref_w.size == w_sz && memcmp(w_mem, ref_w.data, w_sz) == 0);
            assert(ref_s.size == sb_sz && memcmp(s_mem, ref_s.data, sb_sz) == 0);
            assert(ref_b.size == sb_sz && memcmp(b_mem, ref_b.data, sb_sz) == 0);

            /* Exercise inline fallback (!queued when pool failed to spawn) + concurrent close race. */
            {
                ERL_NIF_TERM opt_inline = enif_make_tuple2(ga_env, g_atoms.true_atom, enif_make_uint64(ga_env, 1u));
                ERL_NIF_TERM inline_argv[3] = { spec_list, enif_make_uint64(ga_env, 0u), opt_inline };
                ERL_NIF_TERM inline_res = nif_tiered_table_open(ga_env, 3, inline_argv);
                assert(enif_get_tuple(ga_env, inline_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
                ERL_NIF_TERM h_inline = c_el[1];
                DfmTieredTable *inline_ptr = NULL;
                assert(enif_get_resource(ga_env, h_inline, DFM_TIERED_TABLE_TYPE, (void **)&inline_ptr) && inline_ptr != NULL);
                /* Simulate worker pool creation failure so gather_slabs_gpu_async runs inline fallback. */
                inline_ptr->pool.init_attempted = 1;
                inline_ptr->pool.num_workers = 0u;

                memset(w_mem, 0, w_sz);
                memset(s_mem, 0, sb_sz);
                memset(b_mem, 0, sb_sz);

                ERL_NIF_TERM ga_in_argv[7] = {
                    h_inline, tbl_bin_t, s_idx, rows_bin_t, dst_list, ev_term, enif_make_uint64(ga_env, 11u)
                };
                ERL_NIF_TERM ga_in_res = nif_tiered_table_gather_slabs_gpu_async(ga_env, 7, ga_in_argv);
                assert(enif_get_tuple(ga_env, ga_in_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
                ERL_NIF_TERM tk_in = c_el[1];
                assert(enif_is_identical(nif_tiered_table_async_done(ga_env, 1, &tk_in), g_atoms.true_atom));
                assert(enif_is_identical(nif_tiered_table_async_wait(ga_env, 1, &tk_in), g_atoms.ok));
                assert(inline_ptr->inline_async_inflight == 0u);
                ErlNifUInt64 ev_val2 = 0u;
                assert(enif_get_uint64(ga_env, nif_gpu_event_value(ga_env, 1, &ev_term), &ev_val2) && ev_val2 == 11u);
                assert(memcmp(w_mem, ref_w.data, w_sz) == 0);
                assert(memcmp(s_mem, ref_s.data, sb_sz) == 0);
                assert(memcmp(b_mem, ref_b.data, sb_sz) == 0);

                assert(enif_is_identical(nif_tiered_table_close(ga_env, 1, &h_inline), g_atoms.ok));
                ERL_NIF_TERM closed_res = nif_tiered_table_gather_slabs_gpu_async(ga_env, 7, ga_in_argv);
                assert(enif_get_tuple(ga_env, closed_res, &c_ar, &c_el) && c_ar == 2 &&
                       enif_is_identical(c_el[0], g_atoms.error) && enif_is_identical(c_el[1], g_atoms.closed));
            }

            /* Mark mock bufs deallocated before freeing ga_env so ticket dtor unpins backings cleanly. */
            gb_w->deallocated = 1; gb_w->backing = NULL; gb_w->dev = NULL;
            gb_s->deallocated = 1; gb_s->backing = NULL; gb_s->dev = NULL;
            gb_b->deallocated = 1; gb_b->backing = NULL; gb_b->dev = NULL;
            enif_free_env(ga_env);
            assert(atomic_load_explicit(&bk_w.refcount, memory_order_acquire) == 1);
            assert(atomic_load_explicit(&bk_s.refcount, memory_order_acquire) == 1);
            assert(atomic_load_explicit(&bk_b.refcount, memory_order_acquire) == 1);
            free(w_mem);
            free(s_mem);
            free(b_mem);
        }

        /* Verify W3/W6 packed row width checks, raw slab gather, and gather_rows rejection. */
        {
            uint32_t rw = 0u;
            assert(dfm_tt_packed_row_bytes(128u, 3u, &rw) && rw == 48u);
            assert(dfm_tt_packed_row_bytes(128u, 6u, &rw) && rw == 96u);
            assert(dfm_tt_packed_row_bytes(128u, 4u, &rw) && rw == 64u);
            assert(dfm_tt_packed_row_bytes(128u, 8u, &rw) && rw == 128u);
            assert(!dfm_tt_packed_row_bytes(48u, 3u, &rw));
            assert(!dfm_tt_packed_row_bytes(48u, 6u, &rw));
            assert(!dfm_tt_packed_row_bytes(128u, 5u, &rw));

            ERL_NIF_TERM w3_specs[2];
            w3_specs[0] = dfm_tt_make_spec_tuple(
                env, data_path, 512u, data_path, 512u + 32u * 48u, data_path, 512u + 32u * 48u + 32u * 2u,
                32u, 128u, 3u, 128u, g_atoms.affine, g_atoms.bf16
            );
            w3_specs[1] = dfm_tt_make_spec_tuple(
                env, data_path, 4096u, data_path, 4096u + 32u * 96u, NULL, 0u,
                32u, 128u, 6u, 64u, g_atoms.symmetric, g_atoms.bf16
            );
            ERL_NIF_TERM w3_list = enif_make_list_from_array(env, w3_specs, 2u);
            ERL_NIF_TERM w3_open_argv[3] = { w3_list, enif_make_uint64(env, 1u), g_atoms.true_atom };
            ERL_NIF_TERM w3_open_res = nif_tiered_table_open(env, 3, w3_open_argv);
            assert(enif_get_tuple(env, w3_open_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            ERL_NIF_TERM h_w36 = c_el[1];

            /* gather_rows MUST reject 3/6-bit tables cleanly with {:error, :unsupported_dtype}. */
            ERL_NIF_TERM row_idx_t = 0;
            unsigned char *ri = enif_make_new_binary(env, 2u * 8u, &row_idx_t);
            memset(ri, 0, 16u);
            ERL_NIF_TERM gr_argv[4] = { h_w36, row_idx_t, g_atoms.s64, g_atoms.true_atom };
            ERL_NIF_TERM gr_res = nif_tiered_table_gather_rows(env, 4, gr_argv);
            assert(enif_get_tuple(env, gr_res, &c_ar, &c_el) && c_ar == 2 &&
                   enif_is_identical(c_el[0], g_atoms.error) && enif_is_identical(c_el[1], g_atoms.unsupported_dtype));

            /* Raw slab gather succeeds with exact byte widths for W3 (48 B/row) & W6 (96 B/row). */
            ERL_NIF_TERM one_eid = 0;
            unsigned char *oe = enif_make_new_binary(env, 8u, &one_eid);
            int64_t eid1 = 1;
            memcpy(oe, &eid1, 8u);
            ERL_NIF_TERM gs3_argv[6] = {
                h_w36, enif_make_uint(env, 0u), one_eid, g_atoms.s64,
                enif_make_uint64(env, 8u), g_atoms.true_atom
            };
            ERL_NIF_TERM gs3_res = nif_tiered_table_gather_slabs(env, 6, gs3_argv);
            assert(enif_get_tuple(env, gs3_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            assert(enif_get_tuple(env, c_el[1], &c_ar, &c_tr) && c_ar == 3);
            ErlNifBinary w3_out;
            assert(enif_inspect_binary(env, c_tr[0], &w3_out) && w3_out.size == 8u * 48u);
            assert(memcmp(w3_out.data, file_buf + 512u + 8u * 48u, 8u * 48u) == 0);

            ERL_NIF_TERM gs6_argv[6] = {
                h_w36, enif_make_uint(env, 1u), one_eid, g_atoms.s64,
                enif_make_uint64(env, 8u), g_atoms.true_atom
            };
            ERL_NIF_TERM gs6_res = nif_tiered_table_gather_slabs(env, 6, gs6_argv);
            assert(enif_get_tuple(env, gs6_res, &c_ar, &c_el) && c_ar == 2 && enif_is_identical(c_el[0], g_atoms.ok));
            assert(enif_get_tuple(env, c_el[1], &c_ar, &c_tr) && c_ar == 3 && enif_is_identical(c_tr[2], g_atoms.nil));
            ErlNifBinary w6_out;
            assert(enif_inspect_binary(env, c_tr[0], &w6_out) && w6_out.size == 8u * 96u);
            assert(memcmp(w6_out.data, file_buf + 4096u + 8u * 96u, 8u * 96u) == 0);

            assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_w36), g_atoms.ok));
        }

        /* Verify DirtyIO scheduler flags on async/classify slab NIF entries. */
        {
            int found_cls = 0, found_ga = 0, found_done = 0, found_wait = 0;
            size_t n_funcs = sizeof(nif_funcs) / sizeof(nif_funcs[0]);
            for (size_t fi = 0u; fi < n_funcs; fi++) {
                if (strcmp(nif_funcs[fi].name, "tiered_table_classify_slabs") == 0) {
                    assert(nif_funcs[fi].flags == ERL_NIF_DIRTY_JOB_IO_BOUND);
                    found_cls = 1;
                } else if (strcmp(nif_funcs[fi].name, "tiered_table_gather_slabs_gpu_async") == 0) {
                    assert(nif_funcs[fi].flags == ERL_NIF_DIRTY_JOB_IO_BOUND);
                    found_ga = 1;
                } else if (strcmp(nif_funcs[fi].name, "tiered_table_async_done") == 0) {
                    assert(nif_funcs[fi].flags == 0u);
                    found_done = 1;
                } else if (strcmp(nif_funcs[fi].name, "tiered_table_async_wait") == 0) {
                    assert(nif_funcs[fi].flags == ERL_NIF_DIRTY_JOB_IO_BOUND);
                    found_wait = 1;
                }
            }
            assert(found_cls && found_ga && found_done && found_wait);
        }
    }

    assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_cached_s1), g_atoms.ok));
    assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_uncached_s1), g_atoms.ok));
    /* Leave h_cached_p8 and h_uncached unclosed with live worker pools so GC dtor teardown is verified. */

    /* Verify cache_bytes strictly capped at 1 MiB capacity after heavy eviction. */
    {
        ERL_NIF_TERM st = nif_tiered_table_stats(env, 1, &h_cached);
        ERL_NIF_TERM v_cb = 0, v_cap = 0, v_miss = 0;
        ErlNifUInt64 cb = 0, cap = 0, miss = 0;
        assert(enif_get_map_value(env, st, g_atoms.k_cache_bytes, &v_cb) && enif_get_uint64(env, v_cb, &cb));
        assert(enif_get_map_value(env, st, g_atoms.k_capacity_bytes, &v_cap) && enif_get_uint64(env, v_cap, &cap));
        assert(enif_get_map_value(env, st, g_atoms.k_misses, &v_miss) && enif_get_uint64(env, v_miss, &miss));
        assert(cap == 1024ULL * 1024ULL);
        assert(cb == cap);
        assert(miss > 64u);
    }

    /* Concurrent multithreaded gather + lock-free stats + close race under TSan. */
    {
        DfmTieredTable *tbl_ptr = NULL;
        assert(enif_get_resource(env, h_cached, DFM_TIERED_TABLE_TYPE, (void **)&tbl_ptr) && tbl_ptr != NULL);
        _Atomic int stop_flag = 0;
        pthread_t ths[4];
        DfmTtWorkerArg wargs[4];
        for (int i = 0; i < 4; i++) {
            wargs[i].tbl = tbl_ptr;
            wargs[i].rows = (uint32_t)t1_rows;
            wargs[i].worker_id = i;
            wargs[i].stop_flag = &stop_flag;
            assert(pthread_create(&ths[i], NULL, dfm_tt_concurrent_gather_worker, &wargs[i]) == 0);
        }
        /* Let workers race briefly, then close while active. */
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 2000000L };
        nanosleep(&ts, NULL);
        assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_cached), g_atoms.ok));
        /* Idempotent second close. */
        assert(enif_is_identical(nif_tiered_table_close(env, 1, &h_cached), g_atoms.ok));
        for (int i = 0; i < 4; i++) {
            assert(pthread_join(ths[i], NULL) == 0);
        }

        /* Post-close gather returns {:error, :closed} and stats report 0 fds & 0 cache_bytes. */
        ERL_NIF_TERM post_res = nif_tiered_table_gather_rows(env, 4, g_cached_argv);
        assert(enif_get_tuple(env, post_res, &ar, &el) && ar == 2);
        assert(enif_is_identical(el[0], g_atoms.error) && enif_is_identical(el[1], g_atoms.closed));

        ERL_NIF_TERM st_closed = nif_tiered_table_stats(env, 1, &h_cached);
        ERL_NIF_TERM v_fds = 0, v_cb = 0;
        ErlNifUInt64 fds_u = 99u, cb_u = 99u;
        assert(enif_get_map_value(env, st_closed, g_atoms.k_open_fds, &v_fds) && enif_get_uint64(env, v_fds, &fds_u));
        assert(enif_get_map_value(env, st_closed, g_atoms.k_cache_bytes, &v_cb) && enif_get_uint64(env, v_cb, &cb_u));
        assert(fds_u == 0u && cb_u == 0u);
    }

    /* Release unclosed handle purely through env GC dtor to confirm 0 leaks. */
    enif_free_env(env);
    free(file_buf);
    unlink(sym_path);
    unlink(data_path);
    rmdir(tmp_dir);
    printf("PASS: test_tiered_table_safety\n");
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
    test_metal4_bridge_queue_and_lifecycle_safety();
    test_cuda_uma_without_host_wrap();
    test_metal_host_wrap_probe();
    test_metal4_jit_compile_and_lifecycle_safety();
    test_persistent_weight_and_file_loader_safety();
    test_tiered_table_safety();

    printf("ALL 13 DFM NIF SAFETY TESTS PASSED\n");
    return 0;
}
