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
static _Atomic uint64_t g_mock_buf_destroys = 0;
static _Atomic uint64_t g_mock_host_buf_destroys = 0;
static _Atomic uint64_t g_mock_off_worker_destroys = 0;
static _Atomic int g_mock_check_worker_tid = 0;
static _Atomic int g_mock_fail_ctx_create = 0;
static _Atomic int g_mock_fail_ctx_sync = 0;
static pthread_t g_mock_expected_worker_tid;

static pthread_mutex_t g_stall_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stall_cond = PTHREAD_COND_INITIALIZER;
static int g_stall_active = 0;
static int g_stall_entered = 0;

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
    (void)ctx;
    if (atomic_load_explicit(&g_mock_fail_ctx_sync, memory_order_acquire) != 0) {
        return -7;
    }
    pthread_mutex_lock(&g_stall_lock);
    if (g_stall_active) {
        g_stall_entered = 1;
        pthread_cond_broadcast(&g_stall_cond);
        while (g_stall_active) {
            pthread_cond_wait(&g_stall_cond, &g_stall_lock);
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
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static uint64_t mock_buf_wrap_host(uint64_t ctx, uint64_t ptr, int64_t nbytes) {
    (void)ctx; (void)ptr; (void)nbytes;
    return atomic_fetch_add_explicit(&g_mock_next_buf, 1, memory_order_relaxed);
}

static int32_t mock_buf_destroy(uint64_t addr) {
    (void)addr;
    if (atomic_load_explicit(&g_mock_check_worker_tid, memory_order_acquire) != 0) {
        if (!pthread_equal(pthread_self(), g_mock_expected_worker_tid)) {
            atomic_fetch_add_explicit(&g_mock_off_worker_destroys, 1, memory_order_relaxed);
        }
    }
    atomic_fetch_add_explicit(&g_mock_buf_destroys, 1, memory_order_relaxed);
    return 0;
}

static int32_t mock_host_buf_destroy(uint64_t hbuf_addr) {
    (void)hbuf_addr;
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
    return 0;
}

static DfmGpuDevice *make_mock_device(int pinned_mode, int max_streams) {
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
    d->buf_destroy = mock_buf_destroy;
    d->host_buf_destroy = mock_host_buf_destroy;
    d->device_id = 0;
    d->unified_mem = 1;
    d->use_metal_slabs = 0;
    d->page_size = 4096;
    d->max_streams = max_streams;
    snprintf(d->device_name, sizeof(d->device_name), "MockGPU");
    snprintf(d->device_api, sizeof(d->device_api), "cuda");
    d->empty_buf_addr = mock_buf_alloc(0, 1);
    atomic_init(&d->num_streams, 0);
    atomic_init(&d->pooled_bytes_atomic, 0);
    atomic_init(&d->memory_limit, 0);
    atomic_init(&d->cache_limit, 0);
    atomic_init(&d->pool_needs_trim, 0);
    atomic_init(&d->live_bytes, 0);
    atomic_init(&d->inflight_upload_bytes, 0);
    atomic_init(&d->retired_bytes, 0);
    atomic_init(&d->pending_retire_bytes, 0);
    atomic_init(&d->scratch_bytes, 0);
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

    /* Case E: Tight memory_limit with retired DLPack-wrapped owned backing avoids soft OOM. */
    submit_inline_sync(d, s0);
    flush_pool(d);
    assert(tracked_total_bytes(d) == 0);
    atomic_store_explicit(&d->memory_limit, 4096, memory_order_relaxed);
    DfmGpuBacking *owned_a = make_backing(d, mock_buf_alloc(0, 4096), malloc(4096), NULL, 4096, -1, 0);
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

/* ---------------- Test 2: DirtyCpu pre-alloc OOM + legacy ABI-11 deferred drain ---------------- */

static void test_dirty_cpu_prealloc_oom_and_legacy_deferred_drain(void) {
    /* Subtest 2A: nif_gpu_from_binary_dirty_cpu pre-allocates before popping from d->pool. */
    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    atomic_store_explicit(&d->cache_limit, 64 * 1024 * 1024, memory_order_relaxed);

    int64_t ab = quantize_alloc_bytes(d, 4096);
    void *pooled_host = malloc((size_t)ab);
    assert(pooled_host != NULL);
    uint64_t pooled_addr = mock_buf_alloc(0, ab);
    pool_push_idle(d, pooled_addr, pooled_host, NULL, ab);
    assert(d->pool_count == 1 && d->pool_bytes == ab);

    ErlNifEnv *env = enif_alloc_env();
    unsigned char src_bytes[4096];
    for (size_t i = 0; i < sizeof(src_bytes); i++) src_bytes[i] = (unsigned char)(i & 0xFF);
    ERL_NIF_TERM dev_t = enif_make_resource(env, d);
    ERL_NIF_TERM bin_t = make_test_bin_bytes(env, src_bytes, sizeof(src_bytes));
    ERL_NIF_TERM argv[3] = { dev_t, bin_t, mock_term(&g_mock_ref_node) };

    /* 2A-1: Fail malloc(DfmGpuBacking) -> pool buffer untouched, zero byte drift. */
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

    /* Subtest 2B: Legacy ABI-11 hot-upgrade drain of deferred_inline + deferred_bufs + pool_needs_trim. */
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
    }
    for (int i = 0; i < 4; i++) {
        DfmDeferredBuf *nb = (DfmDeferredBuf *)malloc(sizeof(DfmDeferredBuf));
        nb->buf_addr = mock_buf_alloc(0, 4096);
        nb->host_mem = malloc(4096);
        nb->slab = NULL;
        nb->alloc_bytes = 4096;
        nb->next = d2->deferred_bufs;
        d2->deferred_bufs = nb;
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
    pool_push_idle(d3, 0, sl->base_host, sl, 4096);
    assert(d3->slab_count == 0 && d3->slabs == NULL);
    destroy_mock_device(d3);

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
        assert(verify_macho_cmds(&bad_hdr, cmds_buf) == 0);
        /* 4-byte-only cmdsize alignment on 64-bit Mach-O -> MUST reject. */
        bad_hdr.sizeofcmds = 12;
        lc.cmdsize = 12;
        memcpy(cmds_buf, &lc, sizeof(lc));
        assert(verify_macho_cmds(&bad_hdr, cmds_buf) == 0);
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
            saw_oom++;
        } else {
            int got_inner = enif_get_tuple(env, elems[1], &inner_arity, &inner);
            assert(got_inner && inner_arity == 2);
            assert(enif_is_identical(inner[0], g_atoms.dlopen_failed));
            assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
            assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
            assert(rt->lib_count == 1);
            assert(rt->sha != NULL && memcmp(rt->sha, sha1, 64) == 0);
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

    /* Subtest 5C: Multi-stream dfm_gpu_ctx_dtor waits on all streams before freeing any stream. */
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
    /* Releasing last ref invokes dfm_gpu_ctx_dtor directly across both live streams. */
    enif_release_resource(dm);

    printf("PASS: test_teardown_and_atexit_drain_safety\n");
}

/* ---------------- Test 6: Failed gpu_sync_stream never frees/pools in-flight buffers ---------------- */

static void test_failed_gpu_sync_quarantines_inflight_buffers(void) {
    DfmGpuDevice *d = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    DfmGpuStream *s0 = d->streams[0];

    /* 6A: free_scratch_stream refuses to destroy scratch when gpu_sync_stream fails. */
    s0->scratch_addr = mock_buf_alloc(0, 4096);
    s0->scratch_bytes = 4096;
    atomic_store_explicit(&s0->scratch_bytes_atomic, 4096, memory_order_relaxed);
    atomic_store_explicit(&d->scratch_bytes, 4096, memory_order_relaxed);
    atomic_store_explicit(&s0->submitted_seq, 5, memory_order_relaxed);
    atomic_store_explicit(&s0->completed_seq, 4, memory_order_relaxed);

    uint64_t bd_before = atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    int frc = free_scratch_stream(s0);
    assert(frc == -1);
    assert(s0->scratch_addr != 0 && s0->scratch_bytes == 4096);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 0, memory_order_release);
    frc = free_scratch_stream(s0);
    assert(frc == 0 && s0->scratch_addr == 0 && s0->scratch_bytes == 0);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == bd_before + 1);

    /* 6B: free_pinned_staging_stream refuses to destroy staging buffers on sync failure. */
    s0->stage_bufs[0] = mock_buf_alloc(0, 4096);
    s0->stage_bufs[1] = mock_buf_alloc(0, 4096);
    s0->stage_cap = 4096;
    atomic_store_explicit(&s0->submitted_seq, 6, memory_order_relaxed);
    atomic_store_explicit(&s0->completed_seq, 5, memory_order_relaxed);

    uint64_t hbd_before = atomic_load_explicit(&g_mock_host_buf_destroys, memory_order_relaxed);
    atomic_store_explicit(&g_mock_fail_ctx_sync, 1, memory_order_release);
    frc = free_pinned_staging_stream(s0);
    assert(frc == -1);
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
    printf("PASS: test_failed_gpu_sync_quarantines_inflight_buffers\n");
}

/* ---------------- Test 7: DFM_CAP_CLAIMING_STRIDED_CPU state isolation ---------------- */

static _Atomic int g_dlpack_test_deleters = 0;

static void counting_dlpack_deleter(DLManagedTensor *self) {
    atomic_fetch_add_explicit(&g_dlpack_test_deleters, 1, memory_order_relaxed);
    free(self);
}

static void test_dlpack_claiming_strided_cpu_isolation(void) {
    atomic_store_explicit(&g_dlpack_test_deleters, 0, memory_order_relaxed);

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

    /* Release GPU claim, then run real strided-CPU claim -> commit cycle. */
    atomic_store_explicit(&cap->state, 0u, memory_order_release);
    ERL_NIF_TERM c_argv[2] = { cap_t, g_atoms.false_atom };
    ERL_NIF_TERM cres = nif_dlpack_claim_copy_strided_cpu(env, 2, c_argv);
    got_tpl = enif_get_tuple(env, cres, &arity, &elems);
    assert(got_tpl && arity == 5 && enif_is_identical(elems[0], g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CLAIMING_STRIDED_CPU);

    ErlNifBinary out_bin;
    int got_bin = enif_inspect_binary(env, elems[1], &out_bin);
    assert(got_bin && out_bin.size == 4 * sizeof(float));
    float expected[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    assert(memcmp(out_bin.data, expected, sizeof(expected)) == 0);

    ERL_NIF_TERM fin_res = nif_dlpack_finish_claimed(env, 3, f_commit);
    assert(enif_is_identical(fin_res, g_atoms.ok));
    assert(atomic_load_explicit(&cap->state, memory_order_acquire) == DFM_CAP_CONSUMED);
    assert(cap->ptr == NULL);
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 1);

    enif_free_env(env);
    enif_release_resource(cap);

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
    assert(atomic_load_explicit(&g_dlpack_test_deleters, memory_order_relaxed) == 2);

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
