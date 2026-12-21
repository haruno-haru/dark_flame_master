/*
 * Standalone C11 sanitizer harness for c_src/dfm_nif.c safety invariants.
 *
 * Build & run with Clang ASan+UBSan and TSan:
 *   clang -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
 *     -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
 *     -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c -o /tmp/dfm_safety_asan -lpthread -ldl
 *   clang -std=gnu11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-function \
 *     -O1 -g -fno-omit-frame-pointer -fsanitize=thread \
 *     -DDFM_NIF_TEST_HARNESS -Itest/c_src test/c_src/dfm_nif_safety_test.c -o /tmp/dfm_safety_tsan -lpthread -ldl
 */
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

/* ---------------- Mock GPU Runtime ---------------- */

static _Atomic uint64_t g_mock_next_ctx = 1000;
static _Atomic uint64_t g_mock_next_buf = 10000;
static _Atomic uint64_t g_mock_ctx_creates = 0;
static _Atomic uint64_t g_mock_ctx_destroys = 0;
static _Atomic uint64_t g_mock_buf_destroys = 0;
static _Atomic uint64_t g_mock_off_worker_destroys = 0;
static _Atomic int g_mock_check_worker_tid = 0;
static pthread_t g_mock_expected_worker_tid;

static pthread_mutex_t g_stall_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_stall_cond = PTHREAD_COND_INITIALIZER;
static int g_stall_active = 0;
static int g_stall_entered = 0;

static uint64_t mock_ctx_create(int32_t dev_id) {
    (void)dev_id;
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
    assert(pthread_mutex_init(&d->pool_lock, NULL) == 0);
    assert(pthread_mutex_init(&d->retire_lock, NULL) == 0);
    assert(pthread_mutex_init(&d->stream_init_lock, NULL) == 0);
    d->locks_initialized = 1;
    d->ctx_create = mock_ctx_create;
    d->ctx_destroy = mock_ctx_destroy;
    d->ctx_sync = mock_ctx_sync;
    d->mem_info = mock_mem_info;
    d->buf_alloc = mock_buf_alloc;
    d->buf_wrap_host = mock_buf_wrap_host;
    d->buf_destroy = mock_buf_destroy;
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
    assert(dfm_gpu_stream_start(s0) == 0);
    d->streams[0] = s0;
    atomic_store_explicit(&d->num_streams, 1, memory_order_release);
    return d;
}

static void destroy_mock_device(DfmGpuDevice *d) {
    assert(dfm_gpu_test_teardown_device(d) == 0);
    enif_release_resource(d);
}

/* ---------------- Test 1: Unpinned inline fallback + reentrant DLPack deleter ---------------- */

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
    assert(ctx1.calls == 1 && ctx1.inline_lock_was_free == 1);
    assert(ctx2.calls == 1 && ctx2.inline_lock_was_free == 1);
    assert(atomic_load_explicit(&d->retired_bytes, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&d->pending_retire_bytes, memory_order_relaxed) == 0);
    enif_free_env(env);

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
    assert(enif_get_tuple(ienv, irep, &arity, &elems) && arity == 2 && enif_is_identical(elems[0], g_atoms.ok));
    assert(ctx3.calls == 1 && ctx3.inline_lock_was_free == 1);
    enif_free_env(ienv);
    enif_release_resource(k);

    destroy_mock_device(d);
    printf("PASS: test_inline_fallback_dlpack_no_lock_deadlock\n");
}

/* ---------------- Test 2: pool_return_from_non_worker OOM > 16 inline slots ---------------- */

typedef struct {
    DfmGpuDevice *dev;
    int count;
} OomReturnWorkerArg;

static void *oom_return_thread(void *arg) {
    OomReturnWorkerArg *a = (OomReturnWorkerArg *)arg;
    for (int i = 0; i < a->count; i++) {
        uint64_t addr = mock_buf_alloc(0, 4096);
        void *hmem = malloc(4096);
        g_tls_alloc_fail_mode = 1; /* Force realloc AND malloc(DfmDeferredBuf) to fail! */
        pool_return_from_non_worker(a->dev, addr, hmem, NULL, 4096);
        g_tls_alloc_fail_mode = 0;
    }
    return NULL;
}

static void test_pool_return_oom_no_silent_drop(void) {
    /* Subtest 2A: Pinned live worker thread drains >16 concurrent OOM returns with 0 drops. */
    atomic_store_explicit(&g_deferred_oom_waits, 0, memory_order_relaxed);
    atomic_store_explicit(&g_deferred_oom_drops, 0, memory_order_relaxed);
    atomic_store_explicit(&g_mock_buf_destroys, 0, memory_order_relaxed);
    atomic_store_explicit(&g_mock_off_worker_destroys, 0, memory_order_relaxed);

    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/1);
    assert(d->streams[0]->worker_started == 1);
    g_mock_expected_worker_tid = d->streams[0]->worker_tid;
    atomic_store_explicit(&g_mock_check_worker_tid, 1, memory_order_release);

    /* Ensure pool_count == pool_cap == 0 and cache_limit == 0 so worker destroys returned bufs. */
    atomic_store_explicit(&d->cache_limit, 0, memory_order_relaxed);

    pthread_t th[4];
    OomReturnWorkerArg arg = { .dev = d, .count = 15 }; /* 4 * 15 = 60 > 16 inline slots! */
    for (int t = 0; t < 4; t++) {
        assert(pthread_create(&th[t], NULL, oom_return_thread, &arg) == 0);
    }
    for (int t = 0; t < 4; t++) {
        assert(pthread_join(th[t], NULL) == 0);
    }

    /* Flush remaining deferred entries on stream 0 via sync job. */
    ErlNifEnv *env = enif_alloc_env();
    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    enif_keep_resource(d);
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = enif_alloc_env();
    job->ref = mock_term(&g_mock_ref_node);
    job->u.sync.target_seq = 0;
    uint64_t sends_before = atomic_load_explicit(&g_mock_send_count, memory_order_acquire);
    assert(enif_is_identical(dfm_gpu_submit_job(env, d->streams[0], job), g_atoms.pending));
    while (atomic_load_explicit(&g_mock_send_count, memory_order_acquire) == sends_before) {
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        nanosleep(&ts, NULL);
    }
    enif_free_env(env);

    atomic_store_explicit(&g_mock_check_worker_tid, 0, memory_order_release);
    assert(atomic_load_explicit(&g_deferred_oom_drops, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&g_deferred_oom_waits, memory_order_relaxed) > 0);
    assert(atomic_load_explicit(&g_mock_off_worker_destroys, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == 60);
    destroy_mock_device(d);

    /* Subtest 2B: Unpinned inline fallback drains >16 OOM returns with 0 drops. */
    atomic_store_explicit(&g_deferred_oom_waits, 0, memory_order_relaxed);
    atomic_store_explicit(&g_deferred_oom_drops, 0, memory_order_relaxed);
    atomic_store_explicit(&g_mock_buf_destroys, 0, memory_order_relaxed);

    DfmGpuDevice *d2 = make_mock_device(/*pinned=*/0, /*max_streams=*/1);
    atomic_store_explicit(&d2->cache_limit, 0, memory_order_relaxed);
    for (int i = 0; i < 40; i++) {
        uint64_t addr = mock_buf_alloc(0, 4096);
        void *hmem = malloc(4096);
        g_tls_alloc_fail_mode = 1;
        pool_return_from_non_worker(d2, addr, hmem, NULL, 4096);
        g_tls_alloc_fail_mode = 0;
    }
    drain_deferred_destroys(d2);
    assert(atomic_load_explicit(&g_deferred_oom_drops, memory_order_relaxed) == 0);
    assert(atomic_load_explicit(&g_deferred_oom_waits, memory_order_relaxed) > 0);
    assert(atomic_load_explicit(&g_mock_buf_destroys, memory_order_relaxed) == 40);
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

    printf("PASS: test_pool_return_oom_no_silent_drop\n");
}

/* ---------------- Test 3: nif_lock_and_preload_runtime OOM + taint ---------------- */

static ERL_NIF_TERM make_test_bin(ErlNifEnv *env, const char *s) {
    size_t len = strlen(s);
    ERL_NIF_TERM t = 0;
    unsigned char *p = enif_make_new_binary(env, len, &t);
    assert(p != NULL);
    memcpy(p, s, len);
    return t;
}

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

static void test_preload_runtime_oom_and_taint(void) {
    char tmp_dir[] = "/tmp/dfm_safety_rt_XXXXXX";
    assert(mkdtemp(tmp_dir) != NULL);
    char c_path[PATH_MAX];
    char so_path[PATH_MAX];
    char missing_path[PATH_MAX];
    snprintf(c_path, sizeof(c_path), "%s/libdfm_dummy_rt.c", tmp_dir);
    snprintf(so_path, sizeof(so_path), "%s/libdfm_dummy_rt.so", tmp_dir);
    snprintf(missing_path, sizeof(missing_path), "%s/libdfm_missing_rt.so", tmp_dir);

    FILE *fp = fopen(c_path, "w");
    assert(fp != NULL);
    fprintf(fp, "int dfm_dummy_rt_sym(void) { return 42; }\n");
    fclose(fp);

    char cmd[PATH_MAX * 3];
#if defined(__APPLE__)
    snprintf(cmd, sizeof(cmd), "cc -dynamiclib -o \"%s\" \"%s\"", so_path, c_path);
#else
    snprintf(cmd, sizeof(cmd), "cc -shared -fPIC -o \"%s\" \"%s\"", so_path, c_path);
#endif
    assert(system(cmd) == 0);

    const char *sha1 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *sha2 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    /* 3A: Sweep OOM at every pre-dlopen allocation site -> 0 leaks, rt stays untainted & unlocked. */
    for (int k = 0; k < 16; k++) {
        reset_global_rt_for_test();
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM sha_t = make_test_bin(env, sha1);
        ERL_NIF_TERM arr[2] = { make_test_bin(env, so_path), make_test_bin(env, missing_path) };
        ERL_NIF_TERM list_t = enif_make_list_from_array(env, arr, 2);
        ERL_NIF_TERM argv[2] = { sha_t, list_t };

        g_tls_alloc_fail_mode = 2;
        g_tls_alloc_countdown = k;
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        g_tls_alloc_fail_mode = 0;

        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        assert(enif_get_tuple(env, res, &arity, &elems) && arity == 2);
        assert(enif_is_identical(elems[0], g_atoms.error));

        /* If OOM fired before dlopen loop, rt must remain untainted; if we passed all pre-dlopen
         * allocations, partial dlopen of so_path followed by missing_path MUST taint rt! */
        DfmRtState *rt = get_rt();
        if (atomic_load_explicit(&rt->tainted, memory_order_acquire)) {
            assert(rt->lib_count == 1);
            assert(rt->sha != NULL && memcmp(rt->sha, sha1, 64) == 0);
            enif_free_env(env);
            break;
        }
        enif_free_env(env);
    }

    /* 3B: Confirm tainted rt permanently rejects a conflicting SHA with :runtime_mismatch. */
    DfmRtState *rt = get_rt();
    assert(atomic_load_explicit(&rt->tainted, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&rt->locked, memory_order_acquire) == 0);
    {
        ErlNifEnv *env = enif_alloc_env();
        ERL_NIF_TERM arr[1] = { make_test_bin(env, so_path) };
        ERL_NIF_TERM argv[2] = { make_test_bin(env, sha2), enif_make_list_from_array(env, arr, 1) };
        ERL_NIF_TERM res = nif_lock_and_preload_runtime(env, 2, argv);
        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        assert(enif_get_tuple(env, res, &arity, &elems) && arity == 2);
        assert(enif_is_identical(elems[0], g_atoms.error));
        int inner_arity = 0;
        const ERL_NIF_TERM *inner = NULL;
        assert(enif_get_tuple(env, elems[1], &inner_arity, &inner) && inner_arity == 2);
        assert(enif_is_identical(inner[0], g_atoms.runtime_mismatch));
        enif_free_env(env);
    }

    reset_global_rt_for_test();
    unlink(c_path);
    unlink(so_path);
    rmdir(tmp_dir);
    printf("PASS: test_preload_runtime_oom_and_taint\n");
}

/* ---------------- Test 4: nif_gpu_create_stream OOM never burns a stream slot ---------------- */

static void test_create_stream_oom_no_slot_burn(void) {
    DfmGpuDevice *d = make_mock_device(/*pinned=*/1, /*max_streams=*/4);
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);

    ErlNifEnv *env = enif_alloc_env();
    ERL_NIF_TERM dev_term = enif_make_resource(env, d);
    ERL_NIF_TERM argv[1] = { dev_term };

    uint64_t creates_before = atomic_load_explicit(&g_mock_ctx_creates, memory_order_relaxed);
    g_mock_fail_res_type = DFM_GPU_STREAM_TYPE;
    g_mock_fail_res_next = 1;
    ERL_NIF_TERM res = nif_gpu_create_stream(env, 1, argv);
    g_mock_fail_res_type = NULL;

    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    assert(enif_get_tuple(env, res, &arity, &elems) && arity == 2);
    assert(enif_is_identical(elems[0], g_atoms.error));
    /* Zero stream slots burned and zero ctx_create calls made! */
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 1);
    assert(atomic_load_explicit(&g_mock_ctx_creates, memory_order_relaxed) == creates_before);

    /* Now create all remaining streams (1, 2, 3) up to max_streams = 4. */
    for (int expected_id = 1; expected_id < 4; expected_id++) {
        ERL_NIF_TERM ok_res = nif_gpu_create_stream(env, 1, argv);
        assert(enif_get_tuple(env, ok_res, &arity, &elems) && arity == 3);
        assert(enif_is_identical(elems[0], g_atoms.ok));
        int sid = -1;
        assert(enif_get_int(env, elems[2], &sid) && sid == expected_id);
    }
    assert(atomic_load_explicit(&d->num_streams, memory_order_acquire) == 4);

    /* 5th stream fails with :invalid_stream. */
    ERL_NIF_TERM full_res = nif_gpu_create_stream(env, 1, argv);
    assert(enif_get_tuple(env, full_res, &arity, &elems) && arity == 2);
    assert(enif_is_identical(elems[0], g_atoms.error));
    assert(enif_is_identical(elems[1], g_atoms.invalid_stream));

    enif_free_env(env);
    destroy_mock_device(d);
    printf("PASS: test_create_stream_oom_no_slot_burn\n");
}

/* ---------------- Test 5: Teardown refuses UAF when worker is stalled ---------------- */

static void test_teardown_refuses_uaf_on_stalled_worker(void) {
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
    assert(enif_is_identical(dfm_gpu_submit_job(env, d->streams[0], job), g_atoms.pending));

    /* Wait until worker is inside mock_ctx_sync stall. */
    pthread_mutex_lock(&g_stall_lock);
    while (!g_stall_entered) {
        pthread_cond_wait(&g_stall_cond, &g_stall_lock);
    }
    pthread_mutex_unlock(&g_stall_lock);

    /* Short-timeout teardown MUST fail cleanly (-1) without touching or freeing stream state! */
    assert(dfm_gpu_test_teardown_device_timeout(d, 20) == -1);

    /* Unstall worker and verify clean full teardown returns 0 with zero races/leaks. */
    pthread_mutex_lock(&g_stall_lock);
    g_stall_active = 0;
    pthread_cond_broadcast(&g_stall_cond);
    pthread_mutex_unlock(&g_stall_lock);

    assert(dfm_gpu_test_teardown_device(d) == 0);
    enif_free_env(env);
    enif_release_resource(d);
    printf("PASS: test_teardown_refuses_uaf_on_stalled_worker\n");
}

int main(void) {
    (void)dfm_test_nif_init_placeholder();
    ErlNifEnv *init_env = enif_alloc_env();
    init_atoms(init_env);
    int pinned_out = 0;
    assert(init_resource_types(init_env, &pinned_out) == 0);
    enif_free_env(init_env);

    test_inline_fallback_dlpack_no_lock_deadlock();
    test_pool_return_oom_no_silent_drop();
    test_preload_runtime_oom_and_taint();
    test_create_stream_oom_no_slot_burn();
    test_teardown_refuses_uaf_on_stalled_worker();

    printf("ALL 5 DFM NIF SAFETY TESTS PASSED\n");
    return 0;
}
