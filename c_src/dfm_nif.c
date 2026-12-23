#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <errno.h>
#include <erl_nif.h>
#include <fcntl.h>
#include <limits.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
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

#include "dfm_metal4_bridge.h"

#define DFM_Q_IDLE 0
#define DFM_Q_MOJO 1
#define DFM_Q_M4   2

#if defined(DFM_NIF_TEST_HARNESS)
typedef struct {
    void (*global_info)(const DfmM4Counters *counters, DfmM4Info *out_info);
    DfmM4Ctx *(*ctx_create)(
        const char *expected_device_name,
        DfmM4Counters *counters,
        char *err_reason,
        size_t err_reason_cap
    );
    void (*ctx_destroy)(DfmM4Ctx *ctx);
    int (*ctx_fast_nax_ok)(const DfmM4Ctx *ctx);
    int (*ctx_staged_w4_ok)(const DfmM4Ctx *ctx);
    int (*ctx_prefill_nax_ok)(const DfmM4Ctx *ctx);
    void *(*wrap_host)(DfmM4Ctx *ctx, void *ptr, size_t length);
    void (*unwrap_buf)(void *mtl_buf);
    void *(*alloc_buf)(DfmM4Ctx *ctx, size_t length);
    DfmM4Stream *(*stream_create)(DfmM4Ctx *ctx);
    void (*stream_destroy)(DfmM4Stream *stream);
    int32_t (*validate_plan)(
        const DfmM4Ctx *ctx, const uint8_t *plan_data, size_t plan_len,
        const DfmM4BufBinding *inputs, uint32_t num_inputs,
        const DfmM4BufBinding *outputs, uint32_t num_outputs,
        const DfmM4BufBinding *scratch
    );
    int32_t (*stream_exec)(
        DfmM4Stream *stream, const uint8_t *plan_data, size_t plan_len,
        const DfmM4BufBinding *inputs, uint32_t num_inputs,
        const DfmM4BufBinding *outputs, uint32_t num_outputs,
        const DfmM4BufBinding *scratch, uint64_t exec_seq, int do_sync,
        int *out_did_encode, uint64_t *out_completed_seq
    );
    int32_t (*stream_flush)(DfmM4Stream *stream, uint64_t *out_completed_seq);
    int32_t (*stream_wait_seq)(
        DfmM4Stream *stream, uint64_t target_seq,
        uint64_t *out_completed_seq, int *out_all_idle
    );
    int32_t (*stream_sync)(DfmM4Stream *stream, uint64_t *out_completed_seq);
    uint64_t (*stream_retired_seq)(const DfmM4Stream *stream);
    int32_t (*stream_reset)(DfmM4Stream *stream, uint64_t resume_seq);
    void (*record_fallback)(void);
    void (*record_queue_switch)(void);
} DfmM4TestOps;

static DfmM4TestOps g_dfm_m4_test_ops = {0};

static void dfm_m4_call_global_info(const DfmM4Counters *counters, DfmM4Info *out) {
    memset(out, 0, sizeof(*out));
    out->bridge_abi = DFM_M4_BRIDGE_ABI;
    out->kernel_count = DFM_M4_KERNEL_COUNT;
    if (counters != NULL) {
        out->exec_count = atomic_load_explicit(&counters->exec_count, memory_order_relaxed);
        out->fallback_count = atomic_load_explicit(&counters->fallback_count, memory_order_relaxed);
        out->dispatch_count = atomic_load_explicit(&counters->dispatch_count, memory_order_relaxed);
        out->cb_commit_count = atomic_load_explicit(&counters->cb_commit_count, memory_order_relaxed);
        out->queue_switch_count = atomic_load_explicit(&counters->queue_switch_count, memory_order_relaxed);
        out->gpu_time_ns = atomic_load_explicit(&counters->gpu_time_ns, memory_order_relaxed);
        out->host_encode_ns = atomic_load_explicit(&counters->host_encode_ns, memory_order_relaxed);
    }
    snprintf(out->reason, sizeof(out->reason), "test harness");
    if (g_dfm_m4_test_ops.global_info) g_dfm_m4_test_ops.global_info(counters, out);
}
static DfmM4Ctx *dfm_m4_call_ctx_create(
    const char *name, DfmM4Counters *counters, char *err_reason, size_t err_reason_cap
) {
    return g_dfm_m4_test_ops.ctx_create
        ? g_dfm_m4_test_ops.ctx_create(name, counters, err_reason, err_reason_cap)
        : NULL;
}
static void dfm_m4_call_ctx_destroy(DfmM4Ctx *ctx) {
    if (ctx && g_dfm_m4_test_ops.ctx_destroy) g_dfm_m4_test_ops.ctx_destroy(ctx);
}
static int dfm_m4_call_ctx_fast_nax_ok(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    return g_dfm_m4_test_ops.ctx_fast_nax_ok ? g_dfm_m4_test_ops.ctx_fast_nax_ok(ctx) : 1;
}
static int dfm_m4_call_ctx_staged_w4_ok(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    if (g_dfm_m4_test_ops.ctx_staged_w4_ok) return g_dfm_m4_test_ops.ctx_staged_w4_ok(ctx);
    return dfm_m4_call_ctx_fast_nax_ok(ctx);
}
static int dfm_m4_call_ctx_prefill_nax_ok(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    if (g_dfm_m4_test_ops.ctx_prefill_nax_ok) return g_dfm_m4_test_ops.ctx_prefill_nax_ok(ctx);
    return dfm_m4_call_ctx_fast_nax_ok(ctx);
}
static void *dfm_m4_call_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t len) {
    return g_dfm_m4_test_ops.wrap_host ? g_dfm_m4_test_ops.wrap_host(ctx, ptr, len) : NULL;
}
static void dfm_m4_call_unwrap_buf(void *buf) {
    if (buf && buf != DFM_M4_NOWRAP && g_dfm_m4_test_ops.unwrap_buf) g_dfm_m4_test_ops.unwrap_buf(buf);
}
static void *dfm_m4_call_alloc_buf(DfmM4Ctx *ctx, size_t len) {
    return g_dfm_m4_test_ops.alloc_buf ? g_dfm_m4_test_ops.alloc_buf(ctx, len) : NULL;
}
static DfmM4Stream *dfm_m4_call_stream_create(DfmM4Ctx *ctx) {
    return g_dfm_m4_test_ops.stream_create ? g_dfm_m4_test_ops.stream_create(ctx) : NULL;
}
static void dfm_m4_call_stream_destroy(DfmM4Stream *st) {
    if (st && g_dfm_m4_test_ops.stream_destroy) g_dfm_m4_test_ops.stream_destroy(st);
}
static int32_t dfm_m4_call_validate_plan(
    const DfmM4Ctx *ctx, const uint8_t *plan, size_t plan_len,
    const DfmM4BufBinding *in, uint32_t nin,
    const DfmM4BufBinding *out, uint32_t nout,
    const DfmM4BufBinding *scr
) {
    return g_dfm_m4_test_ops.validate_plan
        ? g_dfm_m4_test_ops.validate_plan(ctx, plan, plan_len, in, nin, out, nout, scr)
        : DFM_M4_OK;
}
static int32_t dfm_m4_call_stream_exec(
    DfmM4Stream *st, const uint8_t *plan, size_t plan_len,
    const DfmM4BufBinding *in, uint32_t nin,
    const DfmM4BufBinding *out, uint32_t nout,
    const DfmM4BufBinding *scr, uint64_t exec_seq, int do_sync,
    int *out_did_encode, uint64_t *out_completed_seq
) {
    if (out_did_encode) *out_did_encode = 0;
    if (out_completed_seq) *out_completed_seq = 0;
    return g_dfm_m4_test_ops.stream_exec
        ? g_dfm_m4_test_ops.stream_exec(
              st, plan, plan_len, in, nin, out, nout, scr, exec_seq, do_sync,
              out_did_encode, out_completed_seq
          )
        : DFM_M4_E_UNSUPPORTED;
}
static int32_t dfm_m4_call_stream_flush(DfmM4Stream *st, uint64_t *out_comp) {
    if (out_comp) *out_comp = 0;
    return (st && g_dfm_m4_test_ops.stream_flush) ? g_dfm_m4_test_ops.stream_flush(st, out_comp) : DFM_M4_OK;
}
static int32_t dfm_m4_call_stream_sync(DfmM4Stream *st, uint64_t *out_comp) {
    if (out_comp) *out_comp = 0;
    return (st && g_dfm_m4_test_ops.stream_sync) ? g_dfm_m4_test_ops.stream_sync(st, out_comp) : DFM_M4_OK;
}
static int32_t dfm_m4_call_stream_wait_seq(
    DfmM4Stream *st, uint64_t target_seq, uint64_t *out_comp, int *out_idle
) {
    if (out_comp) *out_comp = 0;
    if (out_idle) *out_idle = 1;
    if (st && g_dfm_m4_test_ops.stream_wait_seq) {
        return g_dfm_m4_test_ops.stream_wait_seq(st, target_seq, out_comp, out_idle);
    }
    int32_t rc = dfm_m4_call_stream_sync(st, out_comp);
    if (rc == DFM_M4_OK && out_comp && *out_comp < target_seq) *out_comp = target_seq;
    if (out_idle) *out_idle = (rc == DFM_M4_OK) ? 1 : 0;
    return rc;
}
static uint64_t dfm_m4_call_stream_retired_seq(const DfmM4Stream *st) {
    if (!st || !g_dfm_m4_test_ops.stream_retired_seq) return 0;
    return g_dfm_m4_test_ops.stream_retired_seq(st);
}
static int32_t dfm_m4_call_stream_reset(DfmM4Stream *st, uint64_t resume_seq) {
    if (!st) return DFM_M4_OK;
    return g_dfm_m4_test_ops.stream_reset ? g_dfm_m4_test_ops.stream_reset(st, resume_seq) : DFM_M4_OK;
}
#elif defined(DFM_METAL4_BRIDGE)
#define dfm_m4_call_global_info(c, out)                 dfm_m4_global_info(c, out)
#define dfm_m4_call_ctx_create(name, c, er, ec)         dfm_m4_ctx_create(name, c, er, ec)
#define dfm_m4_call_ctx_destroy(ctx)                    dfm_m4_ctx_destroy(ctx)
#define dfm_m4_call_ctx_fast_nax_ok(ctx)                dfm_m4_ctx_fast_nax_ok(ctx)
#define dfm_m4_call_ctx_staged_w4_ok(ctx)               dfm_m4_ctx_staged_w4_ok(ctx)
#define dfm_m4_call_ctx_prefill_nax_ok(ctx)             dfm_m4_ctx_prefill_nax_ok(ctx)
#define dfm_m4_call_wrap_host(ctx, ptr, len)            dfm_m4_wrap_host(ctx, ptr, len)
#define dfm_m4_call_unwrap_buf(buf)                     dfm_m4_unwrap_buf(buf)
#define dfm_m4_call_alloc_buf(ctx, len)                 dfm_m4_alloc_buf(ctx, len)
#define dfm_m4_call_stream_create(ctx)                  dfm_m4_stream_create(ctx)
#define dfm_m4_call_stream_destroy(st)                  dfm_m4_stream_destroy(st)
#define dfm_m4_call_validate_plan(c,p,pl,i,ni,o,no,sc)  dfm_m4_validate_plan(c,p,pl,i,ni,o,no,sc)
#define dfm_m4_call_stream_exec(st,p,pl,i,ni,o,no,s,sq,ds,de,oc) dfm_m4_stream_exec(st,p,pl,i,ni,o,no,s,sq,ds,de,oc)
#define dfm_m4_call_stream_flush(st, oc)                dfm_m4_stream_flush(st, oc)
#define dfm_m4_call_stream_wait_seq(st,sq,oc,oi)        dfm_m4_stream_wait_seq(st,sq,oc,oi)
#define dfm_m4_call_stream_sync(st, oc)                 dfm_m4_stream_sync(st, oc)
#define dfm_m4_call_stream_retired_seq(st)              dfm_m4_stream_retired_seq(st)
#define dfm_m4_call_stream_reset(st, rseq)              dfm_m4_stream_reset(st, rseq)
#else
static inline void dfm_m4_call_global_info(const DfmM4Counters *counters, DfmM4Info *out) {
    memset(out, 0, sizeof(*out));
    out->bridge_abi = DFM_M4_BRIDGE_ABI;
    out->kernel_count = DFM_M4_KERNEL_COUNT;
    if (counters != NULL) {
        out->exec_count = atomic_load_explicit(&counters->exec_count, memory_order_relaxed);
        out->fallback_count = atomic_load_explicit(&counters->fallback_count, memory_order_relaxed);
        out->dispatch_count = atomic_load_explicit(&counters->dispatch_count, memory_order_relaxed);
        out->cb_commit_count = atomic_load_explicit(&counters->cb_commit_count, memory_order_relaxed);
        out->queue_switch_count = atomic_load_explicit(&counters->queue_switch_count, memory_order_relaxed);
        out->gpu_time_ns = atomic_load_explicit(&counters->gpu_time_ns, memory_order_relaxed);
        out->host_encode_ns = atomic_load_explicit(&counters->host_encode_ns, memory_order_relaxed);
    }
    snprintf(out->reason, sizeof(out->reason), "not compiled");
}
static inline DfmM4Ctx *dfm_m4_call_ctx_create(
    const char *n, DfmM4Counters *c, char *er, size_t ec
) {
    (void)n; (void)c;
    if (er && ec > 0) snprintf(er, ec, "not compiled");
    return NULL;
}
static inline void dfm_m4_call_ctx_destroy(DfmM4Ctx *c) { (void)c; }
static inline int dfm_m4_call_ctx_fast_nax_ok(const DfmM4Ctx *c) { (void)c; return 0; }
static inline int dfm_m4_call_ctx_staged_w4_ok(const DfmM4Ctx *c) { (void)c; return 0; }
static inline int dfm_m4_call_ctx_prefill_nax_ok(const DfmM4Ctx *c) { (void)c; return 0; }
static inline void *dfm_m4_call_wrap_host(DfmM4Ctx *c, void *p, size_t l) { (void)c; (void)p; (void)l; return NULL; }
static inline void dfm_m4_call_unwrap_buf(void *b) { (void)b; }
static inline void *dfm_m4_call_alloc_buf(DfmM4Ctx *c, size_t l) { (void)c; (void)l; return NULL; }
static inline DfmM4Stream *dfm_m4_call_stream_create(DfmM4Ctx *c) { (void)c; return NULL; }
static inline void dfm_m4_call_stream_destroy(DfmM4Stream *s) { (void)s; }
static inline int32_t dfm_m4_call_validate_plan(
    const DfmM4Ctx *c, const uint8_t *p, size_t pl,
    const DfmM4BufBinding *i, uint32_t ni,
    const DfmM4BufBinding *o, uint32_t no,
    const DfmM4BufBinding *sc
) {
    (void)c; (void)p; (void)pl; (void)i; (void)ni; (void)o; (void)no; (void)sc;
    return DFM_M4_E_UNSUPPORTED;
}
static inline int32_t dfm_m4_call_stream_exec(
    DfmM4Stream *s, const uint8_t *p, size_t pl,
    const DfmM4BufBinding *i, uint32_t ni,
    const DfmM4BufBinding *o, uint32_t no,
    const DfmM4BufBinding *sc, uint64_t sq, int ds,
    int *de, uint64_t *oc
) {
    (void)s; (void)p; (void)pl; (void)i; (void)ni; (void)o; (void)no; (void)sc; (void)sq; (void)ds;
    if (de) *de = 0;
    if (oc) *oc = 0;
    return DFM_M4_E_UNSUPPORTED;
}
static inline int32_t dfm_m4_call_stream_flush(DfmM4Stream *s, uint64_t *oc) {
    (void)s;
    if (oc) *oc = 0;
    return DFM_M4_OK;
}
static inline int32_t dfm_m4_call_stream_wait_seq(
    DfmM4Stream *s, uint64_t sq, uint64_t *oc, int *oi
) {
    (void)s; (void)sq;
    if (oc) *oc = 0;
    if (oi) *oi = 1;
    return DFM_M4_OK;
}
static inline int32_t dfm_m4_call_stream_sync(DfmM4Stream *s, uint64_t *oc) {
    (void)s;
    if (oc) *oc = 0;
    return DFM_M4_OK;
}
static inline uint64_t dfm_m4_call_stream_retired_seq(const DfmM4Stream *s) {
    (void)s;
    return 0;
}
static inline int32_t dfm_m4_call_stream_reset(DfmM4Stream *s, uint64_t rseq) {
    (void)s; (void)rseq;
    return DFM_M4_OK;
}
#endif

#ifndef RTLD_NODELETE
#error "DarkFlameMaster NIF requires RTLD_NODELETE"
#endif

#if defined(DFM_NIF_TEST_HARNESS) && !defined(DFM_NIF_TEST_HOOKS)
#define DFM_NIF_TEST_HOOKS 1
#endif

#define DFM_DLOPEN_FLAGS (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE)
#define DFM_STACK_IO_CAP 64
#define DFM_STACK_DIMS_CAP 16
#define DFM_STACK_THREADS_CAP 16
#define DFM_DISCRETE_MIN_ALIGN 256
#define DFM_WORKER_STACK_BYTES (2 * 1024 * 1024)
#define DFM_LARGE_STACK_MIN_BYTES ((size_t)(2 * 1024 * 1024))
#define DFM_TRAMPOLINE_STACK_BYTES ((size_t)(4 * 1024 * 1024))
#define DFM_TRAMPOLINE_MAX_SLOTS 16
_Static_assert(DFM_TRAMPOLINE_MAX_SLOTS <= 32, "DFM_TRAMPOLINE_MAX_SLOTS exceeds busy_mask width");
#define DFM_MEM_MODE_AUTO 0
#define DFM_MEM_MODE_DISCRETE 1
#define DFM_MEM_MODE_UNIFIED 2
#define DFM_MEM_MODE_AUTO_UNIFIED 3
#define DFM_MAX_STREAMS 8
#define DFM_GPU_SPIN_NS 75000LL
#define DFM_LARGE_UNIFIED_BYTES (1024 * 1024)
#define DFM_PINNED_STAGING_DEFAULT_THRESHOLD (32 * 1024)
#define DFM_PINNED_STAGING_DEFAULT_CHUNK (1024 * 1024)
#define DFM_PINNED_STAGING_MIN_CHUNK (4 * 1024)
#define DFM_PINNED_STAGING_MAX_CHUNK (64 * 1024 * 1024)
#define DFM_DLPACK_MAX_NDIM 64
#define DFM_DEFERRED_INLINE_CAP 16
/* CPU ENTRY ABI dims[] tail slots coupled to Codegen.CPU entry preamble. */
#define DFM_CPU_DIMS_TAIL_SLOTS 3
#define DFM_CPU_DIMS_TAIL_THREADS 0
#define DFM_CPU_DIMS_TAIL_PAR_FN 1
#define DFM_CPU_DIMS_TAIL_PAR_CTX 2

/* ---------------- Mojo C-ABI Function Pointer Types ---------------- */

typedef int32_t (*dfm_raw_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs
);

typedef int32_t (*dfm_entry_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs,
    uint64_t cpu_ctx_addr,
    const int64_t *dims,
    int64_t num_dims
);

typedef int32_t (*dfm_range_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs,
    int64_t start,
    int64_t stop,
    uint64_t cpu_ctx_addr,
    const int64_t *dims,
    int64_t num_dims
);

typedef void (*dfm_par_cb_fn)(int64_t start, int64_t stop, int64_t *arg);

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
typedef uint64_t (*dfm_gpu_buf_subview_fn)(
    uint64_t ctx_addr,
    uint64_t slab_buf_addr,
    int64_t offset,
    int64_t nbytes
);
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
typedef uint64_t (*dfm_gpu_buf_device_ptr_fn)(uint64_t buf_addr);
typedef uint64_t (*dfm_gpu_buf_wrap_device_fn)(uint64_t ctx_addr, uint64_t dev_addr, int64_t nbytes);
typedef uint64_t (*dfm_gpu_host_buf_alloc_fn)(uint64_t ctx_addr, int64_t nbytes, uint64_t *out_ptr);
typedef int32_t (*dfm_gpu_host_buf_destroy_fn)(uint64_t hbuf_addr);
typedef int32_t (*dfm_gpu_buf_upload_offset_fn)(
    uint64_t ctx_addr,
    uint64_t buf_addr,
    int64_t dev_offset,
    uint64_t host_ptr,
    int64_t nbytes,
    int32_t do_sync
);
typedef int32_t (*dfm_gpu_buf_to_host_offset_fn)(
    uint64_t ctx_addr,
    uint64_t buf_addr,
    int64_t dev_offset,
    uint64_t host_ptr,
    int64_t nbytes,
    int32_t do_sync
);

#include "dfm_dlpack_abi.h"

typedef uint64_t (*dfm_gpu_init_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_exec_fn)(
    uint64_t ctx_addr,
    uint64_t state_addr,
    uint64_t scratch_addr,
    const uint64_t *dev_ins,
    const uint64_t *dev_outs,
    const uint64_t *scalars,
    const int64_t *dims,
    int64_t num_dims,
    int32_t do_sync
);
typedef int32_t (*dfm_gpu_destroy_fn)(uint64_t state_addr);

/* ---------------- Pre-Interned Atoms ---------------- */

typedef struct {
    ERL_NIF_TERM ok;
    ERL_NIF_TERM error;
    ERL_NIF_TERM nil;
    ERL_NIF_TERM true_atom;
    ERL_NIF_TERM false_atom;
    ERL_NIF_TERM pending;
    ERL_NIF_TERM need_sync;
    ERL_NIF_TERM use_dirty_cpu;
    ERL_NIF_TERM scalar;
    ERL_NIF_TERM raw;
    ERL_NIF_TERM entry;
    ERL_NIF_TERM range;
    ERL_NIF_TERM device;
    ERL_NIF_TERM device_async;
    ERL_NIF_TERM host;
    ERL_NIF_TERM auto_atom;
    ERL_NIF_TERM auto_unified;
    ERL_NIF_TERM discrete;
    ERL_NIF_TERM unified;
    ERL_NIF_TERM created;
    ERL_NIF_TERM existing;
    ERL_NIF_TERM all_atom;
    ERL_NIF_TERM errno_atom;
    ERL_NIF_TERM already_deallocated;
    ERL_NIF_TERM buffer_deallocated;
    ERL_NIF_TERM device_mismatch;
    ERL_NIF_TERM single_stream_backend;
    ERL_NIF_TERM invalid_stream;
    ERL_NIF_TERM oom_hard;
    ERL_NIF_TERM oom_retry;
    ERL_NIF_TERM dlopen_failed;
    ERL_NIF_TERM runtime_mismatch;
    ERL_NIF_TERM foreign_runtime;
    ERL_NIF_TERM runtime_not_locked;
    ERL_NIF_TERM kernel_error;
    ERL_NIF_TERM unaligned_pointer;
    ERL_NIF_TERM metal_discrete_pointer_unsupported;
    ERL_NIF_TERM metal_discrete_dlpack_unsupported;
    ERL_NIF_TERM already_consumed;
    ERL_NIF_TERM non_contiguous;
    ERL_NIF_TERM unsupported_device;
    ERL_NIF_TERM unsupported_dtype;
    ERL_NIF_TERM invalid_dlpack;
    ERL_NIF_TERM host_to_discrete_copy_required;
    ERL_NIF_TERM metal4_unsupported;
    ERL_NIF_TERM metal4_bounds_error;
    /* Map key atoms for counters / memory_info / device_info / dlpack_inspect / metal4_info */
    ERL_NIF_TERM k_device_id;
    ERL_NIF_TERM k_device_name;
    ERL_NIF_TERM k_device_api;
    ERL_NIF_TERM k_live_bytes;
    ERL_NIF_TERM k_retired_bytes;
    ERL_NIF_TERM k_pending_retire_bytes;
    ERL_NIF_TERM k_pooled_bytes;
    ERL_NIF_TERM k_scratch_bytes;
    ERL_NIF_TERM k_peak_bytes;
    ERL_NIF_TERM k_memory_limit;
    ERL_NIF_TERM k_cache_limit;
    ERL_NIF_TERM k_device_free;
    ERL_NIF_TERM k_device_total;
    ERL_NIF_TERM k_unified_memory;
    ERL_NIF_TERM k_host_wrap;
    ERL_NIF_TERM k_alloc_seq;
    ERL_NIF_TERM k_retired_kernels;
    ERL_NIF_TERM k_pending_retire_kernels;
    ERL_NIF_TERM k_destroyed_kernels;
    ERL_NIF_TERM k_pinned_staging_threshold;
    ERL_NIF_TERM k_pinned_staging_chunk_bytes;
    ERL_NIF_TERM k_device_type;
    ERL_NIF_TERM k_ndim;
    ERL_NIF_TERM k_shape;
    ERL_NIF_TERM k_dtype_code;
    ERL_NIF_TERM k_dtype_bits;
    ERL_NIF_TERM k_dtype_lanes;
    ERL_NIF_TERM k_byte_offset;
    ERL_NIF_TERM k_contiguous;
    ERL_NIF_TERM k_version;
    ERL_NIF_TERM k_compiled;
    ERL_NIF_TERM k_available;
    ERL_NIF_TERM k_enabled;
    ERL_NIF_TERM k_apple10_nax;
    ERL_NIF_TERM k_context_ready;
    ERL_NIF_TERM k_fast_nax_ok;
    ERL_NIF_TERM k_staged_w4_ok;
    ERL_NIF_TERM k_prefill_nax_ok;
    ERL_NIF_TERM k_metallib_bytes;
    ERL_NIF_TERM k_kernel_count;
    ERL_NIF_TERM k_bridge_abi;
    ERL_NIF_TERM k_reason;
    ERL_NIF_TERM k_exec_count;
    ERL_NIF_TERM k_fallback_count;
    ERL_NIF_TERM k_dispatch_count;
    ERL_NIF_TERM k_cb_commit_count;
    ERL_NIF_TERM k_queue_switch_count;
    ERL_NIF_TERM k_gpu_time_ns;
    ERL_NIF_TERM k_host_encode_ns;
} DfmAtoms;

static DfmAtoms g_atoms;

/* ---------------- NIF Resource Structs ---------------- */

typedef enum {
    DFM_ABI_RAW = 0,
    DFM_ABI_ENTRY = 1,
    DFM_ABI_RANGE = 2
} DfmKernelAbi;

typedef struct {
    void *fn_ptr;
    DfmKernelAbi abi_kind;
} DfmKernel;

typedef struct {
    dfm_cpu_ctx_create_fn cpu_ctx_create;
    dfm_cpu_ctx_destroy_fn cpu_ctx_destroy;
    dfm_gpu_device_count_fn gpu_device_count;
    dfm_gpu_ctx_create_fn gpu_ctx_create;
    dfm_gpu_ctx_info_fn gpu_ctx_info;
    dfm_gpu_ctx_destroy_fn gpu_ctx_destroy;
    dfm_gpu_ctx_sync_fn gpu_ctx_sync;
    dfm_gpu_mem_info_fn gpu_mem_info;
    dfm_gpu_buf_alloc_fn gpu_buf_alloc;
    dfm_gpu_buf_wrap_host_fn gpu_buf_wrap_host;
    dfm_gpu_buf_subview_fn gpu_buf_subview;
    dfm_gpu_buf_upload_fn gpu_buf_upload;
    dfm_gpu_buf_to_host_fn gpu_buf_to_host;
    dfm_gpu_buf_destroy_fn gpu_buf_destroy;
    dfm_gpu_buf_device_ptr_fn gpu_buf_device_ptr;
    dfm_gpu_buf_wrap_device_fn gpu_buf_wrap_device;
    dfm_gpu_host_buf_alloc_fn gpu_host_buf_alloc;
    dfm_gpu_host_buf_destroy_fn gpu_host_buf_destroy;
    dfm_gpu_buf_upload_offset_fn gpu_buf_upload_offset;
    dfm_gpu_buf_to_host_offset_fn gpu_buf_to_host_offset;
} DfmRuntime;

typedef struct {
    uint64_t ctx_addr;
    dfm_cpu_ctx_destroy_fn ctx_destroy;
} DfmCpuCtx;

typedef struct DfmGpuDevice DfmGpuDevice;
typedef struct DfmGpuStream DfmGpuStream;
typedef struct DfmGpuJob DfmGpuJob;

typedef struct DfmSlabSpan {
    int64_t offset;
    int64_t len;
    struct DfmSlabSpan *next;
} DfmSlabSpan;

typedef struct DfmMetalSlab {
    void *base_host;
    uint64_t slab_buf_addr;
    int64_t capacity;
    int64_t alloc_count;
    DfmSlabSpan *free_list;
    struct DfmMetalSlab *next;
    void *m4_buf;           /* Lazy retained id<MTLBuffer> (or DFM_M4_NOWRAP) */
} DfmMetalSlab;

typedef struct {
    uint64_t buf_addr;
    void *host_mem;
    DfmMetalSlab *slab;
    int64_t alloc_bytes;
    void *m4_buf;           /* Cached standalone id<MTLBuffer> (NULL when slab != NULL or unwrapped) */
} PooledGpuBuf;

typedef enum {
    DFM_BACKING_OWNED = 0,
    DFM_BACKING_BORROWED = 1,
    DFM_BACKING_DLPACK = 2
} DfmBackingOrigin;

typedef struct DfmGpuBacking {
    DfmGpuDevice *dev;
    uint64_t buf_addr;
    void *host_mem;
    DfmMetalSlab *slab;
    int64_t alloc_bytes;
    DfmBackingOrigin origin;
    int writable;           /* OWNED: 1; BORROWED: opt-in (default 0); DLPACK: 0 */
    void *dlpack_managed;   /* DLManagedTensor* or DLManagedTensorVersioned* */
    int dlpack_versioned;
    _Atomic int32_t refcount;
    _Atomic int32_t writer_stream;
    _Atomic uint64_t writer_seq;
    _Atomic uint64_t used_seq[DFM_MAX_STREAMS];
    struct DfmGpuBacking *next;
    void *m4_buf;           /* Standalone OWNED retained id<MTLBuffer> (or DFM_M4_NOWRAP) */
    int64_t host_cap;       /* Page-aligned capacity of standalone host_mem (0 if slab/discrete) */
} DfmGpuBacking;

#define DFM_CAP_WRITER_WAIT          (1u << 30)
#define DFM_CAP_CLAIMED_BIT          (1u << 31)
#define DFM_CAP_CLAIMING             (1u << 31)
#define DFM_CAP_CONSUMED             ((1u << 31) | 1u)
#define DFM_CAP_FINISHING            ((1u << 31) | 2u)
#define DFM_CAP_CLAIMING_STRIDED_CPU ((1u << 31) | 3u)
#define DFM_CAP_READER_MASK          ((1u << 30) - 1u)

typedef struct {
    _Atomic uint32_t state; /* 0..2^30-1: readers; bit 30: writer_wait; bit 31: claiming/consumed */
    int versioned;          /* 0 = DLManagedTensor*, 1 = DLManagedTensorVersioned* */
    void *ptr;
} DfmDlpackCapsule;

typedef struct {
    void *dlm;
    int versioned;
} DfmDlpackCpuBuf;

typedef enum {
    DFM_DL_EXPORT_EMPTY = 0,
    DFM_DL_EXPORT_CPU = 1,
    DFM_DL_EXPORT_GPU = 2
} DfmDlExportKind;

typedef struct {
    DfmDlExportKind kind;
    ErlNifEnv *pin_env;
    DfmGpuDevice *gpu_dev;
    DfmGpuBacking *gpu_bk;
    int64_t *shape;
    int64_t *strides;
} DfmDlExportCtx;

typedef struct {
    DLManagedTensor managed;
    DfmDlExportCtx ctx;
    int64_t dims_storage[];
} DfmDlExportV0;

typedef struct {
    DLManagedTensorVersioned managed;
    DfmDlExportCtx ctx;
    int64_t dims_storage[];
} DfmDlExportV1;

typedef struct DfmRetiredKernel {
    uint64_t state_addr;
    dfm_gpu_destroy_fn destroy_fn;
    uint64_t used_seq[DFM_MAX_STREAMS];
    struct DfmRetiredKernel *next;
} DfmRetiredKernel;

typedef struct DfmDeferredBuf {
    uint64_t buf_addr;
    void *host_mem;
    DfmMetalSlab *slab;
    int64_t alloc_bytes;
    struct DfmDeferredBuf *next;
} DfmDeferredBuf;

typedef enum {
    DFM_HOST_OWNER_ENV = 0,
    DFM_HOST_OWNER_DLPACK_CAP = 1,
    DFM_HOST_OWNER_MALLOC = 2
} DfmHostOwnerKind;

typedef struct DfmPendingHostOwner {
    DfmHostOwnerKind kind;
    void *ptr;
    uint64_t seq;
    struct DfmPendingHostOwner *next;
} DfmPendingHostOwner;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} DfmSeqRange;

/*
 * Per-stream single-thread GPU worker owning its Mojo DeviceContext, scratch arena,
 * and pending retirement lists. No other thread touches ctx_addr once the worker starts.
 */
struct DfmGpuStream {
    DfmGpuDevice *dev;
    int32_t stream_id;
    uint64_t ctx_addr;

    /* Worker-exclusive scratch, pinned staging, & deferred retirement lists (single-writer). */
    uint64_t scratch_addr;
    int64_t scratch_bytes;
    _Atomic int64_t scratch_bytes_atomic;
    int inflight_q;             /* Worker-private: DFM_Q_IDLE / DFM_Q_MOJO / DFM_Q_M4 */
    uint64_t m4_failed_seq;     /* Worker-private sticky GPU fault watermark (0 = healthy) */
    DfmM4Stream *m4_stream;     /* Worker-private native Metal 4 persistent serial encoder */
    void *m4_scratch;           /* Bridge-owned Metal 4 scratch MTLBuffer */
    int64_t m4_scratch_bytes;   /* Capacity of m4_scratch (tracked in d->scratch_bytes) */
    uint64_t stage_bufs[2];
    void *stage_ptrs[2];
    int64_t stage_cap;
    DfmGpuBacking *pending_retire;
    int64_t pending_retire_bytes;
    DfmRetiredKernel *pending_retire_kernels;
    uint64_t pending_retire_kernels_count;
    DfmPendingHostOwner *pending_host_owners;

    /* Faulted sequence ranges recorded on Metal 4 stream reset (guarded by d->retire_lock). */
    DfmSeqRange *fault_ranges;
    size_t fault_range_count;
    size_t fault_range_cap;
    _Atomic int has_fault_ranges;
    _Atomic uint64_t m4_failed_seq_atomic;

    /* Strict leaf lock guarding FIFO job list and sleep/shutdown flags. */
    pthread_mutex_t queue_lock;
    pthread_cond_t queue_cond;
    pthread_mutex_t inline_lock; /* Fallback ONLY when !g_dfm_priv.pinned */
    DfmGpuJob *head;
    DfmGpuJob *tail;
    _Atomic uint64_t queued_count;
    _Atomic int shutdown_atomic;
    int worker_sleeping;
    int shutdown;
    int worker_started;
    _Atomic int worker_exited;
    pthread_t worker_tid;

    _Atomic uint64_t submitted_seq;
    _Atomic uint64_t completed_seq;
    _Atomic uint64_t retired_seq; /* Physically finished GPU seq (advances even on faulted CBs) */
};

/*
 * Complete 11-mutex lock ordering & scheduler discipline across c_src/dfm_nif.c:
 *
 *   Domain A - Process-lifetime runtime, loader, & device registry:
 *     1. DfmRtState.lock
 *        Guards Mojo runtime identity (sha, basenames, bases, devs, inos) and the
 *        pinned GPU device registry (gpu_ctxs). Never nested with GPU pool/retire/queue
 *        locks (dfm_gpu_atexit_drain snapshots devices in fixed stack batches under
 *        rt->lock, then unlocks before stopping streams).
 *     2. g_dl_tmp_lock (Linux + glibc only)
 *        Strict leaf lock guarding lazy initialization of the private temporary
 *        directory used by get_glibc_dl_tmp_dir(). Never nests any other mutex.
 *
 *   Domain B - Per-device / per-stream GPU governance (4 mutexes + unpinned fallback):
 *     3. DfmGpuDevice.stream_init_lock
 *        Guards stream creation and publication (streams[i], num_streams). Permitted
 *        order: stream_init_lock -> pool_lock / retire_lock (currently unnested);
 *        held across driver ctx_create / stream_start, NEVER held across
 *        enif_release_resource.
 *     4. DfmGpuDevice.pool_lock
 *        Guards Metal slabs, idle buffer pool, and pool_bytes. Permitted hierarchy:
 *        pool_lock -> retire_lock (currently unnested; NEVER reversed). NEVER held
 *        across GPU driver calls, enif_release_resource, or enif_free_env.
 *     5. DfmGpuDevice.retire_lock
 *        Guards shared retired lists (retired, retired_kernels, deferred_dead_slabs,
 *        deferred_bufs, deferred_inline), backing refcount transitions, and donation
 *        claims. NEVER held across GPU driver calls, enif_release_resource,
 *        enif_free_env, or foreign DLPack deleters.
 *     6. DfmGpuStream.queue_lock
 *        Strict leaf lock guarding FIFO job queue, worker_sleeping, and shutdown.
 *        Always acquired alone; never nests any other mutex.
 *     7. DfmGpuStream.inline_lock
 *        Fallback serialization ONLY when !g_dfm_priv.pinned (no worker thread).
 *        Nests inline_lock -> pool_lock / retire_lock; MUST ALWAYS be unlocked BEFORE
 *        enif_free_env, any foreign DLPack deleter call, or any enif_release_resource
 *        that can drop a refcount to 0 and invoke a non-trivial destructor (2->1
 *        releases after enif_make_resource and unpublished dev==NULL releases are
 *        no-ops).
 *     Cross-stream causal barrier: Worker S never waits on Worker T's queue; callers
 *     synchronize producer stream W before enqueueing dependent work onto stream S.
 *     DfmGpuDevice is pinned for OS process lifetime (exposed as DFM_GPU_CTX_TYPE).
 *
 *   Domain C - Persistent CPU work-stealing pool (disjoint from A, B, D):
 *     8. DfmCpuPool.busy_lock
 *        Strictly try-locked (pthread_mutex_trylock) for exclusive persistent-pool
 *        dispatch (contending callers fall back to local workers). Edge:
 *        busy_lock -> wake_lock (NEVER reversed).
 *     9. DfmCpuPool.wake_lock
 *        Guards CPU worker wake_conds[64], wake_cond_high, and done_cond.
 *
 *   Domain D - Large-stack CPU trampoline pool (disjoint from A, B, C):
 *    10. DfmStackTrampolinePool.pool_lock
 *        Guards trampoline slot allocation, busy_mask, and shutdown. Permitted order:
 *        pool_lock -> DfmTrampolineSlot.lock (currently unnested; NEVER reversed).
 *    11. DfmTrampolineSlot.lock
 *        Leaf lock for individual large-stack trampoline job handoff and completion.
 */
struct DfmGpuDevice {
    uint64_t empty_buf_addr;
    int locks_initialized;

    pthread_mutex_t pool_lock;
    pthread_mutex_t retire_lock;
    pthread_mutex_t stream_init_lock;

    dfm_gpu_ctx_create_fn ctx_create;
    dfm_gpu_ctx_destroy_fn ctx_destroy;
    dfm_gpu_ctx_sync_fn ctx_sync;
    dfm_gpu_mem_info_fn mem_info;
    dfm_gpu_buf_alloc_fn buf_alloc;
    dfm_gpu_buf_wrap_host_fn buf_wrap_host;
    dfm_gpu_buf_subview_fn buf_subview;
    dfm_gpu_buf_upload_fn buf_upload;
    dfm_gpu_buf_to_host_fn buf_to_host;
    dfm_gpu_buf_destroy_fn buf_destroy;
    dfm_gpu_buf_device_ptr_fn buf_device_ptr;
    dfm_gpu_buf_wrap_device_fn buf_wrap_device;
    dfm_gpu_host_buf_alloc_fn host_buf_alloc;
    dfm_gpu_host_buf_destroy_fn host_buf_destroy;
    dfm_gpu_buf_upload_offset_fn buf_upload_offset;
    dfm_gpu_buf_to_host_offset_fn buf_to_host_offset;

    int32_t device_id;
    int unified_mem;
    int supports_host_wrap;
    int use_metal_slabs;
    int is_hip;
    int64_t page_size;
    int64_t total_vram;
    int64_t slab_max_bytes;
    char device_name[128];
    char device_api[32];

    int max_streams;
    _Atomic int num_streams;
    DfmGpuStream *streams[DFM_MAX_STREAMS];
    DfmM4Ctx *m4_ctx;           /* Process-lifetime native Metal 4 context (NULL if disabled/unsupported) */

    /* Protected by pool_lock ONLY (driver calls always run outside pool_lock). */
    DfmMetalSlab *slabs;
    int slab_count;
    int64_t slab_total_bytes;

    PooledGpuBuf *pool;
    int pool_count;
    int pool_cap;
    int64_t pool_bytes;

    _Atomic int64_t memory_limit;
    _Atomic int64_t cache_limit;
    _Atomic int64_t pinned_staging_threshold;
    _Atomic int64_t pinned_staging_chunk_bytes;

    /* Retired and deferred-destroy lists populated under retire_lock (< 50 ns). */
    DfmGpuBacking *retired;
    DfmRetiredKernel *retired_kernels;
    DfmMetalSlab *deferred_dead_slabs;
    DfmDeferredBuf *deferred_bufs;
    PooledGpuBuf deferred_inline[DFM_DEFERRED_INLINE_CAP];
    int deferred_inline_count;
    _Atomic int pool_needs_trim;

    /* Atomic telemetry counters (read lock-free on normal schedulers). */
    _Atomic int64_t total_tracked_bytes;
    _Atomic int64_t live_bytes;
    _Atomic int64_t inflight_upload_bytes;
    _Atomic int64_t retired_bytes;
    _Atomic int64_t pending_retire_bytes;
    _Atomic int64_t scratch_bytes;
    _Atomic int64_t quarantined_bytes;
    _Atomic uint64_t quarantined_buf_count;
    _Atomic int64_t peak_bytes;
    _Atomic uint64_t alloc_seq;
    _Atomic uint64_t retired_kernels_count;
    _Atomic uint64_t pending_retire_kernels_count;
    _Atomic uint64_t destroyed_kernels_count;
};

typedef struct {
    DfmGpuDevice *dev;
    int32_t stream_id;
} DfmGpuStreamHandle;

typedef struct {
    DfmGpuDevice *dev;
    DfmGpuBacking *backing; /* NULL for zero-byte buffers or once deallocated */
    int64_t nbytes;
    int deallocated;
    int donation_pending;   /* Guarded by dev->retire_lock: 0=idle, 1=reserved, 2=dealloc_requested */
} DfmGpuBuf;

typedef struct {
    DfmGpuDevice *dev;
    uint64_t state_addr;
    dfm_gpu_exec_fn exec_fn;
    dfm_gpu_destroy_fn destroy_fn;
    DfmRetiredKernel *retire_node; /* Pre-allocated at load time so dtor never mallocs */
    _Atomic uint64_t used_seq[DFM_MAX_STREAMS];
} DfmGpuKernel;

typedef enum {
    DFM_GPU_MODE_DEVICE_SYNC = 0,
    DFM_GPU_MODE_DEVICE_ASYNC = 1,
    DFM_GPU_MODE_HOST = 2
} DfmGpuInvokeMode;

typedef enum {
    DFM_FROM_BIN_COPY = 0,
    DFM_FROM_BIN_PREALLOC_HOST = 1,
    DFM_FROM_BIN_SLAB_VIEW = 2,
    DFM_FROM_BIN_NEW_SLAB = 3
} DfmFromBinSubmode;

typedef enum {
    DFM_JOB_LOAD_KERNEL_INIT = 0,
    DFM_JOB_FROM_BINARY = 1,
    DFM_JOB_TO_BINARY = 2,
    DFM_JOB_INVOKE = 3,
    DFM_JOB_SYNC = 4,
    DFM_JOB_CLEAR_CACHE = 5,
    DFM_JOB_TRIM_POOL = 6,
    DFM_JOB_MEM_INFO = 7,
    DFM_JOB_DEVICE_INFO = 8,
    DFM_JOB_TO_POINTER = 9,
    DFM_JOB_FROM_POINTER = 10,
    DFM_JOB_TO_DLPACK = 11,
    DFM_JOB_FROM_DLPACK = 12,
    DFM_JOB_METAL4 = 13,
    DFM_JOB_RESET_M4 = 14
} DfmGpuJobKind;

struct DfmGpuJob {
    DfmGpuJobKind kind;
    struct DfmGpuJob *next;

    DfmGpuDevice *dev;
    ErlNifEnv *env;
    ErlNifPid caller;
    ERL_NIF_TERM ref;
    int has_bin_in; /* 1 if job->env holds copied input binaries -> use separate msg_env */

    union {
        struct {
            dfm_gpu_init_fn init_fn;
            dfm_gpu_exec_fn exec_fn;
            dfm_gpu_destroy_fn destroy_fn;
            DfmRetiredKernel *retire_node;
        } load_kernel;

        struct {
            DfmFromBinSubmode submode;
            ERL_NIF_TERM bin_term;
            int64_t nbytes;
            int64_t ab;
            void *host_mem;
            int64_t host_cap;
            DfmMetalSlab *slab;
            int64_t slab_offset;
            int inflight_accounted;
        } from_bin;

        struct {
            DfmGpuBacking *backing;
            int64_t nbytes;
            int64_t copy_len;
        } to_bin;

        struct {
            DfmGpuKernel *kernel;
            ERL_NIF_TERM plan_term; /* Valid when job->kind == DFM_JOB_METAL4 */
            DfmGpuInvokeMode mode;
            int64_t scratch_bytes;
            int64_t q_scratch;
            int64_t hard_needed;
            int64_t retry_needed;
            unsigned int in_len;
            unsigned int out_len;
            int64_t num_dims;
            int has_donations;
            int pinned_any;
            void *slab_mem; /* Single contiguous allocation for all invoke arrays */
            DfmGpuBuf **in_bufs;
            DfmGpuBacking **pinned_ins;
            ERL_NIF_TERM *in_bin_terms;
            unsigned char *in_is_bin;
            unsigned char *in_is_scalar;
            uint64_t *in_scalars;
            int64_t *in_allocs;
            int64_t *out_sizes;
            int64_t *out_allocs;
            int64_t *don_slots;
            unsigned char *don_est;
            int64_t *dims;
        } invoke;

        struct {
            uint64_t target_seq; /* 0 = full sync + drain */
        } sync;

        struct {
            DfmGpuBacking *backing;
            int64_t nbytes;
            int do_sync;
        } to_ptr;

        struct {
            uint64_t addr;
            int64_t nbytes;
            int writable;
            int copy_if_unaligned;
        } from_ptr;

        struct {
            DfmGpuBacking *backing;
            int64_t nbytes;
            int do_sync;
            int versioned;
            uint8_t type_code;
            uint8_t bits;
            int32_t ndim;
            int64_t shape[DFM_DLPACK_MAX_NDIM];
        } to_dlpack;

        struct {
            DfmDlpackCapsule *cap; /* Non-NULL if from BEAM capsule (held in state=1 until done) */
            void *dlm;
            int versioned;
            uint64_t eff_addr;
            int64_t nbytes;
            int32_t dl_device_type;
            uint8_t type_code;
            uint8_t bits;
            int32_t ndim;
            int64_t shape[DFM_DLPACK_MAX_NDIM];
            int copy_if_unaligned;
            int copy_if_host;
        } from_dlpack;
    } u;
};

static ErlNifResourceType *DFM_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_RUNTIME_TYPE = NULL;
static ErlNifResourceType *DFM_CPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_STREAM_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_DLPACK_CAPSULE_TYPE = NULL;
static ErlNifResourceType *DFM_DLPACK_CPU_BUF_TYPE = NULL;

/*
 * Process-lifetime Mojo runtime lock & hot-upgrade ABI contract.
 * Bump DFM_NIF_STATE_ABI whenever ANY resource struct layout, dtor contract,
 * DfmRtState, DfmNifPriv, DfmCpuPool, DfmStackTrampolinePool, DfmRangeJob,
 * DfmGpuDevice, DfmGpuStream, DfmGpuBacking, DfmGpuJob, DfmMetalSlab,
 * DfmDlpackCapsule, DfmDlpackCpuBuf, or synchronization protocol changes.
 */
#define DFM_NIF_PRIV_MAGIC 0x44464d4eu
#define DFM_NIF_STATE_ABI  15u
#define DFM_POOL_WAKE_SLOTS 64
#if defined(__aarch64__) || defined(__x86_64__) || defined(__i386__)
#define DFM_POOL_SPIN_ITERS 10000
#else
#define DFM_POOL_SPIN_ITERS 0
#endif

static inline void dfm_cpu_pause(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("isb" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__riscv)
    /* Base RV32I/RV64I Zihintpause encoding (FENCE W, 0 = 0x0100000f), safe NOP on all RV cores. */
    __asm__ __volatile__(".insn i 0x0f, 0, x0, x0, 0x010" ::: "memory");
#else
    sched_yield();
#endif
}

typedef struct {
    int32_t device_id;
    DfmGpuDevice *dev; /* pinned for process lifetime via enif_keep_resource */
} DfmPinnedGpuEntry;

typedef struct {
    dfm_range_fn fn;
    dfm_par_cb_fn cb_fn;
    int64_t *cb_arg;
    uint64_t cpu_ctx_addr;
    const uint64_t *inputs;
    const uint64_t *outputs;
    const int64_t *dims;
    int64_t num_dims;
    int64_t total_items;
    int64_t chunk_size;
    _Atomic uint64_t next_pos;
    _Atomic int32_t err_rc;
} DfmRangeJob;

typedef struct {
    pthread_mutex_t busy_lock;
    pthread_mutex_t wake_lock;
    pthread_cond_t wake_conds[DFM_POOL_WAKE_SLOTS];
    pthread_cond_t wake_cond_high;
    pthread_cond_t done_cond;
    int wake_conds_init;
    int64_t spawned_workers;
    uint64_t epoch;
    _Atomic uint64_t state;
    _Atomic int64_t done_workers;
    _Atomic uint64_t sleeping_mask;
    _Atomic int64_t sleeping_high;
    _Atomic int caller_sleeping;
    DfmRangeJob *job;
#if defined(__linux__)
    uint8_t *affinity_bytes;
    size_t affinity_len;
    uint64_t affinity_gen;
    _Atomic uint64_t affinity_gen_atomic;
    cpu_set_t *default_set;
    size_t default_set_size;
#endif
} DfmCpuPool;

typedef struct {
    DfmKernelAbi abi_kind;
    void *fn_ptr;
    const uint64_t *inputs;
    const uint64_t *outputs;
    uint64_t cpu_ctx_addr;
    int64_t *dims_ptr;
    int64_t num_dims;
    int64_t resolved_threads;
    long online_cpus;
    const uint8_t *aff_bytes;
    size_t aff_len;
    int32_t rc;
} DfmTrampolineJob;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work_cond;
    pthread_cond_t done_cond;
    pthread_t tid;
    int started;
    int shutdown;
    int has_work;
    int done;
    _Atomic int worker_exited;
    DfmTrampolineJob *job;
} DfmTrampolineSlot;

/*
 * Orthogonal large-stack worker pool for CPU kernels that require more stack space
 * than BEAM Dirty CPU scheduler threads provide (e.g. 328 KiB on Linux vs 512 KiB
 * Mojo linalg.matmul frames). Kept completely separate from DfmCpuPool so kernels
 * invoked through a trampoline slot retain full parallel DfmCpuPool execution.
 */
typedef struct {
    pthread_mutex_t pool_lock;
    int shutting_down;
    int slot_count;
    uint32_t busy_mask;
    _Atomic int64_t owner_pid;
    _Atomic int atexit_ran;
    DfmTrampolineSlot slots[DFM_TRAMPOLINE_MAX_SLOTS];
} DfmStackTrampolinePool;

typedef struct {
    pthread_mutex_t lock;
    _Atomic int locked;
    _Atomic int tainted;
    char *sha;
    size_t sha_len;
    char **basenames;
    const void **bases;
    dev_t *devs;
    ino_t *inos;
    size_t lib_count;
    _Atomic uint64_t last_loader_gen;
    DfmPinnedGpuEntry *gpu_ctxs;
    size_t gpu_ctx_count;
    size_t gpu_ctx_cap;
    _Atomic int gpu_atexit_registered; /* 0 = unregistered, 1 = registering, 2 = registered */
    DfmCpuPool cpu_pool;
    DfmStackTrampolinePool trampoline_pool;
    DfmM4Counters m4_counters;
    int m4_ctx_state;           /* 0 = uninitialized, 1 = ready, -1 = failed/disabled */
    int m4_fast_nax_ok;
    int m4_staged_w4_ok;
    int m4_prefill_nax_ok;
    char m4_ctx_reason[128];
} DfmRtState;

#ifdef DFM_METAL4_BRIDGE
#define DFM_NIF_BUILD_FLAGS (1u | ((uint32_t)DFM_M4_BRIDGE_ABI << 8))
#else
#define DFM_NIF_BUILD_FLAGS 0u
#endif

typedef struct {
    uint32_t magic;
    uint32_t abi;
    int pinned;
    uint32_t build_flags;
    DfmRtState *rt;
} DfmNifPriv;

/* Compile-time ABI v15 layout & constant pins (portable across LP64 targets). */
_Static_assert(DFM_NIF_STATE_ABI == 15u, "Update ABI layout pins when bumping DFM_NIF_STATE_ABI");
_Static_assert(DFM_MAX_STREAMS == 8, "DFM_MAX_STREAMS changes DfmGpuDevice/Backing/Kernel ABI");
_Static_assert(DFM_DEFERRED_INLINE_CAP == 16, "DFM_DEFERRED_INLINE_CAP changes DfmGpuDevice ABI");
_Static_assert(DFM_POOL_WAKE_SLOTS == 64, "DFM_POOL_WAKE_SLOTS changes DfmCpuPool ABI");
_Static_assert(DFM_TRAMPOLINE_MAX_SLOTS == 16, "DFM_TRAMPOLINE_MAX_SLOTS changes DfmStackTrampolinePool ABI");
_Static_assert(DFM_CPU_DIMS_TAIL_SLOTS == 3, "CPU ENTRY ABI dims tail slot count mismatch");
_Static_assert(offsetof(DfmNifPriv, magic) == 0, "DfmNifPriv.magic offset mismatch");
_Static_assert(offsetof(DfmNifPriv, abi) == 4, "DfmNifPriv.abi offset mismatch");
_Static_assert(offsetof(DfmNifPriv, pinned) == 8, "DfmNifPriv.pinned offset mismatch");
_Static_assert(offsetof(DfmNifPriv, build_flags) == 12, "DfmNifPriv.build_flags offset mismatch");
_Static_assert(offsetof(DfmGpuDevice, empty_buf_addr) == 0, "DfmGpuDevice.empty_buf_addr offset mismatch");
_Static_assert(
    offsetof(DfmGpuDevice, supports_host_wrap) ==
        offsetof(DfmGpuDevice, unified_mem) + sizeof(int),
    "DfmGpuDevice.supports_host_wrap offset mismatch"
);
_Static_assert(
    offsetof(DfmGpuDevice, use_metal_slabs) ==
        offsetof(DfmGpuDevice, supports_host_wrap) + sizeof(int),
    "DfmGpuDevice.use_metal_slabs offset mismatch"
);
_Static_assert(
    sizeof(((DfmGpuDevice *)0)->streams) == DFM_MAX_STREAMS * sizeof(DfmGpuStream *),
    "DfmGpuDevice.streams size mismatch"
);
_Static_assert(
    sizeof(((DfmGpuDevice *)0)->deferred_inline) == DFM_DEFERRED_INLINE_CAP * sizeof(PooledGpuBuf),
    "DfmGpuDevice.deferred_inline size mismatch"
);
_Static_assert(offsetof(DfmRtState, lock) == 0, "DfmRtState.lock offset mismatch");
_Static_assert(offsetof(DfmRtState, locked) < offsetof(DfmRtState, tainted), "DfmRtState ordering changed");
_Static_assert(offsetof(DfmRtState, gpu_ctx_cap) < offsetof(DfmRtState, gpu_atexit_registered), "DfmRtState atexit ordering changed");
_Static_assert(offsetof(DfmRtState, cpu_pool) < offsetof(DfmRtState, trampoline_pool), "DfmRtState pool ordering changed");
_Static_assert(offsetof(DfmRtState, trampoline_pool) < offsetof(DfmRtState, m4_counters), "DfmRtState m4 ordering changed");
#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(DfmNifPriv) == 24, "DfmNifPriv 64-bit ABI size mismatch");
_Static_assert(offsetof(DfmNifPriv, rt) == 16, "DfmNifPriv.rt 64-bit offset mismatch");
_Static_assert(sizeof(DfmGpuStreamHandle) == 16, "DfmGpuStreamHandle 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmGpuBuf) == 32, "DfmGpuBuf 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmDlpackCapsule) == 16, "DfmDlpackCapsule 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmDlpackCpuBuf) == 16, "DfmDlpackCpuBuf 64-bit ABI size mismatch");
_Static_assert(sizeof(PooledGpuBuf) == 40, "PooledGpuBuf 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmPinnedGpuEntry) == 16, "DfmPinnedGpuEntry 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmMetalSlab) == 56, "DfmMetalSlab 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmGpuKernel) == 104, "DfmGpuKernel 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmGpuBacking) == 168, "DfmGpuBacking 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmPendingHostOwner) == 32, "DfmPendingHostOwner 64-bit ABI size mismatch");
#endif

static DfmRtState g_local_rt_state = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .locked = 0,
    .tainted = 0,
    .gpu_atexit_registered = 0,
    .cpu_pool = {
        .busy_lock = PTHREAD_MUTEX_INITIALIZER,
        .wake_lock = PTHREAD_MUTEX_INITIALIZER,
        .wake_cond_high = PTHREAD_COND_INITIALIZER,
        .done_cond = PTHREAD_COND_INITIALIZER,
        .wake_conds_init = 0,
        .spawned_workers = 0,
        .epoch = 0,
        .state = 0,
        .done_workers = 0,
        .sleeping_mask = 0,
        .sleeping_high = 0,
        .caller_sleeping = 0,
        .job = NULL
    },
    .trampoline_pool = {
        .pool_lock = PTHREAD_MUTEX_INITIALIZER,
        .shutting_down = 0,
        .slot_count = 0,
        .busy_mask = 0,
        .owner_pid = 0,
        .atexit_ran = 0
    }
};
static _Atomic(DfmRtState *) g_rt_ptr = &g_local_rt_state;
static DfmNifPriv g_dfm_priv = {
    .magic = DFM_NIF_PRIV_MAGIC,
    .abi = DFM_NIF_STATE_ABI,
    .pinned = 0,
    .build_flags = DFM_NIF_BUILD_FLAGS,
    .rt = &g_local_rt_state
};

static inline DfmRtState *get_rt(void) {
    return atomic_load_explicit(&g_rt_ptr, memory_order_acquire);
}

static inline int is_runtime_locked(void) {
    return atomic_load_explicit(&get_rt()->locked, memory_order_acquire) != 0;
}

static inline void dfm_m4_call_record_fallback(void) {
    atomic_fetch_add_explicit(&get_rt()->m4_counters.fallback_count, 1, memory_order_relaxed);
#if defined(DFM_NIF_TEST_HARNESS)
    if (g_dfm_m4_test_ops.record_fallback) g_dfm_m4_test_ops.record_fallback();
#endif
}

static inline void dfm_m4_call_record_queue_switch(void) {
    atomic_fetch_add_explicit(&get_rt()->m4_counters.queue_switch_count, 1, memory_order_relaxed);
#if defined(DFM_NIF_TEST_HARNESS)
    if (g_dfm_m4_test_ops.record_queue_switch) g_dfm_m4_test_ops.record_queue_switch();
#endif
}

/* ---------------- Common Term & Allocation Helpers ---------------- */

static size_t dfm_effective_stack_size(size_t requested) {
    size_t sz = requested;
#ifdef PTHREAD_STACK_MIN
    long min_stack = (long)PTHREAD_STACK_MIN;
    if (min_stack > 0 && sz < (size_t)min_stack) {
        sz = (size_t)min_stack;
    }
#endif
#ifdef _SC_THREAD_STACK_MIN
    long dyn_min = sysconf(_SC_THREAD_STACK_MIN);
    if (dyn_min > 0 && sz < (size_t)dyn_min) {
        sz = (size_t)dyn_min;
    }
#endif
    long pg = sysconf(_SC_PAGESIZE);
    if (pg > 0) {
        size_t page = (size_t)pg;
        size_t rem = sz % page;
        if (rem != 0 && sz <= SIZE_MAX - (page - rem)) {
            sz += page - rem;
        }
    }
    return sz;
}

static ERL_NIF_TERM make_bin_len(ErlNifEnv *env, const char *s, size_t len) {
    ERL_NIF_TERM term = 0;
    unsigned char *buf = enif_make_new_binary(env, len, &term);
    if (buf && len > 0) {
        memcpy(buf, s, len);
    }
    return term;
}

static ERL_NIF_TERM make_cstr_binary(ErlNifEnv *env, const char *s) {
    return make_bin_len(env, s ? s : "", s ? strlen(s) : 0);
}

static ERL_NIF_TERM make_error_binary(ErlNifEnv *env, const char *msg) {
    return enif_make_tuple2(env, g_atoms.error, make_cstr_binary(env, msg));
}

static ERL_NIF_TERM make_error_tagged(ErlNifEnv *env, ERL_NIF_TERM tag, ERL_NIF_TERM detail) {
    return enif_make_tuple2(env, g_atoms.error, enif_make_tuple2(env, tag, detail));
}

static ERL_NIF_TERM make_oom_error(ErlNifEnv *env, int hard, int64_t needed) {
    return make_error_tagged(
        env,
        hard ? g_atoms.oom_hard : g_atoms.oom_retry,
        enif_make_int64(env, needed)
    );
}

/* Copies an Erlang binary into a NUL-terminated C string; rejects embedded NUL bytes via *badarg_out. */
static char *bin_to_cstr(const ErlNifBinary *bin, int *badarg_out) {
    if (badarg_out) *badarg_out = 0;
    if (bin->size > 0 && memchr(bin->data, '\0', bin->size) != NULL) {
        if (badarg_out) *badarg_out = 1;
        return NULL;
    }
    char *s = (char *)malloc(bin->size + 1);
    if (!s) {
        return NULL;
    }
    if (bin->size > 0) {
        memcpy(s, bin->data, bin->size);
    }
    s[bin->size] = '\0';
    return s;
}

static int parse_dims_tuple(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    int64_t *stack_buf,
    int stack_cap,
    int extra_slots,
    int64_t **out_ptr,
    int64_t *out_len
) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    if (!enif_get_tuple(env, term, &arity, &elems)) {
        return 0;
    }
    int total_slots = arity + extra_slots;
    if (total_slots == 0) {
        *out_ptr = NULL;
        *out_len = 0;
        return 1;
    }
    int64_t *buf = stack_buf;
    if (total_slots > stack_cap) {
        buf = (int64_t *)malloc((size_t)total_slots * sizeof(int64_t));
        if (!buf) {
            return -1;
        }
    }
    for (int i = 0; i < arity; i++) {
        ErlNifSInt64 v = 0;
        if (!enif_get_int64(env, elems[i], &v)) {
            if (buf != stack_buf) free(buf);
            return 0;
        }
        buf[i] = (int64_t)v;
    }
    for (int i = arity; i < total_slots; i++) {
        buf[i] = 0;
    }
    *out_ptr = buf;
    *out_len = (int64_t)arity;
    return 1;
}

static int parse_cpu_ctx_opt(ErlNifEnv *env, ERL_NIF_TERM term, uint64_t *out_addr) {
    if (enif_is_identical(term, g_atoms.nil)) {
        *out_addr = 0;
        return 1;
    }
    DfmCpuCtx *ctx = NULL;
    if (enif_get_resource(env, term, DFM_CPU_CTX_TYPE, (void **)&ctx) && ctx != NULL && ctx->ctx_addr != 0) {
        *out_addr = ctx->ctx_addr;
        return 1;
    }
    return 0;
}

/* ---------------- Dynamic OS Loader Runtime Isolation ---------------- */

static const char *path_basename(const char *path) {
    if (!path) return "";
    const char *slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static int basename_matches_runtime(const char *bn, const char *target) {
    if (strcmp(bn, target) == 0) return 1;
    size_t tlen = strlen(target);
    if (tlen > 3 && strcmp(target + tlen - 3, ".so") == 0) {
        if (strncmp(bn, target, tlen) == 0 && bn[tlen] == '.') return 1;
    }
    return 0;
}

#if defined(__APPLE__)
static _Atomic uint64_t g_darwin_add_gen = 1;
static pthread_once_t g_darwin_dyld_once = PTHREAD_ONCE_INIT;

static void darwin_image_added_cb(const struct mach_header *mh, intptr_t vmaddr_slide) {
    (void)mh;
    (void)vmaddr_slide;
    atomic_fetch_add_explicit(&g_darwin_add_gen, 1, memory_order_relaxed);
}

static void register_darwin_dyld_cb(void) {
    _dyld_register_func_for_add_image(darwin_image_added_cb);
}
#elif defined(__linux__)
static int linux_gen_cb(struct dl_phdr_info *info, size_t size, void *data) {
    if (size >= offsetof(struct dl_phdr_info, dlpi_adds) + sizeof(info->dlpi_adds)) {
        *(uint64_t *)data = (uint64_t)info->dlpi_adds;
    }
    return 1;
}
#endif

static uint64_t current_loader_gen(void) {
#if defined(__APPLE__)
    /* Only register a process-lifetime dyld callback when this NIF image is pinned. */
    if (!g_dfm_priv.pinned) return 0;
    pthread_once(&g_darwin_dyld_once, register_darwin_dyld_cb);
    return atomic_load_explicit(&g_darwin_add_gen, memory_order_acquire);
#elif defined(__linux__)
    uint64_t gen = 0;
    dl_iterate_phdr(linux_gen_cb, &gen);
    return gen;
#else
    return 0;
#endif
}

typedef int (*loader_visit_fn)(const char *name, const void *base, void *ctx);

typedef struct {
    loader_visit_fn fn;
    void *ctx;
} LoaderVisitWrap;

#if defined(__linux__)
static int linux_visit_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    LoaderVisitWrap *w = (LoaderVisitWrap *)data;
    if (!info->dlpi_name || info->dlpi_name[0] == '\0') return 0;
    return w->fn(info->dlpi_name, (const void *)(uintptr_t)info->dlpi_addr, w->ctx);
}
#endif

static void visit_loaded_images(loader_visit_fn fn, void *ctx) {
#if defined(__APPLE__)
    uint32_t n = _dyld_image_count();
    for (uint32_t i = 0; i < n; i++) {
        const char *name = _dyld_get_image_name(i);
        if (!name || name[0] == '\0') continue;
        if (fn(name, (const void *)_dyld_get_image_header(i), ctx) != 0) break;
    }
#elif defined(__linux__)
    LoaderVisitWrap wrap = { .fn = fn, .ctx = ctx };
    dl_iterate_phdr(linux_visit_cb, &wrap);
#else
    (void)fn;
    (void)ctx;
#endif
}

typedef struct {
    DfmRtState *rt;
    int conflict;
    char conflict_name[512];
} PostLockCheckCtx;

static int post_lock_visit_cb(const char *name, const void *base, void *data) {
    PostLockCheckCtx *chk = (PostLockCheckCtx *)data;
    DfmRtState *rt = chk->rt;
    const char *bn = path_basename(name);
    for (size_t i = 0; i < rt->lib_count; i++) {
        if (basename_matches_runtime(bn, rt->basenames[i])) {
            if (rt->bases == NULL || base != rt->bases[i]) {
                snprintf(chk->conflict_name, sizeof(chk->conflict_name), "%s", name);
                chk->conflict = 1;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}

/*
 * Fast O(1)-when-clean post-dlopen check: if monotonic loader add counter has not increased since
 * last verified check, returns 0 without scanning. Otherwise inspects mapped images directly
 * inside the loader callback (avoiding post-unlock dlpi_name UAF) and verifies base addresses.
 */
static int verify_no_foreign_runtime_mapped(char *conflict_buf, size_t conflict_cap) {
    if (!is_runtime_locked()) {
        return 0;
    }
    DfmRtState *rt = get_rt();
    if (atomic_load_explicit(&rt->tainted, memory_order_acquire) != 0) {
        snprintf(conflict_buf, conflict_cap, "runtime lock tainted by earlier foreign library conflict");
        return 1;
    }

    uint64_t gen = current_loader_gen();
    if (gen != 0 && gen == atomic_load_explicit(&rt->last_loader_gen, memory_order_acquire)) {
        return 0;
    }

    PostLockCheckCtx chk;
    memset(&chk, 0, sizeof(chk));
    chk.rt = rt;
    visit_loaded_images(post_lock_visit_cb, &chk);

    if (chk.conflict) {
        atomic_store_explicit(&rt->tainted, 1, memory_order_release);
        snprintf(conflict_buf, conflict_cap, "%s", chk.conflict_name[0] ? chk.conflict_name : "unknown");
        return 1;
    }

    if (gen != 0) {
        atomic_store_explicit(&rt->last_loader_gen, gen, memory_order_release);
    }
    return 0;
}

#include "dfm_standalone_verify.h"

typedef struct {
    int conflict;
    char conflict_name[512];
} UnlockedModCheckCtx;

static int unlocked_mod_visit_cb(const char *name, const void *base, void *data) {
    (void)base;
    UnlockedModCheckCtx *chk = (UnlockedModCheckCtx *)data;
    const char *bn = path_basename(name);
    if (is_modular_runtime_basename(bn)) {
        snprintf(chk->conflict_name, sizeof(chk->conflict_name), "%s", name);
        chk->conflict = 1;
        return 1;
    }
    return 0;
}

static int verify_no_modular_runtime_mapped(char *conflict_buf, size_t conflict_cap) {
    DfmRtState *rt = get_rt();
    if (atomic_load_explicit(&rt->tainted, memory_order_acquire) != 0) {
        snprintf(conflict_buf, conflict_cap, "runtime lock tainted by earlier foreign library conflict");
        return 1;
    }
    UnlockedModCheckCtx chk;
    memset(&chk, 0, sizeof(chk));
    visit_loaded_images(unlocked_mod_visit_cb, &chk);
    if (chk.conflict) {
        atomic_store_explicit(&rt->tainted, 1, memory_order_release);
        snprintf(conflict_buf, conflict_cap, "%s", chk.conflict_name[0] ? chk.conflict_name : "unknown");
        return 1;
    }
    return 0;
}

/*
 * Shared helper for every NIF that calls dlopen(path): enforces process runtime lock before
 * dlopen and runs O(1)-fast post-dlopen foreign runtime check.
 */
static int dlopen_checked(ErlNifEnv *env, const char *path, void **handle_out, ERL_NIF_TERM *err_out) {
    if (!is_runtime_locked()) {
        *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.runtime_not_locked);
        return 0;
    }
    if (atomic_load_explicit(&get_rt()->tainted, memory_order_acquire) != 0) {
        *err_out = make_error_tagged(
            env,
            g_atoms.foreign_runtime,
            make_cstr_binary(env, "runtime lock tainted by earlier foreign library conflict")
        );
        return 0;
    }
    dlerror();
    void *h = dlopen(path, DFM_DLOPEN_FLAGS);
    if (!h) {
        const char *err = dlerror();
        *err_out = make_error_tagged(env, g_atoms.dlopen_failed, make_cstr_binary(env, err ? err : "dlopen failed"));
        return 0;
    }
    char foreign[512];
    foreign[0] = '\0';
    if (verify_no_foreign_runtime_mapped(foreign, sizeof(foreign))) {
        *err_out = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, foreign[0] ? foreign : "unknown"));
        return 0;
    }
    *handle_out = h;
    return 1;
}

#if defined(__linux__) && defined(__GLIBC__)
static pthread_mutex_t g_dl_tmp_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_dl_tmp_dir[PATH_MAX - 64];
static int g_dl_tmp_dir_ready = 0; /* 0 = uninit, 1 = created, -1 = unavailable */
static _Atomic uint64_t g_dl_tmp_seq = 0;

static void cleanup_dl_tmp_dir(void) {
    if (g_dl_tmp_dir[0] != '\0') {
        (void)rmdir(g_dl_tmp_dir);
    }
}

static const char *get_glibc_dl_tmp_dir(void) {
    pthread_mutex_lock(&g_dl_tmp_lock);
    if (g_dl_tmp_dir_ready == 0) {
        const char *base = getenv("TMPDIR");
        if (!base || base[0] == '\0') {
            base = "/tmp";
        }
        size_t blen = strlen(base);
        while (blen > 1 && base[blen - 1] == '/') {
            blen--;
        }
        if (blen + sizeof("/dfm_dl_XXXXXX") < sizeof(g_dl_tmp_dir)) {
            memcpy(g_dl_tmp_dir, base, blen);
            memcpy(g_dl_tmp_dir + blen, "/dfm_dl_XXXXXX", sizeof("/dfm_dl_XXXXXX"));
            if (mkdtemp(g_dl_tmp_dir) != NULL) {
                (void)chmod(g_dl_tmp_dir, 0700);
                (void)atexit(cleanup_dl_tmp_dir);
                g_dl_tmp_dir_ready = 1;
            } else {
                g_dl_tmp_dir[0] = '\0';
                g_dl_tmp_dir_ready = -1;
            }
        } else {
            g_dl_tmp_dir[0] = '\0';
            g_dl_tmp_dir_ready = -1;
        }
    }
    const char *res = (g_dl_tmp_dir_ready == 1) ? g_dl_tmp_dir : NULL;
    pthread_mutex_unlock(&g_dl_tmp_lock);
    return res;
}
#endif

/*
 * CPU kernel dlopen helper: permits loading a verified zero-Modular-runtime standalone
 * shared library even before any Modular runtime is locked. On Linux, opens via
 * /proc/self/fd/<fd> for zero-TOCTOU loading; on Darwin (where dlopen takes a path),
 * verifies the open fd pre-load and validates the mapped Mach-O image post-load via dladdr.
 */
static int dlopen_checked_kernel(
    ErlNifEnv *env,
    const char *path,
    const char *sym,
    void **handle_out,
    void **fn_ptr_out,
    ERL_NIF_TERM *err_out
) {
    if (is_runtime_locked()) {
        void *h = NULL;
        if (!dlopen_checked(env, path, &h, err_out)) {
            return 0;
        }
        dlerror();
        void *fn_ptr = dlsym(h, sym);
        const char *dlsym_err = dlerror();
        if (!fn_ptr || dlsym_err) {
            *err_out = make_error_binary(env, dlsym_err ? dlsym_err : "dlsym failed");
            return 0;
        }
        *handle_out = h;
        *fn_ptr_out = fn_ptr;
        return 1;
    }

    DfmRtState *rt = get_rt();
    if (atomic_load_explicit(&rt->tainted, memory_order_acquire) != 0) {
        *err_out = make_error_tagged(
            env,
            g_atoms.foreign_runtime,
            make_cstr_binary(env, "runtime lock tainted by earlier foreign library conflict")
        );
        return 0;
    }

    struct stat st_before;
    memset(&st_before, 0, sizeof(st_before));
    int fd = open_and_verify_standalone(path, &st_before);
    if (fd < 0) {
        *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.runtime_not_locked);
        return 0;
    }

    void *h = NULL;
    const char *dlopen_err = NULL;
#if defined(__linux__)
    int used_proc_fd = 0;
    char fd_path[64];
    snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", fd);
#if defined(__GLIBC__)
    /*
     * glibc _dl_map_object() matches existing RTLD_NODELETE entries by literal l_name string
     * before opening the file. Passing "/proc/self/fd/<fd>" directly collides whenever POSIX
     * recycles <fd> across consecutive loads. Mint a unique monotonic symlink pointing to
     * "/proc/self/fd/<fd>" inside a 0700 process-private dir so glibc always opens the exact
     * verified fd (zero TOCTOU) while still deduplicating reloads by (st_dev, st_ino).
     */
    if (access(fd_path, R_OK) == 0) {
        const char *tmp_dir = get_glibc_dl_tmp_dir();
        if (tmp_dir != NULL) {
            uint64_t seq = atomic_fetch_add_explicit(&g_dl_tmp_seq, 1, memory_order_relaxed) + 1;
            char link_path[PATH_MAX];
            int n = snprintf(
                link_path,
                sizeof(link_path),
                "%s/k_%ld_%llu.so",
                tmp_dir,
                (long)getpid(),
                (unsigned long long)seq
            );
            if (n > 0 && (size_t)n < sizeof(link_path) && symlink(fd_path, link_path) == 0) {
                used_proc_fd = 1;
                dlerror();
                h = dlopen(link_path, DFM_DLOPEN_FLAGS);
                dlopen_err = h ? NULL : dlerror();
                (void)unlink(link_path);
            }
        }
    }
#else
    if (access(fd_path, R_OK) == 0) {
        used_proc_fd = 1;
        dlerror();
        h = dlopen(fd_path, DFM_DLOPEN_FLAGS);
        dlopen_err = h ? NULL : dlerror();
    }
#endif
    if (!used_proc_fd) {
        struct stat st_now;
        if (stat(path, &st_now) != 0 ||
            st_now.st_dev != st_before.st_dev ||
            st_now.st_ino != st_before.st_ino ||
            st_now.st_size != st_before.st_size ||
            st_now.st_mtim.tv_sec != st_before.st_mtim.tv_sec ||
            st_now.st_mtim.tv_nsec != st_before.st_mtim.tv_nsec) {
            close(fd);
            *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.runtime_not_locked);
            return 0;
        }
        dlerror();
        h = dlopen(path, DFM_DLOPEN_FLAGS);
        dlopen_err = h ? NULL : dlerror();
    }
    close(fd);
#else
    close(fd);
    dlerror();
    h = dlopen(path, DFM_DLOPEN_FLAGS);
    dlopen_err = h ? NULL : dlerror();
#endif

    if (!h) {
        *err_out = make_error_tagged(env, g_atoms.dlopen_failed, make_cstr_binary(env, dlopen_err ? dlopen_err : "dlopen failed"));
        return 0;
    }

    dlerror();
    void *fn_ptr = dlsym(h, sym);
    const char *dlsym_err = dlerror();

    char foreign[512];
    foreign[0] = '\0';
    pthread_mutex_lock(&rt->lock);
    int locked_now = atomic_load_explicit(&rt->locked, memory_order_acquire) != 0;
    int conflict = locked_now
        ? verify_no_foreign_runtime_mapped(foreign, sizeof(foreign))
        : verify_no_modular_runtime_mapped(foreign, sizeof(foreign));
#if defined(__APPLE__)
    if (!conflict && !locked_now) {
        struct stat st_after;
        int stat_ok = (stat(path, &st_after) == 0 &&
                       st_after.st_dev == st_before.st_dev &&
                       st_after.st_ino == st_before.st_ino &&
                       st_after.st_size == st_before.st_size &&
                       st_after.st_mtimespec.tv_sec == st_before.st_mtimespec.tv_sec &&
                       st_after.st_mtimespec.tv_nsec == st_before.st_mtimespec.tv_nsec);
        int mem_ok = 1;
        if (fn_ptr != NULL) {
            Dl_info dli;
            memset(&dli, 0, sizeof(dli));
            if (dladdr(fn_ptr, &dli) == 0 || dli.dli_fbase == NULL) {
                mem_ok = 0;
            } else {
                const struct mach_header_64 *mh = (const struct mach_header_64 *)dli.dli_fbase;
                mem_ok = verify_macho_cmds(mh, (const unsigned char *)(mh + 1));
            }
        }
        if (!stat_ok || !mem_ok) {
            atomic_store_explicit(&rt->tainted, 1, memory_order_release);
            snprintf(foreign, sizeof(foreign), "loaded image failed standalone verification: %s", path);
            conflict = 1;
        }
    }
#elif defined(__linux__)
    if (!conflict && !locked_now && !used_proc_fd) {
        struct stat st_after;
        int stat_ok = (stat(path, &st_after) == 0 &&
                       st_after.st_dev == st_before.st_dev &&
                       st_after.st_ino == st_before.st_ino &&
                       st_after.st_size == st_before.st_size &&
                       st_after.st_mtim.tv_sec == st_before.st_mtim.tv_sec &&
                       st_after.st_mtim.tv_nsec == st_before.st_mtim.tv_nsec);
        int lm_ok = 1;
#if defined(__GLIBC__)
        struct link_map *lm = NULL;
        if (dlinfo(h, RTLD_DI_LINKMAP, &lm) != 0 || lm == NULL || lm->l_name == NULL) {
            lm_ok = 0;
        }
#endif
        if (!stat_ok || !lm_ok) {
            atomic_store_explicit(&rt->tainted, 1, memory_order_release);
            snprintf(foreign, sizeof(foreign), "loaded image changed during standalone load: %s", path);
            conflict = 1;
        }
    }
#endif
    pthread_mutex_unlock(&rt->lock);

    if (conflict) {
        *err_out = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, foreign[0] ? foreign : "unknown"));
        return 0;
    }
    if (!fn_ptr || dlsym_err) {
        *err_out = make_error_binary(env, dlsym_err ? dlsym_err : "dlsym failed");
        return 0;
    }
    *handle_out = h;
    *fn_ptr_out = fn_ptr;
    return 1;
}

/* ---------------- GPU Memory Governance & Stream Helpers ---------------- */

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
            DfmGpuBacking *tail = incoming;
            popped_bytes += backing_tracked_bytes(tail);
            while (tail->next != NULL) {
                tail = tail->next;
                popped_bytes += backing_tracked_bytes(tail);
            }
            /* Transfer popped_bytes from retired_bytes to pending_retire_bytes without undercounting. */
            if (popped_bytes > 0) {
                atomic_fetch_add_explicit(&d->pending_retire_bytes, popped_bytes, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->retired_bytes, popped_bytes, memory_order_relaxed);
            }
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
                    pool_push_idle_m4(d, b->buf_addr, b->host_mem, b->slab, ab, m4b);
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
    if (cur > 0) {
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
    atomic_init(&bk->writer_seq, seq);
    for (int i = 0; i < DFM_MAX_STREAMS; i++) {
        atomic_init(&bk->used_seq[i], (i == writer_stream) ? seq : 0);
    }
    bk->next = NULL;
    bk->m4_buf = NULL;
    bk->host_cap = (origin == DFM_BACKING_OWNED && slab == NULL && host_mem != NULL && d != NULL)
        ? align_up_i64(alloc_bytes, d->page_size)
        : 0;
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

/* Forward declarations for GPU stream worker & lifecycle. */
static void dfm_gpu_exec_job(DfmGpuStream *s, DfmGpuJob *job, ErlNifEnv *inline_env, ERL_NIF_TERM *inline_reply);
static void dfm_gpu_stream_request_stop(DfmGpuStream *s);
static int dfm_gpu_stream_wait_stop_ms(DfmGpuStream *s, int timeout_ms);

static void *dfm_gpu_stream_worker(void *arg) {
    DfmGpuStream *s = (DfmGpuStream *)arg;
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    for (;;) {
        if (atomic_load_explicit(&s->queued_count, memory_order_acquire) == 0 &&
            atomic_load_explicit(&s->shutdown_atomic, memory_order_acquire) == 0) {
            int64_t t0 = dfm_monotonic_ns();
            for (;;) {
                for (int k = 0; k < 64; k++) {
                    dfm_cpu_pause();
                    if (atomic_load_explicit(&s->queued_count, memory_order_acquire) != 0 ||
                        atomic_load_explicit(&s->shutdown_atomic, memory_order_acquire) != 0) {
                        goto pop_next;
                    }
                }
                if (dfm_monotonic_ns() - t0 >= DFM_GPU_SPIN_NS) {
                    break;
                }
            }
            /* Flush any open persistent Metal 4 serial encoder before sleeping on queue_cond. */
            if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, NULL);
                }
            }
        }

pop_next:
        pthread_mutex_lock(&s->queue_lock);
        while (s->head == NULL && !s->shutdown) {
            s->worker_sleeping = 1;
            pthread_cond_wait(&s->queue_cond, &s->queue_lock);
            s->worker_sleeping = 0;
        }
        if (s->head == NULL && s->shutdown) {
            pthread_mutex_unlock(&s->queue_lock);
            break;
        }
        DfmGpuJob *job = s->head;
        s->head = job->next;
        if (s->head == NULL) {
            s->tail = NULL;
        }
        job->next = NULL;
        atomic_fetch_sub_explicit(&s->queued_count, 1, memory_order_release);
        pthread_mutex_unlock(&s->queue_lock);

        dfm_gpu_exec_job(s, job, NULL, NULL);
    }

    if (s->m4_stream != NULL) {
        uint64_t m4_comp = 0;
        int32_t src = dfm_m4_call_stream_sync(s->m4_stream, &m4_comp);
        (void)dfm_stream_advance_m4_completed(s, m4_comp);
        if (src != DFM_M4_OK) {
            dfm_stream_mark_m4_failed(s, m4_comp + 1u);
        } else if (s->m4_failed_seq == 0) {
            s->inflight_q = DFM_Q_IDLE;
        }
    }

    atomic_store_explicit(&s->worker_exited, 1, memory_order_release);
    return NULL;
}

/*
 * Stops and drains all registered GPU stream workers in fixed 16-slot stack batches
 * (zero heap allocation, OOM-safe for >16 devices) under one shared monotonic deadline.
 */
static void dfm_gpu_atexit_drain_with_budget_ms(int budget_ms) {
    DfmRtState *rt_state = get_rt();
    size_t offset = 0;
    /* Broadcast shutdown across all streams first so workers drain concurrently. */
    for (;;) {
        DfmGpuDevice *batch[16];
        size_t n = 0;
        pthread_mutex_lock(&rt_state->lock);
        size_t total = rt_state->gpu_ctx_count;
        while (offset < total && n < 16) {
            batch[n++] = rt_state->gpu_ctxs[offset++].dev;
        }
        pthread_mutex_unlock(&rt_state->lock);
        if (n == 0) break;
        for (size_t i = 0; i < n; i++) {
            DfmGpuDevice *d = batch[i];
            if (!d) continue;
            int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
            for (int k = 0; k < ns; k++) {
                if (d->streams[k] != NULL) {
                    dfm_gpu_stream_request_stop(d->streams[k]);
                }
            }
        }
    }

    int64_t deadline_ns = dfm_monotonic_ns() + (int64_t)budget_ms * 1000000LL;
    offset = 0;
    for (;;) {
        DfmGpuDevice *batch[16];
        size_t n = 0;
        pthread_mutex_lock(&rt_state->lock);
        size_t total = rt_state->gpu_ctx_count;
        while (offset < total && n < 16) {
            batch[n++] = rt_state->gpu_ctxs[offset++].dev;
        }
        pthread_mutex_unlock(&rt_state->lock);
        if (n == 0) break;
        for (size_t i = 0; i < n; i++) {
            DfmGpuDevice *d = batch[i];
            if (!d) continue;
            int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
            for (int k = 0; k < ns; k++) {
                if (d->streams[k] != NULL) {
                    int64_t rem_ns = deadline_ns - dfm_monotonic_ns();
                    int rem_ms = (rem_ns > 0) ? (int)((rem_ns + 999999LL) / 1000000LL) : 0;
                    (void)dfm_gpu_stream_wait_stop_ms(d->streams[k], rem_ms);
                }
            }
        }
    }
}

static void dfm_gpu_atexit_drain(void) {
    dfm_gpu_atexit_drain_with_budget_ms(1000);
}

/*
 * Lock-free 3-state atexit registration stored in shared DfmRtState so ABI-compatible
 * hot-upgraded NIF images never register duplicate handlers and failed atexit() calls
 * are never falsely marked as registered.
 */
static void dfm_ensure_gpu_atexit_registered(void) {
    DfmRtState *rt = get_rt();
    for (;;) {
        int state = atomic_load_explicit(&rt->gpu_atexit_registered, memory_order_acquire);
        if (state == 2) {
            return;
        }
        if (state == 0) {
            int expected = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &rt->gpu_atexit_registered, &expected, 1,
                    memory_order_acq_rel, memory_order_acquire)) {
                int rc = atexit(dfm_gpu_atexit_drain);
                atomic_store_explicit(
                    &rt->gpu_atexit_registered, (rc == 0) ? 2 : 0, memory_order_release
                );
                return;
            }
            continue;
        }
        dfm_cpu_pause();
    }
}

static DfmGpuStream *dfm_gpu_stream_alloc(DfmGpuDevice *d, int32_t stream_id, uint64_t ctx_addr) {
    DfmGpuStream *s = (DfmGpuStream *)calloc(1, sizeof(DfmGpuStream));
    if (!s) return NULL;
    if (pthread_mutex_init(&s->queue_lock, NULL) != 0) {
        free(s);
        return NULL;
    }
    if (pthread_cond_init(&s->queue_cond, NULL) != 0) {
        pthread_mutex_destroy(&s->queue_lock);
        free(s);
        return NULL;
    }
    if (pthread_mutex_init(&s->inline_lock, NULL) != 0) {
        pthread_cond_destroy(&s->queue_cond);
        pthread_mutex_destroy(&s->queue_lock);
        free(s);
        return NULL;
    }
    s->dev = d;
    s->stream_id = stream_id;
    s->ctx_addr = ctx_addr;
    atomic_init(&s->scratch_bytes_atomic, 0);
    atomic_init(&s->has_fault_ranges, 0);
    atomic_init(&s->m4_failed_seq_atomic, 0);
    atomic_init(&s->queued_count, 0);
    atomic_init(&s->shutdown_atomic, 0);
    atomic_init(&s->worker_exited, 0);
    atomic_init(&s->submitted_seq, 0);
    atomic_init(&s->completed_seq, 0);
    atomic_init(&s->retired_seq, 0);
    return s;
}

static int dfm_gpu_stream_start(DfmGpuStream *s) {
    if (!g_dfm_priv.pinned) {
        s->worker_started = 0;
        return 0;
    }
    dfm_ensure_gpu_atexit_registered();
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return -1;
    }
    if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) != 0 ||
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    int rc = pthread_create(&s->worker_tid, &attr, dfm_gpu_stream_worker, s);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        return -1;
    }
    s->worker_started = 1;
    return 0;
}

static void dfm_gpu_stream_request_stop(DfmGpuStream *s) {
    if (!s || !s->worker_started) return;
    pthread_mutex_lock(&s->queue_lock);
    s->shutdown = 1;
    atomic_store_explicit(&s->shutdown_atomic, 1, memory_order_release);
    pthread_cond_broadcast(&s->queue_cond);
    pthread_mutex_unlock(&s->queue_lock);
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_wait_stop_hook)(DfmGpuStream *s) = NULL;
#endif

static int dfm_gpu_stream_wait_stop_ms(DfmGpuStream *s, int timeout_ms) {
    if (!s || !s->worker_started) return 1;
    if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
        return 1;
    }
    int64_t deadline_ns = (timeout_ms > 0)
        ? (dfm_monotonic_ns() + (int64_t)timeout_ms * 1000000LL)
        : 0;
    for (;;) {
#ifdef DFM_NIF_TEST_HOOKS
        if (g_dfm_test_wait_stop_hook != NULL) {
            g_dfm_test_wait_stop_hook(s);
        }
#endif
        if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
            return 1;
        }
        if (timeout_ms >= 0 && dfm_monotonic_ns() >= deadline_ns) {
            return 0;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
        nanosleep(&ts, NULL);
    }
}

static void dfm_gpu_stream_free_unstarted(DfmGpuStream *s) {
    if (!s) return;
    free(s->fault_ranges);
    s->fault_ranges = NULL;
    s->fault_range_count = 0;
    s->fault_range_cap = 0;
    pthread_mutex_destroy(&s->inline_lock);
    pthread_cond_destroy(&s->queue_cond);
    pthread_mutex_destroy(&s->queue_lock);
    free(s);
}

static ERL_NIF_TERM dfm_gpu_submit_job(ErlNifEnv *caller_env, DfmGpuStream *s, DfmGpuJob *job) {
    if (s->worker_started) {
        pthread_mutex_lock(&s->queue_lock);
        if (s->shutdown) {
            pthread_mutex_unlock(&s->queue_lock);
            /* Rare exit race: run inline cleanup / error. */
            ERL_NIF_TERM err = make_error_binary(caller_env, "GPU worker stream is shutting down");
            /* Clean up job resources as if caller died. */
            ErlNifEnv *drop_env = job->env;
            job->env = NULL;
            if (drop_env) enif_free_env(drop_env);
            if (job->kind == DFM_JOB_LOAD_KERNEL_INIT) {
                free(job->u.load_kernel.retire_node);
            } else if (job->kind == DFM_JOB_FROM_BINARY) {
                if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST ||
                    job->u.from_bin.submode == DFM_FROM_BIN_NEW_SLAB) {
                    free(job->u.from_bin.host_mem);
                } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                    slab_release_slice_deferred(job->dev, job->u.from_bin.slab,
                                                job->u.from_bin.host_mem, job->u.from_bin.ab);
                }
                if (job->u.from_bin.inflight_accounted) {
                    atomic_fetch_sub_explicit(&job->dev->inflight_upload_bytes,
                                              job->u.from_bin.ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&job->dev->total_tracked_bytes,
                                              job->u.from_bin.ab, memory_order_release);
                }
            } else if (job->kind == DFM_JOB_TO_BINARY && job->u.to_bin.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_bin.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_TO_POINTER && job->u.to_ptr.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_ptr.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_TO_DLPACK && job->u.to_dlpack.backing != NULL) {
                pthread_mutex_lock(&job->dev->retire_lock);
                backing_unref_locked(job->dev, job->u.to_dlpack.backing);
                pthread_mutex_unlock(&job->dev->retire_lock);
            } else if (job->kind == DFM_JOB_FROM_DLPACK) {
                if (job->u.from_dlpack.cap != NULL) {
                    atomic_store_explicit(&job->u.from_dlpack.cap->state, 0u, memory_order_release);
                    enif_release_resource(job->u.from_dlpack.cap);
                    job->u.from_dlpack.cap = NULL;
                }
            } else if (job->kind == DFM_JOB_INVOKE || job->kind == DFM_JOB_METAL4) {
                if (job->u.invoke.pinned_any) {
                    pthread_mutex_lock(&job->dev->retire_lock);
                    for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                        if (job->u.invoke.pinned_ins[i] != NULL) {
                            backing_unref_locked(job->dev, job->u.invoke.pinned_ins[i]);
                        }
                    }
                    pthread_mutex_unlock(&job->dev->retire_lock);
                }
                for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                    if (job->u.invoke.in_bufs[i] != NULL) {
                        enif_release_resource(job->u.invoke.in_bufs[i]);
                    }
                }
                if (job->u.invoke.kernel) enif_release_resource(job->u.invoke.kernel);
                free(job->u.invoke.slab_mem);
            }
            if (job->dev) enif_release_resource(job->dev);
            free(job);
            return err;
        }
        job->next = NULL;
        if (s->tail != NULL) {
            s->tail->next = job;
            s->tail = job;
        } else {
            s->head = job;
            s->tail = job;
        }
        atomic_fetch_add_explicit(&s->queued_count, 1, memory_order_release);
        if (s->worker_sleeping) {
            pthread_cond_signal(&s->queue_cond);
        }
        pthread_mutex_unlock(&s->queue_lock);
        return g_atoms.pending;
    }

    ERL_NIF_TERM reply = g_atoms.ok;
    /*
     * Unpinned inline fallback under memory_limit: flush retired DLPack-wrapped owned
     * backings outside inline_lock BEFORE entering an allocating job. Only pass
     * force_sync = 1 when tracked_total_bytes + est_alloc > memory_limit so well-below-limit
     * jobs drain already-completed backings without forcing an unnecessary GPU sync stall.
     */
    int64_t mem_limit = atomic_load_explicit(&s->dev->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 &&
        (job->kind == DFM_JOB_FROM_BINARY || job->kind == DFM_JOB_INVOKE ||
         job->kind == DFM_JOB_METAL4 ||
         job->kind == DFM_JOB_FROM_POINTER || job->kind == DFM_JOB_FROM_DLPACK)) {
        int64_t est_alloc = 0;
        if (job->kind == DFM_JOB_FROM_BINARY) {
            est_alloc = job->u.from_bin.inflight_accounted ? 0 : job->u.from_bin.ab;
        } else if (job->kind == DFM_JOB_INVOKE || job->kind == DFM_JOB_METAL4) {
            est_alloc = job->u.invoke.retry_needed;
        } else if (job->kind == DFM_JOB_FROM_POINTER) {
            DfmGpuDevice *d = s->dev;
            int aligned = (d->page_size <= 1) || ((job->u.from_ptr.addr % (uint64_t)d->page_size) == 0);
            if (d->supports_host_wrap && !aligned && job->u.from_ptr.copy_if_unaligned && job->u.from_ptr.nbytes > 0) {
                est_alloc = quantize_alloc_bytes(d, job->u.from_ptr.nbytes);
            }
        } else if (job->kind == DFM_JOB_FROM_DLPACK) {
            DfmGpuDevice *d = s->dev;
            int32_t dl_dev = job->u.from_dlpack.dl_device_type;
            if (dl_dev == kDLCPU && job->u.from_dlpack.nbytes > 0) {
                if (d->supports_host_wrap) {
                    int aligned = (d->page_size <= 1) ||
                                  ((job->u.from_dlpack.eff_addr % (uint64_t)d->page_size) == 0);
                    if (!aligned && job->u.from_dlpack.copy_if_unaligned) {
                        est_alloc = quantize_alloc_bytes(d, job->u.from_dlpack.nbytes);
                    }
                } else if (job->u.from_dlpack.copy_if_host) {
                    est_alloc = quantize_alloc_bytes(d, job->u.from_dlpack.nbytes);
                }
            }
        }
        int need_sync = (add_sat_i64(tracked_total_bytes(s->dev), est_alloc) > mem_limit) ? 1 : 0;
        DfmDlpackDeferList pre_defer = {NULL, NULL, NULL, NULL};
        pthread_mutex_lock(&s->inline_lock);
        int has_pending = (s->pending_retire != NULL || s->pending_host_owners != NULL);
        if (!has_pending) {
            pthread_mutex_lock(&s->dev->retire_lock);
            has_pending = (s->dev->retired != NULL);
            pthread_mutex_unlock(&s->dev->retire_lock);
        }
        if (has_pending) {
            (void)drain_retired_stream_ex(s, need_sync, &pre_defer);
        }
        pthread_mutex_unlock(&s->inline_lock);
        if (pre_defer.head != NULL || pre_defer.host_head != NULL) {
            dfm_gpu_inline_finish_dlpack_deleters(s, &pre_defer, NULL, 0);
        }
    }
    pthread_mutex_lock(&s->inline_lock);
    /* dfm_gpu_exec_job releases s->inline_lock before any env/resource cleanup. */
    dfm_gpu_exec_job(s, job, caller_env, &reply);
    return reply;
}

/* ---------------- Resource Destructors ---------------- */

static void dfm_cpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmCpuCtx *c = (DfmCpuCtx *)obj;
    if (c->ctx_addr != 0 && c->ctx_destroy != NULL) {
        c->ctx_destroy(c->ctx_addr);
        c->ctx_addr = 0;
    }
}

/*
 * Only runs if nif_gpu_init_runtime fails before pinning the singleton device.
 * Pinned devices hold an extra enif_keep_resource(d) for OS process lifetime so
 * this dtor is never reached with live workers in normal production. Note that
 * ERTS frees the resource payload `obj` itself upon return from a dtor; waiting
 * on ALL streams before freeing any d->streams[i] ensures a slow stream j cannot
 * dereference a freed d->streams[i]->completed_seq while stopping.
 */
static void dfm_gpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuDevice *d = (DfmGpuDevice *)obj;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    int all_stopped = 1;
    for (int i = 0; i < ns; i++) {
        if (d->streams[i] != NULL) {
            dfm_gpu_stream_request_stop(d->streams[i]);
        }
    }
    int64_t deadline_ns = dfm_monotonic_ns() + 2000LL * 1000000LL;
    for (int i = 0; i < ns; i++) {
        if (d->streams[i] != NULL) {
            int64_t rem_ns = deadline_ns - dfm_monotonic_ns();
            int rem_ms = (rem_ns > 0) ? (int)((rem_ns + 999999LL) / 1000000LL) : 0;
            if (!dfm_gpu_stream_wait_stop_ms(d->streams[i], rem_ms)) {
                all_stopped = 0;
            }
        }
    }
    if (all_stopped) {
        for (int i = 0; i < ns; i++) {
            if (d->streams[i] != NULL) {
                if (d->streams[i]->m4_scratch != NULL) {
                    dfm_m4_call_unwrap_buf(d->streams[i]->m4_scratch);
                    d->streams[i]->m4_scratch = NULL;
                    d->streams[i]->m4_scratch_bytes = 0;
                }
                if (d->streams[i]->m4_stream != NULL) {
                    dfm_m4_call_stream_destroy(d->streams[i]->m4_stream);
                    d->streams[i]->m4_stream = NULL;
                }
                dfm_gpu_stream_free_unstarted(d->streams[i]);
                d->streams[i] = NULL;
            }
        }
        if (d->m4_ctx != NULL) {
            dfm_m4_call_ctx_destroy(d->m4_ctx);
            d->m4_ctx = NULL;
        }
        if (d->locks_initialized) {
            pthread_mutex_destroy(&d->stream_init_lock);
            pthread_mutex_destroy(&d->pool_lock);
            pthread_mutex_destroy(&d->retire_lock);
            d->locks_initialized = 0;
        }
        free(d->pool);
        d->pool = NULL;
    }
}

static void dfm_gpu_stream_handle_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuStreamHandle *sh = (DfmGpuStreamHandle *)obj;
    if (sh->dev != NULL) {
        enif_release_resource(sh->dev);
        sh->dev = NULL;
    }
}

/* Non-blocking normal-scheduler GC dtor: < 50 ns, zero GPU driver calls. */
static void dfm_gpu_buf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuBuf *b = (DfmGpuBuf *)obj;
    DfmGpuDevice *d = b->dev;
    if (d != NULL) {
        pthread_mutex_lock(&d->retire_lock);
        DfmGpuBacking *bk = b->backing;
        b->backing = NULL;
        b->deallocated = 1;
        if (bk != NULL) {
            backing_unref_locked(d, bk);
        }
        pthread_mutex_unlock(&d->retire_lock);
        enif_release_resource(d);
        b->dev = NULL;
    }
}

/* Non-blocking normal-scheduler GC dtor: < 50 ns, zero malloc, zero GPU driver calls. */
static void dfm_gpu_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuKernel *k = (DfmGpuKernel *)obj;
    DfmGpuDevice *d = k->dev;
    DfmRetiredKernel *node = k->retire_node;
    k->retire_node = NULL;
    uint64_t state_addr = k->state_addr;
    dfm_gpu_destroy_fn destroy_fn = k->destroy_fn;
    uint64_t used_copy[DFM_MAX_STREAMS];
    for (int i = 0; i < DFM_MAX_STREAMS; i++) {
        used_copy[i] = atomic_load_explicit(&k->used_seq[i], memory_order_acquire);
    }
    k->state_addr = 0;
    k->destroy_fn = NULL;
    k->dev = NULL;

    if (d != NULL) {
        if (node != NULL && state_addr != 0 && destroy_fn != NULL) {
            node->state_addr = state_addr;
            node->destroy_fn = destroy_fn;
            memcpy(node->used_seq, used_copy, sizeof(used_copy));
            pthread_mutex_lock(&d->retire_lock);
            node->next = d->retired_kernels;
            d->retired_kernels = node;
            atomic_fetch_add_explicit(&d->retired_kernels_count, 1, memory_order_relaxed);
            pthread_mutex_unlock(&d->retire_lock);
        } else {
            free(node);
        }
        enif_release_resource(d);
    } else {
        free(node);
    }
}

/* Runs outside all mutexes: invokes DLPack deleter iff capsule was never consumed. */
static void dfm_dlpack_capsule_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)obj;
    uint32_t prev = atomic_exchange_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_acq_rel);
    if (prev == 0u || prev == DFM_CAP_CLAIMING || prev == DFM_CAP_CLAIMING_STRIDED_CPU) {
        void *ptr = cap->ptr;
        int ver = cap->versioned;
        cap->ptr = NULL;
        dfm_dlpack_call_deleter(ptr, ver);
    } else {
        cap->ptr = NULL;
    }
}

/* Runs outside all mutexes when a zero-copy kDLCPU resource binary is GC'd. */
static void dfm_dlpack_cpu_buf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmDlpackCpuBuf *cb = (DfmDlpackCpuBuf *)obj;
    void *dlm = cb->dlm;
    int ver = cb->versioned;
    cb->dlm = NULL;
    dfm_dlpack_call_deleter(dlm, ver);
}

/* ---------------- NIF Lifecycle (on_load / on_upgrade) ---------------- */

static void init_atoms(ErlNifEnv *env) {
    g_atoms.ok = enif_make_atom(env, "ok");
    g_atoms.error = enif_make_atom(env, "error");
    g_atoms.nil = enif_make_atom(env, "nil");
    g_atoms.true_atom = enif_make_atom(env, "true");
    g_atoms.false_atom = enif_make_atom(env, "false");
    g_atoms.pending = enif_make_atom(env, "pending");
    g_atoms.need_sync = enif_make_atom(env, "need_sync");
    g_atoms.use_dirty_cpu = enif_make_atom(env, "use_dirty_cpu");
    g_atoms.scalar = enif_make_atom(env, "scalar");
    g_atoms.raw = enif_make_atom(env, "raw");
    g_atoms.entry = enif_make_atom(env, "entry");
    g_atoms.range = enif_make_atom(env, "range");
    g_atoms.device = enif_make_atom(env, "device");
    g_atoms.device_async = enif_make_atom(env, "device_async");
    g_atoms.host = enif_make_atom(env, "host");
    g_atoms.auto_atom = enif_make_atom(env, "auto");
    g_atoms.auto_unified = enif_make_atom(env, "auto_unified");
    g_atoms.discrete = enif_make_atom(env, "discrete");
    g_atoms.unified = enif_make_atom(env, "unified");
    g_atoms.created = enif_make_atom(env, "created");
    g_atoms.existing = enif_make_atom(env, "existing");
    g_atoms.all_atom = enif_make_atom(env, "all");
    g_atoms.errno_atom = enif_make_atom(env, "errno");
    g_atoms.already_deallocated = enif_make_atom(env, "already_deallocated");
    g_atoms.buffer_deallocated = enif_make_atom(env, "buffer_deallocated");
    g_atoms.device_mismatch = enif_make_atom(env, "device_mismatch");
    g_atoms.single_stream_backend = enif_make_atom(env, "single_stream_backend");
    g_atoms.invalid_stream = enif_make_atom(env, "invalid_stream");
    g_atoms.oom_hard = enif_make_atom(env, "oom_hard");
    g_atoms.oom_retry = enif_make_atom(env, "oom_retry");
    g_atoms.dlopen_failed = enif_make_atom(env, "dlopen_failed");
    g_atoms.runtime_mismatch = enif_make_atom(env, "runtime_mismatch");
    g_atoms.foreign_runtime = enif_make_atom(env, "foreign_runtime");
    g_atoms.runtime_not_locked = enif_make_atom(env, "runtime_not_locked");
    g_atoms.kernel_error = enif_make_atom(env, "kernel_error");
    g_atoms.unaligned_pointer = enif_make_atom(env, "unaligned_pointer");
    g_atoms.metal_discrete_pointer_unsupported = enif_make_atom(env, "metal_discrete_pointer_unsupported");
    g_atoms.metal_discrete_dlpack_unsupported = enif_make_atom(env, "metal_discrete_dlpack_unsupported");
    g_atoms.already_consumed = enif_make_atom(env, "already_consumed");
    g_atoms.non_contiguous = enif_make_atom(env, "non_contiguous");
    g_atoms.unsupported_device = enif_make_atom(env, "unsupported_device");
    g_atoms.unsupported_dtype = enif_make_atom(env, "unsupported_dtype");
    g_atoms.invalid_dlpack = enif_make_atom(env, "invalid_dlpack");
    g_atoms.host_to_discrete_copy_required = enif_make_atom(env, "host_to_discrete_copy_required");
    g_atoms.metal4_unsupported = enif_make_atom(env, "metal4_unsupported");
    g_atoms.metal4_bounds_error = enif_make_atom(env, "metal4_bounds_error");

    g_atoms.k_device_id = enif_make_atom(env, "device_id");
    g_atoms.k_device_name = enif_make_atom(env, "device_name");
    g_atoms.k_device_api = enif_make_atom(env, "device_api");
    g_atoms.k_live_bytes = enif_make_atom(env, "live_bytes");
    g_atoms.k_retired_bytes = enif_make_atom(env, "retired_bytes");
    g_atoms.k_pending_retire_bytes = enif_make_atom(env, "pending_retire_bytes");
    g_atoms.k_pooled_bytes = enif_make_atom(env, "pooled_bytes");
    g_atoms.k_scratch_bytes = enif_make_atom(env, "scratch_bytes");
    g_atoms.k_peak_bytes = enif_make_atom(env, "peak_bytes");
    g_atoms.k_memory_limit = enif_make_atom(env, "memory_limit");
    g_atoms.k_cache_limit = enif_make_atom(env, "cache_limit");
    g_atoms.k_device_free = enif_make_atom(env, "device_free");
    g_atoms.k_device_total = enif_make_atom(env, "device_total");
    g_atoms.k_unified_memory = enif_make_atom(env, "unified_memory");
    g_atoms.k_host_wrap = enif_make_atom(env, "host_wrap");
    g_atoms.k_alloc_seq = enif_make_atom(env, "alloc_seq");
    g_atoms.k_retired_kernels = enif_make_atom(env, "retired_kernels");
    g_atoms.k_pending_retire_kernels = enif_make_atom(env, "pending_retire_kernels");
    g_atoms.k_destroyed_kernels = enif_make_atom(env, "destroyed_kernels");
    g_atoms.k_pinned_staging_threshold = enif_make_atom(env, "pinned_staging_threshold");
    g_atoms.k_pinned_staging_chunk_bytes = enif_make_atom(env, "pinned_staging_chunk_bytes");
    g_atoms.k_device_type = enif_make_atom(env, "device_type");
    g_atoms.k_ndim = enif_make_atom(env, "ndim");
    g_atoms.k_shape = enif_make_atom(env, "shape");
    g_atoms.k_dtype_code = enif_make_atom(env, "dtype_code");
    g_atoms.k_dtype_bits = enif_make_atom(env, "dtype_bits");
    g_atoms.k_dtype_lanes = enif_make_atom(env, "dtype_lanes");
    g_atoms.k_byte_offset = enif_make_atom(env, "byte_offset");
    g_atoms.k_contiguous = enif_make_atom(env, "contiguous");
    g_atoms.k_version = enif_make_atom(env, "version");
    g_atoms.k_compiled = enif_make_atom(env, "compiled");
    g_atoms.k_available = enif_make_atom(env, "available");
    g_atoms.k_enabled = enif_make_atom(env, "enabled");
    g_atoms.k_apple10_nax = enif_make_atom(env, "apple10_nax");
    g_atoms.k_context_ready = enif_make_atom(env, "context_ready");
    g_atoms.k_fast_nax_ok = enif_make_atom(env, "fast_nax_ok");
    g_atoms.k_staged_w4_ok = enif_make_atom(env, "staged_w4_ok");
    g_atoms.k_prefill_nax_ok = enif_make_atom(env, "prefill_nax_ok");
    g_atoms.k_metallib_bytes = enif_make_atom(env, "metallib_bytes");
    g_atoms.k_kernel_count = enif_make_atom(env, "kernel_count");
    g_atoms.k_bridge_abi = enif_make_atom(env, "bridge_abi");
    g_atoms.k_reason = enif_make_atom(env, "reason");
    g_atoms.k_exec_count = enif_make_atom(env, "exec_count");
    g_atoms.k_fallback_count = enif_make_atom(env, "fallback_count");
    g_atoms.k_dispatch_count = enif_make_atom(env, "dispatch_count");
    g_atoms.k_cb_commit_count = enif_make_atom(env, "cb_commit_count");
    g_atoms.k_queue_switch_count = enif_make_atom(env, "queue_switch_count");
    g_atoms.k_gpu_time_ns = enif_make_atom(env, "gpu_time_ns");
    g_atoms.k_host_encode_ns = enif_make_atom(env, "host_encode_ns");
}

static int init_resource_types(ErlNifEnv *env, int *pinned_out) {
    ErlNifResourceFlags flags = ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER;

    ErlNifResourceType *t_kernel = enif_open_resource_type(env, NULL, "dfm_kernel", NULL, flags, NULL);
    ErlNifResourceType *t_rt = enif_open_resource_type(env, NULL, "dfm_runtime", NULL, flags, NULL);
    ErlNifResourceType *t_cpu_ctx = enif_open_resource_type(env, NULL, "dfm_cpu_ctx", dfm_cpu_ctx_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_ctx = enif_open_resource_type(env, NULL, "dfm_gpu_ctx", dfm_gpu_ctx_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_stream = enif_open_resource_type(env, NULL, "dfm_gpu_stream", dfm_gpu_stream_handle_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_buf = enif_open_resource_type(env, NULL, "dfm_gpu_buf", dfm_gpu_buf_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_kernel = enif_open_resource_type(env, NULL, "dfm_gpu_kernel", dfm_gpu_kernel_dtor, flags, NULL);
    ErlNifResourceType *t_dlpack_cap = enif_open_resource_type(env, NULL, "dfm_dlpack_capsule", dfm_dlpack_capsule_dtor, flags, NULL);
    ErlNifResourceType *t_dlpack_cpu = enif_open_resource_type(env, NULL, "dfm_dlpack_cpu_buf", dfm_dlpack_cpu_buf_dtor, flags, NULL);

    if (!t_kernel || !t_rt || !t_cpu_ctx || !t_gpu_ctx || !t_gpu_stream ||
        !t_gpu_buf || !t_gpu_kernel || !t_dlpack_cap || !t_dlpack_cpu) {
        return -1;
    }

    if (DFM_KERNEL_TYPE != t_kernel) DFM_KERNEL_TYPE = t_kernel;
    if (DFM_RUNTIME_TYPE != t_rt) DFM_RUNTIME_TYPE = t_rt;
    if (DFM_CPU_CTX_TYPE != t_cpu_ctx) DFM_CPU_CTX_TYPE = t_cpu_ctx;
    if (DFM_GPU_CTX_TYPE != t_gpu_ctx) DFM_GPU_CTX_TYPE = t_gpu_ctx;
    if (DFM_GPU_STREAM_TYPE != t_gpu_stream) DFM_GPU_STREAM_TYPE = t_gpu_stream;
    if (DFM_GPU_BUF_TYPE != t_gpu_buf) DFM_GPU_BUF_TYPE = t_gpu_buf;
    if (DFM_GPU_KERNEL_TYPE != t_gpu_kernel) DFM_GPU_KERNEL_TYPE = t_gpu_kernel;
    if (DFM_DLPACK_CAPSULE_TYPE != t_dlpack_cap) DFM_DLPACK_CAPSULE_TYPE = t_dlpack_cap;
    if (DFM_DLPACK_CPU_BUF_TYPE != t_dlpack_cpu) DFM_DLPACK_CPU_BUF_TYPE = t_dlpack_cpu;

    int pinned = 0;
    Dl_info self_info;
    if (dladdr((void *)init_resource_types, &self_info) && self_info.dli_fname) {
        if (dlopen(self_info.dli_fname, DFM_DLOPEN_FLAGS) != NULL) {
            pinned = 1;
        }
    }
    if (pinned_out) *pinned_out = pinned;
    return 0;
}

static int on_load(ErlNifEnv *env, void **priv_data, ERL_NIF_TERM load_info) {
    (void)load_info;
    init_atoms(env);
    int pinned = 0;
    if (init_resource_types(env, &pinned) != 0) {
        return -1;
    }
    g_dfm_priv.pinned = pinned;
    *priv_data = (void *)&g_dfm_priv;
    return 0;
}

/*
 * Hot upgrade compatibility check:
 * - Refuses NULL, mismatched ABI, or unpinned previous images BEFORE ERL_NIF_RT_TAKEOVER.
 * - Compatible cross-image upgrades adopt the first pinned image's DfmRtState via atomic release.
 * - Same-image reloads perform zero mutations (TSan-clean under concurrent Dirty NIFs).
 */
static int on_upgrade(ErlNifEnv *env, void **priv_data, void **old_priv_data, ERL_NIF_TERM load_info) {
    (void)load_info;
    const DfmNifPriv *old = (old_priv_data != NULL) ? (const DfmNifPriv *)(*old_priv_data) : NULL;
    if (old == NULL ||
        old->magic != DFM_NIF_PRIV_MAGIC ||
        old->abi != DFM_NIF_STATE_ABI ||
        !old->pinned ||
        old->build_flags != DFM_NIF_BUILD_FLAGS ||
        old->rt == NULL) {
        return 1;
    }
    int pinned = 0;
    if (init_resource_types(env, &pinned) != 0) {
        return 1;
    }
    if (old != &g_dfm_priv) {
        init_atoms(env);
        /* Force a fresh loader-table verification after cross-image NIF upgrade. */
        atomic_store_explicit(&old->rt->last_loader_gen, 0, memory_order_release);
        atomic_store_explicit(&g_rt_ptr, old->rt, memory_order_release);
        g_dfm_priv.rt = old->rt;
        g_dfm_priv.pinned = pinned;
    }
    *priv_data = (void *)&g_dfm_priv;
    return 0;
}

/* ---------------- OS Primitives ---------------- */

static ERL_NIF_TERM nif_geteuid(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argc;
    (void)argv;
    return enif_make_uint64(env, (uint64_t)geteuid());
}

static ERL_NIF_TERM make_posix_errno_term(ErlNifEnv *env, int err) {
    const char *name = NULL;
    switch (err) {
        case EACCES:       name = "eacces"; break;
        case EEXIST:       name = "eexist"; break;
        case ENOENT:       name = "enoent"; break;
        case ENOTDIR:      name = "enotdir"; break;
        case EROFS:        name = "erofs"; break;
        case ENOSPC:       name = "enospc"; break;
        case ENAMETOOLONG: name = "enametoolong"; break;
        case ELOOP:        name = "eloop"; break;
        case EDQUOT:       name = "edquot"; break;
        case EPERM:        name = "eperm"; break;
        case EINVAL:       name = "einval"; break;
        case EIO:          name = "eio"; break;
        default:           name = NULL; break;
    }
    if (name != NULL) {
        return enif_make_atom(env, name);
    }
    return enif_make_tuple2(env, g_atoms.errno_atom, enif_make_int(env, err));
}

static ERL_NIF_TERM nif_mkdir_private(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) || path_bin.size == 0) {
        return enif_make_badarg(env);
    }
    int badarg = 0;
    char *path = bin_to_cstr(&path_bin, &badarg);
    if (!path) return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");

    int rc = mkdir(path, 0700);
    int saved_err = errno;
    free(path);

    if (rc == 0) {
        return g_atoms.ok;
    }
    return enif_make_tuple2(env, g_atoms.error, make_posix_errno_term(env, saved_err));
}

static ERL_NIF_TERM nif_standalone_shared_lib(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) || path_bin.size == 0) {
        return enif_make_badarg(env);
    }
    int badarg = 0;
    char *path = bin_to_cstr(&path_bin, &badarg);
    if (!path) return badarg ? enif_make_badarg(env) : g_atoms.false_atom;
    int standalone = verify_binary_is_standalone(path);
    free(path);
    return standalone ? g_atoms.true_atom : g_atoms.false_atom;
}

static ERL_NIF_TERM nif_libc_abi(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argc;
    (void)argv;
#if defined(__APPLE__)
    return make_cstr_binary(env, "macos");
#elif defined(__linux__)
#if defined(__GLIBC__)
    const char *ver = gnu_get_libc_version();
    if (ver && ver[0] != '\0') {
        char buf[64];
        snprintf(buf, sizeof(buf), "gnu%s", ver);
        return make_cstr_binary(env, buf);
    }
    return make_cstr_binary(env, "gnu");
#else
    return make_cstr_binary(env, "musl");
#endif
#else
    return make_cstr_binary(env, "unknown");
#endif
}

/* ---------------- Process-Lifetime Runtime Lock ---------------- */

typedef struct {
    DfmRtState *rt;
    char **paths;
    const char **basenames;
    char **real_paths;
    unsigned int num_paths;
    int conflict;
    char conflict_name[512];
} PreloadPreScanCtx;

static int preload_pre_visit_cb(const char *name, const void *base, void *data) {
    (void)base;
    PreloadPreScanCtx *s = (PreloadPreScanCtx *)data;
    const char *bn = path_basename(name);
    for (unsigned int tidx = 0; tidx < s->num_paths; tidx++) {
        if (!basename_matches_runtime(bn, s->basenames[tidx])) continue;
        char *mapped_real = realpath(name, NULL);
        int same_file = (mapped_real != NULL && s->real_paths[tidx] != NULL &&
                         strcmp(mapped_real, s->real_paths[tidx]) == 0);
        if (same_file && atomic_load_explicit(&s->rt->tainted, memory_order_relaxed) != 0) {
            struct stat st;
            if (stat(s->paths[tidx], &st) != 0) {
                same_file = 0;
            } else {
                for (size_t k = 0; k < s->rt->lib_count; k++) {
                    if (s->rt->basenames[k] && strcmp(s->rt->basenames[k], s->basenames[tidx]) == 0) {
                        if (st.st_dev != s->rt->devs[k] || st.st_ino != s->rt->inos[k]) {
                            same_file = 0;
                        }
                        break;
                    }
                }
            }
        }
        free(mapped_real);
        if (!same_file) {
            snprintf(s->conflict_name, sizeof(s->conflict_name), "%s", name);
            s->conflict = 1;
            return 1;
        }
        return 0;
    }
    return 0;
}

typedef struct {
    char **basenames;
    const void **bases;
    unsigned char *found;
    unsigned int num_paths;
    int conflict;
    char conflict_name[512];
} PreloadPostScanCtx;

static int preload_post_visit_cb(const char *name, const void *base, void *data) {
    PreloadPostScanCtx *s = (PreloadPostScanCtx *)data;
    const char *bn = path_basename(name);
    for (unsigned int idx = 0; idx < s->num_paths; idx++) {
        if (!basename_matches_runtime(bn, s->basenames[idx])) continue;
        if (!s->found[idx]) {
            s->bases[idx] = base;
            s->found[idx] = 1;
        } else if (s->bases[idx] != base) {
            snprintf(s->conflict_name, sizeof(s->conflict_name), "%s", name);
            s->conflict = 1;
            return 1;
        }
        return 0;
    }
    return 0;
}

/*
 * Must be called with rt->lock held. Union-merges newly mapped libraries bn_final[0..mapped_count-1]
 * with any previously recorded RTLD_NODELETE libraries in rt, preserving verified (dev, ino)
 * identities whenever a post-dlopen stat() left (loaded_devs[m], loaded_inos[m]) == (0, 0),
 * and transfers ownership of the pre-allocated arrays into rt with rt->tainted = 1.
 */
static void preload_taint_merge_and_commit_locked(
    DfmRtState *rt,
    int is_tainted,
    size_t mapped_count,
    unsigned int num_paths,
    char **sha_final_p,
    size_t sha_len,
    char ***bn_final_p,
    dev_t **loaded_devs_p,
    ino_t **loaded_inos_p
) {
    char **bn_final = *bn_final_p;
    dev_t *loaded_devs = *loaded_devs_p;
    ino_t *loaded_inos = *loaded_inos_p;

    for (size_t k = mapped_count; k < (size_t)num_paths; k++) {
        free(bn_final[k]);
        bn_final[k] = NULL;
    }
    size_t merged_count = mapped_count;
    if (is_tainted && rt->basenames) {
        for (size_t k = 0; k < rt->lib_count; k++) {
            int found_dup = 0;
            if (rt->basenames[k]) {
                for (size_t m = 0; m < merged_count; m++) {
                    if (bn_final[m] && strcmp(bn_final[m], rt->basenames[k]) == 0) {
                        found_dup = 1;
                        /* Preserve previously verified (dev, ino) if post-dlopen stat() failed. */
                        if (loaded_devs[m] == 0 && loaded_inos[m] == 0 &&
                            rt->devs != NULL && rt->inos != NULL &&
                            (rt->devs[k] != 0 || rt->inos[k] != 0)) {
                            loaded_devs[m] = rt->devs[k];
                            loaded_inos[m] = rt->inos[k];
                        }
                    }
                }
            }
            if (found_dup) {
                free(rt->basenames[k]);
                rt->basenames[k] = NULL;
            } else if (rt->basenames[k]) {
                bn_final[merged_count] = rt->basenames[k];
                rt->basenames[k] = NULL;
                loaded_devs[merged_count] = rt->devs ? rt->devs[k] : 0;
                loaded_inos[merged_count] = rt->inos ? rt->inos[k] : 0;
                merged_count++;
            }
        }
        free(rt->basenames);
    } else if (rt->basenames) {
        for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
        free(rt->basenames);
    }
    free(rt->sha);
    free(rt->devs);
    free(rt->inos);
    rt->sha = *sha_final_p;
    rt->sha_len = sha_len;
    rt->basenames = bn_final;
    rt->devs = loaded_devs;
    rt->inos = loaded_inos;
    rt->lib_count = merged_count;
    *sha_final_p = NULL;
    *bn_final_p = NULL;
    *loaded_devs_p = NULL;
    *loaded_inos_p = NULL;
    atomic_store_explicit(&rt->tainted, 1, memory_order_release);
}

static ERL_NIF_TERM nif_lock_and_preload_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    ErlNifBinary sha_bin;
    unsigned int num_paths = 0;
    if (!enif_inspect_binary(env, argv[0], &sha_bin) ||
        !enif_get_list_length(env, argv[1], &num_paths) ||
        sha_bin.size != 64 || num_paths == 0) {
        return enif_make_badarg(env);
    }
    for (size_t i = 0; i < 64; i++) {
        unsigned char ch = sha_bin.data[i];
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return enif_make_badarg(env);
        }
    }

    DfmRtState *rt = get_rt();
    pthread_mutex_lock(&rt->lock);

    /* Fast path BEFORE parsing/allocating paths: already locked requires only taint & SHA checks. */
    if (atomic_load_explicit(&rt->locked, memory_order_relaxed)) {
        ERL_NIF_TERM res;
        if (atomic_load_explicit(&rt->tainted, memory_order_relaxed) != 0) {
            res = make_error_tagged(
                env,
                g_atoms.foreign_runtime,
                make_cstr_binary(env, "runtime lock tainted by earlier foreign library conflict")
            );
        } else if (sha_bin.size == rt->sha_len && memcmp(sha_bin.data, rt->sha, rt->sha_len) == 0) {
            res = g_atoms.ok;
        } else {
            res = make_error_tagged(env, g_atoms.runtime_mismatch, make_bin_len(env, rt->sha, rt->sha_len));
        }
        pthread_mutex_unlock(&rt->lock);
        return res;
    }

    int is_tainted = atomic_load_explicit(&rt->tainted, memory_order_relaxed);
    if (is_tainted) {
        if (rt->sha == NULL || rt->sha_len == 0) {
            ERL_NIF_TERM res = make_error_tagged(
                env,
                g_atoms.foreign_runtime,
                make_cstr_binary(env, "runtime lock tainted by earlier foreign library conflict")
            );
            pthread_mutex_unlock(&rt->lock);
            return res;
        }
        if (sha_bin.size != rt->sha_len || memcmp(sha_bin.data, rt->sha, rt->sha_len) != 0) {
            ERL_NIF_TERM res = make_error_tagged(env, g_atoms.runtime_mismatch, make_bin_len(env, rt->sha, rt->sha_len));
            pthread_mutex_unlock(&rt->lock);
            return res;
        }
    }

    char **paths = (char **)calloc(num_paths, sizeof(char *));
    const char **basenames = (const char **)calloc(num_paths, sizeof(const char *));
    char **real_paths = (char **)calloc(num_paths, sizeof(char *));
    dev_t *loaded_devs = NULL;
    ino_t *loaded_inos = NULL;
    char *sha_final = NULL;
    char **bn_final = NULL;
    const void **bases_final = NULL;
    unsigned char *found_final = NULL;
    size_t merge_cap = (size_t)num_paths + (is_tainted ? rt->lib_count : 0);
    if (!paths || !basenames || !real_paths) {
        pthread_mutex_unlock(&rt->lock);
        free(paths);
        free(basenames);
        free(real_paths);
        return make_error_binary(env, "out of memory");
    }

    ERL_NIF_TERM list = argv[1], head, tail;
    ERL_NIF_TERM ret = g_atoms.ok;
    int badarg = 0;
    for (unsigned int i = 0; i < num_paths; i++) {
        ErlNifBinary pbin;
        if (!enif_get_list_cell(env, list, &head, &tail) ||
            !enif_inspect_binary(env, head, &pbin) || pbin.size == 0) {
            badarg = 1;
            break;
        }
        int nul_badarg = 0;
        paths[i] = bin_to_cstr(&pbin, &nul_badarg);
        if (!paths[i]) {
            if (nul_badarg) {
                badarg = 1;
                break;
            }
            ret = make_error_binary(env, "out of memory");
            goto cleanup;
        }
        basenames[i] = path_basename(paths[i]);
        real_paths[i] = realpath(paths[i], NULL);
        list = tail;
    }
    if (badarg) {
        ret = enif_make_badarg(env);
        goto cleanup;
    }

    PreloadPreScanCtx pre;
    memset(&pre, 0, sizeof(pre));
    pre.rt = rt;
    pre.paths = paths;
    pre.basenames = basenames;
    pre.real_paths = real_paths;
    pre.num_paths = num_paths;
    visit_loaded_images(preload_pre_visit_cb, &pre);
    if (pre.conflict) {
        ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, pre.conflict_name));
        goto cleanup;
    }

    /*
     * On a tainted retry, every library already mapped with RTLD_NODELETE must
     * remain present in the retry list with matching (dev, ino) BEFORE any new
     * dlopen() runs so a retry can never silently drop or swap mapped libraries.
     */
    if (is_tainted && rt->lib_count > 0) {
        for (size_t k = 0; k < rt->lib_count; k++) {
            int matched = 0;
            if (rt->basenames && rt->basenames[k]) {
                for (unsigned int j = 0; j < num_paths; j++) {
                    if (strcmp(rt->basenames[k], basenames[j]) == 0) {
                        struct stat st;
                        if (stat(paths[j], &st) == 0 &&
                            rt->devs && rt->inos &&
                            st.st_dev == rt->devs[k] && st.st_ino == rt->inos[k]) {
                            matched = 1;
                        }
                        break;
                    }
                }
            }
            if (!matched) {
                const char *missing_bn = (rt->basenames && rt->basenames[k])
                    ? rt->basenames[k]
                    : "previously mapped runtime library";
                ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, missing_bn));
                goto cleanup;
            }
        }
    }

    /*
     * Pre-allocate ALL post-dlopen bookkeeping (including union merge capacity for
     * tainted retries) BEFORE calling dlopen() even once. Once any shared library is
     * mapped with RTLD_NODELETE, recording its identity cannot fail with host OOM.
     */
    loaded_devs = (dev_t *)calloc(merge_cap, sizeof(dev_t));
    loaded_inos = (ino_t *)calloc(merge_cap, sizeof(ino_t));
    sha_final = (char *)malloc(sha_bin.size + 1);
    bn_final = (char **)calloc(merge_cap, sizeof(char *));
    bases_final = (const void **)calloc(num_paths, sizeof(const void *));
    found_final = (unsigned char *)calloc(num_paths, sizeof(unsigned char));
    if (!loaded_devs || !loaded_inos || !sha_final || !bn_final || !bases_final || !found_final) {
        ret = make_error_binary(env, "out of memory");
        goto cleanup;
    }
    memcpy(sha_final, sha_bin.data, sha_bin.size);
    sha_final[sha_bin.size] = '\0';
    for (unsigned int i = 0; i < num_paths; i++) {
        bn_final[i] = strdup(basenames[i]);
        if (!bn_final[i]) {
            ret = make_error_binary(env, "out of memory");
            goto cleanup;
        }
        if (is_tainted && rt->basenames && rt->devs && rt->inos) {
            for (size_t k = 0; k < rt->lib_count; k++) {
                if (rt->basenames[k] && strcmp(rt->basenames[k], basenames[i]) == 0) {
                    loaded_devs[i] = rt->devs[k];
                    loaded_inos[i] = rt->inos[k];
                    break;
                }
            }
        }
    }

    for (unsigned int i = 0; i < num_paths; i++) {
        dlerror();
        void *handle = dlopen(paths[i], DFM_DLOPEN_FLAGS);
        if (!handle) {
            const char *err = dlerror();
            if (i > 0) {
                preload_taint_merge_and_commit_locked(
                    rt, is_tainted, (size_t)i, num_paths,
                    &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
                );
            }
            ERL_NIF_TERM detail = enif_make_tuple2(
                env, make_cstr_binary(env, paths[i]), make_cstr_binary(env, err ? err : "dlopen failed")
            );
            ret = make_error_tagged(env, g_atoms.dlopen_failed, detail);
            goto cleanup;
        }
        struct stat st;
        if (stat(paths[i], &st) == 0) {
            loaded_devs[i] = st.st_dev;
            loaded_inos[i] = st.st_ino;
        } else {
            /*
             * Library is now mapped with RTLD_NODELETE, but post-dlopen stat() failed.
             * Preserve previously verified (dev, ino) identities, taint rt, and fail cleanly.
             */
            preload_taint_merge_and_commit_locked(
                rt, is_tainted, (size_t)i + 1u, num_paths,
                &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
            );
            ERL_NIF_TERM detail = enif_make_tuple2(
                env, make_cstr_binary(env, paths[i]), make_cstr_binary(env, "stat failed after dlopen")
            );
            ret = make_error_tagged(env, g_atoms.dlopen_failed, detail);
            goto cleanup;
        }
    }

    PreloadPostScanCtx post;
    memset(&post, 0, sizeof(post));
    post.basenames = bn_final;
    post.bases = bases_final;
    post.found = found_final;
    post.num_paths = num_paths;
    visit_loaded_images(preload_post_visit_cb, &post);

    int missing_base = 0;
    for (unsigned int i = 0; i < num_paths; i++) {
        if (!found_final[i]) {
            missing_base = 1;
            break;
        }
    }

    if (post.conflict || missing_base) {
        preload_taint_merge_and_commit_locked(
            rt, is_tainted, (size_t)num_paths, num_paths,
            &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
        );
        const char *msg = post.conflict
            ? post.conflict_name
            : "preloaded Mojo runtime library not found in OS dynamic loader table";
        ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, msg));
        goto cleanup;
    }

    if (is_tainted) {
        free(rt->sha);
        for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
        free(rt->basenames);
        free(rt->devs);
        free(rt->inos);
    }

    rt->sha = sha_final;
    rt->sha_len = sha_bin.size;
    rt->basenames = bn_final;
    rt->bases = bases_final;
    rt->devs = NULL;
    rt->inos = NULL;
    rt->lib_count = num_paths;
    sha_final = NULL;
    bn_final = NULL;
    bases_final = NULL;
    atomic_store_explicit(&rt->tainted, 0, memory_order_release);
    atomic_store_explicit(&rt->last_loader_gen, current_loader_gen(), memory_order_release);
    atomic_store_explicit(&rt->locked, 1, memory_order_release);

cleanup:
    pthread_mutex_unlock(&rt->lock);
    free(found_final);
    free(bases_final);
    free(loaded_devs);
    free(loaded_inos);
    free(sha_final);
    if (bn_final != NULL) {
        for (size_t i = 0; i < merge_cap; i++) {
            free(bn_final[i]);
        }
        free(bn_final);
    }
    for (unsigned int i = 0; i < num_paths; i++) {
        free(paths[i]);
        free(real_paths[i]);
    }
    free(paths);
    free(basenames);
    free(real_paths);
    return ret;
}

/* ---------------- Runtime Handle & Context Creation ---------------- */

static ERL_NIF_TERM nif_runtime_open(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) || path_bin.size == 0) {
        return enif_make_badarg(env);
    }
    int badarg = 0;
    char *path = bin_to_cstr(&path_bin, &badarg);
    if (!path) return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");

    void *h = NULL;
    ERL_NIF_TERM err_term;
    int ok = dlopen_checked(env, path, &h, &err_term);
    free(path);
    if (!ok) return err_term;

    DfmRuntime tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.cpu_ctx_create = (dfm_cpu_ctx_create_fn)dlsym(h, "dfm_cpu_ctx_create");
    tmp.cpu_ctx_destroy = (dfm_cpu_ctx_destroy_fn)dlsym(h, "dfm_cpu_ctx_destroy");
    tmp.gpu_device_count = (dfm_gpu_device_count_fn)dlsym(h, "dfm_gpu_device_count");
    tmp.gpu_ctx_create = (dfm_gpu_ctx_create_fn)dlsym(h, "dfm_gpu_ctx_create");
    tmp.gpu_ctx_info = (dfm_gpu_ctx_info_fn)dlsym(h, "dfm_gpu_ctx_info");
    tmp.gpu_ctx_destroy = (dfm_gpu_ctx_destroy_fn)dlsym(h, "dfm_gpu_ctx_destroy");
    tmp.gpu_ctx_sync = (dfm_gpu_ctx_sync_fn)dlsym(h, "dfm_gpu_ctx_sync");
    tmp.gpu_mem_info = (dfm_gpu_mem_info_fn)dlsym(h, "dfm_gpu_mem_info");
    tmp.gpu_buf_alloc = (dfm_gpu_buf_alloc_fn)dlsym(h, "dfm_gpu_buf_alloc");
    tmp.gpu_buf_wrap_host = (dfm_gpu_buf_wrap_host_fn)dlsym(h, "dfm_gpu_buf_wrap_host");
    tmp.gpu_buf_subview = (dfm_gpu_buf_subview_fn)dlsym(h, "dfm_gpu_buf_subview");
    tmp.gpu_buf_upload = (dfm_gpu_buf_upload_fn)dlsym(h, "dfm_gpu_buf_upload");
    tmp.gpu_buf_to_host = (dfm_gpu_buf_to_host_fn)dlsym(h, "dfm_gpu_buf_to_host");
    tmp.gpu_buf_destroy = (dfm_gpu_buf_destroy_fn)dlsym(h, "dfm_gpu_buf_destroy");
    tmp.gpu_buf_device_ptr = (dfm_gpu_buf_device_ptr_fn)dlsym(h, "dfm_gpu_buf_device_ptr");
    tmp.gpu_buf_wrap_device = (dfm_gpu_buf_wrap_device_fn)dlsym(h, "dfm_gpu_buf_wrap_device");
    tmp.gpu_host_buf_alloc = (dfm_gpu_host_buf_alloc_fn)dlsym(h, "dfm_gpu_host_buf_alloc");
    tmp.gpu_host_buf_destroy = (dfm_gpu_host_buf_destroy_fn)dlsym(h, "dfm_gpu_host_buf_destroy");
    tmp.gpu_buf_upload_offset = (dfm_gpu_buf_upload_offset_fn)dlsym(h, "dfm_gpu_buf_upload_offset");
    tmp.gpu_buf_to_host_offset = (dfm_gpu_buf_to_host_offset_fn)dlsym(h, "dfm_gpu_buf_to_host_offset");

    if (!tmp.cpu_ctx_create || !tmp.cpu_ctx_destroy || !tmp.gpu_device_count ||
        !tmp.gpu_ctx_create || !tmp.gpu_ctx_info || !tmp.gpu_ctx_destroy ||
        !tmp.gpu_ctx_sync || !tmp.gpu_mem_info || !tmp.gpu_buf_alloc ||
        !tmp.gpu_buf_wrap_host || !tmp.gpu_buf_upload || !tmp.gpu_buf_to_host ||
        !tmp.gpu_buf_destroy) {
        return make_error_binary(env, "missing required symbols in Mojo runtime library");
    }

    DfmRuntime *rt = (DfmRuntime *)enif_alloc_resource(DFM_RUNTIME_TYPE, sizeof(DfmRuntime));
    if (!rt) return make_error_binary(env, "out of memory");
    *rt = tmp;

    ERL_NIF_TERM term = enif_make_resource(env, rt);
    enif_release_resource(rt);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static int parse_cpu_ids_opt(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    const uint8_t **out_bytes,
    size_t *out_len
) {
    if (enif_is_identical(term, g_atoms.nil)) {
        *out_bytes = NULL;
        *out_len = 0;
        return 1;
    }
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, term, &bin) || (bin.size % 4) != 0 ||
        bin.size > (size_t)65536u * 4u) {
        return 0;
    }
    size_t count = bin.size / 4;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bin.data[i * 4]
            | ((uint32_t)bin.data[i * 4 + 1] << 8)
            | ((uint32_t)bin.data[i * 4 + 2] << 16)
            | ((uint32_t)bin.data[i * 4 + 3] << 24);
        if (id > 65535u) {
            return 0;
        }
    }
    *out_bytes = (bin.size > 0) ? bin.data : NULL;
    *out_len = bin.size;
    return 1;
}

#if defined(__linux__)
typedef struct {
    cpu_set_t stack_orig;
    cpu_set_t *orig_set;
    size_t orig_size;
    int active;
} DfmSavedAffinity;

static int dfm_get_self_affinity(cpu_set_t *stack_buf, cpu_set_t **out_set, size_t *out_size) {
    int rc = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), stack_buf);
    if (rc == 0) {
        *out_set = stack_buf;
        *out_size = sizeof(cpu_set_t);
        return 0;
    }
    if (rc != EINVAL) return -1;
    size_t ncpus = (size_t)CPU_SETSIZE * 2;
    while (ncpus <= 65536) {
        cpu_set_t *dyn = CPU_ALLOC(ncpus);
        if (!dyn) return -1;
        size_t sz = CPU_ALLOC_SIZE(ncpus);
        rc = pthread_getaffinity_np(pthread_self(), sz, dyn);
        if (rc == 0) {
            *out_set = dyn;
            *out_size = sz;
            return 0;
        }
        CPU_FREE(dyn);
        if (rc != EINVAL) return -1;
        ncpus *= 2;
    }
    return -1;
}

static int dfm_build_cpuset_from_ids(
    const uint8_t *bytes,
    size_t len,
    cpu_set_t *stack_buf,
    cpu_set_t **out_set,
    size_t *out_size
) {
    if (!bytes || len == 0 || (len % 4) != 0) return -1;
    size_t count = len / 4;
    uint32_t max_cpu = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bytes[i * 4]
            | ((uint32_t)bytes[i * 4 + 1] << 8)
            | ((uint32_t)bytes[i * 4 + 2] << 16)
            | ((uint32_t)bytes[i * 4 + 3] << 24);
        if (id > 65535u) return -1;
        if (id > max_cpu) max_cpu = id;
    }
    size_t ncpus = (size_t)max_cpu + 1;
    cpu_set_t *set = NULL;
    size_t sz = 0;
    if (ncpus <= (size_t)CPU_SETSIZE) {
        set = stack_buf;
        sz = sizeof(cpu_set_t);
        CPU_ZERO(set);
    } else {
        set = CPU_ALLOC(ncpus);
        if (!set) return -1;
        sz = CPU_ALLOC_SIZE(ncpus);
        CPU_ZERO_S(sz, set);
    }
    for (size_t i = 0; i < count; i++) {
        uint32_t id = (uint32_t)bytes[i * 4]
            | ((uint32_t)bytes[i * 4 + 1] << 8)
            | ((uint32_t)bytes[i * 4 + 2] << 16)
            | ((uint32_t)bytes[i * 4 + 3] << 24);
        CPU_SET_S((size_t)id, sz, set);
    }
    *out_set = set;
    *out_size = sz;
    return 0;
}

static void dfm_apply_cpuset_bytes_self(const uint8_t *bytes, size_t len) {
    cpu_set_t stack_target;
    cpu_set_t *target = NULL;
    size_t target_sz = 0;
    if (dfm_build_cpuset_from_ids(bytes, len, &stack_target, &target, &target_sz) == 0) {
        (void)pthread_setaffinity_np(pthread_self(), target_sz, target);
        if (target != &stack_target) CPU_FREE(target);
    }
}

static void dfm_enter_cpu_affinity(const uint8_t *bytes, size_t len, DfmSavedAffinity *saved) {
    saved->orig_set = NULL;
    saved->orig_size = 0;
    saved->active = 0;
    if (!bytes || len == 0) return;

    cpu_set_t stack_target;
    cpu_set_t *target = NULL;
    size_t target_sz = 0;
    if (dfm_build_cpuset_from_ids(bytes, len, &stack_target, &target, &target_sz) != 0) {
        return;
    }

    if (dfm_get_self_affinity(&saved->stack_orig, &saved->orig_set, &saved->orig_size) == 0) {
        if (pthread_setaffinity_np(pthread_self(), target_sz, target) == 0) {
            saved->active = 1;
        } else {
            if (saved->orig_set != &saved->stack_orig) CPU_FREE(saved->orig_set);
            saved->orig_set = NULL;
            saved->orig_size = 0;
        }
    }

    if (target != &stack_target) CPU_FREE(target);
}

static void dfm_leave_cpu_affinity(DfmSavedAffinity *saved) {
    if (saved->active && saved->orig_set != NULL) {
        (void)pthread_setaffinity_np(pthread_self(), saved->orig_size, saved->orig_set);
    }
    if (saved->orig_set != NULL && saved->orig_set != &saved->stack_orig) {
        CPU_FREE(saved->orig_set);
    }
    saved->orig_set = NULL;
    saved->orig_size = 0;
    saved->active = 0;
}
#endif

static ERL_NIF_TERM nif_cpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    const uint8_t *aff_bytes = NULL;
    size_t aff_len = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !parse_cpu_ids_opt(env, argv[1], &aff_bytes, &aff_len)) {
        return enif_make_badarg(env);
    }

#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    dfm_enter_cpu_affinity(aff_bytes, aff_len, &saved_aff);
#else
    (void)aff_bytes;
    (void)aff_len;
#endif
    uint64_t ctx_addr = rt->cpu_ctx_create();
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
    if (ctx_addr == 0) {
        return make_error_binary(env, "failed to create persistent CPU DeviceContext");
    }

    DfmCpuCtx *c = (DfmCpuCtx *)enif_alloc_resource(DFM_CPU_CTX_TYPE, sizeof(DfmCpuCtx));
    if (!c) {
        rt->cpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "out of memory");
    }
    c->ctx_addr = ctx_addr;
    c->ctx_destroy = rt->cpu_ctx_destroy;

    ERL_NIF_TERM term = enif_make_resource(env, c);
    enif_release_resource(c);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static ERL_NIF_TERM nif_gpu_device_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt) {
        return enif_make_badarg(env);
    }
    int32_t count = rt->gpu_device_count();
    if (count < 0) count = 0;
    return enif_make_tuple2(env, g_atoms.ok, enif_make_int(env, count));
}

static DfmGpuDevice *find_pinned_gpu_dev_locked(DfmRtState *rt_state, int32_t device_id) {
    for (size_t i = 0; i < rt_state->gpu_ctx_count; i++) {
        if (rt_state->gpu_ctxs[i].device_id == device_id) {
            return rt_state->gpu_ctxs[i].dev;
        }
    }
    return NULL;
}

static ERL_NIF_TERM build_device_info_reply(
    ErlNifEnv *env,
    int32_t reported_id,
    const char *dev_name,
    const char *dev_api,
    int unified,
    int host_wrap,
    int64_t dev_free,
    int64_t dev_total,
    int is_existing
) {
    ERL_NIF_TERM keys[] = {
        g_atoms.k_device_id,
        g_atoms.k_device_name,
        g_atoms.k_device_api,
        g_atoms.k_unified_memory,
        g_atoms.k_host_wrap,
        g_atoms.k_device_free,
        g_atoms.k_device_total,
        g_atoms.existing
    };
    ERL_NIF_TERM vals[] = {
        enif_make_int(env, reported_id),
        make_cstr_binary(env, dev_name),
        make_cstr_binary(env, dev_api),
        unified ? g_atoms.true_atom : g_atoms.false_atom,
        host_wrap ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_int64(env, dev_free),
        enif_make_int64(env, dev_total),
        is_existing ? g_atoms.true_atom : g_atoms.false_atom
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct GPU device info map");
    }
    return enif_make_tuple2(env, g_atoms.ok, map);
}

static ERL_NIF_TERM nif_gpu_device_info_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    int device_id = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    DfmRtState *rt_state = get_rt();
    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *existing = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (existing != NULL) {
        enif_keep_resource(existing);
    }
    pthread_mutex_unlock(&rt_state->lock);

    if (existing != NULL) {
        DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
        if (!job || !jenv) {
            if (jenv) enif_free_env(jenv);
            free(job);
            enif_release_resource(existing);
            return make_error_binary(env, "out of memory");
        }
        job->kind = DFM_JOB_DEVICE_INFO;
        job->dev = existing;
        job->env = jenv;
        enif_self(env, &job->caller);
        job->ref = enif_make_copy(jenv, argv[2]);
        return dfm_gpu_submit_job(env, existing->streams[0], job);
    }

    char dev_name[128] = {0};
    char dev_api[32] = {0};
    int32_t reported_id = (int32_t)device_id;
    int unified = 0;
    int64_t dev_free = 0, dev_total = 0;

    uint64_t tmp_ctx = rt->gpu_ctx_create((int32_t)device_id);
    if (tmp_ctx == 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "failed to query GPU device_id=%d", device_id);
        return make_error_binary(env, msg);
    }
    if (rt->gpu_ctx_info(tmp_ctx, dev_name, (int64_t)sizeof(dev_name),
                         dev_api, (int64_t)sizeof(dev_api), &reported_id) == 0) {
        dev_name[sizeof(dev_name) - 1] = '\0';
        dev_api[sizeof(dev_api) - 1] = '\0';
        if (reported_id < 0) reported_id = (int32_t)device_id;
    }
    unified = (strcmp(dev_api, "metal") == 0);
    /*
     * Never wrap/destroy a Metal host buffer on an uncoordinated temporary
     * context after releasing rt_state->lock: another thread may initialize
     * and execute on the live Metal context concurrently, racing on the shared
     * pointer -> MTLBuffer map. Report cold capability from the resolved
     * symbol; live devices probe once during initialization.
     */
    int host_wrap = (unified && rt->gpu_buf_wrap_host != NULL);
    int64_t f = 0, t = 0;
    if (rt->gpu_mem_info(tmp_ctx, &f, &t) == 0 && t > 0) {
        dev_free = f;
        dev_total = t;
    }
    rt->gpu_ctx_destroy(tmp_ctx);

    return build_device_info_reply(env, reported_id, dev_name, dev_api, unified, host_wrap, dev_free, dev_total, 0);
}

static int gpu_mode_conflicts(DfmGpuDevice *existing, int requested_mode) {
    if (requested_mode == DFM_MEM_MODE_DISCRETE && existing->supports_host_wrap != 0) return 1;
    if (requested_mode == DFM_MEM_MODE_UNIFIED && existing->supports_host_wrap == 0) return 1;
    return 0;
}

static ERL_NIF_TERM nif_gpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    int device_id = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0) {
        return enif_make_badarg(env);
    }

    int mem_mode = DFM_MEM_MODE_AUTO;
    if (enif_is_identical(argv[2], g_atoms.auto_atom)) {
        mem_mode = DFM_MEM_MODE_AUTO;
    } else if (enif_is_identical(argv[2], g_atoms.auto_unified)) {
        mem_mode = DFM_MEM_MODE_AUTO_UNIFIED;
    } else if (enif_is_identical(argv[2], g_atoms.discrete)) {
        mem_mode = DFM_MEM_MODE_DISCRETE;
    } else if (enif_is_identical(argv[2], g_atoms.unified)) {
        mem_mode = DFM_MEM_MODE_UNIFIED;
    } else {
        return enif_make_badarg(env);
    }

    DfmRtState *rt_state = get_rt();
    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *existing = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (existing != NULL) {
        int conflict = gpu_mode_conflicts(existing, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, existing);
        pthread_mutex_unlock(&rt_state->lock);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, existing->supports_host_wrap ? "unified" : "discrete");
            return make_error_binary(env, msg);
        }
        return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.existing);
    }
    pthread_mutex_unlock(&rt_state->lock);

    uint64_t ctx_addr = rt->gpu_ctx_create((int32_t)device_id);
    if (ctx_addr == 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "failed to create GPU DeviceContext for device_id=%d", device_id);
        return make_error_binary(env, msg);
    }

    uint64_t empty_buf = rt->gpu_buf_alloc(ctx_addr, DFM_DISCRETE_MIN_ALIGN);
    if (empty_buf == 0) {
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to allocate sentinel GPU buffer");
    }

    DfmGpuDevice *d = (DfmGpuDevice *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuDevice));
    if (!d) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "out of memory");
    }

    memset(d, 0, sizeof(DfmGpuDevice));
    if (pthread_mutex_init(&d->pool_lock, NULL) != 0) {
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU pool mutex");
    }
    if (pthread_mutex_init(&d->retire_lock, NULL) != 0) {
        pthread_mutex_destroy(&d->pool_lock);
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU retire mutex");
    }
    if (pthread_mutex_init(&d->stream_init_lock, NULL) != 0) {
        pthread_mutex_destroy(&d->retire_lock);
        pthread_mutex_destroy(&d->pool_lock);
        enif_release_resource(d);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU stream mutex");
    }
    d->locks_initialized = 1;
    d->empty_buf_addr = empty_buf;
    d->device_id = (int32_t)device_id;

    d->ctx_create = rt->gpu_ctx_create;
    d->ctx_destroy = rt->gpu_ctx_destroy;
    d->ctx_sync = rt->gpu_ctx_sync;
    d->mem_info = rt->gpu_mem_info;
    d->buf_alloc = rt->gpu_buf_alloc;
    d->buf_wrap_host = rt->gpu_buf_wrap_host;
    d->buf_subview = rt->gpu_buf_subview;
    d->buf_upload = rt->gpu_buf_upload;
    d->buf_to_host = rt->gpu_buf_to_host;
    d->buf_destroy = rt->gpu_buf_destroy;
    d->buf_device_ptr = rt->gpu_buf_device_ptr;
    d->buf_wrap_device = rt->gpu_buf_wrap_device;
    d->host_buf_alloc = rt->gpu_host_buf_alloc;
    d->host_buf_destroy = rt->gpu_host_buf_destroy;
    d->buf_upload_offset = rt->gpu_buf_upload_offset;
    d->buf_to_host_offset = rt->gpu_buf_to_host_offset;

    int32_t reported_id = (int32_t)device_id;
    if (rt->gpu_ctx_info(ctx_addr, d->device_name, (int64_t)sizeof(d->device_name),
                         d->device_api, (int64_t)sizeof(d->device_api), &reported_id) == 0) {
        d->device_name[sizeof(d->device_name) - 1] = '\0';
        d->device_api[sizeof(d->device_api) - 1] = '\0';
        if (reported_id >= 0) d->device_id = reported_id;
    }
    d->is_hip = (strcmp(d->device_api, "hip") == 0);

    /*
     * Multi-stream (> 1) requires a verified per-backend hardware multi-DeviceContext probe.
     * Apple Metal's shared raw-pointer -> MTLBuffer map in libAsyncRTMojoBindings is not
     * thread-safe under concurrent alloc/free + launch across multiple DeviceContexts, and
     * HIP remains pinned to 1 stream in production until hardware-probed. CUDA passed the
     * multi-DeviceContext concurrency, cross-context buffer/function sharing, cuBLAS, and
     * compute-sanitizer memcheck/racecheck probes.
     */
#ifdef DFM_NIF_TEST_HARNESS
    d->max_streams = (strcmp(d->device_api, "metal") == 0) ? 1 : DFM_MAX_STREAMS;
#else
    d->max_streams = (strcmp(d->device_api, "cuda") == 0) ? DFM_MAX_STREAMS : 1;
#endif

    long ps = sysconf(_SC_PAGESIZE);
    d->page_size = (ps > 0) ? (int64_t)ps : 4096;

    int is_metal = (strcmp(d->device_api, "metal") == 0);
    int want_wrap_probe = is_metal && (mem_mode == DFM_MEM_MODE_UNIFIED ||
                                       mem_mode == DFM_MEM_MODE_AUTO_UNIFIED ||
                                       mem_mode == DFM_MEM_MODE_AUTO);
    if (want_wrap_probe && rt->gpu_buf_wrap_host != NULL) {
        void *probe_mem = NULL;
        if (posix_memalign(&probe_mem, (size_t)d->page_size, (size_t)d->page_size) == 0 && probe_mem != NULL) {
            uint64_t probe_buf = rt->gpu_buf_wrap_host(ctx_addr, (uint64_t)(uintptr_t)probe_mem, d->page_size);
            if (probe_buf != 0) {
                rt->gpu_buf_destroy(probe_buf);
                d->supports_host_wrap = 1;
            }
            free(probe_mem);
        }
    }
    d->unified_mem = d->supports_host_wrap ||
                     (!is_metal && mem_mode == DFM_MEM_MODE_AUTO_UNIFIED);
    if (mem_mode == DFM_MEM_MODE_UNIFIED && !d->supports_host_wrap) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "host-memory wrapping is not supported on this GPU for :unified mode");
    }

    int64_t dev_free = 0, dev_total = 0;
    if (rt->gpu_mem_info(ctx_addr, &dev_free, &dev_total) == 0 && dev_total > 0) {
        d->total_vram = dev_total;
    } else {
        d->total_vram = 0;
    }

    if (d->supports_host_wrap && is_metal && d->buf_subview != NULL) {
        d->use_metal_slabs = 1;
        if (d->total_vram >= (int64_t)24 * 1024 * 1024 * 1024) {
            d->slab_max_bytes = (int64_t)1024 * 1024 * 1024;
        } else if (d->total_vram >= (int64_t)8 * 1024 * 1024 * 1024) {
            d->slab_max_bytes = (int64_t)512 * 1024 * 1024;
        } else {
            d->slab_max_bytes = (int64_t)256 * 1024 * 1024;
        }
    }

    char m4_init_reason[128] = {0};
    int m4_attempted = 0;
    int m4_fast_nax = 0;
    int m4_staged_w4 = 0;
    int m4_prefill_nax = 0;
    if (g_dfm_priv.pinned && d->supports_host_wrap && d->device_id == 0 && is_metal) {
        m4_attempted = 1;
        d->m4_ctx = dfm_m4_call_ctx_create(
            d->device_name, &rt_state->m4_counters, m4_init_reason, sizeof(m4_init_reason)
        );
        if (d->m4_ctx != NULL) {
            m4_staged_w4 = dfm_m4_call_ctx_staged_w4_ok(d->m4_ctx);
            m4_prefill_nax = dfm_m4_call_ctx_prefill_nax_ok(d->m4_ctx);
            m4_fast_nax = dfm_m4_call_ctx_fast_nax_ok(d->m4_ctx);
        }
    }

    DfmGpuStream *s0 = dfm_gpu_stream_alloc(d, 0, ctx_addr);
    if (!s0) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "out of memory");
    }
    d->streams[0] = s0;
    atomic_init(&d->num_streams, 1);
    atomic_init(&d->pool_needs_trim, 0);
    atomic_init(&d->memory_limit, 0);
    atomic_init(&d->cache_limit, 0);
    atomic_init(&d->pinned_staging_threshold, DFM_PINNED_STAGING_DEFAULT_THRESHOLD);
    atomic_init(&d->pinned_staging_chunk_bytes, DFM_PINNED_STAGING_DEFAULT_CHUNK);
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

    pthread_mutex_lock(&rt_state->lock);
    DfmGpuDevice *winner = find_pinned_gpu_dev_locked(rt_state, (int32_t)device_id);
    if (winner != NULL) {
        int conflict = gpu_mode_conflicts(winner, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, winner);
        pthread_mutex_unlock(&rt_state->lock);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, winner->supports_host_wrap ? "unified" : "discrete");
            return make_error_binary(env, msg);
        }
        return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.existing);
    }

    if (rt_state->gpu_ctx_count == rt_state->gpu_ctx_cap) {
        size_t new_cap = (rt_state->gpu_ctx_cap > 0) ? (rt_state->gpu_ctx_cap * 2) : 4;
        DfmPinnedGpuEntry *grown = (DfmPinnedGpuEntry *)realloc(
            rt_state->gpu_ctxs, new_cap * sizeof(DfmPinnedGpuEntry)
        );
        if (!grown) {
            pthread_mutex_unlock(&rt_state->lock);
            rt->gpu_buf_destroy(empty_buf);
            rt->gpu_ctx_destroy(ctx_addr);
            d->empty_buf_addr = 0;
            enif_release_resource(d);
            return make_error_binary(env, "out of memory");
        }
        rt_state->gpu_ctxs = grown;
        rt_state->gpu_ctx_cap = new_cap;
    }

    if (dfm_gpu_stream_start(s0) != 0) {
        pthread_mutex_unlock(&rt_state->lock);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        d->empty_buf_addr = 0;
        enif_release_resource(d);
        return make_error_binary(env, "failed to start GPU worker thread");
    }

    enif_keep_resource(d);
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].device_id = (int32_t)device_id;
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].dev = d;
    rt_state->gpu_ctx_count++;
    if (m4_attempted) {
        rt_state->m4_ctx_state = (d->m4_ctx != NULL) ? 1 : -1;
        rt_state->m4_fast_nax_ok = m4_fast_nax;
        rt_state->m4_staged_w4_ok = m4_staged_w4;
        rt_state->m4_prefill_nax_ok = m4_prefill_nax;
        snprintf(rt_state->m4_ctx_reason, sizeof(rt_state->m4_ctx_reason), "%s", m4_init_reason);
    }
    ERL_NIF_TERM term = enif_make_resource(env, d);
    pthread_mutex_unlock(&rt_state->lock);

    enif_release_resource(d);
    return enif_make_tuple3(env, g_atoms.ok, term, g_atoms.created);
}

/* ---------------- CPU Kernel Loading & Unified Invocation ---------------- */

static ERL_NIF_TERM nif_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    ErlNifBinary path_bin, sym_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) ||
        !enif_inspect_binary(env, argv[1], &sym_bin) ||
        path_bin.size == 0 || sym_bin.size == 0) {
        return enif_make_badarg(env);
    }

    DfmKernelAbi abi_kind;
    if (enif_is_identical(argv[2], g_atoms.raw)) {
        abi_kind = DFM_ABI_RAW;
    } else if (enif_is_identical(argv[2], g_atoms.entry)) {
        abi_kind = DFM_ABI_ENTRY;
    } else if (enif_is_identical(argv[2], g_atoms.range)) {
        abi_kind = DFM_ABI_RANGE;
    } else {
        return enif_make_badarg(env);
    }

    int bad_path = 0, bad_sym = 0;
    char *path = bin_to_cstr(&path_bin, &bad_path);
    char *sym = bin_to_cstr(&sym_bin, &bad_sym);
    if (!path || !sym) {
        free(path);
        free(sym);
        return (bad_path || bad_sym) ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
    }

    void *handle = NULL;
    void *fn_ptr = NULL;
    ERL_NIF_TERM err_term;
    if (!dlopen_checked_kernel(env, path, sym, &handle, &fn_ptr, &err_term)) {
        free(path);
        free(sym);
        return err_term;
    }
    free(path);
    free(sym);

    DfmKernel *k = (DfmKernel *)enif_alloc_resource(DFM_KERNEL_TYPE, sizeof(DfmKernel));
    if (!k) return make_error_binary(env, "out of memory");
    k->fn_ptr = fn_ptr;
    k->abi_kind = abi_kind;

    ERL_NIF_TERM term = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

typedef struct {
    DfmCpuPool *pool;
    int64_t worker_id;
    uint64_t initial_epoch;
#if defined(__linux__)
    uint64_t initial_aff_gen;
#endif
} DfmPoolWorkerInit;

static void run_range_job_stealing(DfmRangeJob *job) {
    int64_t total = job->total_items;
    int64_t chunk = job->chunk_size;
    if (job->cb_fn != NULL) {
        dfm_par_cb_fn cb = job->cb_fn;
        int64_t *arg = job->cb_arg;
        for (;;) {
            uint64_t s_u = atomic_fetch_add_explicit(&job->next_pos, (uint64_t)chunk, memory_order_relaxed);
            if (s_u >= (uint64_t)total) {
                break;
            }
            int64_t s = (int64_t)s_u;
            int64_t e = (total - s > chunk) ? (s + chunk) : total;
            cb(s, e, arg);
        }
        return;
    }
    for (;;) {
        if (atomic_load_explicit(&job->err_rc, memory_order_relaxed) != 0) {
            break;
        }
        uint64_t s_u = atomic_fetch_add_explicit(&job->next_pos, (uint64_t)chunk, memory_order_relaxed);
        if (s_u >= (uint64_t)total) {
            break;
        }
        int64_t s = (int64_t)s_u;
        int64_t e = (total - s > chunk) ? (s + chunk) : total;
        int32_t rc = job->fn(
            job->inputs, job->outputs, s, e, job->cpu_ctx_addr, job->dims, job->num_dims
        );
        if (rc != 0) {
            int32_t expected = 0;
            atomic_compare_exchange_strong_explicit(
                &job->err_rc, &expected, rc, memory_order_release, memory_order_relaxed
            );
            break;
        }
    }
}

static void *local_range_worker_entry(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    run_range_job_stealing((DfmRangeJob *)arg);
    return NULL;
}

static void *cpu_pool_worker_entry(void *arg) {
    DfmPoolWorkerInit *init = (DfmPoolWorkerInit *)arg;
    DfmCpuPool *pool = init->pool;
    int64_t my_id = init->worker_id;
    uint64_t seen_epoch = init->initial_epoch;
#if defined(__linux__)
    uint64_t seen_aff_gen = init->initial_aff_gen;
#endif
    free(init);

#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif

    for (;;) {
        uint64_t st = atomic_load_explicit(&pool->state, memory_order_acquire);
        uint64_t st_epoch = st >> 16;
        int64_t st_active = (int64_t)(st & 0xFFFFu);
        if (st_epoch == seen_epoch || my_id > st_active) {
            if (st_epoch != seen_epoch) {
                seen_epoch = st_epoch;
            }
            for (int sp = 0; sp < DFM_POOL_SPIN_ITERS; sp++) {
                dfm_cpu_pause();
                st = atomic_load_explicit(&pool->state, memory_order_acquire);
                st_epoch = st >> 16;
                st_active = (int64_t)(st & 0xFFFFu);
                if (st_epoch != seen_epoch) {
                    if (my_id <= st_active) {
                        break;
                    }
                    seen_epoch = st_epoch;
                }
            }
        }
        if (st_epoch == seen_epoch || my_id > st_active) {
            pthread_mutex_lock(&pool->wake_lock);
            int low_slot = (my_id >= 1 && my_id <= DFM_POOL_WAKE_SLOTS);
            uint64_t my_bit = low_slot ? (1ULL << (unsigned)(my_id - 1)) : 0ULL;
            if (low_slot) {
                atomic_fetch_or_explicit(&pool->sleeping_mask, my_bit, memory_order_seq_cst);
            } else {
                atomic_fetch_add_explicit(&pool->sleeping_high, 1, memory_order_seq_cst);
            }
            for (;;) {
                st = atomic_load_explicit(&pool->state, memory_order_seq_cst);
                st_epoch = st >> 16;
                st_active = (int64_t)(st & 0xFFFFu);
                if (st_epoch != seen_epoch) {
                    if (my_id <= st_active) {
                        break;
                    }
                    seen_epoch = st_epoch;
                }
                pthread_cond_wait(
                    low_slot ? &pool->wake_conds[my_id - 1] : &pool->wake_cond_high,
                    &pool->wake_lock
                );
            }
            if (low_slot) {
                atomic_fetch_and_explicit(&pool->sleeping_mask, ~my_bit, memory_order_seq_cst);
            } else {
                atomic_fetch_sub_explicit(&pool->sleeping_high, 1, memory_order_seq_cst);
            }
            pthread_mutex_unlock(&pool->wake_lock);
        }
        seen_epoch = st_epoch;
        DfmRangeJob *job = pool->job;

#if defined(__linux__)
        if (atomic_load_explicit(&pool->affinity_gen_atomic, memory_order_acquire) != seen_aff_gen) {
            int apply_aff = 0;
            uint8_t aff_stack[256];
            uint8_t *aff_copy = NULL;
            size_t aff_copy_len = 0;
            cpu_set_t restore_stack;
            cpu_set_t *restore_set = NULL;
            size_t restore_sz = 0;
            pthread_mutex_lock(&pool->wake_lock);
            if (seen_aff_gen != pool->affinity_gen) {
                if (pool->affinity_bytes != NULL && pool->affinity_len > 0) {
                    aff_copy_len = pool->affinity_len;
                    aff_copy = (aff_copy_len <= sizeof(aff_stack))
                        ? aff_stack
                        : (uint8_t *)malloc(aff_copy_len);
                    if (aff_copy != NULL) {
                        memcpy(aff_copy, pool->affinity_bytes, aff_copy_len);
                        apply_aff = 1;
                        seen_aff_gen = pool->affinity_gen;
                    }
                } else if (pool->default_set != NULL && pool->default_set_size > 0) {
                    restore_sz = pool->default_set_size;
                    restore_set = (restore_sz <= sizeof(restore_stack))
                        ? &restore_stack
                        : (cpu_set_t *)malloc(restore_sz);
                    if (restore_set != NULL) {
                        memcpy(restore_set, pool->default_set, restore_sz);
                        apply_aff = 2;
                        seen_aff_gen = pool->affinity_gen;
                    }
                } else {
                    seen_aff_gen = pool->affinity_gen;
                }
            }
            pthread_mutex_unlock(&pool->wake_lock);

            if (apply_aff == 1) {
                dfm_apply_cpuset_bytes_self(aff_copy, aff_copy_len);
                if (aff_copy != aff_stack) free(aff_copy);
            } else if (apply_aff == 2) {
                (void)pthread_setaffinity_np(pthread_self(), restore_sz, restore_set);
                if (restore_set != &restore_stack) free(restore_set);
            }
        }
#endif

        run_range_job_stealing(job);

        int64_t done = atomic_fetch_add_explicit(&pool->done_workers, 1, memory_order_seq_cst) + 1;
        if (done == st_active &&
            atomic_load_explicit(&pool->caller_sleeping, memory_order_seq_cst) != 0) {
            pthread_mutex_lock(&pool->wake_lock);
            pthread_cond_signal(&pool->done_cond);
            pthread_mutex_unlock(&pool->wake_lock);
        }
    }
    return NULL;
}

static int run_range_local_stealing(DfmRangeJob *job, int64_t nthreads) {
    pthread_t threads_stack[DFM_STACK_THREADS_CAP];
    unsigned char spawned_stack[DFM_STACK_THREADS_CAP];
    pthread_t *threads = (nthreads <= DFM_STACK_THREADS_CAP)
        ? threads_stack
        : (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    unsigned char *spawned_flags = (nthreads <= DFM_STACK_THREADS_CAP)
        ? spawned_stack
        : (unsigned char *)calloc((size_t)nthreads, sizeof(unsigned char));

    if (!threads || !spawned_flags) {
        if (threads != threads_stack) free(threads);
        if (spawned_flags != spawned_stack) free(spawned_flags);
        return -1;
    }
    if (spawned_flags == spawned_stack) {
        memset(spawned_stack, 0, (size_t)nthreads);
    }

    pthread_attr_t attr;
    int have_attr = 0;
    if (pthread_attr_init(&attr) == 0) {
        if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) == 0) {
            have_attr = 1;
        } else {
            pthread_attr_destroy(&attr);
        }
    }
    if (have_attr) {
        for (int64_t t = 1; t < nthreads; t++) {
            if (pthread_create(&threads[t], &attr, local_range_worker_entry, job) == 0) {
                spawned_flags[t] = 1;
            }
        }
        pthread_attr_destroy(&attr);
    }

    run_range_job_stealing(job);

    for (int64_t t = 1; t < nthreads; t++) {
        if (spawned_flags[t]) {
            pthread_join(threads[t], NULL);
        }
    }
    if (threads != threads_stack) free(threads);
    if (spawned_flags != spawned_stack) free(spawned_flags);
    return 0;
}

static int dispatch_range_job(
    DfmRangeJob *job,
    int64_t nthreads,
    long online_cpus,
    const uint8_t *aff_bytes,
    size_t aff_len
#if defined(__linux__)
    ,
    const DfmSavedAffinity *saved_aff
#endif
) {
    DfmRtState *rt = get_rt();
    DfmCpuPool *pool = &rt->cpu_pool;
    int64_t want_workers = nthreads - 1;
    int64_t pool_cap = (online_cpus > 1)
        ? ((int64_t)online_cpus - 1)
        : ((online_cpus == 1) ? 1 : 63);
    if (pool_cap > 65535) pool_cap = 65535;
    if (want_workers > pool_cap) want_workers = pool_cap;

#if !defined(__linux__)
    (void)aff_bytes;
    (void)aff_len;
#endif

    /*
     * Use the persistent detached pool only when the NIF image is pinned (RTLD_NODELETE)
     * and the pool is idle; concurrent callers fall back to joinable dynamic work-stealing.
     */
    if (g_dfm_priv.pinned && want_workers > 0 && pthread_mutex_trylock(&pool->busy_lock) == 0) {
        int need_setup = (pool->spawned_workers < want_workers);
#if defined(__linux__)
        int caller_pinned = (saved_aff != NULL && saved_aff->active);
        int aff_changed = 0;
        if (aff_len == 0 || caller_pinned) {
            if (pool->default_set == NULL && caller_pinned && saved_aff->orig_set != NULL &&
                saved_aff->orig_size > 0) {
                need_setup = 1;
            }
            aff_changed = (pool->affinity_len != aff_len) ||
                (aff_len > 0 && (pool->affinity_bytes == NULL ||
                                 memcmp(pool->affinity_bytes, aff_bytes, aff_len) != 0));
            if (aff_changed) {
                need_setup = 1;
            }
        }
#endif
        if (need_setup) {
            pthread_mutex_lock(&pool->wake_lock);
#if defined(__linux__)
            if (aff_len == 0 || caller_pinned) {
                if (pool->default_set == NULL && caller_pinned && saved_aff->orig_set != NULL &&
                    saved_aff->orig_size > 0) {
                    cpu_set_t *def = (cpu_set_t *)malloc(saved_aff->orig_size);
                    if (def != NULL) {
                        memcpy(def, saved_aff->orig_set, saved_aff->orig_size);
                        pool->default_set = def;
                        pool->default_set_size = saved_aff->orig_size;
                    }
                }
                if (aff_changed) {
                    if (aff_len > 0) {
                        uint8_t *next_buf = (uint8_t *)malloc(aff_len);
                        if (next_buf == NULL) {
                            pthread_mutex_unlock(&pool->wake_lock);
                            pthread_mutex_unlock(&pool->busy_lock);
                            return run_range_local_stealing(job, nthreads);
                        }
                        memcpy(next_buf, aff_bytes, aff_len);
                        free(pool->affinity_bytes);
                        pool->affinity_bytes = next_buf;
                        pool->affinity_len = aff_len;
                        pool->affinity_gen++;
                        atomic_store_explicit(&pool->affinity_gen_atomic, pool->affinity_gen, memory_order_release);
                    } else {
                        free(pool->affinity_bytes);
                        pool->affinity_bytes = NULL;
                        pool->affinity_len = 0;
                        pool->affinity_gen++;
                        atomic_store_explicit(&pool->affinity_gen_atomic, pool->affinity_gen, memory_order_release);
                    }
                }
            }
#endif
            if (!pool->wake_conds_init) {
                for (int i = 0; i < DFM_POOL_WAKE_SLOTS; i++) {
                    pthread_cond_init(&pool->wake_conds[i], NULL);
                }
                pool->wake_conds_init = 1;
            }
            if (pool->spawned_workers < want_workers) {
                pthread_attr_t attr;
                int have_attr = 0;
                if (pthread_attr_init(&attr) == 0) {
                    if (pthread_attr_setstacksize(&attr, dfm_effective_stack_size(DFM_WORKER_STACK_BYTES)) == 0 &&
                        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) == 0) {
                        have_attr = 1;
                    } else {
                        pthread_attr_destroy(&attr);
                    }
                }
                while (pool->spawned_workers < want_workers) {
                    DfmPoolWorkerInit *init = (DfmPoolWorkerInit *)malloc(sizeof(DfmPoolWorkerInit));
                    if (!init) break;
                    int64_t next_id = pool->spawned_workers + 1;
                    init->pool = pool;
                    init->worker_id = next_id;
                    init->initial_epoch = pool->epoch;
#if defined(__linux__)
                    init->initial_aff_gen = pool->affinity_gen;
#endif
                    pthread_t tid;
                    if (have_attr &&
                        pthread_create(&tid, &attr, cpu_pool_worker_entry, init) == 0) {
                        pool->spawned_workers = next_id;
                    } else {
                        free(init);
                        break;
                    }
                }
                if (have_attr) {
                    pthread_attr_destroy(&attr);
                }
            }
            pthread_mutex_unlock(&pool->wake_lock);
        }

        int64_t active = (pool->spawned_workers < want_workers) ? pool->spawned_workers : want_workers;
        if (active > 0) {
            pool->job = job;
            atomic_store_explicit(&pool->done_workers, 0, memory_order_relaxed);
            atomic_store_explicit(&pool->caller_sleeping, 0, memory_order_relaxed);
            uint64_t next_epoch = (pool->epoch + 1u) & 0xFFFFFFFFFFFFULL;
            pool->epoch = next_epoch;
            uint64_t next_state = (next_epoch << 16) | (uint64_t)active;
            atomic_store_explicit(&pool->state, next_state, memory_order_seq_cst);

            uint64_t active_mask = (active >= DFM_POOL_WAKE_SLOTS)
                ? ~0ULL
                : ((1ULL << (unsigned)active) - 1ULL);
            uint64_t sm = atomic_load_explicit(&pool->sleeping_mask, memory_order_seq_cst) & active_mask;
            int64_t sh = (active > DFM_POOL_WAKE_SLOTS)
                ? atomic_load_explicit(&pool->sleeping_high, memory_order_seq_cst)
                : 0;
            if (sm != 0ULL || sh > 0) {
                pthread_mutex_lock(&pool->wake_lock);
                sm = atomic_load_explicit(&pool->sleeping_mask, memory_order_relaxed) & active_mask;
                while (sm != 0ULL) {
                    int bit = __builtin_ctzll(sm);
                    pthread_cond_signal(&pool->wake_conds[bit]);
                    sm &= sm - 1ULL;
                }
                if (active > DFM_POOL_WAKE_SLOTS &&
                    atomic_load_explicit(&pool->sleeping_high, memory_order_relaxed) > 0) {
                    pthread_cond_broadcast(&pool->wake_cond_high);
                }
                pthread_mutex_unlock(&pool->wake_lock);
            }

            run_range_job_stealing(job);

            if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) < active) {
                for (int sp = 0; sp < DFM_POOL_SPIN_ITERS; sp++) {
                    dfm_cpu_pause();
                    if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) >= active) {
                        break;
                    }
                }
            }
            if (atomic_load_explicit(&pool->done_workers, memory_order_acquire) < active) {
                pthread_mutex_lock(&pool->wake_lock);
                atomic_store_explicit(&pool->caller_sleeping, 1, memory_order_seq_cst);
                while (atomic_load_explicit(&pool->done_workers, memory_order_seq_cst) < active) {
                    pthread_cond_wait(&pool->done_cond, &pool->wake_lock);
                }
                atomic_store_explicit(&pool->caller_sleeping, 0, memory_order_relaxed);
                pthread_mutex_unlock(&pool->wake_lock);
            }
            pool->job = NULL;
        } else {
            run_range_job_stealing(job);
        }
        pthread_mutex_unlock(&pool->busy_lock);
        return 0;
    }

    return run_range_local_stealing(job, nthreads);
}

typedef struct {
    long online_cpus;
    const uint8_t *aff_bytes;
    size_t aff_len;
#if defined(__linux__)
    const DfmSavedAffinity *saved_aff;
#endif
} DfmParExecCtx;

static void dfm_cpu_par_range(
    int64_t exec_ctx_addr,
    int64_t total_items,
    int64_t chunk_size,
    int64_t nthreads,
    int64_t cb_fn_addr,
    int64_t *cb_arg
) {
    if (total_items <= 0 || cb_fn_addr == 0) return;
    dfm_par_cb_fn cb = (dfm_par_cb_fn)(uintptr_t)cb_fn_addr;
    if (chunk_size < 1) chunk_size = 1;
    if (nthreads <= 1 || total_items <= chunk_size || exec_ctx_addr == 0) {
        cb(0, total_items, cb_arg);
        return;
    }
    int64_t max_chunks = (total_items - 1) / chunk_size + 1;
    if (nthreads > max_chunks) nthreads = max_chunks;
    if (nthreads <= 1) {
        cb(0, total_items, cb_arg);
        return;
    }
    DfmParExecCtx *ectx = (DfmParExecCtx *)(uintptr_t)exec_ctx_addr;
    if (ectx->online_cpus > 0) {
        int64_t hw_cap = (int64_t)ectx->online_cpus * 2;
        if (nthreads > hw_cap) nthreads = hw_cap;
    }
    if (nthreads <= 1) {
        cb(0, total_items, cb_arg);
        return;
    }
    DfmRangeJob job;
    memset(&job, 0, sizeof(job));
    job.cb_fn = cb;
    job.cb_arg = cb_arg;
    job.total_items = total_items;
    job.chunk_size = chunk_size;
    atomic_init(&job.next_pos, 0);
    atomic_init(&job.err_rc, 0);
    if (dispatch_range_job(
            &job, nthreads, ectx->online_cpus, ectx->aff_bytes, ectx->aff_len
#if defined(__linux__)
            , ectx->saved_aff
#endif
        ) != 0) {
        run_range_job_stealing(&job);
    }
}

/* ---------------- Large-Stack CPU Trampoline Pool ---------------- */

static size_t dfm_caller_stack_size(void) {
    static _Thread_local int cached = 0;
    static _Thread_local size_t cached_size = 0;
    if (cached) {
        return cached_size;
    }
    size_t sz = 0;
#if defined(__linux__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) == 0) {
        size_t attr_sz = 0;
        if (pthread_attr_getstacksize(&attr, &attr_sz) == 0) {
            sz = attr_sz;
        }
        pthread_attr_destroy(&attr);
    }
#elif defined(__APPLE__)
    sz = pthread_get_stacksize_np(pthread_self());
#endif
    cached_size = sz;
    cached = 1;
    return sz;
}

static void dfm_run_trampoline_job(DfmTrampolineJob *job) {
#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    dfm_enter_cpu_affinity(job->aff_bytes, job->aff_len, &saved_aff);
#endif
    if (job->abi_kind == DFM_ABI_RAW) {
        job->rc = ((dfm_raw_fn)job->fn_ptr)(job->inputs, job->outputs);
    } else {
        DfmParExecCtx par_ctx;
        par_ctx.online_cpus = job->online_cpus;
        par_ctx.aff_bytes = job->aff_bytes;
        par_ctx.aff_len = job->aff_len;
#if defined(__linux__)
        par_ctx.saved_aff = &saved_aff;
#endif
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_THREADS] = job->resolved_threads;
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_PAR_FN] = (int64_t)(uintptr_t)&dfm_cpu_par_range;
        job->dims_ptr[job->num_dims + DFM_CPU_DIMS_TAIL_PAR_CTX] = (int64_t)(uintptr_t)&par_ctx;
        job->rc = ((dfm_entry_fn)job->fn_ptr)(
            job->inputs, job->outputs, job->cpu_ctx_addr, job->dims_ptr, job->num_dims
        );
    }
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
}

static void *dfm_trampoline_worker_entry(void *arg) {
    DfmTrampolineSlot *slot = (DfmTrampolineSlot *)arg;
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    pthread_mutex_lock(&slot->lock);
    for (;;) {
        while (!slot->has_work && !slot->shutdown) {
            pthread_cond_wait(&slot->work_cond, &slot->lock);
        }
        if (!slot->has_work && slot->shutdown) {
            break;
        }
        DfmTrampolineJob *job = slot->job;
        slot->has_work = 0;
        pthread_mutex_unlock(&slot->lock);

        dfm_run_trampoline_job(job);

        pthread_mutex_lock(&slot->lock);
        slot->done = 1;
        pthread_cond_signal(&slot->done_cond);
    }
    pthread_mutex_unlock(&slot->lock);
    atomic_store_explicit(&slot->worker_exited, 1, memory_order_release);
    return NULL;
}

static void *dfm_trampoline_oneshot_entry(void *arg) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
    dfm_run_trampoline_job((DfmTrampolineJob *)arg);
    return NULL;
}

static int dfm_trampoline_exec_oneshot(DfmTrampolineJob *job) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return -1;
    }
    size_t stack_sz = dfm_effective_stack_size(DFM_TRAMPOLINE_STACK_BYTES);
    if (pthread_attr_setstacksize(&attr, stack_sz) != 0) {
        pthread_attr_destroy(&attr);
        return -1;
    }
    pthread_t tid;
    int rc = pthread_create(&tid, &attr, dfm_trampoline_oneshot_entry, job);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        return -1;
    }
    if (pthread_join(tid, NULL) != 0) {
        return -1;
    }
    return 0;
}

static pthread_once_t g_trampoline_atexit_once = PTHREAD_ONCE_INIT;

static void dfm_trampoline_atexit_drain(void) {
    DfmRtState *rt_state = get_rt();
    DfmStackTrampolinePool *pool = &rt_state->trampoline_pool;
    int64_t owner = atomic_load_explicit(&pool->owner_pid, memory_order_acquire);
    if (owner == 0 || owner != (int64_t)getpid()) {
        return;
    }
    if (atomic_exchange_explicit(&pool->atexit_ran, 1, memory_order_acq_rel) != 0) {
        return;
    }

    pthread_mutex_lock(&pool->pool_lock);
    pool->shutting_down = 1;
    int count = pool->slot_count;
    int started_flags[DFM_TRAMPOLINE_MAX_SLOTS];
    for (int i = 0; i < count; i++) {
        started_flags[i] = pool->slots[i].started;
    }
    pthread_mutex_unlock(&pool->pool_lock);

    for (int i = 0; i < count; i++) {
        if (!started_flags[i]) continue;
        DfmTrampolineSlot *s = &pool->slots[i];
        pthread_mutex_lock(&s->lock);
        s->shutdown = 1;
        pthread_cond_signal(&s->work_cond);
        pthread_mutex_unlock(&s->lock);
    }

    int joined[DFM_TRAMPOLINE_MAX_SLOTS];
    memset(joined, 0, sizeof(joined));
    int remaining = 0;
    for (int i = 0; i < count; i++) {
        if (started_flags[i]) {
            remaining++;
        }
    }

    for (int wait_ms = 0; remaining > 0 && wait_ms <= 2000; wait_ms++) {
        for (int i = 0; i < count; i++) {
            if (!started_flags[i] || joined[i]) continue;
            DfmTrampolineSlot *s = &pool->slots[i];
            if (atomic_load_explicit(&s->worker_exited, memory_order_acquire) != 0) {
                if (pthread_join(s->tid, NULL) == 0) {
                    joined[i] = 1;
                }
                started_flags[i] = 0;
                remaining--;
            }
        }
        if (remaining > 0 && wait_ms < 2000) {
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
            nanosleep(&ts, NULL);
        }
    }

    uint32_t joined_mask = 0;
    for (int i = 0; i < count; i++) {
        if (joined[i]) {
            joined_mask |= (1u << (unsigned)i);
        }
    }

    uint32_t destroy_mask = 0;
    if (joined_mask != 0) {
        for (int wait_ms = 0; wait_ms <= 200; wait_ms++) {
            pthread_mutex_lock(&pool->pool_lock);
            uint32_t busy = pool->busy_mask;
            uint32_t ready = joined_mask & ~busy & ~destroy_mask;
            if (ready != 0) {
                for (int i = 0; i < count; i++) {
                    if (ready & (1u << (unsigned)i)) {
                        pool->slots[i].started = 0;
                    }
                }
                destroy_mask |= ready;
            }
            int all_ready = (destroy_mask == joined_mask);
            pthread_mutex_unlock(&pool->pool_lock);
            if (all_ready) {
                break;
            }
            if (wait_ms < 200) {
                struct timespec ts = { .tv_sec = 0, .tv_nsec = 1000000L };
                nanosleep(&ts, NULL);
            }
        }
        for (int i = 0; i < count; i++) {
            if (destroy_mask & (1u << (unsigned)i)) {
                DfmTrampolineSlot *s = &pool->slots[i];
                pthread_cond_destroy(&s->done_cond);
                pthread_cond_destroy(&s->work_cond);
                pthread_mutex_destroy(&s->lock);
            }
        }
    }
}

static void dfm_register_trampoline_atexit(void) {
    (void)atexit(dfm_trampoline_atexit_drain);
}

static int dfm_trampoline_exec(DfmTrampolineJob *job) {
    if (!g_dfm_priv.pinned) {
        return dfm_trampoline_exec_oneshot(job);
    }

    DfmRtState *rt_state = get_rt();
    DfmStackTrampolinePool *pool = &rt_state->trampoline_pool;
    int64_t cur_pid = (int64_t)getpid();
    int64_t owner = atomic_load_explicit(&pool->owner_pid, memory_order_acquire);
    if (owner == 0) {
        int64_t expected = 0;
        if (!atomic_compare_exchange_strong_explicit(
                &pool->owner_pid, &expected, cur_pid,
                memory_order_acq_rel, memory_order_acquire)) {
            owner = expected;
        } else {
            owner = cur_pid;
        }
    }
    if (owner != cur_pid) {
        return dfm_trampoline_exec_oneshot(job);
    }
    pthread_once(&g_trampoline_atexit_once, dfm_register_trampoline_atexit);

    int idx = -1;
    DfmTrampolineSlot *slot = NULL;

    pthread_mutex_lock(&pool->pool_lock);
    if (pool->shutting_down) {
        pthread_mutex_unlock(&pool->pool_lock);
        return dfm_trampoline_exec_oneshot(job);
    }

    for (int i = 0; i < pool->slot_count; i++) {
        if (pool->slots[i].started && (pool->busy_mask & (1u << (unsigned)i)) == 0) {
            pool->busy_mask |= (1u << (unsigned)i);
            idx = i;
            slot = &pool->slots[i];
            break;
        }
    }

    if (slot == NULL && pool->slot_count < DFM_TRAMPOLINE_MAX_SLOTS) {
        int next_idx = pool->slot_count;
        DfmTrampolineSlot *s = &pool->slots[next_idx];
        memset(s, 0, sizeof(*s));
        if (pthread_mutex_init(&s->lock, NULL) != 0) {
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        if (pthread_cond_init(&s->work_cond, NULL) != 0) {
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        if (pthread_cond_init(&s->done_cond, NULL) != 0) {
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        atomic_init(&s->worker_exited, 0);

        pthread_attr_t attr;
        if (pthread_attr_init(&attr) != 0) {
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        size_t stack_sz = dfm_effective_stack_size(DFM_TRAMPOLINE_STACK_BYTES);
        if (pthread_attr_setstacksize(&attr, stack_sz) != 0) {
            pthread_attr_destroy(&attr);
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }

        int crc = pthread_create(&s->tid, &attr, dfm_trampoline_worker_entry, s);
        pthread_attr_destroy(&attr);
        if (crc != 0) {
            pthread_cond_destroy(&s->done_cond);
            pthread_cond_destroy(&s->work_cond);
            pthread_mutex_destroy(&s->lock);
            pthread_mutex_unlock(&pool->pool_lock);
            return -1;
        }
        s->started = 1;
        pool->slot_count = next_idx + 1;
        pool->busy_mask |= (1u << (unsigned)next_idx);
        idx = next_idx;
        slot = s;
    }
    pthread_mutex_unlock(&pool->pool_lock);

    if (slot == NULL) {
        return dfm_trampoline_exec_oneshot(job);
    }

    int ran_on_slot = 0;
    pthread_mutex_lock(&slot->lock);
    if (!slot->shutdown) {
        slot->job = job;
        slot->done = 0;
        slot->has_work = 1;
        pthread_cond_signal(&slot->work_cond);
        while (!slot->done) {
            pthread_cond_wait(&slot->done_cond, &slot->lock);
        }
        slot->job = NULL;
        slot->done = 0;
        ran_on_slot = 1;
    }
    pthread_mutex_unlock(&slot->lock);

    pthread_mutex_lock(&pool->pool_lock);
    pool->busy_mask &= ~(1u << (unsigned)idx);
    pthread_mutex_unlock(&pool->pool_lock);

    if (!ran_on_slot) {
        return dfm_trampoline_exec_oneshot(job);
    }
    return 0;
}

/*
 * cpu_invoke(cpu_ctx | nil, kernel, inputs, output_sizes, dims_tuple, total_items, num_threads, cpu_ids_bin | nil)
 */
static ERL_NIF_TERM nif_cpu_invoke(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 8) return enif_make_badarg(env);

    uint64_t cpu_ctx_addr = 0;
    DfmKernel *k = NULL;
    unsigned int in_len = 0, out_len = 0;
    ErlNifSInt64 total_items = 0;
    int num_threads = 1;
    const uint8_t *aff_bytes = NULL;
    size_t aff_len = 0;

    if (!parse_cpu_ctx_opt(env, argv[0], &cpu_ctx_addr) ||
        !enif_get_resource(env, argv[1], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr ||
        !enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len) ||
        !enif_get_int64(env, argv[5], &total_items) || total_items < 0 ||
        !enif_get_int(env, argv[6], &num_threads) || num_threads < 1 ||
        !parse_cpu_ids_opt(env, argv[7], &aff_bytes, &aff_len)) {
        return enif_make_badarg(env);
    }

    int64_t dims_stack[DFM_STACK_DIMS_CAP + DFM_CPU_DIMS_TAIL_SLOTS];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(
        env, argv[4], dims_stack,
        DFM_STACK_DIMS_CAP + DFM_CPU_DIMS_TAIL_SLOTS, DFM_CPU_DIMS_TAIL_SLOTS,
        &dims_ptr, &num_dims
    );
    if (dims_rc <= 0) {
        return dims_rc < 0 ? make_error_binary(env, "out of memory") : enif_make_badarg(env);
    }

    uint64_t in_stack[DFM_STACK_IO_CAP];
    uint64_t out_stack[DFM_STACK_IO_CAP];
    ERL_NIF_TERM term_stack[DFM_STACK_IO_CAP];

    uint64_t *in_ptrs = (in_len <= DFM_STACK_IO_CAP) ? in_stack : (uint64_t *)malloc(in_len * sizeof(uint64_t));
    uint64_t *out_ptrs = (out_len <= DFM_STACK_IO_CAP) ? out_stack : (uint64_t *)malloc(out_len * sizeof(uint64_t));
    ERL_NIF_TERM *out_terms = (out_len <= DFM_STACK_IO_CAP) ? term_stack : (ERL_NIF_TERM *)malloc(out_len * sizeof(ERL_NIF_TERM));

    ERL_NIF_TERM result;
#if defined(__linux__)
    DfmSavedAffinity saved_aff;
    saved_aff.orig_set = NULL;
    saved_aff.orig_size = 0;
    saved_aff.active = 0;
#endif
    if ((in_len > 0 && !in_ptrs) || (out_len > 0 && (!out_ptrs || !out_terms))) {
        result = make_error_binary(env, "out of memory");
        goto out;
    }

    ERL_NIF_TERM cur = argv[2], head;
    for (unsigned int i = 0; i < in_len; i++) {
        ErlNifBinary bin;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_inspect_binary(env, head, &bin)) {
            result = enif_make_badarg(env);
            goto out;
        }
        in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
    }

    cur = argv[3];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            result = enif_make_badarg(env);
            goto out;
        }
        unsigned char *buf = enif_make_new_binary(env, (size_t)sz, &out_terms[j]);
        if (!buf && sz > 0) {
            result = make_error_binary(env, "out of memory");
            goto out;
        }
        if (k->abi_kind == DFM_ABI_RANGE && total_items == 0 && buf != NULL && sz > 0) {
            memset(buf, 0, (size_t)sz);
        }
        out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    int needs_trampoline =
        ((k->abi_kind == DFM_ABI_ENTRY && cpu_ctx_addr != 0) ||
         k->abi_kind == DFM_ABI_RAW) &&
        (dfm_caller_stack_size() < DFM_LARGE_STACK_MIN_BYTES);

#if defined(__linux__)
    if (!needs_trampoline && !(k->abi_kind == DFM_ABI_RANGE && total_items == 0)) {
        dfm_enter_cpu_affinity(aff_bytes, aff_len, &saved_aff);
    }
#endif

    int32_t rc = 0;
    if (needs_trampoline) {
        long online_cpus = 0;
        int64_t resolved_threads = 1;
        if (k->abi_kind == DFM_ABI_ENTRY) {
            online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
            resolved_threads = (int64_t)num_threads;
            if (online_cpus > 0) {
                int64_t hw_cap = (int64_t)online_cpus * 2;
                if (resolved_threads > hw_cap) resolved_threads = hw_cap;
            }
            if (resolved_threads < 1) resolved_threads = 1;
        }
        DfmTrampolineJob tjob;
        tjob.abi_kind = k->abi_kind;
        tjob.fn_ptr = k->fn_ptr;
        tjob.inputs = in_ptrs;
        tjob.outputs = out_ptrs;
        tjob.cpu_ctx_addr = cpu_ctx_addr;
        tjob.dims_ptr = dims_ptr;
        tjob.num_dims = num_dims;
        tjob.resolved_threads = resolved_threads;
        tjob.online_cpus = online_cpus;
        tjob.aff_bytes = aff_bytes;
        tjob.aff_len = aff_len;
        tjob.rc = 0;
        if (dfm_trampoline_exec(&tjob) != 0) {
            result = make_error_binary(env, "failed to create large-stack CPU worker thread");
            goto out;
        }
        rc = tjob.rc;
    } else if (k->abi_kind == DFM_ABI_RAW) {
        rc = ((dfm_raw_fn)k->fn_ptr)(in_ptrs, out_ptrs);
    } else if (k->abi_kind == DFM_ABI_ENTRY) {
        long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
        int64_t resolved_threads = (int64_t)num_threads;
        if (online_cpus > 0) {
            int64_t hw_cap = (int64_t)online_cpus * 2;
            if (resolved_threads > hw_cap) resolved_threads = hw_cap;
        }
        if (resolved_threads < 1) resolved_threads = 1;
        DfmParExecCtx par_ctx;
        par_ctx.online_cpus = online_cpus;
        par_ctx.aff_bytes = aff_bytes;
        par_ctx.aff_len = aff_len;
#if defined(__linux__)
        par_ctx.saved_aff = &saved_aff;
#endif
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_THREADS] = resolved_threads;
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_PAR_FN] = (int64_t)(uintptr_t)&dfm_cpu_par_range;
        dims_ptr[num_dims + DFM_CPU_DIMS_TAIL_PAR_CTX] = (int64_t)(uintptr_t)&par_ctx;
        rc = ((dfm_entry_fn)k->fn_ptr)(in_ptrs, out_ptrs, cpu_ctx_addr, dims_ptr, num_dims);
    } else {
        dfm_range_fn range_fn = (dfm_range_fn)k->fn_ptr;
        if (total_items == 0) {
            rc = 0;
        } else {
            int64_t nthreads = (int64_t)num_threads;
            long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
            if (online_cpus > 0) {
                int64_t hw_cap = (int64_t)online_cpus * 2;
                if (nthreads > hw_cap) nthreads = hw_cap;
            }
            if (nthreads > total_items) nthreads = total_items;

            if (nthreads <= 1) {
                rc = range_fn(in_ptrs, out_ptrs, 0, total_items, cpu_ctx_addr, dims_ptr, num_dims);
            } else {
                int64_t target_chunks = nthreads * 8;
                int64_t chunk = (total_items - 1) / target_chunks + 1;
                if (chunk < 1024) chunk = 1024;
                chunk = (chunk > INT64_MAX - 63) ? total_items : ((chunk + 63) & ~((int64_t)63));
                if (chunk > total_items) chunk = total_items;
                int64_t max_useful = (total_items - 1) / chunk + 1;
                if (nthreads > max_useful) nthreads = max_useful;

                if (nthreads <= 1) {
                    rc = range_fn(in_ptrs, out_ptrs, 0, total_items, cpu_ctx_addr, dims_ptr, num_dims);
                } else {
                    DfmRangeJob job;
                    memset(&job, 0, sizeof(job));
                    job.fn = range_fn;
                    job.cpu_ctx_addr = cpu_ctx_addr;
                    job.inputs = in_ptrs;
                    job.outputs = out_ptrs;
                    job.dims = dims_ptr;
                    job.num_dims = num_dims;
                    job.total_items = total_items;
                    job.chunk_size = chunk;
                    atomic_init(&job.next_pos, 0);
                    atomic_init(&job.err_rc, 0);

                    if (dispatch_range_job(
                            &job,
                            nthreads,
                            online_cpus,
                            aff_bytes,
                            aff_len
#if defined(__linux__)
                            ,
                            &saved_aff
#endif
                        ) != 0) {
                        result = make_error_binary(env, "out of memory");
                        goto out;
                    }
                    rc = atomic_load_explicit(&job.err_rc, memory_order_acquire);
                }
            }
        }
    }

    if (rc != 0) {
        result = make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
    } else {
        result = enif_make_tuple2(env, g_atoms.ok, enif_make_list_from_array(env, out_terms, out_len));
    }

out:
#if defined(__linux__)
    dfm_leave_cpu_affinity(&saved_aff);
#endif
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    if (in_ptrs != in_stack) free(in_ptrs);
    if (out_ptrs != out_stack) free(out_ptrs);
    if (out_terms != term_stack) free(out_terms);
    return result;
}

/* ---------------- DLPack v0.8 / v1.0 Helpers ---------------- */

static int dlpack_dtype_elem_bytes(DLDataType dt, int64_t *out_bytes) {
    if (dt.lanes != 1) return 0;
    switch (dt.code) {
        case kDLInt:
        case kDLUInt:
            if (dt.bits == 8)  { *out_bytes = 1; return 1; }
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            if (dt.bits == 32) { *out_bytes = 4; return 1; }
            if (dt.bits == 64) { *out_bytes = 8; return 1; }
            return 0;
        case kDLFloat:
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            if (dt.bits == 32) { *out_bytes = 4; return 1; }
            if (dt.bits == 64) { *out_bytes = 8; return 1; }
            return 0;
        case kDLBfloat:
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            return 0;
        case kDLComplex:
            if (dt.bits == 64)  { *out_bytes = 8;  return 1; }
            if (dt.bits == 128) { *out_bytes = 16; return 1; }
            return 0;
        case kDLFloat8_e4m3fn:
        case kDLFloat8_e5m2:
            if (dt.bits == 8) { *out_bytes = 1; return 1; }
            return 0;
        default:
            return 0;
    }
}

static void dfm_dl_export_cleanup(DfmDlExportCtx *ctx) {
    if (ctx->kind == DFM_DL_EXPORT_CPU) {
        ErlNifEnv *pin = ctx->pin_env;
        ctx->pin_env = NULL;
        if (pin != NULL) {
            enif_free_env(pin);
        }
    } else if (ctx->kind == DFM_DL_EXPORT_GPU) {
        DfmGpuDevice *d = ctx->gpu_dev;
        DfmGpuBacking *bk = ctx->gpu_bk;
        ctx->gpu_dev = NULL;
        ctx->gpu_bk = NULL;
        if (d != NULL && bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        if (d != NULL) {
            enif_release_resource(d);
        }
    }
}

static void dfm_dl_deleter_v0(DLManagedTensor *self) {
    if (!self) return;
    DfmDlExportV0 *ex = (DfmDlExportV0 *)self;
    dfm_dl_export_cleanup(&ex->ctx);
    free(ex);
}

static void dfm_dl_deleter_v1(DLManagedTensorVersioned *self) {
    if (!self) return;
    DfmDlExportV1 *ex = (DfmDlExportV1 *)self;
    dfm_dl_export_cleanup(&ex->ctx);
    free(ex);
}

static void dfm_dl_fill_tensor(
    DLTensor *t,
    int64_t *dims_storage,
    void *data,
    int32_t device_type,
    int32_t device_id,
    int32_t ndim,
    const int64_t *shape,
    uint8_t type_code,
    uint8_t bits,
    int64_t total_bytes
) {
    t->data = (total_bytes > 0) ? data : NULL;
    t->device.device_type = device_type;
    t->device.device_id = device_id;
    t->ndim = ndim;
    t->dtype.code = type_code;
    t->dtype.bits = bits;
    t->dtype.lanes = 1;
    t->byte_offset = 0;

    if (ndim > 0) {
        int64_t *s_dst = dims_storage;
        memcpy(s_dst, shape, (size_t)ndim * sizeof(int64_t));
        t->shape = s_dst;
        if (total_bytes > 0) {
            int64_t *st_dst = dims_storage + ndim;
            int64_t stride = 1;
            for (int32_t i = ndim - 1; i >= 0; i--) {
                st_dst[i] = stride;
                stride *= shape[i];
            }
            t->strides = st_dst;
        } else {
            t->strides = NULL;
        }
    } else {
        t->shape = NULL;
        t->strides = NULL;
    }
}

static void *dfm_dl_alloc_export(
    int versioned,
    DfmDlExportKind kind,
    ErlNifEnv *pin_env,
    DfmGpuDevice *gpu_dev,
    DfmGpuBacking *gpu_bk,
    void *data,
    int32_t device_type,
    int32_t device_id,
    int32_t ndim,
    const int64_t *shape,
    uint8_t type_code,
    uint8_t bits,
    int64_t total_bytes,
    uint64_t v1_flags
) {
    size_t dims_cnt = (ndim > 0) ? ((size_t)ndim * 2u) : 0u;
    if (versioned) {
        size_t sz = sizeof(DfmDlExportV1) + dims_cnt * sizeof(int64_t);
        DfmDlExportV1 *ex = (DfmDlExportV1 *)calloc(1, sz);
        if (!ex) return NULL;
        ex->ctx.kind = kind;
        ex->ctx.pin_env = pin_env;
        ex->ctx.gpu_dev = gpu_dev;
        ex->ctx.gpu_bk = gpu_bk;
        ex->managed.version.major = 1u;
        ex->managed.version.minor = 0u;
        ex->managed.manager_ctx = &ex->ctx;
        ex->managed.deleter = dfm_dl_deleter_v1;
        ex->managed.flags = v1_flags;
        dfm_dl_fill_tensor(
            &ex->managed.dl_tensor, ex->dims_storage, data,
            device_type, device_id, ndim, shape, type_code, bits, total_bytes
        );
        ex->ctx.shape = ex->managed.dl_tensor.shape;
        ex->ctx.strides = ex->managed.dl_tensor.strides;
        return ex;
    } else {
        size_t sz = sizeof(DfmDlExportV0) + dims_cnt * sizeof(int64_t);
        DfmDlExportV0 *ex = (DfmDlExportV0 *)calloc(1, sz);
        if (!ex) return NULL;
        ex->ctx.kind = kind;
        ex->ctx.pin_env = pin_env;
        ex->ctx.gpu_dev = gpu_dev;
        ex->ctx.gpu_bk = gpu_bk;
        ex->managed.manager_ctx = &ex->ctx;
        ex->managed.deleter = dfm_dl_deleter_v0;
        dfm_dl_fill_tensor(
            &ex->managed.dl_tensor, ex->dims_storage, data,
            device_type, device_id, ndim, shape, type_code, bits, total_bytes
        );
        ex->ctx.shape = ex->managed.dl_tensor.shape;
        ex->ctx.strides = ex->managed.dl_tensor.strides;
        return ex;
    }
}

static ERL_NIF_TERM dfm_dl_wrap_capsule(ErlNifEnv *env, void *managed_ptr, int versioned) {
    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
    );
    if (!cap) {
        dfm_dlpack_call_deleter(managed_ptr, versioned);
        return make_error_binary(env, "out of memory");
    }
    atomic_init(&cap->state, 0u);
    cap->versioned = versioned;
    cap->ptr = managed_ptr;
    ERL_NIF_TERM term = enif_make_resource(env, cap);
    enif_release_resource(cap);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static int parse_shape_tuple_checked(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    int64_t elem_bytes,
    int32_t *out_ndim,
    int64_t out_shape[DFM_DLPACK_MAX_NDIM],
    int64_t *out_total_bytes
) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    if (!enif_get_tuple(env, term, &arity, &elems) || arity < 0 || arity > DFM_DLPACK_MAX_NDIM) {
        return 0;
    }
    int64_t total_elems = 1;
    for (int i = 0; i < arity; i++) {
        ErlNifSInt64 dim = 0;
        if (!enif_get_int64(env, elems[i], &dim) || dim < 0) {
            return 0;
        }
        out_shape[i] = (int64_t)dim;
        int64_t next = 0;
        if (__builtin_mul_overflow(total_elems, (int64_t)dim, &next)) {
            return 0;
        }
        total_elems = next;
    }
    int64_t total_bytes = 0;
    if (__builtin_mul_overflow(total_elems, elem_bytes, &total_bytes)) {
        return 0;
    }
    *out_ndim = (int32_t)arity;
    *out_total_bytes = total_bytes;
    return 1;
}

static ERL_NIF_TERM make_shape_tuple(ErlNifEnv *env, const int64_t *shape, int32_t ndim) {
    if (ndim <= 0) {
        return enif_make_tuple(env, 0);
    }
    ERL_NIF_TERM elems[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < ndim; i++) {
        elems[i] = enif_make_int64(env, shape[i]);
    }
    return enif_make_tuple_from_array(env, elems, (unsigned int)ndim);
}

typedef struct {
    const DLTensor *tensor;
    int64_t elem_bytes;
    int64_t total_elems;
    int64_t total_bytes;
    uint64_t eff_addr;
    int contiguous;
    int32_t ndim;
    int64_t shape[DFM_DLPACK_MAX_NDIM];
} DfmDlParsed;

/* Returns 0 on success, 1 = invalid_dlpack, 2 = unsupported_dtype. */
static int dlpack_parse_and_validate(void *managed, int versioned, DfmDlParsed *out) {
    if (!managed) return 1;
    const DLTensor *t = NULL;
    if (versioned) {
        const DLManagedTensorVersioned *v = (const DLManagedTensorVersioned *)managed;
        if (v->version.major != 1u) return 1;
        t = &v->dl_tensor;
    } else {
        const DLManagedTensor *m = (const DLManagedTensor *)managed;
        t = &m->dl_tensor;
    }
    if (t->ndim < 0 || t->ndim > DFM_DLPACK_MAX_NDIM) return 1;
    if (t->ndim > 0 && t->shape == NULL) return 1;

    int64_t elem_bytes = 0;
    if (!dlpack_dtype_elem_bytes(t->dtype, &elem_bytes)) {
        return 2;
    }

    int64_t total_elems = 1;
    for (int32_t i = 0; i < t->ndim; i++) {
        int64_t d = t->shape[i];
        if (d < 0) return 1;
        out->shape[i] = d;
        int64_t next = 0;
        if (__builtin_mul_overflow(total_elems, d, &next)) return 1;
        total_elems = next;
    }
    int64_t total_bytes = 0;
    if (__builtin_mul_overflow(total_elems, elem_bytes, &total_bytes)) return 1;
    if ((uint64_t)total_bytes > (uint64_t)SIZE_MAX) return 1;

    uint64_t eff_addr = 0;
    if (total_bytes > 0) {
        if (t->data == NULL) return 1;
        uint64_t base_addr = (uint64_t)(uintptr_t)t->data;
        if (t->byte_offset > (uint64_t)UINTPTR_MAX - base_addr) return 1;
        eff_addr = base_addr + t->byte_offset;
    }

    int contiguous = 1;
    if (total_elems > 0 && t->ndim > 0 && t->strides != NULL) {
        int64_t expected = 1;
        for (int32_t i = t->ndim - 1; i >= 0; i--) {
            if (t->shape[i] > 1) {
                if (t->strides[i] != expected) {
                    contiguous = 0;
                    break;
                }
                int64_t next = 0;
                if (__builtin_mul_overflow(expected, t->shape[i], &next)) {
                    contiguous = 0;
                    break;
                }
                expected = next;
            }
        }
    }

    if (total_bytes > 0) {
        if (contiguous) {
            if ((uint64_t)total_bytes > (uint64_t)UINTPTR_MAX - eff_addr) return 1;
        } else {
            __int128 min_off = 0;
            __int128 max_off = 0;
            for (int32_t i = 0; i < t->ndim; i++) {
                if (t->shape[i] <= 1) continue;
                __int128 sb = (__int128)t->strides[i] * (__int128)elem_bytes;
                if (sb < (__int128)INT64_MIN || sb > (__int128)INT64_MAX) return 1;
                __int128 span_bytes = (__int128)(t->shape[i] - 1) * sb;
                if (span_bytes < (__int128)INT64_MIN || span_bytes > (__int128)INT64_MAX) return 1;
                if (span_bytes < 0) {
                    min_off += span_bytes;
                } else {
                    max_off += span_bytes;
                }
            }
            if (min_off < (__int128)INT64_MIN || max_off > (__int128)INT64_MAX) return 1;
            __int128 lo = (__int128)eff_addr + min_off;
            __int128 hi = (__int128)eff_addr + max_off + (__int128)elem_bytes;
            if (lo <= 0 || hi > (__int128)UINTPTR_MAX) return 1;
        }
    }

    out->tensor = t;
    out->elem_bytes = elem_bytes;
    out->total_elems = total_elems;
    out->total_bytes = total_bytes;
    out->eff_addr = eff_addr;
    out->contiguous = contiguous;
    out->ndim = t->ndim;
    return 0;
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_mid_strided_copy_hook)(DfmDlpackCapsule *cap, size_t copied_bytes) = NULL;
#endif

static void dlpack_copy_strided_to_contig(
    const DfmDlParsed *p,
    uint8_t *dst
#ifdef DFM_NIF_TEST_HOOKS
    , DfmDlpackCapsule *hook_cap
#endif
) {
    if (p->total_bytes <= 0) return;
    if (p->contiguous) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)p->total_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)p->total_bytes);
        }
#endif
        return;
    }
    const DLTensor *t = p->tensor;
    int64_t elem_bytes = p->elem_bytes;

    /* Compact out all singleton dimensions (shape <= 1) without reading their strides. */
    int32_t c_ndim = 0;
    int64_t c_shape[DFM_DLPACK_MAX_NDIM];
    int64_t c_stride_bytes[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < p->ndim; i++) {
        if (p->shape[i] <= 1) continue;
        c_shape[c_ndim] = p->shape[i];
        /* Range-validated in dlpack_parse_and_validate to fit int64_t without overflow. */
        c_stride_bytes[c_ndim] = (int64_t)((__int128)t->strides[i] * (__int128)elem_bytes);
        c_ndim++;
    }

    if (c_ndim == 0) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)elem_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)elem_bytes);
        }
#endif
        return;
    }

    /* Coalesce contiguous innermost compacted dimension when stride == 1 element. */
    int32_t outer_ndim = c_ndim;
    int64_t inner_bytes = elem_bytes;
    if (c_stride_bytes[c_ndim - 1] == elem_bytes) {
        inner_bytes = c_shape[c_ndim - 1] * elem_bytes;
        outer_ndim = c_ndim - 1;
    }

    if (outer_ndim == 0) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)inner_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)inner_bytes);
        }
#endif
        return;
    }

    int64_t idx[DFM_DLPACK_MAX_NDIM];
    uint64_t reset_bytes[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < outer_ndim; i++) {
        idx[i] = 0;
        /* (c_shape[i] - 1) * c_stride_bytes[i] was range-validated to [INT64_MIN, INT64_MAX]. */
        int64_t span = (int64_t)((__int128)(c_shape[i] - 1) * (__int128)c_stride_bytes[i]);
        reset_bytes[i] = (uint64_t)span;
    }

    uintptr_t cur_addr = (uintptr_t)p->eff_addr;
    uint8_t *out_p = dst;
#ifdef DFM_NIF_TEST_HOOKS
    int hook_fired = 0;
#endif

    for (;;) {
        memcpy(out_p, (const void *)cur_addr, (size_t)inner_bytes);
        out_p += inner_bytes;
#ifdef DFM_NIF_TEST_HOOKS
        if (!hook_fired && hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            hook_fired = 1;
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)(out_p - dst));
        }
#endif

        int32_t ax = outer_ndim - 1;
        while (ax >= 0) {
            if (idx[ax] + 1 < c_shape[ax]) {
                idx[ax]++;
                cur_addr += (uintptr_t)(uint64_t)c_stride_bytes[ax];
                break;
            }
            cur_addr -= (uintptr_t)reset_bytes[ax];
            idx[ax] = 0;
            ax--;
        }
        if (ax < 0) break;
    }
}

/* ---------------- GPU Worker Job Executor ---------------- */

static void dfm_job_begin_reply_env(
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ErlNifEnv **out_env,
    int *out_separate,
    ERL_NIF_TERM *out_ref
) {
    if (inline_env != NULL) {
        *out_env = inline_env;
        *out_separate = 0;
        *out_ref = 0;
    } else if (job->has_bin_in) {
        ErlNifEnv *m = enif_alloc_env();
        if (m != NULL) {
            *out_env = m;
            *out_separate = 1;
            *out_ref = enif_make_copy(m, job->ref);
        } else {
            *out_env = job->env;
            *out_separate = 0;
            *out_ref = job->ref;
        }
    } else {
        *out_env = job->env;
        *out_separate = 0;
        *out_ref = job->ref;
    }
}

/* Must ALWAYS be called OUTSIDE all mutexes. */
static void dfm_job_deliver_and_free_envs(
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply,
    ErlNifEnv *reply_env,
    int separate_env,
    ERL_NIF_TERM reply_ref,
    ERL_NIF_TERM reply_val
) {
    if (inline_env != NULL) {
        if (inline_reply) *inline_reply = reply_val;
        if (job->env != NULL) {
            enif_free_env(job->env);
            job->env = NULL;
        }
    } else {
        ERL_NIF_TERM msg = enif_make_tuple2(reply_env, reply_ref, reply_val);
        (void)enif_send(NULL, &job->caller, reply_env, msg);
        /*
         * Always free reply_env outside all mutexes: if enif_send returned 0 (dead caller),
         * ERTS runs all DfmGpuBuf / DfmGpuKernel / resource-binary dtors cleanly (0 B leak).
         */
        enif_free_env(reply_env);
        if (separate_env && job->env != NULL) {
            enif_free_env(job->env);
        }
        job->env = NULL;
    }
}

static void dfm_job_drop_dead_caller(DfmGpuJob *job) {
    DfmGpuDevice *d = job->dev;
    if (job->env != NULL) {
        enif_free_env(job->env);
        job->env = NULL;
    }
    switch (job->kind) {
        case DFM_JOB_LOAD_KERNEL_INIT:
            free(job->u.load_kernel.retire_node);
            break;
        case DFM_JOB_FROM_BINARY:
            if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST ||
                job->u.from_bin.submode == DFM_FROM_BIN_NEW_SLAB) {
                free(job->u.from_bin.host_mem);
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                slab_release_slice_unlocked(d, job->u.from_bin.slab,
                                            job->u.from_bin.host_mem, job->u.from_bin.ab);
            }
            if (job->u.from_bin.inflight_accounted) {
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, job->u.from_bin.ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, job->u.from_bin.ab, memory_order_release);
            }
            break;
        case DFM_JOB_TO_BINARY:
            if (job->u.to_bin.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_bin.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_TO_POINTER:
            if (job->u.to_ptr.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_ptr.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_TO_DLPACK:
            if (job->u.to_dlpack.backing != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, job->u.to_dlpack.backing);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        case DFM_JOB_FROM_DLPACK:
            if (job->u.from_dlpack.cap != NULL) {
                atomic_store_explicit(&job->u.from_dlpack.cap->state, 0u, memory_order_release);
                enif_release_resource(job->u.from_dlpack.cap);
                job->u.from_dlpack.cap = NULL;
            }
            break;
        case DFM_JOB_INVOKE:
        case DFM_JOB_METAL4:
            if (job->u.invoke.pinned_any) {
                pthread_mutex_lock(&d->retire_lock);
                for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                    if (job->u.invoke.pinned_ins[i] != NULL) {
                        backing_unref_locked(d, job->u.invoke.pinned_ins[i]);
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            for (unsigned int i = 0; i < job->u.invoke.in_len; i++) {
                if (job->u.invoke.in_bufs[i] != NULL) {
                    enif_release_resource(job->u.invoke.in_bufs[i]);
                }
            }
            if (job->u.invoke.kernel != NULL) {
                enif_release_resource(job->u.invoke.kernel);
            }
            free(job->u.invoke.slab_mem);
            break;
        default:
            break;
    }
    if (d != NULL) {
        enif_release_resource(d);
    }
    free(job);
}

static void dfm_gpu_exec_invoke_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    DfmGpuDevice *d = s->dev;
    DfmGpuKernel *k = job->u.invoke.kernel;
    DfmGpuInvokeMode mode = job->u.invoke.mode;
    int do_sync = (mode != DFM_GPU_MODE_DEVICE_ASYNC) ? 1 : 0;
    unsigned int in_len = job->u.invoke.in_len;
    unsigned int out_len = job->u.invoke.out_len;
    int64_t num_dims = job->u.invoke.num_dims;
    int64_t scratch_bytes = job->u.invoke.scratch_bytes;
    int64_t q_scratch = job->u.invoke.q_scratch;
    int64_t hard_needed = job->u.invoke.hard_needed;
    int64_t retry_needed = job->u.invoke.retry_needed;
    int has_donations = job->u.invoke.has_donations;

    DfmGpuBuf **in_bufs = job->u.invoke.in_bufs;
    DfmGpuBacking **pinned_ins = job->u.invoke.pinned_ins;
    ERL_NIF_TERM *in_bin_terms = job->u.invoke.in_bin_terms;
    unsigned char *in_is_bin = job->u.invoke.in_is_bin;
    unsigned char *in_is_scalar = job->u.invoke.in_is_scalar;
    uint64_t *in_scalars = job->u.invoke.in_scalars;
    int64_t *in_allocs = job->u.invoke.in_allocs;
    int64_t *out_sizes = job->u.invoke.out_sizes;
    int64_t *out_allocs = job->u.invoke.out_allocs;
    int64_t *don_slots = job->u.invoke.don_slots;
    unsigned char *don_est = job->u.invoke.don_est;
    int64_t *dims_ptr = job->u.invoke.dims;

    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);

    uint64_t in_addrs_s[DFM_STACK_IO_CAP];
    void *in_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *in_slabs_s[DFM_STACK_IO_CAP];
    ErlNifBinary in_bins_s[DFM_STACK_IO_CAP];

    uint64_t out_addrs_s[DFM_STACK_IO_CAP];
    void *out_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *out_slabs_s[DFM_STACK_IO_CAP];
    ERL_NIF_TERM out_terms_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *out_bks_s[DFM_STACK_IO_CAP];
    DfmGpuBuf *out_res_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *donated_bks_s[DFM_STACK_IO_CAP];

    int heap_in = (in_len > DFM_STACK_IO_CAP);
    int heap_out = (out_len > DFM_STACK_IO_CAP);
    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    uint64_t *in_addrs = heap_in ? (uint64_t *)calloc(in_n, sizeof(*in_addrs)) : in_addrs_s;
    void **in_hosts = heap_in ? (void **)calloc(in_n, sizeof(*in_hosts)) : in_hosts_s;
    DfmMetalSlab **in_slabs = heap_in ? (DfmMetalSlab **)calloc(in_n, sizeof(*in_slabs)) : in_slabs_s;
    ErlNifBinary *in_bins = heap_in ? (ErlNifBinary *)calloc(in_n, sizeof(*in_bins)) : in_bins_s;

    uint64_t *out_addrs = heap_out ? (uint64_t *)calloc(out_n, sizeof(*out_addrs)) : out_addrs_s;
    void **out_hosts = heap_out ? (void **)calloc(out_n, sizeof(*out_hosts)) : out_hosts_s;
    DfmMetalSlab **out_slabs = heap_out ? (DfmMetalSlab **)calloc(out_n, sizeof(*out_slabs)) : out_slabs_s;
    ERL_NIF_TERM *out_terms = heap_out ? (ERL_NIF_TERM *)calloc(out_n, sizeof(*out_terms)) : out_terms_s;
    DfmGpuBacking **out_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*out_bks)) : out_bks_s;
    DfmGpuBuf **out_res = heap_out ? (DfmGpuBuf **)calloc(out_n, sizeof(*out_res)) : out_res_s;
    DfmGpuBacking **donated_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*donated_bks)) : donated_bks_s;

    if (!heap_in) {
        memset(in_addrs_s, 0, in_n * sizeof(*in_addrs_s));
        memset(in_hosts_s, 0, in_n * sizeof(*in_hosts_s));
        memset(in_slabs_s, 0, in_n * sizeof(*in_slabs_s));
        memset(in_bins_s, 0, in_n * sizeof(*in_bins_s));
    }
    if (!heap_out) {
        memset(out_addrs_s, 0, out_n * sizeof(*out_addrs_s));
        memset(out_hosts_s, 0, out_n * sizeof(*out_hosts_s));
        memset(out_slabs_s, 0, out_n * sizeof(*out_slabs_s));
        memset(out_bks_s, 0, out_n * sizeof(*out_bks_s));
        memset(out_res_s, 0, out_n * sizeof(*out_res_s));
        memset(donated_bks_s, 0, out_n * sizeof(*donated_bks_s));
    }

    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;
    int stream_quiescent = 1;
    int used_direct_upload = 0;
    uint64_t ticket = 0;

    if (!in_addrs || !in_hosts || !in_slabs || !in_bins ||
        !out_addrs || !out_hosts || !out_slabs || !out_terms ||
        !out_bks || !out_res || !donated_bks) {
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_scalar[i]) {
            in_addrs[i] = 0;
        } else if (in_is_bin[i]) {
            enif_inspect_binary(job->env, in_bin_terms[i], &in_bins[i]);
        } else if (pinned_ins[i] != NULL) {
            if (dfm_backing_is_faulted(d, pinned_ins[i])) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
                goto finish;
            }
            in_addrs[i] = pinned_ins[i]->buf_addr;
        } else {
            in_addrs[i] = d->empty_buf_addr;
        }
    }

    drain_retired_stream_ex(s, 0, defer_dlpack);

    int alloc_ok = 1;
    int oom_hard = 0;
    int host_oom = 0;
    int32_t rc = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;
    int did_discrete_upload = 0;
    int claimed_any_donation = 0;

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) continue;
        if (in_bins[i].size == 0) {
            in_addrs[i] = d->empty_buf_addr;
            continue;
        }
        in_addrs[i] = acquire_buf_or_shrink_scratch(
            s, in_allocs[i], 0, allow_free_scr,
            scratch_bytes, q_scratch, 0, &in_hosts[i], &in_slabs[i], &oom_hard, defer_dlpack
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        if (in_hosts[i] != NULL) {
            memcpy(in_hosts[i], in_bins[i].data, in_bins[i].size);
        } else {
            int chunk_async = 0;
            int chunk_direct = 0;
            int chunk_oom = 0;
            int must_bounce = (!separate_env && inline_env == NULL) ? 1 : 0;
            rc = gpu_upload_staged(
                s, in_addrs[i], in_bins[i].data, (int64_t)in_bins[i].size,
                d->is_hip ? 1 : 0, must_bounce, &chunk_async, &chunk_direct, &chunk_oom
            );
            if (chunk_direct && (chunk_async || rc != 0)) {
                used_direct_upload = 1;
            }
            if (chunk_oom) {
                host_oom = 1;
                alloc_ok = 0;
                rc = 0;
                break;
            }
            if (rc != 0) {
                alloc_ok = 0;
                break;
            }
            if (chunk_async) {
                did_discrete_upload = 1;
            }
        }
    }

    if (alloc_ok && did_discrete_upload && !do_sync && !d->is_hip) {
        rc = gpu_sync_stream(s);
        if (rc != 0) {
            alloc_ok = 0;
        } else {
            used_direct_upload = 0;
        }
    }

    if (alloc_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_addrs[j] = d->empty_buf_addr;
                continue;
            }
            if (don_est[j]) {
                continue;
            }
            out_addrs[j] = acquire_buf_or_shrink_scratch(
                s, out_allocs[j], 0, allow_free_scr,
                scratch_bytes, q_scratch, 0, &out_hosts[j], &out_slabs[j], &oom_hard, defer_dlpack
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_scratch_stream(s, scratch_bytes, 0, &oom_hard, defer_dlpack) != 0) {
            alloc_ok = 0;
        }
    }

    int32_t enter_rc = 0;
    if (alloc_ok) {
        /* Drain any active Metal 4 queue BEFORE claiming donations or consuming a seq ticket. */
        enter_rc = dfm_stream_enter_queue(s, DFM_Q_MOJO);
        if (enter_rc != 0) {
            rc = enter_rc;
        }
    }

    if (alloc_ok && rc == 0 && has_donations && mode != DFM_GPU_MODE_HOST) {
        while (alloc_ok) {
            int need_fallback = 0;
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                int64_t ds = don_slots[j];
                DfmGpuBuf *b = in_bufs[ds];
                if (!(b != NULL && !b->deallocated && b->donation_pending == 0 && b->backing != NULL &&
                      backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                      atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2 &&
                      all_other_streams_completed(d, s->stream_id, b->backing))) {
                    don_est[j] = 0;
                    need_fallback = 1;
                }
            }
            if (!need_fallback) {
                for (unsigned int j = 0; j < out_len; j++) {
                    if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                    int64_t ds = don_slots[j];
                    DfmGpuBuf *b = in_bufs[ds];
                    DfmGpuBacking *bk = b->backing;
                    b->backing = NULL;
                    b->deallocated = 1;
                    donated_bks[j] = bk;
                    out_addrs[j] = bk->buf_addr;
                    out_hosts[j] = bk->host_mem;
                    out_slabs[j] = bk->slab;
                    claimed_any_donation = 1;
                }
                pthread_mutex_unlock(&d->retire_lock);
                break;
            }
            pthread_mutex_unlock(&d->retire_lock);

            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                hard_needed = add_sat_i64(hard_needed, out_allocs[j]);
                retry_needed = add_sat_i64(retry_needed, out_allocs[j]);
            }
            int64_t cur_mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
            if (cur_mem_limit > 0 && hard_needed > cur_mem_limit) {
                oom_hard = 1;
                alloc_ok = 0;
                break;
            }
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                out_addrs[j] = acquire_buf_or_shrink_scratch(
                    s, out_allocs[j], 0, allow_free_scr,
                    scratch_bytes, q_scratch, 1, &out_hosts[j], &out_slabs[j], &oom_hard, defer_dlpack
                );
                if (out_addrs[j] == 0) {
                    alloc_ok = 0;
                    break;
                }
            }
        }
    }

    uint64_t dummy_scalar = 0;
    int64_t dummy_dim = 0;
    const uint64_t *scalars_arg = (in_len > 0 && in_scalars != NULL) ? in_scalars : &dummy_scalar;
    const int64_t *dims_arg = (num_dims > 0 && dims_ptr != NULL) ? dims_ptr : &dummy_dim;
    if (alloc_ok && rc == 0) {
        ticket = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
        atomic_store_explicit(&k->used_seq[s->stream_id], ticket, memory_order_release);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                atomic_store_explicit(&pinned_ins[i]->used_seq[s->stream_id], ticket, memory_order_release);
            }
        }
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] != NULL) {
                atomic_store_explicit(&donated_bks[j]->used_seq[s->stream_id], ticket, memory_order_release);
                atomic_store_explicit(&donated_bks[j]->writer_stream, s->stream_id, memory_order_release);
                atomic_store_explicit(&donated_bks[j]->writer_seq, ticket, memory_order_release);
            }
        }
        uint64_t exec_scratch = (s->scratch_addr != 0) ? s->scratch_addr : d->empty_buf_addr;
        rc = k->exec_fn(s->ctx_addr, k->state_addr, exec_scratch, in_addrs, out_addrs, scalars_arg, dims_arg, num_dims, do_sync);
        if (rc == 0) {
            if (do_sync) {
                s->inflight_q = DFM_Q_IDLE;
                dfm_stream_set_completed_and_retired(s, ticket);
            } else {
                s->inflight_q = DFM_Q_MOJO;
                stream_quiescent = 0;
            }
        } else {
            s->inflight_q = DFM_Q_MOJO;
            stream_quiescent = (gpu_sync_stream(s) == 0);
        }
    }

    if (!alloc_ok && (did_discrete_upload || used_direct_upload || (rc != 0 && !d->supports_host_wrap))) {
        stream_quiescent = (gpu_sync_stream(s) == 0);
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i] || in_addrs[i] == 0 || in_addrs[i] == d->empty_buf_addr) continue;
        if (alloc_ok && rc == 0 && !do_sync) {
            DfmGpuBacking *tbk = make_backing(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], s->stream_id, ticket);
            if (tbk) {
                tbk->next = s->pending_retire;
                s->pending_retire = tbk;
                s->pending_retire_bytes += in_allocs[i];
                atomic_fetch_add_explicit(&d->pending_retire_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (stream_quiescent || gpu_sync_stream(s) == 0) {
                stream_quiescent = 1;
                pool_push_idle(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else {
                /* Both make_backing and gpu_sync_stream failed: quarantine in-flight input buffer. */
                atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&d->quarantined_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            }
        } else if (stream_quiescent) {
            pool_push_idle(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
        } else {
            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (qseq < ticket) qseq = ticket;
            retire_or_quarantine_inflight_buf(s, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], qseq);
        }
        in_addrs[i] = 0;
        in_hosts[i] = NULL;
        in_slabs[i] = NULL;
    }

    if (!alloc_ok || rc != 0) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (stream_quiescent || enter_rc != 0) {
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf(s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq);
                }
                out_addrs[j] = 0;
                out_hosts[j] = NULL;
                out_slabs[j] = NULL;
            }
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(d, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        reply_val = host_oom
            ? make_error_binary(reply_env, "out of memory")
            : ((rc != 0)
                ? make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc))
                : make_oom_error(reply_env, oom_hard, oom_hard ? hard_needed : retry_needed));
        goto finish;
    }

    if (mode == DFM_GPU_MODE_HOST && !d->supports_host_wrap) {
        int dl_host_oom = 0;
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_terms[j] = make_bin_len(reply_env, "", 0);
                continue;
            }
            unsigned char *dst = enif_make_new_binary(reply_env, (size_t)out_sizes[j], &out_terms[j]);
            if (!dst) {
                dl_host_oom = 1;
                break;
            }
            int chunk_oom = 0;
            rc = gpu_download_staged(s, out_addrs[j], dst, out_sizes[j], &chunk_oom);
            if (chunk_oom) {
                dl_host_oom = 1;
                rc = 0;
                break;
            }
            if (rc != 0) break;
        }
        int dl_quiescent = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                            atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                           ? 1
                           : (gpu_sync_stream(s) == 0);
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (dl_quiescent) {
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf(s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq);
                }
            }
        }
        if (dl_host_oom) {
            reply_val = make_error_binary(reply_env, "out of memory");
        } else if (rc != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
        } else {
            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, enif_make_list_from_array(reply_env, out_terms, out_len));
        }
        goto finish;
    }

    int64_t total_out_alloc = 0;
    uint64_t nonempty_outs = 0;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] > 0 && donated_bks[j] == NULL) {
            total_out_alloc = add_sat_i64(total_out_alloc, out_allocs[j]);
            nonempty_outs++;
        }
    }
    if (total_out_alloc > 0) {
        int64_t now_live = atomic_fetch_add_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed) + total_out_alloc;
        update_peak_bytes(d, now_live);
        atomic_fetch_add_explicit(&d->alloc_seq, nonempty_outs, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, total_out_alloc, memory_order_relaxed);
    }

    int wrap_ok = 1;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode != DFM_GPU_MODE_HOST) {
                DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
                if (!b) { wrap_ok = 0; break; }
                b->dev = NULL;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 1;
                out_res[j] = b;
            }
            continue;
        }
        DfmGpuBacking *bk = (donated_bks[j] != NULL)
            ? donated_bks[j]
            : make_backing(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket);
        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
        if (!bk || !b) {
            if (donated_bks[j] == NULL) free(bk);
            wrap_ok = 0;
            break;
        }
        b->dev = NULL;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 1;
        out_bks[j] = bk;
        out_res[j] = b;
    }

    if (!wrap_ok) {
        int out_quiescent = (do_sync || stream_quiescent) ? 1 : (gpu_sync_stream(s) == 0);
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_res[j] != NULL) {
                enif_release_resource(out_res[j]);
                out_res[j] = NULL;
            }
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (out_quiescent) {
                    free(out_bks[j]);
                    out_bks[j] = NULL;
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                } else {
                    /* Stream sync failed: keep potentially in-flight outputs out of d->pool. */
                    DfmGpuBacking *qbk = out_bks[j];
                    out_bks[j] = NULL;
                    if (qbk == NULL) {
                        qbk = make_backing(
                            d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket
                        );
                    }
                    if (qbk != NULL) {
                        qbk->next = s->pending_retire;
                        s->pending_retire = qbk;
                        s->pending_retire_bytes += out_allocs[j];
                        atomic_fetch_add_explicit(&d->pending_retire_bytes, out_allocs[j], memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&d->quarantined_bytes, out_allocs[j], memory_order_relaxed);
                    }
                }
            } else if (donated_bks[j] == NULL) {
                free(out_bks[j]);
                out_bks[j] = NULL;
            }
        }
        if (total_out_alloc > 0) {
            atomic_fetch_sub_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed);
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(d, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode == DFM_GPU_MODE_HOST) {
                out_terms[j] = make_bin_len(reply_env, "", 0);
            } else {
                DfmGpuBuf *b = out_res[j];
                enif_keep_resource(d);
                b->dev = d;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 0;
                out_terms[j] = enif_make_resource(reply_env, b);
                enif_release_resource(b);
            }
            continue;
        }
        DfmGpuBuf *b = out_res[j];
        enif_keep_resource(d);
        b->dev = d;
        b->backing = out_bks[j];
        b->nbytes = out_sizes[j];
        b->deallocated = 0;
        if (mode == DFM_GPU_MODE_HOST && out_hosts[j] != NULL) {
            out_terms[j] = enif_make_resource_binary(reply_env, b, out_hosts[j], (size_t)out_sizes[j]);
        } else {
            out_terms[j] = enif_make_resource(reply_env, b);
        }
        enif_release_resource(b);
    }

    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, enif_make_list_from_array(reply_env, out_terms, out_len));

finish:
    /*
     * Release input backing pins BEFORE waking the caller so back-to-back pipelined donated
     * invocations immediately observe refcount == 1 without racing against worker teardown.
     */
    if (job->u.invoke.pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }

    /* Retain job->env on stream s if an unconfirmed direct host->GPU upload may still read it. */
    if (!stream_quiescent && used_direct_upload && job->env != NULL) {
        uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
        if (qseq < ticket) qseq = ticket;
        stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_ENV, job->env, qseq);
        job->env = NULL;
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    /* Unlock inline_lock before any enif_release_resource / enif_free_env / deleter calls. */
    if (inline_env != NULL) {
        if (inline_reply) *inline_reply = reply_val;
        pthread_mutex_unlock(&s->inline_lock);
        dfm_gpu_inline_finish_dlpack_deleters(s, &inline_deferred_dlpack, NULL, 0);
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_release_resource(in_bufs[i]);
        }
    }

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);

    enif_release_resource(k);
    enif_release_resource(d);

    if (heap_in) {
        free(in_addrs); free(in_hosts); free(in_slabs); free(in_bins);
    }
    if (heap_out) {
        free(out_addrs); free(out_hosts); free(out_slabs);
        free(out_terms); free(out_bks); free(out_res); free(donated_bks);
    }
    free(job->u.invoke.slab_mem);
    free(job);
}

static void retire_or_quarantine_inflight_buf_m4(
    DfmGpuStream *s,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t ab,
    uint64_t seq,
    void *m4_buf
) {
    DfmGpuBacking *prev_head = s->pending_retire;
    retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, seq);
    if (m4_buf != NULL && m4_buf != DFM_M4_NOWRAP) {
        if (s->pending_retire != prev_head && s->pending_retire != NULL) {
            s->pending_retire->m4_buf = m4_buf;
        }
    }
}

static int dfm_m4_bind_owned_region(
    DfmGpuDevice *d,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    int64_t host_cap_override,
    int64_t logical_len,
    void **io_m4_buf,
    DfmM4BufBinding *out_bind
) {
    memset(out_bind, 0, sizeof(*out_bind));
    if (logical_len == 0) {
        out_bind->supported = 1u;
        return 1;
    }
    if (host_mem == NULL || d->m4_ctx == NULL) {
        return 0;
    }
    if (slab != NULL) {
        if (slab->m4_buf == NULL) {
            void *wrapped = dfm_m4_call_wrap_host(d->m4_ctx, slab->base_host, (size_t)slab->capacity);
            slab->m4_buf = wrapped ? wrapped : DFM_M4_NOWRAP;
        }
        if (slab->m4_buf == DFM_M4_NOWRAP) {
            return 0;
        }
        uintptr_t base_u = (uintptr_t)slab->base_host;
        uintptr_t ptr_u = (uintptr_t)host_mem;
        if (ptr_u < base_u) {
            return 0;
        }
        uint64_t off = (uint64_t)(ptr_u - base_u);
        uint64_t cap = (uint64_t)slab->capacity;
        if (off > cap || (uint64_t)logical_len > cap - off) {
            return 0;
        }
        out_bind->mtl_buf = slab->m4_buf;
        out_bind->base_offset = off;
        out_bind->logical_len = (uint64_t)logical_len;
        out_bind->mtl_cap = cap;
        out_bind->supported = 1u;
        return 1;
    }
    int64_t cap_i = (host_cap_override > 0) ? host_cap_override : align_up_i64(alloc_bytes, d->page_size);
    if (cap_i <= 0 || cap_i == INT64_MAX || logical_len > cap_i) {
        return 0;
    }
    if (*io_m4_buf == NULL) {
        void *wrapped = dfm_m4_call_wrap_host(d->m4_ctx, host_mem, (size_t)cap_i);
        *io_m4_buf = wrapped ? wrapped : DFM_M4_NOWRAP;
    }
    if (*io_m4_buf == DFM_M4_NOWRAP) {
        return 0;
    }
    out_bind->mtl_buf = *io_m4_buf;
    out_bind->base_offset = 0;
    out_bind->logical_len = (uint64_t)logical_len;
    out_bind->mtl_cap = (uint64_t)cap_i;
    out_bind->supported = 1u;
    return 1;
}

static uint64_t acquire_buf_or_shrink_m4_scratch(
    DfmGpuStream *s,
    int64_t alloc_bytes,
    int allow_free_scr,
    int64_t raw_scratch_bytes,
    int64_t q_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    void **out_m4_buf,
    int *out_oom_hard,
    int32_t *out_sync_err,
    DfmDlpackDeferList *defer_dlpack
) {
    if (out_sync_err) *out_sync_err = 0;
    uint64_t addr = pool_acquire_buf_m4(
        s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
    );
    if (addr != 0) return addr;
    if ((out_oom_hard && *out_oom_hard) || raw_scratch_bytes <= 0) return 0;
    if (s->scratch_addr != 0) {
        int32_t ms = free_mojo_scratch_stream(s);
        if (ms != 0) {
            if (out_sync_err) *out_sync_err = ms;
            return 0;
        }
        addr = pool_acquire_buf_m4(
            s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
        );
        if (addr != 0) return addr;
        if (out_oom_hard && *out_oom_hard) return 0;
    }
    if (s->m4_scratch_bytes <= q_scratch) return 0;
    int32_t m4s = free_m4_scratch_stream(s);
    if (m4s != 0) {
        if (out_sync_err) *out_sync_err = m4s;
        return 0;
    }
    return pool_acquire_buf_m4(
        s, alloc_bytes, 0, allow_free_scr, out_host_mem, out_slab, out_m4_buf, out_oom_hard, defer_dlpack
    );
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_m4_post_donate_hook)(DfmGpuBuf *b) = NULL;
#endif

static void dfm_gpu_exec_metal4_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    DfmGpuDevice *d = s->dev;
    DfmGpuInvokeMode mode = job->u.invoke.mode;
    int do_sync = (mode != DFM_GPU_MODE_DEVICE_ASYNC) ? 1 : 0;
    unsigned int in_len = job->u.invoke.in_len;
    unsigned int out_len = job->u.invoke.out_len;
    int64_t scratch_bytes = job->u.invoke.scratch_bytes;
    int64_t q_scratch = job->u.invoke.q_scratch;
    int64_t hard_needed = job->u.invoke.hard_needed;
    int64_t retry_needed = job->u.invoke.retry_needed;
    int has_donations = job->u.invoke.has_donations;

    DfmGpuBuf **in_bufs = job->u.invoke.in_bufs;
    DfmGpuBacking **pinned_ins = job->u.invoke.pinned_ins;
    ERL_NIF_TERM *in_bin_terms = job->u.invoke.in_bin_terms;
    unsigned char *in_is_bin = job->u.invoke.in_is_bin;
    int64_t *in_allocs = job->u.invoke.in_allocs;
    int64_t *out_sizes = job->u.invoke.out_sizes;
    int64_t *out_allocs = job->u.invoke.out_allocs;
    int64_t *don_slots = job->u.invoke.don_slots;
    unsigned char *don_est = job->u.invoke.don_est;

    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);

    uint64_t in_addrs_s[DFM_STACK_IO_CAP];
    void *in_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *in_slabs_s[DFM_STACK_IO_CAP];
    void *in_temp_m4_s[DFM_STACK_IO_CAP];
    ErlNifBinary in_bins_s[DFM_STACK_IO_CAP];
    DfmM4BufBinding in_binds_s[DFM_STACK_IO_CAP];

    uint64_t out_addrs_s[DFM_STACK_IO_CAP];
    void *out_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *out_slabs_s[DFM_STACK_IO_CAP];
    void *out_fresh_m4_s[DFM_STACK_IO_CAP];
    ERL_NIF_TERM out_terms_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *out_bks_s[DFM_STACK_IO_CAP];
    DfmGpuBuf *out_res_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *donated_bks_s[DFM_STACK_IO_CAP];
    DfmM4BufBinding out_binds_s[DFM_STACK_IO_CAP];

    int heap_in = (in_len > DFM_STACK_IO_CAP);
    int heap_out = (out_len > DFM_STACK_IO_CAP);
    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    uint64_t *in_addrs = heap_in ? (uint64_t *)calloc(in_n, sizeof(*in_addrs)) : in_addrs_s;
    void **in_hosts = heap_in ? (void **)calloc(in_n, sizeof(*in_hosts)) : in_hosts_s;
    DfmMetalSlab **in_slabs = heap_in ? (DfmMetalSlab **)calloc(in_n, sizeof(*in_slabs)) : in_slabs_s;
    void **in_temp_m4 = heap_in ? (void **)calloc(in_n, sizeof(*in_temp_m4)) : in_temp_m4_s;
    ErlNifBinary *in_bins = heap_in ? (ErlNifBinary *)calloc(in_n, sizeof(*in_bins)) : in_bins_s;
    DfmM4BufBinding *in_binds = heap_in ? (DfmM4BufBinding *)calloc(in_n, sizeof(*in_binds)) : in_binds_s;

    uint64_t *out_addrs = heap_out ? (uint64_t *)calloc(out_n, sizeof(*out_addrs)) : out_addrs_s;
    void **out_hosts = heap_out ? (void **)calloc(out_n, sizeof(*out_hosts)) : out_hosts_s;
    DfmMetalSlab **out_slabs = heap_out ? (DfmMetalSlab **)calloc(out_n, sizeof(*out_slabs)) : out_slabs_s;
    void **out_fresh_m4 = heap_out ? (void **)calloc(out_n, sizeof(*out_fresh_m4)) : out_fresh_m4_s;
    ERL_NIF_TERM *out_terms = heap_out ? (ERL_NIF_TERM *)calloc(out_n, sizeof(*out_terms)) : out_terms_s;
    DfmGpuBacking **out_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*out_bks)) : out_bks_s;
    DfmGpuBuf **out_res = heap_out ? (DfmGpuBuf **)calloc(out_n, sizeof(*out_res)) : out_res_s;
    DfmGpuBacking **donated_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*donated_bks)) : donated_bks_s;
    DfmM4BufBinding *out_binds = heap_out ? (DfmM4BufBinding *)calloc(out_n, sizeof(*out_binds)) : out_binds_s;

    if (!heap_in) {
        memset(in_addrs_s, 0, in_n * sizeof(*in_addrs_s));
        memset(in_hosts_s, 0, in_n * sizeof(*in_hosts_s));
        memset(in_slabs_s, 0, in_n * sizeof(*in_slabs_s));
        memset(in_temp_m4_s, 0, in_n * sizeof(*in_temp_m4_s));
        memset(in_bins_s, 0, in_n * sizeof(*in_bins_s));
        memset(in_binds_s, 0, in_n * sizeof(*in_binds_s));
    }
    if (!heap_out) {
        memset(out_addrs_s, 0, out_n * sizeof(*out_addrs_s));
        memset(out_hosts_s, 0, out_n * sizeof(*out_hosts_s));
        memset(out_slabs_s, 0, out_n * sizeof(*out_slabs_s));
        memset(out_fresh_m4_s, 0, out_n * sizeof(*out_fresh_m4_s));
        memset(out_bks_s, 0, out_n * sizeof(*out_bks_s));
        memset(out_res_s, 0, out_n * sizeof(*out_res_s));
        memset(donated_bks_s, 0, out_n * sizeof(*donated_bks_s));
        memset(out_binds_s, 0, out_n * sizeof(*out_binds_s));
    }

    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;
    int stream_quiescent = 1;
    uint64_t ticket = 0;

    if (!in_addrs || !in_hosts || !in_slabs || !in_temp_m4 || !in_bins || !in_binds ||
        !out_addrs || !out_hosts || !out_slabs || !out_fresh_m4 || !out_terms ||
        !out_bks || !out_res || !donated_bks || !out_binds) {
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    /* Native Metal 4 bridge is disabled on unpinned inline fallback or when context is absent. */
    if (inline_env != NULL || d->m4_ctx == NULL || !d->supports_host_wrap) {
        dfm_m4_call_record_fallback();
        reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
        goto finish;
    }

    if (s->m4_stream == NULL) {
        s->m4_stream = dfm_m4_call_stream_create(d->m4_ctx);
        if (s->m4_stream == NULL) {
            dfm_m4_call_record_fallback();
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
            goto finish;
        }
    }

    ErlNifBinary plan_bin = {0};
    if (!enif_inspect_binary(job->env, job->u.invoke.plan_term, &plan_bin) ||
        plan_bin.size < sizeof(DfmM4PlanHdr)) {
        reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_bounds_error);
        goto finish;
    }

    /* Pre-check all existing GPU inputs BEFORE touching donations or allocating buffers. */
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_bin[i]) {
            enif_inspect_binary(job->env, in_bin_terms[i], &in_bins[i]);
        } else if (pinned_ins[i] != NULL) {
            if (dfm_backing_is_faulted(d, pinned_ins[i])) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
                goto finish;
            }
            if (pinned_ins[i]->origin != DFM_BACKING_OWNED || pinned_ins[i]->host_mem == NULL) {
                dfm_m4_call_record_fallback();
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
                goto finish;
            }
            in_addrs[i] = pinned_ins[i]->buf_addr;
        } else {
            in_addrs[i] = d->empty_buf_addr;
        }
    }

    drain_retired_stream_ex(s, 0, defer_dlpack);

    int alloc_ok = 1;
    int oom_hard = 0;
    int pre_encode_err = DFM_M4_OK;
    int32_t m4_rc = DFM_M4_OK;
    int32_t enter_rc = 0;
    int32_t scratch_sync_err = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;
    int claimed_any_donation = 0;
    int encoded_any = 0;

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) continue;
        if (in_bins[i].size == 0) {
            in_addrs[i] = d->empty_buf_addr;
            in_binds[i].supported = 1u;
            continue;
        }
        in_addrs[i] = acquire_buf_or_shrink_m4_scratch(
            s, in_allocs[i], allow_free_scr, scratch_bytes, q_scratch,
            &in_hosts[i], &in_slabs[i], &in_temp_m4[i], &oom_hard, &scratch_sync_err, defer_dlpack
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        if (in_hosts[i] == NULL) {
            pre_encode_err = DFM_M4_E_UNSUPPORTED;
            alloc_ok = 0;
            break;
        }
        memcpy(in_hosts[i], in_bins[i].data, in_bins[i].size);
        if (!dfm_m4_bind_owned_region(
                d, in_hosts[i], in_slabs[i], in_allocs[i], 0,
                (int64_t)in_bins[i].size, &in_temp_m4[i], &in_binds[i])) {
            pre_encode_err = DFM_M4_E_UNSUPPORTED;
            alloc_ok = 0;
            break;
        }
    }

    if (alloc_ok) {
        for (unsigned int i = 0; i < in_len; i++) {
            if (in_is_bin[i]) continue;
            if (pinned_ins[i] == NULL) {
                in_binds[i].supported = 1u;
                continue;
            }
            if (!dfm_m4_bind_owned_region(
                    d, pinned_ins[i]->host_mem, pinned_ins[i]->slab,
                    pinned_ins[i]->alloc_bytes, pinned_ins[i]->host_cap,
                    in_bufs[i]->nbytes, &pinned_ins[i]->m4_buf, &in_binds[i])) {
                pre_encode_err = DFM_M4_E_UNSUPPORTED;
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_addrs[j] = d->empty_buf_addr;
                out_binds[j].supported = 1u;
                continue;
            }
            if (don_est[j]) {
                continue;
            }
            out_addrs[j] = acquire_buf_or_shrink_m4_scratch(
                s, out_allocs[j], allow_free_scr, scratch_bytes, q_scratch,
                &out_hosts[j], &out_slabs[j], &out_fresh_m4[j], &oom_hard, &scratch_sync_err, defer_dlpack
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
            if (!dfm_m4_bind_owned_region(
                    d, out_hosts[j], out_slabs[j], out_allocs[j], 0,
                    out_sizes[j], &out_fresh_m4[j], &out_binds[j])) {
                pre_encode_err = DFM_M4_E_UNSUPPORTED;
                alloc_ok = 0;
                break;
            }
        }
    }

    if (alloc_ok && has_donations && mode != DFM_GPU_MODE_HOST) {
        while (alloc_ok) {
            int need_fallback = 0;
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                int64_t ds = don_slots[j];
                DfmGpuBuf *b = in_bufs[ds];
                if (!(b != NULL && !b->deallocated && b->donation_pending == 0 && b->backing != NULL &&
                      b->backing->origin == DFM_BACKING_OWNED &&
                      backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                      atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2 &&
                      all_other_streams_completed(d, s->stream_id, b->backing))) {
                    don_est[j] = 0;
                    need_fallback = 1;
                }
            }
            if (!need_fallback) {
                for (unsigned int j = 0; j < out_len; j++) {
                    if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                    int64_t ds = don_slots[j];
                    DfmGpuBuf *b = in_bufs[ds];
                    DfmGpuBacking *bk = b->backing;
                    b->backing = NULL;
                    b->deallocated = 1;
                    b->donation_pending = 1;
                    donated_bks[j] = bk;
                    out_addrs[j] = bk->buf_addr;
                    out_hosts[j] = bk->host_mem;
                    out_slabs[j] = bk->slab;
                    out_binds[j] = in_binds[ds];
                    claimed_any_donation = 1;
                }
                pthread_mutex_unlock(&d->retire_lock);
#ifdef DFM_NIF_TEST_HOOKS
                if (g_dfm_test_m4_post_donate_hook != NULL) {
                    for (unsigned int j = 0; j < out_len; j++) {
                        if (donated_bks[j] != NULL) {
                            g_dfm_test_m4_post_donate_hook(in_bufs[don_slots[j]]);
                        }
                    }
                }
#endif
                break;
            }
            pthread_mutex_unlock(&d->retire_lock);

            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                hard_needed = add_sat_i64(hard_needed, out_allocs[j]);
                retry_needed = add_sat_i64(retry_needed, out_allocs[j]);
            }
            int64_t cur_mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
            if (cur_mem_limit > 0 && hard_needed > cur_mem_limit) {
                oom_hard = 1;
                alloc_ok = 0;
                break;
            }
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                out_addrs[j] = acquire_buf_or_shrink_m4_scratch(
                    s, out_allocs[j], allow_free_scr, scratch_bytes, q_scratch,
                    &out_hosts[j], &out_slabs[j], &out_fresh_m4[j], &oom_hard, &scratch_sync_err, defer_dlpack
                );
                if (out_addrs[j] == 0) {
                    alloc_ok = 0;
                    break;
                }
                if (!dfm_m4_bind_owned_region(
                        d, out_hosts[j], out_slabs[j], out_allocs[j], 0,
                        out_sizes[j], &out_fresh_m4[j], &out_binds[j])) {
                    pre_encode_err = DFM_M4_E_UNSUPPORTED;
                    alloc_ok = 0;
                    break;
                }
            }
        }
    }

    /*
     * Ensure and bind stream scratch strictly AFTER all acquire_buf_or_shrink_m4_scratch
     * loops (including donation fallback) so s->m4_scratch cannot be freed while bound.
     */
    DfmM4BufBinding scr_bind;
    memset(&scr_bind, 0, sizeof(scr_bind));
    scr_bind.supported = 1u;
    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_m4_scratch_stream(s, scratch_bytes, 0, &oom_hard, &scratch_sync_err, defer_dlpack) != 0 ||
            s->m4_scratch == NULL || s->m4_scratch_bytes < scratch_bytes) {
            alloc_ok = 0;
        } else {
            scr_bind.mtl_buf = s->m4_scratch;
            scr_bind.base_offset = 0;
            scr_bind.logical_len = (uint64_t)scratch_bytes;
            scr_bind.mtl_cap = (uint64_t)s->m4_scratch_bytes;
            scr_bind.supported = 1u;
        }
    }

    if (alloc_ok) {
        /* Validate plan against bound buffers BEFORE draining an active Mojo queue. */
        if (s->inflight_q == DFM_Q_MOJO) {
            int32_t vrc = dfm_m4_call_validate_plan(
                d->m4_ctx, plan_bin.data, plan_bin.size,
                in_binds, in_len, out_binds, out_len, &scr_bind
            );
            if (vrc == DFM_M4_E_UNSUPPORTED || vrc == DFM_M4_E_BOUNDS) {
                pre_encode_err = vrc;
            }
        }
        if (pre_encode_err == DFM_M4_OK) {
            enter_rc = dfm_stream_enter_queue(s, DFM_Q_M4);
        }
        if (pre_encode_err == DFM_M4_OK && enter_rc == 0) {
            uint64_t next_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) + 1;
            int did_encode = 0;
            uint64_t m4_comp_seq = 0;
            m4_rc = dfm_m4_call_stream_exec(
                s->m4_stream, plan_bin.data, plan_bin.size,
                in_binds, in_len, out_binds, out_len, &scr_bind,
                next_seq, do_sync, &did_encode, &m4_comp_seq
            );
            if (m4_rc == DFM_M4_E_UNSUPPORTED || m4_rc == DFM_M4_E_BOUNDS) {
                pre_encode_err = m4_rc;
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else if (!did_encode) {
                /* Pre-dispatch failure (e.g. CB creation nil or prior stream fault): zero GPU work encoded. */
                if (m4_rc == DFM_M4_E_GPU) {
                    dfm_stream_mark_m4_failed(s, m4_comp_seq + 1u);
                }
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else {
                encoded_any = 1;
                /* Publish submitted_seq BEFORE advancing completed_seq/retired_seq. */
                ticket = atomic_fetch_add_explicit(&s->submitted_seq, 1, memory_order_relaxed) + 1;
                if (claimed_any_donation) {
                    pthread_mutex_lock(&d->retire_lock);
                    for (unsigned int j = 0; j < out_len; j++) {
                        if (donated_bks[j] != NULL) {
                            in_bufs[don_slots[j]]->donation_pending = 0;
                        }
                    }
                    pthread_mutex_unlock(&d->retire_lock);
                }
                if (dfm_stream_advance_m4_completed(s, m4_comp_seq) &&
                    (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                for (unsigned int i = 0; i < in_len; i++) {
                    if (pinned_ins[i] != NULL) {
                        atomic_store_explicit(&pinned_ins[i]->used_seq[s->stream_id], ticket, memory_order_release);
                    }
                }
                for (unsigned int j = 0; j < out_len; j++) {
                    if (donated_bks[j] != NULL) {
                        atomic_store_explicit(&donated_bks[j]->used_seq[s->stream_id], ticket, memory_order_release);
                        atomic_store_explicit(&donated_bks[j]->writer_stream, s->stream_id, memory_order_release);
                        atomic_store_explicit(&donated_bks[j]->writer_seq, ticket, memory_order_release);
                    }
                }
                if (m4_rc == DFM_M4_OK) {
                    if (do_sync) {
                        if (s->m4_failed_seq == 0) {
                            s->inflight_q = DFM_Q_IDLE;
                            dfm_stream_set_completed_and_retired(s, ticket);
                        }
                    } else {
                        s->inflight_q = DFM_Q_M4;
                        stream_quiescent = 0;
                    }
                } else {
                    if (m4_rc == DFM_M4_E_GPU) {
                        dfm_stream_mark_m4_failed(s, m4_comp_seq + 1u);
                    }
                    s->inflight_q = DFM_Q_M4;
                    stream_quiescent = (gpu_sync_stream(s) == 0);
                }
            }
        }
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i] || in_addrs[i] == 0 || in_addrs[i] == d->empty_buf_addr) continue;
        if (alloc_ok && encoded_any && m4_rc == DFM_M4_OK && !do_sync) {
            DfmGpuBacking *tbk = make_backing(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], s->stream_id, ticket);
            if (tbk) {
                tbk->m4_buf = in_temp_m4[i];
                in_temp_m4[i] = NULL;
                tbk->next = s->pending_retire;
                s->pending_retire = tbk;
                s->pending_retire_bytes += in_allocs[i];
                atomic_fetch_add_explicit(&d->pending_retire_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (stream_quiescent) {
                pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
                in_temp_m4[i] = NULL;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else if (gpu_sync_stream(s) == 0) {
                stream_quiescent = 1;
                pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
                in_temp_m4[i] = NULL;
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            } else {
                /* Recovery sync observed a GPU fault: never return {:ok, outputs}. */
                m4_rc = DFM_M4_E_GPU;
                alloc_ok = 0;
                in_temp_m4[i] = NULL;
                atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&d->quarantined_bytes, in_allocs[i], memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
            }
        } else if (stream_quiescent) {
            pool_push_idle_m4(d, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], in_temp_m4[i]);
            in_temp_m4[i] = NULL;
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, in_allocs[i], memory_order_relaxed);
        } else {
            uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (qseq < ticket) qseq = ticket;
            retire_or_quarantine_inflight_buf_m4(
                s, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], qseq, in_temp_m4[i]
            );
            in_temp_m4[i] = NULL;
        }
        in_addrs[i] = 0;
        in_hosts[i] = NULL;
        in_slabs[i] = NULL;
    }

    if (!alloc_ok || enter_rc != 0 || pre_encode_err != DFM_M4_OK || m4_rc != DFM_M4_OK) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (stream_quiescent) {
                    pool_push_idle_m4(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], out_fresh_m4[j]);
                    out_fresh_m4[j] = NULL;
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, out_allocs[j], memory_order_relaxed);
                } else {
                    uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    if (qseq < ticket) qseq = ticket;
                    retire_or_quarantine_inflight_buf_m4(
                        s, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], qseq, out_fresh_m4[j]
                    );
                    out_fresh_m4[j] = NULL;
                }
                out_addrs[j] = 0;
                out_hosts[j] = NULL;
                out_slabs[j] = NULL;
            }
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    DfmGpuBuf *b = in_bufs[don_slots[j]];
                    if (!encoded_any) {
                        if (b->donation_pending == 2) {
                            /* Concurrent nif_gpu_deallocate arrived during reservation. */
                            b->donation_pending = 0;
                            backing_unref_locked(d, donated_bks[j]);
                        } else {
                            /* Lossless rollback: zero GPU work was encoded, restore donated buffer intact. */
                            b->backing = donated_bks[j];
                            b->deallocated = 0;
                            b->donation_pending = 0;
                        }
                    } else {
                        b->donation_pending = 0;
                        backing_unref_locked(d, donated_bks[j]);
                    }
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        if (pre_encode_err == DFM_M4_E_UNSUPPORTED) {
            dfm_m4_call_record_fallback();
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_unsupported);
        } else if (pre_encode_err == DFM_M4_E_BOUNDS) {
            reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal4_bounds_error);
        } else if (enter_rc != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, enter_rc));
        } else if (scratch_sync_err != 0) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, scratch_sync_err));
        } else if (m4_rc != DFM_M4_OK) {
            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -m4_rc));
        } else {
            reply_val = make_oom_error(reply_env, oom_hard, oom_hard ? hard_needed : retry_needed);
        }
        goto finish;
    }

    int64_t total_out_alloc = 0;
    uint64_t nonempty_outs = 0;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] > 0 && donated_bks[j] == NULL) {
            total_out_alloc = add_sat_i64(total_out_alloc, out_allocs[j]);
            nonempty_outs++;
        }
    }
    if (total_out_alloc > 0) {
        int64_t now_live = atomic_fetch_add_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed) + total_out_alloc;
        update_peak_bytes(d, now_live);
        atomic_fetch_add_explicit(&d->alloc_seq, nonempty_outs, memory_order_relaxed);
        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, total_out_alloc, memory_order_relaxed);
    }

    int wrap_ok = 1;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode != DFM_GPU_MODE_HOST) {
                DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
                if (!b) { wrap_ok = 0; break; }
                b->dev = NULL;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 1;
                out_res[j] = b;
            }
            continue;
        }
        DfmGpuBacking *bk = (donated_bks[j] != NULL)
            ? donated_bks[j]
            : make_backing(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket);
        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
        if (!bk || !b) {
            if (donated_bks[j] == NULL) free(bk);
            wrap_ok = 0;
            break;
        }
        if (donated_bks[j] == NULL && out_fresh_m4[j] != NULL) {
            bk->m4_buf = out_fresh_m4[j];
            out_fresh_m4[j] = NULL;
        }
        b->dev = NULL;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 1;
        out_bks[j] = bk;
        out_res[j] = b;
    }

    if (!wrap_ok) {
        int out_quiescent = (do_sync || stream_quiescent) ? 1 : (gpu_sync_stream(s) == 0);
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_res[j] != NULL) {
                enif_release_resource(out_res[j]);
                out_res[j] = NULL;
            }
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != d->empty_buf_addr) {
                if (out_quiescent) {
                    if (out_bks[j] != NULL && out_bks[j]->m4_buf != NULL) {
                        dfm_m4_call_unwrap_buf(out_bks[j]->m4_buf);
                        out_bks[j]->m4_buf = NULL;
                    }
                    if (out_fresh_m4[j] != NULL) {
                        dfm_m4_call_unwrap_buf(out_fresh_m4[j]);
                        out_fresh_m4[j] = NULL;
                    }
                    free(out_bks[j]);
                    out_bks[j] = NULL;
                    pool_push_idle(d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                } else {
                    DfmGpuBacking *qbk = out_bks[j];
                    out_bks[j] = NULL;
                    if (qbk == NULL) {
                        qbk = make_backing(
                            d, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], s->stream_id, ticket
                        );
                        if (qbk != NULL) {
                            qbk->m4_buf = out_fresh_m4[j];
                            out_fresh_m4[j] = NULL;
                        }
                    }
                    if (qbk != NULL) {
                        qbk->next = s->pending_retire;
                        s->pending_retire = qbk;
                        s->pending_retire_bytes += out_allocs[j];
                        atomic_fetch_add_explicit(&d->pending_retire_bytes, out_allocs[j], memory_order_relaxed);
                    } else {
                        atomic_fetch_add_explicit(&d->quarantined_buf_count, 1, memory_order_relaxed);
                        atomic_fetch_add_explicit(&d->quarantined_bytes, out_allocs[j], memory_order_relaxed);
                    }
                }
            } else if (donated_bks[j] == NULL) {
                free(out_bks[j]);
                out_bks[j] = NULL;
            }
        }
        if (total_out_alloc > 0) {
            atomic_fetch_sub_explicit(&d->live_bytes, total_out_alloc, memory_order_relaxed);
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&d->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(d, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&d->retire_lock);
        }
        reply_val = make_error_binary(reply_env, "out of memory");
        goto finish;
    }

    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode == DFM_GPU_MODE_HOST) {
                out_terms[j] = make_bin_len(reply_env, "", 0);
            } else {
                DfmGpuBuf *b = out_res[j];
                enif_keep_resource(d);
                b->dev = d;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 0;
                out_terms[j] = enif_make_resource(reply_env, b);
                enif_release_resource(b);
            }
            continue;
        }
        DfmGpuBuf *b = out_res[j];
        enif_keep_resource(d);
        b->dev = d;
        b->backing = out_bks[j];
        b->nbytes = out_sizes[j];
        b->deallocated = 0;
        if (mode == DFM_GPU_MODE_HOST && out_hosts[j] != NULL) {
            out_terms[j] = enif_make_resource_binary(reply_env, b, out_hosts[j], (size_t)out_sizes[j]);
        } else {
            out_terms[j] = enif_make_resource(reply_env, b);
        }
        enif_release_resource(b);
    }

    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, enif_make_list_from_array(reply_env, out_terms, out_len));

finish:
    if (job->u.invoke.pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    if (inline_env != NULL) {
        if (inline_reply) *inline_reply = reply_val;
        pthread_mutex_unlock(&s->inline_lock);
        dfm_gpu_inline_finish_dlpack_deleters(s, &inline_deferred_dlpack, NULL, 0);
    }

    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_release_resource(in_bufs[i]);
        }
    }

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);

    enif_release_resource(d);

    if (heap_in) {
        free(in_addrs); free(in_hosts); free(in_slabs); free(in_temp_m4); free(in_bins); free(in_binds);
    }
    if (heap_out) {
        free(out_addrs); free(out_hosts); free(out_slabs); free(out_fresh_m4);
        free(out_terms); free(out_bks); free(out_res); free(donated_bks); free(out_binds);
    }
    free(job->u.invoke.slab_mem);
    free(job);
}

static void dfm_gpu_exec_job(
    DfmGpuStream *s,
    DfmGpuJob *job,
    ErlNifEnv *inline_env,
    ERL_NIF_TERM *inline_reply
) {
    if (inline_env == NULL && !enif_is_process_alive(job->env, &job->caller)) {
        dfm_job_drop_dead_caller(job);
        return;
    }

    if (job->kind == DFM_JOB_INVOKE) {
        dfm_gpu_exec_invoke_job(s, job, inline_env, inline_reply);
        return;
    }
    if (job->kind == DFM_JOB_METAL4) {
        dfm_gpu_exec_metal4_job(s, job, inline_env, inline_reply);
        return;
    }

    DfmGpuDevice *d = s->dev;
    ErlNifEnv *reply_env = NULL;
    int separate_env = 0;
    ERL_NIF_TERM reply_ref = 0;
    dfm_job_begin_reply_env(job, inline_env, &reply_env, &separate_env, &reply_ref);
    ERL_NIF_TERM reply_val = g_atoms.ok;
    DfmDlpackCapsule *post_unlock_release_cap = NULL;
    void *post_unlock_deleter_ptr = NULL;
    int post_unlock_deleter_ver = 0;
    DfmDlpackDeferList inline_deferred_dlpack = {NULL, NULL, NULL, NULL};
    DfmDlpackDeferList *defer_dlpack = (inline_env != NULL) ? &inline_deferred_dlpack : NULL;

    switch (job->kind) {
        case DFM_JOB_LOAD_KERNEL_INIT: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            int32_t sync_rc = dfm_stream_enter_queue(s, DFM_Q_MOJO);
            uint64_t state_addr = 0;
            uint64_t init_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            if (sync_rc == 0 && d->is_hip &&
                init_seq != atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                sync_rc = gpu_sync_stream(s);
            }
            if (sync_rc == 0) {
                state_addr = job->u.load_kernel.init_fn(s->ctx_addr);
                if (state_addr != 0) {
                    sync_rc = gpu_sync_stream(s);
                    if (sync_rc != 0) {
                        job->u.load_kernel.destroy_fn(state_addr);
                        state_addr = 0;
                    } else {
                        init_seq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                    }
                }
            }
            if (sync_rc != 0) {
                free(job->u.load_kernel.retire_node);
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else if (state_addr == 0) {
                free(job->u.load_kernel.retire_node);
                reply_val = make_error_binary(reply_env, "dfm_gpu_init failed");
            } else {
                DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
                if (!k) {
                    free(job->u.load_kernel.retire_node);
                    job->u.load_kernel.destroy_fn(state_addr);
                    reply_val = make_error_binary(reply_env, "out of memory");
                } else {
                    enif_keep_resource(d);
                    k->dev = d;
                    k->state_addr = state_addr;
                    k->exec_fn = job->u.load_kernel.exec_fn;
                    k->destroy_fn = job->u.load_kernel.destroy_fn;
                    k->retire_node = job->u.load_kernel.retire_node;
                    for (int i = 0; i < DFM_MAX_STREAMS; i++) {
                        atomic_init(&k->used_seq[i], (i == s->stream_id) ? init_seq : 0);
                    }
                    ERL_NIF_TERM term = enif_make_resource(reply_env, k);
                    enif_release_resource(k);
                    reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                }
            }
            break;
        }

        case DFM_JOB_FROM_BINARY: {
            int64_t nbytes = job->u.from_bin.nbytes;
            int64_t ab = job->u.from_bin.ab;
            int accounted = job->u.from_bin.inflight_accounted;
            int64_t extra_budget = accounted ? 0 : ab;
            void *host_mem = NULL;
            DfmMetalSlab *slab = NULL;
            uint64_t buf_addr = 0;
            int oom_hard = 0;
            int host_oom = 0;
            int32_t rc = 0;
            int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);

            (void)drain_retired_stream_ex(s, 0, defer_dlpack);

            if (job->u.from_bin.submode == DFM_FROM_BIN_COPY) {
                ErlNifBinary bin = {0};
                if (!enif_inspect_binary(job->env, job->u.from_bin.bin_term, &bin)) {
                    rc = -1;
                } else {
                    buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr != 0) accounted = 1;
                }
                if (buf_addr != 0) {
                    if (host_mem != NULL) {
                        memcpy(host_mem, bin.data, bin.size);
                    } else {
                        int used_direct = 0;
                        int must_bounce = (!separate_env && inline_env == NULL) ? 1 : 0;
                        rc = gpu_upload_staged(
                            s, buf_addr, bin.data, (int64_t)bin.size, 1,
                            must_bounce, NULL, &used_direct, &host_oom
                        );
                        if (host_oom) {
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            buf_addr = 0;
                            rc = 0;
                        } else if (rc != 0) {
                            int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                           atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                          ? 1
                                          : (gpu_sync_stream(s) == 0);
                            if (sync_ok) {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            } else {
                                uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                                retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                                accounted = 0;
                                if (used_direct && job->env != NULL) {
                                    stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_ENV, job->env, qseq);
                                    job->env = NULL;
                                }
                            }
                            buf_addr = 0;
                        }
                    }
                }
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_PREALLOC_HOST) {
                void *pre_mem = job->u.from_bin.host_mem;
                int64_t wrap_sz = job->u.from_bin.host_cap;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        buf_addr = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)pre_mem, wrap_sz);
                        if (buf_addr != 0) {
                            host_mem = pre_mem;
                            pre_mem = NULL;
                            break;
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                }
                free(pre_mem);
            } else if (job->u.from_bin.submode == DFM_FROM_BIN_SLAB_VIEW) {
                DfmMetalSlab *sl = job->u.from_bin.slab;
                void *hmem = job->u.from_bin.host_mem;
                int64_t off = job->u.from_bin.slab_offset;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        buf_addr = d->buf_subview(s->ctx_addr, sl->slab_buf_addr, off, ab);
                        if (buf_addr != 0) {
                            host_mem = hmem;
                            slab = sl;
                            break;
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                }
                if (buf_addr == 0) {
                    slab_release_slice_unlocked(d, sl, hmem, ab);
                }
            } else { /* DFM_FROM_BIN_NEW_SLAB */
                void *base = job->u.from_bin.host_mem;
                int64_t cap = job->u.from_bin.host_cap;
                int ok_budget = 1;
                if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                    reclaim_stream(s, 1, defer_dlpack);
                    if (add_sat_i64(tracked_total_bytes(d), extra_budget) > mem_limit) {
                        ok_budget = 0;
                    }
                }
                if (ok_budget) {
                    for (int attempt = 0; attempt < 2; attempt++) {
                        uint64_t slab_buf = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)base, cap);
                        if (slab_buf != 0) {
                            DfmMetalSlab *new_sl = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
                            DfmSlabSpan *rem = (cap > ab) ? (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan)) : NULL;
                            uint64_t view = (new_sl && (cap == ab || rem))
                                ? d->buf_subview(s->ctx_addr, slab_buf, 0, ab)
                                : 0;
                            if (view != 0) {
                                new_sl->base_host = base;
                                new_sl->slab_buf_addr = slab_buf;
                                new_sl->capacity = cap;
                                new_sl->alloc_count = 1;
                                if (rem != NULL) {
                                    rem->offset = ab;
                                    rem->len = cap - ab;
                                    rem->next = NULL;
                                    new_sl->free_list = rem;
                                }
                                pthread_mutex_lock(&d->pool_lock);
                                new_sl->next = d->slabs;
                                d->slabs = new_sl;
                                d->slab_count++;
                                d->slab_total_bytes += cap;
                                pthread_mutex_unlock(&d->pool_lock);
                                buf_addr = view;
                                host_mem = base;
                                slab = new_sl;
                                base = NULL;
                                break;
                            } else {
                                free(rem);
                                free(new_sl);
                                d->buf_destroy(slab_buf);
                            }
                        }
                        if (attempt == 0) reclaim_stream(s, 1, defer_dlpack);
                    }
                    /* Single-buffer wrap fallback if slab allocation/subview failed. */
                    if (buf_addr == 0 && base != NULL) {
                        int64_t wrap_sz = align_up_i64(ab, d->page_size);
                        if (wrap_sz > 0 && wrap_sz <= cap) {
                            uint64_t single = d->buf_wrap_host(s->ctx_addr, (uint64_t)(uintptr_t)base, wrap_sz);
                            if (single != 0) {
                                buf_addr = single;
                                host_mem = base;
                                slab = NULL;
                                base = NULL;
                            }
                        }
                    }
                }
                free(base);
            }

            if (host_oom) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                }
                reply_val = make_error_binary(reply_env, "out of memory");
            } else if (rc != 0) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                }
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
            } else if (buf_addr == 0) {
                if (accounted) {
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                }
                reply_val = make_oom_error(reply_env, oom_hard, ab);
            } else {
                uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                if (!accounted && !try_reserve_tracked_bytes(d, ab)) {
                    destroy_raw_buf_unlocked(d, buf_addr, host_mem, slab, ab);
                    reply_val = make_oom_error(reply_env, 1, ab);
                } else {
                    commit_backing_telemetry(d, ab);
                    if (accounted) {
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    }
                    DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                    DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                    if (!bk || !b) {
                        free(bk);
                        pool_push_idle(d, buf_addr, host_mem, slab, ab);
                        atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        enif_keep_resource(d);
                        b->dev = d;
                        b->backing = bk;
                        b->nbytes = nbytes;
                        b->deallocated = 0;
                        ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                        enif_release_resource(b);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                    }
                }
            }
            break;
        }

        case DFM_JOB_TO_BINARY: {
            DfmGpuBacking *bk = job->u.to_bin.backing;
            int64_t nbytes = job->u.to_bin.nbytes;
            int64_t copy_len = job->u.to_bin.copy_len;
            int unref_bk = 1;

            if (bk->host_mem != NULL) {
                int32_t sync_rc = 0;
                uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                } else if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
                if (sync_rc != 0) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
                } else if (copy_len < nbytes || bk->origin == DFM_BACKING_BORROWED) {
                    /* Always copy for partial reads OR unowned borrowed pointers (prevent UAF). */
                    ERL_NIF_TERM bin_term;
                    unsigned char *dst = enif_make_new_binary(reply_env, (size_t)copy_len, &bin_term);
                    if (!dst) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        memcpy(dst, bk->host_mem, (size_t)copy_len);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                    }
                } else {
                    DfmGpuBuf *pin = dfm_alloc_gpu_buf_res();
                    if (!pin) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        enif_keep_resource(d);
                        pin->dev = d;
                        pin->backing = bk;
                        pin->nbytes = nbytes;
                        pin->deallocated = 0;
                        ERL_NIF_TERM bin_term = enif_make_resource_binary(reply_env, pin, bk->host_mem, (size_t)nbytes);
                        enif_release_resource(pin);
                        unref_bk = 0; /* ownership transferred to pin resource */
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                    }
                }
            } else {
                uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -DFM_M4_E_GPU));
                } else {
                    ERL_NIF_TERM bin_term;
                    unsigned char *dst = enif_make_new_binary(reply_env, (size_t)copy_len, &bin_term);
                    if (!dst) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        int dl_oom = 0;
                        int32_t rc = gpu_download_staged(s, bk->buf_addr, dst, copy_len, &dl_oom);
                        if (rc == 0) {
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, bin_term);
                        } else if (dl_oom) {
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            uint64_t useq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                            if (useq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                                atomic_store_explicit(&bk->used_seq[s->stream_id], useq, memory_order_release);
                            }
                            reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
                        }
                    }
                }
            }

            if (unref_bk) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        }

        case DFM_JOB_SYNC: {
            uint64_t target = job->u.sync.target_seq;
            int32_t rc = 0;
            if (target == 0) {
                rc = gpu_sync_stream(s);
                if (rc == 0) {
                    drain_retired_stream_ex(s, 0, defer_dlpack);
                }
            } else if (dfm_stream_seq_is_faulted(d, s, target)) {
                rc = -DFM_M4_E_GPU;
            } else if (atomic_load_explicit(&s->completed_seq, memory_order_relaxed) < target) {
                rc = gpu_sync_stream_to_seq(s, target);
            }
            reply_val = (rc == 0)
                ? g_atoms.ok
                : make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
            break;
        }

        case DFM_JOB_RESET_M4: {
            if (s->m4_stream == NULL) {
                reply_val = g_atoms.ok;
                break;
            }
            if (s->inflight_q == DFM_Q_MOJO) {
                int32_t mojo_rc = gpu_sync_stream(s);
                if (mojo_rc != 0) {
                    reply_val = make_error_tagged(
                        reply_env, g_atoms.kernel_error, enif_make_int(reply_env, mojo_rc)
                    );
                    break;
                }
            }
            uint64_t m4_comp = 0;
            int32_t sync_rc = dfm_m4_call_stream_sync(s->m4_stream, &m4_comp);
            (void)dfm_stream_advance_m4_completed(s, m4_comp);
            if (sync_rc != DFM_M4_OK) {
                dfm_stream_mark_m4_failed(s, m4_comp + 1u);
            }
            uint64_t sub = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
            int has_fault = (s->m4_failed_seq != 0) ? 1 : 0;
            uint64_t lo = has_fault ? s->m4_failed_seq : 0u;
            uint64_t hi = (has_fault && sub >= lo) ? sub : lo;
            uint64_t sub_after = has_fault ? (hi + 1u) : sub;
            int oom_err = 0;
            if (has_fault) {
                pthread_mutex_lock(&d->retire_lock);
                if (s->fault_range_count == s->fault_range_cap) {
                    size_t new_cap = (s->fault_range_cap > 0) ? (s->fault_range_cap * 2u) : 8u;
                    DfmSeqRange *grown = (DfmSeqRange *)realloc(
                        s->fault_ranges, new_cap * sizeof(DfmSeqRange)
                    );
                    if (grown == NULL) {
                        oom_err = 1;
                    } else {
                        s->fault_ranges = grown;
                        s->fault_range_cap = new_cap;
                    }
                }
                pthread_mutex_unlock(&d->retire_lock);
            }
            if (oom_err) {
                reply_val = make_error_binary(reply_env, "out of memory");
            } else {
                int32_t rrc = dfm_m4_call_stream_reset(s->m4_stream, sub_after);
                if (rrc != DFM_M4_OK) {
                    reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, -rrc));
                } else {
                    if (has_fault) {
                        pthread_mutex_lock(&d->retire_lock);
                        if (s->fault_range_count > 0 &&
                            lo <= s->fault_ranges[s->fault_range_count - 1].hi + 1u) {
                            if (hi > s->fault_ranges[s->fault_range_count - 1].hi) {
                                s->fault_ranges[s->fault_range_count - 1].hi = hi;
                            }
                            if (lo < s->fault_ranges[s->fault_range_count - 1].lo) {
                                s->fault_ranges[s->fault_range_count - 1].lo = lo;
                            }
                        } else {
                            s->fault_ranges[s->fault_range_count].lo = lo;
                            s->fault_ranges[s->fault_range_count].hi = hi;
                            s->fault_range_count++;
                        }
                        pthread_mutex_unlock(&d->retire_lock);
                        atomic_store_explicit(&s->has_fault_ranges, 1, memory_order_release);
                        s->m4_failed_seq = 0;
                        atomic_store_explicit(&s->m4_failed_seq_atomic, 0, memory_order_release);
                        atomic_store_explicit(&s->submitted_seq, sub_after, memory_order_relaxed);
                    }
                    s->inflight_q = DFM_Q_IDLE;
                    dfm_stream_set_completed_and_retired(s, sub_after);
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                    reply_val = g_atoms.ok;
                }
            }
            break;
        }

        case DFM_JOB_CLEAR_CACHE: {
            int32_t sync_rc = 0;
            if (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) !=
                atomic_load_explicit(&s->completed_seq, memory_order_relaxed) ||
                s->inflight_q != DFM_Q_IDLE) {
                sync_rc = gpu_sync_stream(s);
            }
            int32_t reclaim_rc = reclaim_stream(s, 1, defer_dlpack);
            if (sync_rc == 0) sync_rc = reclaim_rc;
            reply_val = (sync_rc == 0)
                ? g_atoms.ok
                : make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            break;
        }

        case DFM_JOB_TRIM_POOL: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            trim_pool_to_limit(d);
            reply_val = g_atoms.ok;
            break;
        }

        case DFM_JOB_MEM_INFO: {
            drain_retired_stream_ex(s, 0, defer_dlpack);
            int64_t dev_free = 0, dev_total = d->total_vram;
            int64_t f = 0, t = 0;
            if (d->mem_info(s->ctx_addr, &f, &t) == 0 && t > 0) {
                dev_free = f;
                dev_total = t;
            }
            pthread_mutex_lock(&d->pool_lock);
            int64_t pool_bytes = d->pool_bytes;
            pthread_mutex_unlock(&d->pool_lock);

            int64_t pending_retire_bytes = atomic_load_explicit(&d->pending_retire_bytes, memory_order_relaxed);
            uint64_t pending_retire_kernels = atomic_load_explicit(&d->pending_retire_kernels_count, memory_order_relaxed);

            ERL_NIF_TERM keys[] = {
                g_atoms.k_device_id,
                g_atoms.k_device_name,
                g_atoms.k_device_api,
                g_atoms.k_live_bytes,
                g_atoms.k_retired_bytes,
                g_atoms.k_pending_retire_bytes,
                g_atoms.k_pooled_bytes,
                g_atoms.k_scratch_bytes,
                g_atoms.k_peak_bytes,
                g_atoms.k_memory_limit,
                g_atoms.k_cache_limit,
                g_atoms.k_device_free,
                g_atoms.k_device_total,
                g_atoms.k_unified_memory,
                g_atoms.k_host_wrap,
                g_atoms.k_alloc_seq,
                g_atoms.k_retired_kernels,
                g_atoms.k_pending_retire_kernels,
                g_atoms.k_destroyed_kernels,
                g_atoms.k_pinned_staging_threshold,
                g_atoms.k_pinned_staging_chunk_bytes
            };
            ERL_NIF_TERM vals[] = {
                enif_make_int(reply_env, d->device_id),
                make_cstr_binary(reply_env, d->device_name),
                make_cstr_binary(reply_env, d->device_api),
                enif_make_int64(reply_env, atomic_load_explicit(&d->live_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->retired_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, pending_retire_bytes),
                enif_make_int64(reply_env, pool_bytes),
                enif_make_int64(reply_env, atomic_load_explicit(&d->scratch_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->peak_bytes, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->memory_limit, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->cache_limit, memory_order_relaxed)),
                enif_make_int64(reply_env, dev_free),
                enif_make_int64(reply_env, dev_total),
                d->unified_mem ? g_atoms.true_atom : g_atoms.false_atom,
                d->supports_host_wrap ? g_atoms.true_atom : g_atoms.false_atom,
                enif_make_uint64(reply_env, atomic_load_explicit(&d->alloc_seq, memory_order_relaxed)),
                enif_make_uint64(reply_env, atomic_load_explicit(&d->retired_kernels_count, memory_order_relaxed)),
                enif_make_uint64(reply_env, pending_retire_kernels),
                enif_make_uint64(reply_env, atomic_load_explicit(&d->destroyed_kernels_count, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->pinned_staging_threshold, memory_order_relaxed)),
                enif_make_int64(reply_env, atomic_load_explicit(&d->pinned_staging_chunk_bytes, memory_order_relaxed))
            };
            ERL_NIF_TERM map;
            if (!enif_make_map_from_arrays(reply_env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
                reply_val = make_error_binary(reply_env, "failed to construct memory info map");
            } else {
                reply_val = map;
            }
            break;
        }

        case DFM_JOB_DEVICE_INFO: {
            int64_t dev_free = 0, dev_total = d->total_vram;
            int64_t f = 0, t = 0;
            if (d->mem_info(s->ctx_addr, &f, &t) == 0 && t > 0) {
                dev_free = f;
                dev_total = t;
            }
            reply_val = build_device_info_reply(
                reply_env, d->device_id, d->device_name, d->device_api,
                d->unified_mem, d->supports_host_wrap, dev_free, dev_total, 1
            );
            break;
        }

        case DFM_JOB_TO_POINTER: {
            DfmGpuBacking *bk = job->u.to_ptr.backing;
            int64_t nbytes = job->u.to_ptr.nbytes;
            int do_sync = job->u.to_ptr.do_sync;
            int32_t sync_rc = 0;
            uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
            if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                sync_rc = -DFM_M4_E_GPU;
            } else if (do_sync) {
                if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
            } else if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                }
            }
            if (sync_rc != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else if (bk->host_mem != NULL) {
                reply_val = enif_make_tuple3(
                    reply_env,
                    g_atoms.ok,
                    enif_make_uint64(reply_env, (uint64_t)(uintptr_t)bk->host_mem),
                    enif_make_uint64(reply_env, (uint64_t)nbytes)
                );
            } else if (strcmp(d->device_api, "metal") == 0) {
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
            } else if (d->buf_device_ptr == NULL) {
                reply_val = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
            } else {
                uint64_t dptr = d->buf_device_ptr(bk->buf_addr);
                if (dptr == 0) {
                    reply_val = make_error_binary(reply_env, "failed to query GPU device pointer");
                } else {
                    reply_val = enif_make_tuple3(
                        reply_env,
                        g_atoms.ok,
                        enif_make_uint64(reply_env, dptr),
                        enif_make_uint64(reply_env, (uint64_t)nbytes)
                    );
                }
            }
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
            break;
        }

        case DFM_JOB_FROM_POINTER: {
            uint64_t addr = job->u.from_ptr.addr;
            int64_t nbytes = job->u.from_ptr.nbytes;
            int writable = job->u.from_ptr.writable;
            int copy_if_unaligned = job->u.from_ptr.copy_if_unaligned;
            drain_retired_stream_ex(s, 0, defer_dlpack);

            if (d->supports_host_wrap) {
                int aligned = (d->page_size <= 1) || ((addr % (uint64_t)d->page_size) == 0);
                if (aligned) {
                    int64_t wrap_sz = align_up_i64(nbytes, d->page_size);
                    if (wrap_sz <= 0 || wrap_sz == INT64_MAX || addr > UINT64_MAX - (uint64_t)wrap_sz) {
                        reply_val = make_error_binary(reply_env, "pointer address/size overflow");
                    } else {
                        uint64_t buf_addr = d->buf_wrap_host(s->ctx_addr, addr, wrap_sz);
                        if (buf_addr == 0) {
                            reply_val = make_error_binary(reply_env, "failed to wrap aligned host pointer for unified GPU");
                        } else {
                            DfmGpuBacking *bk = make_backing_ex(
                                d, buf_addr, (void *)(uintptr_t)addr, NULL, nbytes,
                                DFM_BACKING_BORROWED, writable ? 1 : 0, NULL, 0, -1, 0
                            );
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                d->buf_destroy(buf_addr);
                                reply_val = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                                enif_release_resource(b);
                                reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                            }
                        }
                    }
                } else if (!copy_if_unaligned) {
                    reply_val = make_error_tagged(
                        reply_env, g_atoms.unaligned_pointer, enif_make_int64(reply_env, d->page_size)
                    );
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        reply_val = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        memcpy(host_mem, (const void *)(uintptr_t)addr, (size_t)nbytes);
                        uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                        commit_backing_telemetry(d, ab);
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                            enif_release_resource(b);
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                        }
                    }
                }
            } else if (strcmp(d->device_api, "metal") == 0) {
                reply_val = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
            } else if (d->buf_wrap_device == NULL) {
                reply_val = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_wrap_device");
            } else {
                uint64_t buf_addr = d->buf_wrap_device(s->ctx_addr, addr, nbytes);
                if (buf_addr == 0) {
                    reply_val = make_error_binary(reply_env, "failed to wrap external GPU device pointer");
                } else {
                    DfmGpuBacking *bk = make_backing_ex(
                        d, buf_addr, NULL, NULL, nbytes,
                        DFM_BACKING_BORROWED, writable ? 1 : 0, NULL, 0, -1, 0
                    );
                    DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                    if (!bk || !b) {
                        free(bk);
                        d->buf_destroy(buf_addr);
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        enif_keep_resource(d);
                        b->dev = d;
                        b->backing = bk;
                        b->nbytes = nbytes;
                        b->deallocated = 0;
                        ERL_NIF_TERM term = enif_make_resource(reply_env, b);
                        enif_release_resource(b);
                        reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                    }
                }
            }
            break;
        }

        case DFM_JOB_TO_DLPACK: {
            DfmGpuBacking *bk = job->u.to_dlpack.backing;
            int64_t nbytes = job->u.to_dlpack.nbytes;
            int do_sync = job->u.to_dlpack.do_sync;
            int ver = job->u.to_dlpack.versioned;
            int unref_bk = 1;
            int32_t sync_rc = 0;
            uint64_t wseq = atomic_load_explicit(&bk->writer_seq, memory_order_acquire);
            if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                sync_rc = -DFM_M4_E_GPU;
            } else if (do_sync) {
                if (wseq > atomic_load_explicit(&s->completed_seq, memory_order_relaxed)) {
                    sync_rc = gpu_sync_stream_to_seq(s, wseq);
                }
            } else if (s->inflight_q == DFM_Q_M4 && s->m4_stream != NULL) {
                uint64_t m4_comp = 0;
                int32_t frc = dfm_m4_call_stream_flush(s->m4_stream, &m4_comp);
                int advanced = dfm_stream_advance_m4_completed(s, m4_comp);
                if (frc != DFM_M4_OK) {
                    dfm_stream_mark_m4_failed(s, m4_comp + 1u);
                }
                if (advanced && (s->pending_retire != NULL || s->pending_host_owners != NULL)) {
                    (void)drain_retired_stream_ex(s, 0, defer_dlpack);
                }
                if (dfm_stream_seq_is_faulted(d, s, wseq)) {
                    sync_rc = -DFM_M4_E_GPU;
                }
            }
            if (sync_rc != 0) {
                reply_val = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, sync_rc));
            } else {
                void *data_ptr = NULL;
                int32_t dl_dev_type = 0;
                int32_t dl_dev_id = 0;
                ERL_NIF_TERM err_term = 0;

                if (bk->host_mem != NULL) {
                    /* Honest unified memory export: kDLCPU with physical unified VA (never kDLMetal). */
                    data_ptr = bk->host_mem;
                    dl_dev_type = kDLCPU;
                    dl_dev_id = 0;
                } else if (strcmp(d->device_api, "cuda") == 0) {
                    if (d->buf_device_ptr == NULL) {
                        err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
                    } else {
                        uint64_t dp = d->buf_device_ptr(bk->buf_addr);
                        if (dp == 0) {
                            err_term = make_error_binary(reply_env, "failed to query CUDA device pointer");
                        } else {
                            data_ptr = (void *)(uintptr_t)dp;
                            dl_dev_type = kDLCUDA;
                            dl_dev_id = d->device_id;
                        }
                    }
                } else if (strcmp(d->device_api, "hip") == 0) {
                    if (d->buf_device_ptr == NULL) {
                        err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_device_ptr");
                    } else {
                        uint64_t dp = d->buf_device_ptr(bk->buf_addr);
                        if (dp == 0) {
                            err_term = make_error_binary(reply_env, "failed to query ROCm device pointer");
                        } else {
                            data_ptr = (void *)(uintptr_t)dp;
                            dl_dev_type = kDLROCM;
                            dl_dev_id = d->device_id;
                        }
                    }
                } else if (strcmp(d->device_api, "metal") == 0) {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.metal_discrete_dlpack_unsupported);
                } else {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.unsupported_device);
                }

                if (err_term != 0) {
                    reply_val = err_term;
                } else {
                    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
                        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
                    );
                    if (!cap) {
                        reply_val = make_error_binary(reply_env, "out of memory");
                    } else {
                        /* Immutable Elixir tensors always export read-only in DLPack v1.0. */
                        uint64_t v1_flags = DLPACK_FLAG_BITMASK_READ_ONLY;
                        void *ex = dfm_dl_alloc_export(
                            ver, DFM_DL_EXPORT_GPU, NULL, d, bk, data_ptr,
                            dl_dev_type, dl_dev_id,
                            job->u.to_dlpack.ndim, job->u.to_dlpack.shape,
                            job->u.to_dlpack.type_code, job->u.to_dlpack.bits,
                            nbytes, v1_flags
                        );
                        if (!ex) {
                            atomic_init(&cap->state, DFM_CAP_CONSUMED);
                            cap->versioned = ver;
                            cap->ptr = NULL;
                            post_unlock_release_cap = cap;
                            reply_val = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            unref_bk = 0; /* ownership of bk refcount + d refcount moved to DLPack export */
                            atomic_init(&cap->state, 0u);
                            cap->versioned = ver;
                            cap->ptr = ex;
                            ERL_NIF_TERM term = enif_make_resource(reply_env, cap);
                            post_unlock_release_cap = cap;
                            reply_val = enif_make_tuple2(reply_env, g_atoms.ok, term);
                        }
                    }
                }
            }
            if (unref_bk) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
            }
            break;
        }

        case DFM_JOB_FROM_DLPACK: {
            DfmDlpackCapsule *cap = job->u.from_dlpack.cap;
            void *dlm = job->u.from_dlpack.dlm;
            int ver = job->u.from_dlpack.versioned;
            uint64_t eff_addr = job->u.from_dlpack.eff_addr;
            int64_t nbytes = job->u.from_dlpack.nbytes;
            int32_t dl_dev_type = job->u.from_dlpack.dl_device_type;
            int copy_if_unaligned = job->u.from_dlpack.copy_if_unaligned;
            int copy_if_host = job->u.from_dlpack.copy_if_host;

            drain_retired_stream_ex(s, 0, defer_dlpack);

            int consumed_zero_copy = 0;
            int consumed_by_copy = 0;
            int defer_cap_dma = 0;
            uint64_t defer_cap_seq = 0;
            DfmGpuBuf *out_buf = NULL;
            ERL_NIF_TERM err_term = 0;

            if (dl_dev_type == kDLCUDA || dl_dev_type == kDLROCM) {
                if (d->buf_wrap_device == NULL) {
                    err_term = make_error_binary(reply_env, "runtime does not support dfm_gpu_buf_wrap_device");
                } else {
                    uint64_t buf_addr = d->buf_wrap_device(s->ctx_addr, eff_addr, nbytes);
                    if (buf_addr == 0) {
                        err_term = make_error_binary(reply_env, "failed to wrap DLPack device buffer");
                    } else {
                        DfmGpuBacking *bk = make_backing_ex(
                            d, buf_addr, NULL, NULL, nbytes,
                            DFM_BACKING_DLPACK, 0, dlm, ver, -1, 0
                        );
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            d->buf_destroy(buf_addr);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            out_buf = b;
                            consumed_zero_copy = 1;
                        }
                    }
                }
            } else if (dl_dev_type == kDLCPU && d->supports_host_wrap) {
                int aligned = (d->page_size <= 1) || ((eff_addr % (uint64_t)d->page_size) == 0);
                if (aligned) {
                    int64_t wrap_sz = align_up_i64(nbytes, d->page_size);
                    if (wrap_sz <= 0 || wrap_sz == INT64_MAX || eff_addr > UINT64_MAX - (uint64_t)wrap_sz) {
                        err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.invalid_dlpack);
                    } else {
                        uint64_t buf_addr = d->buf_wrap_host(s->ctx_addr, eff_addr, wrap_sz);
                        if (buf_addr == 0) {
                            err_term = make_error_binary(reply_env, "failed to wrap aligned DLPack host buffer");
                        } else {
                            DfmGpuBacking *bk = make_backing_ex(
                                d, buf_addr, (void *)(uintptr_t)eff_addr, NULL, nbytes,
                                DFM_BACKING_DLPACK, 0, dlm, ver, -1, 0
                            );
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                d->buf_destroy(buf_addr);
                                err_term = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                out_buf = b;
                                consumed_zero_copy = 1;
                            }
                        }
                    }
                } else if (!copy_if_unaligned) {
                    err_term = make_error_tagged(
                        reply_env, g_atoms.unaligned_pointer, enif_make_int64(reply_env, d->page_size)
                    );
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        err_term = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        memcpy(host_mem, (const void *)(uintptr_t)eff_addr, (size_t)nbytes);
                        uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                        commit_backing_telemetry(d, ab);
                        atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                        DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                        if (!bk || !b) {
                            free(bk);
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else {
                            enif_keep_resource(d);
                            b->dev = d;
                            b->backing = bk;
                            b->nbytes = nbytes;
                            b->deallocated = 0;
                            out_buf = b;
                            consumed_by_copy = 1;
                        }
                    }
                }
            } else if (dl_dev_type == kDLCPU && !d->supports_host_wrap) {
                if (!copy_if_host) {
                    err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.host_to_discrete_copy_required);
                } else {
                    int64_t ab = quantize_alloc_bytes(d, nbytes);
                    void *host_mem = NULL;
                    DfmMetalSlab *slab = NULL;
                    int oom_hard = 0;
                    uint64_t buf_addr = pool_acquire_buf(s, ab, 0, 1, &host_mem, &slab, &oom_hard, defer_dlpack);
                    if (buf_addr == 0) {
                        err_term = make_oom_error(reply_env, oom_hard, ab);
                    } else {
                        int used_direct = 0;
                        int dl_host_oom = 0;
                        int must_bounce = (cap == NULL) ? 1 : 0;
                        int32_t rc = gpu_upload_staged(
                            s, buf_addr, (const void *)(uintptr_t)eff_addr, nbytes, 1,
                            must_bounce, NULL, &used_direct, &dl_host_oom
                        );
                        if (dl_host_oom) {
                            pool_push_idle(d, buf_addr, host_mem, slab, ab);
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            err_term = make_error_binary(reply_env, "out of memory");
                        } else if (rc != 0) {
                            int sync_ok = (atomic_load_explicit(&s->submitted_seq, memory_order_relaxed) ==
                                           atomic_load_explicit(&s->completed_seq, memory_order_relaxed))
                                          ? 1
                                          : (gpu_sync_stream(s) == 0);
                            if (sync_ok) {
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            } else {
                                uint64_t qseq = atomic_load_explicit(&s->submitted_seq, memory_order_relaxed);
                                retire_or_quarantine_inflight_buf(s, buf_addr, host_mem, slab, ab, qseq);
                                if (used_direct && cap != NULL) {
                                    defer_cap_dma = 1;
                                    defer_cap_seq = qseq;
                                }
                            }
                            err_term = make_error_tagged(reply_env, g_atoms.kernel_error, enif_make_int(reply_env, rc));
                        } else {
                            uint64_t seq = atomic_load_explicit(&s->completed_seq, memory_order_relaxed);
                            commit_backing_telemetry(d, ab);
                            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                            DfmGpuBacking *bk = make_backing(d, buf_addr, host_mem, slab, ab, s->stream_id, seq);
                            DfmGpuBuf *b = bk ? dfm_alloc_gpu_buf_res() : NULL;
                            if (!bk || !b) {
                                free(bk);
                                pool_push_idle(d, buf_addr, host_mem, slab, ab);
                                atomic_fetch_sub_explicit(&d->live_bytes, ab, memory_order_relaxed);
                                err_term = make_error_binary(reply_env, "out of memory");
                            } else {
                                enif_keep_resource(d);
                                b->dev = d;
                                b->backing = bk;
                                b->nbytes = nbytes;
                                b->deallocated = 0;
                                out_buf = b;
                                consumed_by_copy = 1;
                            }
                        }
                    }
                }
            } else {
                err_term = enif_make_tuple2(reply_env, g_atoms.error, g_atoms.unsupported_device);
            }

            if (out_buf != NULL) {
                ERL_NIF_TERM buf_term = enif_make_resource(reply_env, out_buf);
                enif_release_resource(out_buf);
                ERL_NIF_TERM shape_term = make_shape_tuple(
                    reply_env, job->u.from_dlpack.shape, job->u.from_dlpack.ndim
                );
                reply_val = enif_make_tuple5(
                    reply_env,
                    g_atoms.ok,
                    buf_term,
                    shape_term,
                    enif_make_uint(reply_env, job->u.from_dlpack.type_code),
                    enif_make_uint(reply_env, job->u.from_dlpack.bits)
                );
                if (cap != NULL) {
                    cap->ptr = NULL;
                    atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
                    post_unlock_release_cap = cap;
                }
                if (consumed_by_copy && !consumed_zero_copy) {
                    post_unlock_deleter_ptr = dlm;
                    post_unlock_deleter_ver = ver;
                }
            } else {
                reply_val = err_term;
                if (cap != NULL) {
                    if (defer_cap_dma) {
                        /* Keep cap in DFM_CAP_CLAIMING until stream sync confirms DMA finished. */
                        stream_defer_or_quarantine_host_owner(s, DFM_HOST_OWNER_DLPACK_CAP, cap, defer_cap_seq);
                    } else {
                        /* Revert CLAIMING -> UNCONSUMED so caller may retry or GC cleans up cleanly. */
                        atomic_store_explicit(&cap->state, 0u, memory_order_release);
                        post_unlock_release_cap = cap;
                    }
                }
            }
            break;
        }

        default:
            break;
    }

    if (s->pending_host_owners != NULL) {
        if (drain_completed_host_owners_stream(s, defer_dlpack) && defer_dlpack == NULL) {
            (void)drain_retired_stream_ex(s, 0, NULL);
        }
    }

    /* Unlock inline_lock before any enif_free_env / enif_release_resource / deleter calls. */
    if (inline_env != NULL) {
        int had_deferred = (inline_deferred_dlpack.head != NULL ||
                            inline_deferred_dlpack.host_head != NULL ||
                            post_unlock_deleter_ptr != NULL);
        if (inline_reply) *inline_reply = reply_val;
        pthread_mutex_unlock(&s->inline_lock);
        dfm_gpu_inline_finish_dlpack_deleters(
            s, &inline_deferred_dlpack, post_unlock_deleter_ptr, post_unlock_deleter_ver
        );
        if (job->kind == DFM_JOB_CLEAR_CACHE && had_deferred) {
            pthread_mutex_lock(&s->inline_lock);
            flush_pool(d);
            pthread_mutex_unlock(&s->inline_lock);
        }
    } else if (post_unlock_deleter_ptr != NULL) {
        dfm_dlpack_call_deleter(post_unlock_deleter_ptr, post_unlock_deleter_ver);
    }
    if (post_unlock_release_cap != NULL) {
        enif_release_resource(post_unlock_release_cap);
    }

    dfm_job_deliver_and_free_envs(job, inline_env, inline_reply, reply_env, separate_env, reply_ref, reply_val);
    enif_release_resource(d);
    free(job);
}

/* ---------------- Persistent GPU Buffer & Governance NIFs ---------------- */

static ERL_NIF_TERM nif_gpu_from_binary_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifBinary bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_inspect_binary(env, argv[1], &bin) || !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    /* Zero-byte tensors allocate zero VRAM immediately on the normal scheduler. */
    if (bin.size == 0) {
        DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
        if (!b) return make_error_binary(env, "out of memory");
        enif_keep_resource(d);
        b->dev = d;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 0;
        ERL_NIF_TERM term = enif_make_resource(env, b);
        enif_release_resource(b);
        return enif_make_tuple2(env, g_atoms.ok, term);
    }

    int64_t ab = quantize_alloc_bytes(d, (int64_t)bin.size);
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
        return make_oom_error(env, 1, ab);
    }

    /* Large (> 1 MB) host-wrapped uploads offload posix_memalign + memcpy to DirtyCpu. */
    if (d->supports_host_wrap && bin.size > DFM_LARGE_UNIFIED_BYTES) {
        return g_atoms.use_dirty_cpu;
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_FROM_BINARY;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->has_bin_in = 1;
    job->u.from_bin.submode = DFM_FROM_BIN_COPY;
    job->u.from_bin.bin_term = enif_make_copy(jenv, argv[1]);
    job->u.from_bin.nbytes = (int64_t)bin.size;
    job->u.from_bin.ab = ab;

    return dfm_gpu_submit_job(env, d->streams[0], job);
}

/*
 * DirtyCpu helper for unified memory uploads > 1 MB: performs posix_memalign + memcpy on DirtyCpu
 * so neither DirtyIo nor Stream 0 is stalled by multi-megabyte host copies.
 */
static ERL_NIF_TERM nif_gpu_from_binary_dirty_cpu(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifBinary bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_inspect_binary(env, argv[1], &bin) || !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    if (bin.size == 0) {
        DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
        if (!b) return make_error_binary(env, "out of memory");
        enif_keep_resource(d);
        b->dev = d;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 0;
        ERL_NIF_TERM term = enif_make_resource(env, b);
        enif_release_resource(b);
        return enif_make_tuple2(env, g_atoms.ok, term);
    }

    int64_t ab = quantize_alloc_bytes(d, (int64_t)bin.size);
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
        return make_oom_error(env, 1, ab);
    }

    /* Fast path: pop an exact-size pooled host-wrapped buffer under pool_lock and memcpy right here. */
    if (d->supports_host_wrap) {
        /*
         * Pre-allocate DfmGpuBacking + DfmGpuBuf BEFORE locking d->pool_lock or popping
         * from d->pool so the pool-hit fast path is 100% infallible under host OOM and
         * never needs to return or destroy a GPU buffer from a DirtyCpu thread.
         */
        DfmGpuBacking *pre_bk = (DfmGpuBacking *)malloc(sizeof(DfmGpuBacking));
        DfmGpuBuf *pre_b = pre_bk
            ? dfm_alloc_gpu_buf_res()
            : NULL;
        if (!pre_bk || !pre_b) {
            free(pre_bk);
            return make_error_binary(env, "out of memory");
        }
        pre_b->dev = NULL;
        pre_b->backing = NULL;
        pre_b->nbytes = 0;
        pre_b->deallocated = 1;

        uint64_t popped_addr = 0;
        void *popped_host = NULL;
        DfmMetalSlab *popped_slab = NULL;
        void *popped_m4 = NULL;
        int reserved_span = 0;
        DfmMetalSlab *res_slab = NULL;
        int64_t res_off = 0;
        void *res_host = NULL;
        int64_t new_slab_cap = 0;
        int over_budget = 0;
        int inflight_reserved = 0;

        pthread_mutex_lock(&d->pool_lock);
        if (mem_limit == 0 || tracked_total_bytes(d) <= mem_limit) {
            for (int i = d->pool_count - 1; i >= 0; i--) {
                if (d->pool[i].alloc_bytes == ab && d->pool[i].host_mem != NULL) {
                    popped_addr = d->pool[i].buf_addr;
                    popped_host = d->pool[i].host_mem;
                    popped_slab = d->pool[i].slab;
                    popped_m4 = d->pool[i].m4_buf;
                    /* Add to inflight_upload_bytes BEFORE decrementing pool_bytes (no headroom window). */
                    atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    inflight_reserved = 1;
                    d->pool_bytes -= ab;
                    d->pool[i] = d->pool[d->pool_count - 1];
                    d->pool_count--;
                    break;
                }
            }
        }
        if (popped_addr == 0) {
            if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), ab) > mem_limit) {
                over_budget = 1;
            } else if (d->use_metal_slabs && ab <= d->slab_max_bytes) {
                if (try_reserve_tracked_bytes(d, ab)) {
                    reserved_span = slab_reserve_span_locked(d, ab, &res_slab, &res_off, &res_host);
                    if (!reserved_span) {
                        new_slab_cap = compute_next_slab_cap_locked(d, ab, mem_limit);
                    }
                    if (reserved_span || new_slab_cap > 0) {
                        atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                        inflight_reserved = 1;
                    } else {
                        atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                    }
                } else {
                    over_budget = 1;
                }
            } else {
                if (try_reserve_tracked_bytes(d, ab)) {
                    atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    inflight_reserved = 1;
                } else {
                    over_budget = 1;
                }
            }
        }
        pthread_mutex_unlock(&d->pool_lock);

        if (popped_addr != 0) {
            init_backing_ex(
                pre_bk, d, popped_addr, popped_host, popped_slab, ab,
                DFM_BACKING_OWNED, 1, NULL, 0, -1, 0
            );
            pre_bk->m4_buf = popped_m4;
            memcpy(popped_host, bin.data, bin.size);
            commit_backing_telemetry(d, ab);
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
            enif_keep_resource(d);
            pre_b->dev = d;
            pre_b->backing = pre_bk;
            pre_b->nbytes = (int64_t)bin.size;
            pre_b->deallocated = 0;
            ERL_NIF_TERM term = enif_make_resource(env, pre_b);
            enif_release_resource(pre_b);
            return enif_make_tuple2(env, g_atoms.ok, term);
        }

        /* Pool miss: release pre-allocated host wrappers outside pool_lock. */
        free(pre_bk);
        enif_release_resource(pre_b);

        if (reserved_span) {
            memcpy(res_host, bin.data, bin.size);
            DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
            ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
            if (!job || !jenv) {
                if (jenv) enif_free_env(jenv);
                free(job);
                slab_release_slice_deferred(d, res_slab, res_host, ab);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                return make_error_binary(env, "out of memory");
            }
            enif_keep_resource(d);
            job->kind = DFM_JOB_FROM_BINARY;
            job->dev = d;
            job->env = jenv;
            enif_self(env, &job->caller);
            job->ref = enif_make_copy(jenv, argv[2]);
            job->u.from_bin.submode = DFM_FROM_BIN_SLAB_VIEW;
            job->u.from_bin.nbytes = (int64_t)bin.size;
            job->u.from_bin.ab = ab;
            job->u.from_bin.slab = res_slab;
            job->u.from_bin.slab_offset = res_off;
            job->u.from_bin.host_mem = res_host;
            job->u.from_bin.inflight_accounted = 1;
            return dfm_gpu_submit_job(env, d->streams[0], job);
        }

        if (!over_budget && new_slab_cap > 0) {
            void *base = NULL;
            if (posix_memalign(&base, (size_t)d->page_size, (size_t)new_slab_cap) == 0 && base != NULL) {
                memcpy(base, bin.data, bin.size);
                DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
                ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
                if (!job || !jenv) {
                    if (jenv) enif_free_env(jenv);
                    free(job);
                    free(base);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                    return make_error_binary(env, "out of memory");
                }
                enif_keep_resource(d);
                job->kind = DFM_JOB_FROM_BINARY;
                job->dev = d;
                job->env = jenv;
                enif_self(env, &job->caller);
                job->ref = enif_make_copy(jenv, argv[2]);
                job->u.from_bin.submode = DFM_FROM_BIN_NEW_SLAB;
                job->u.from_bin.nbytes = (int64_t)bin.size;
                job->u.from_bin.ab = ab;
                job->u.from_bin.host_mem = base;
                job->u.from_bin.host_cap = new_slab_cap;
                job->u.from_bin.inflight_accounted = 1;
                return dfm_gpu_submit_job(env, d->streams[0], job);
            }
        }

        if (!over_budget && (!d->use_metal_slabs || ab > d->slab_max_bytes)) {
            int64_t wrap_sz = align_up_i64(ab, d->page_size);
            void *mem = NULL;
            if (wrap_sz > 0 && wrap_sz != INT64_MAX &&
                posix_memalign(&mem, (size_t)d->page_size, (size_t)wrap_sz) == 0 && mem != NULL) {
                memcpy(mem, bin.data, bin.size);
                DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
                ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
                if (!job || !jenv) {
                    if (jenv) enif_free_env(jenv);
                    free(job);
                    free(mem);
                    atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                    atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                    return make_error_binary(env, "out of memory");
                }
                enif_keep_resource(d);
                job->kind = DFM_JOB_FROM_BINARY;
                job->dev = d;
                job->env = jenv;
                enif_self(env, &job->caller);
                job->ref = enif_make_copy(jenv, argv[2]);
                job->u.from_bin.submode = DFM_FROM_BIN_PREALLOC_HOST;
                job->u.from_bin.nbytes = (int64_t)bin.size;
                job->u.from_bin.ab = ab;
                job->u.from_bin.host_mem = mem;
                job->u.from_bin.host_cap = wrap_sz;
                job->u.from_bin.inflight_accounted = 1;
                return dfm_gpu_submit_job(env, d->streams[0], job);
            }
        }

        if (inflight_reserved) {
            atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
            atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
        }
    }

    /* Fallback (soft-limit pressure or alloc fallback): let Stream 0 reclaim and copy. */
    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_FROM_BINARY;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->has_bin_in = 1;
    job->u.from_bin.submode = DFM_FROM_BIN_COPY;
    job->u.from_bin.bin_term = enif_make_copy(jenv, argv[1]);
    job->u.from_bin.nbytes = (int64_t)bin.size;
    job->u.from_bin.ab = ab;
    return dfm_gpu_submit_job(env, d->streams[0], job);
}

/*
 * gpu_to_binary_async(buf, byte_limit, ref) -- normal scheduler (< 2 us).
 * Fast-paths already-synced unified buffers directly on the normal scheduler with zero worker hop.
 */
static ERL_NIF_TERM nif_gpu_to_binary_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->dev ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    int64_t requested_limit = -1;
    if (!enif_is_identical(argv[1], g_atoms.all_atom)) {
        ErlNifSInt64 lim = 0;
        if (!enif_get_int64(env, argv[1], &lim) || lim < 0) {
            return enif_make_badarg(env);
        }
        requested_limit = (int64_t)lim;
    }

    DfmGpuDevice *d = b->dev;
    pthread_mutex_lock(&d->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&d->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }

    int64_t copy_len = b->nbytes;
    if (requested_limit >= 0 && requested_limit < copy_len) {
        copy_len = requested_limit;
    }

    if (copy_len == 0 || bk == NULL) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        return enif_make_tuple2(env, g_atoms.ok, make_bin_len(env, "", 0));
    }

    int32_t ws = atomic_load_explicit(&bk->writer_stream, memory_order_acquire);
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    int32_t target_stream = (ws >= 0 && ws < ns) ? ws : 0;
    uint64_t wseq = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&bk->writer_seq, memory_order_acquire)
        : 0;
    uint64_t comp = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&d->streams[target_stream]->completed_seq, memory_order_acquire)
        : 0;

    if (ws >= 0 && ws < ns && dfm_stream_seq_is_faulted(d, d->streams[target_stream], wseq)) {
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, -DFM_M4_E_GPU));
    }

    if (bk->host_mem != NULL) {
        int synced = (ws < 0) || (ws < ns && wseq <= comp);
        if (synced && copy_len == b->nbytes && bk->origin != DFM_BACKING_BORROWED) {
            DfmGpuBuf *pin = dfm_alloc_gpu_buf_res();
            if (!pin) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
                return make_error_binary(env, "out of memory");
            }
            enif_keep_resource(d);
            pin->dev = d;
            pin->backing = bk;
            pin->nbytes = b->nbytes;
            pin->deallocated = 0;
            ERL_NIF_TERM bin_term = enif_make_resource_binary(env, pin, bk->host_mem, (size_t)b->nbytes);
            enif_release_resource(pin);
            return enif_make_tuple2(env, g_atoms.ok, bin_term);
        }
        if (synced && (copy_len < b->nbytes || bk->origin == DFM_BACKING_BORROWED) &&
            copy_len <= DFM_LARGE_UNIFIED_BYTES) {
            ERL_NIF_TERM bin_term;
            unsigned char *dst = enif_make_new_binary(env, (size_t)copy_len, &bin_term);
            if (!dst) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
                return make_error_binary(env, "out of memory");
            }
            memcpy(dst, bk->host_mem, (size_t)copy_len);
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
            return enif_make_tuple2(env, g_atoms.ok, bin_term);
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_TO_BINARY;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->u.to_bin.backing = bk;
    job->u.to_bin.nbytes = b->nbytes;
    job->u.to_bin.copy_len = copy_len;

    return dfm_gpu_submit_job(env, d->streams[target_stream], job);
}

/* Zero-copy, backend_deallocate-safe alias of an existing GPU buffer handle (normal scheduler, < 50 ns). */
static ERL_NIF_TERM nif_gpu_alias(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->dev) {
        return enif_make_badarg(env);
    }
    DfmGpuDevice *d = b->dev;

    pthread_mutex_lock(&d->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&d->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }

    DfmGpuBuf *alias = dfm_alloc_gpu_buf_res();
    if (!alias) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    alias->dev = d;
    alias->backing = bk;
    alias->nbytes = b->nbytes;
    alias->deallocated = 0;

    ERL_NIF_TERM term = enif_make_resource(env, alias);
    enif_release_resource(alias);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static ERL_NIF_TERM nif_gpu_deallocate(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->dev) {
        return enif_make_badarg(env);
    }

    DfmGpuDevice *d = b->dev;
    pthread_mutex_lock(&d->retire_lock);
    int was_dealloc;
    if (b->donation_pending == 1) {
        /* Concurrent deallocate arrived during pre-encode Metal 4 donation reservation. */
        b->donation_pending = 2;
        was_dealloc = 0;
    } else {
        was_dealloc = b->deallocated;
        b->deallocated = 1;
        DfmGpuBacking *bk = b->backing;
        b->backing = NULL;
        if (bk != NULL) {
            backing_unref_locked(d, bk);
        }
    }
    pthread_mutex_unlock(&d->retire_lock);

    return was_dealloc ? g_atoms.already_deallocated : g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_sync_to_seq_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 4) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    DfmGpuKernel *k = NULL;
    int stream_idx = 0;
    ErlNifUInt64 target_seq = 0;
    if (enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) && d != NULL) {
        /* direct device handle */
    } else if (enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) && k != NULL && k->dev != NULL) {
        d = k->dev;
    } else {
        return enif_make_badarg(env);
    }
    if (!enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0 ||
        !enif_get_uint64(env, argv[2], &target_seq) ||
        !enif_is_ref(env, argv[3])) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }
    DfmGpuStream *s = d->streams[stream_idx];
    if (target_seq > 0) {
        uint64_t comp = atomic_load_explicit(&s->completed_seq, memory_order_acquire);
        if (dfm_stream_seq_is_faulted(d, s, (uint64_t)target_seq)) {
            return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, -DFM_M4_E_GPU));
        }
        if (comp >= (uint64_t)target_seq) {
            return g_atoms.ok;
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[3]);
    job->u.sync.target_seq = (uint64_t)target_seq;
    return dfm_gpu_submit_job(env, s, job);
}

static ERL_NIF_TERM nif_gpu_clear_cache_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_CLEAR_CACHE;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);
}

static ERL_NIF_TERM nif_gpu_reset_peak_memory(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    int64_t live = atomic_load_explicit(&d->live_bytes, memory_order_relaxed);
    atomic_store_explicit(&d->peak_bytes, live, memory_order_relaxed);
    return g_atoms.ok;
}

/* gpu_set_limits_async(ctx, memory_limit, cache_limit, ref): -1 = unchanged, 0 = unlimited/disabled. */
static ERL_NIF_TERM nif_gpu_set_limits_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 4) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifSInt64 mem_lim = -1, cache_lim = -1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_get_int64(env, argv[1], &mem_lim) || mem_lim < -1 ||
        !enif_get_int64(env, argv[2], &cache_lim) || cache_lim < -1 ||
        !enif_is_ref(env, argv[3])) {
        return enif_make_badarg(env);
    }
    if (mem_lim >= 0) {
        atomic_store_explicit(&d->memory_limit, (int64_t)mem_lim, memory_order_relaxed);
    }
    if (cache_lim >= 0) {
        atomic_store_explicit(&d->cache_limit, (int64_t)cache_lim, memory_order_release);
        DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
        ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
        if (!job || !jenv) {
            if (jenv) enif_free_env(jenv);
            free(job);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(d);
        job->kind = DFM_JOB_TRIM_POOL;
        job->dev = d;
        job->env = jenv;
        enif_self(env, &job->caller);
        job->ref = enif_make_copy(jenv, argv[3]);
        return dfm_gpu_submit_job(env, d->streams[0], job);
    }
    return g_atoms.ok;
}

/* Lock-free normal-scheduler atomic telemetry snapshot for Coordinator. */
static ERL_NIF_TERM nif_gpu_counters(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    ERL_NIF_TERM keys[] = {
        g_atoms.k_live_bytes,
        g_atoms.k_retired_bytes,
        g_atoms.k_scratch_bytes,
        g_atoms.k_peak_bytes,
        g_atoms.k_memory_limit,
        g_atoms.k_cache_limit,
        g_atoms.k_alloc_seq,
        g_atoms.k_retired_kernels,
        g_atoms.k_destroyed_kernels
    };
    ERL_NIF_TERM vals[] = {
        enif_make_int64(env, atomic_load_explicit(&d->live_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&d->retired_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&d->scratch_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&d->peak_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&d->memory_limit, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&d->cache_limit, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&d->alloc_seq, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&d->retired_kernels_count, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&d->destroyed_kernels_count, memory_order_relaxed))
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct GPU counters map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_memory_info_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_is_ref(env, argv[1])) {
        return enif_make_badarg(env);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_MEM_INFO;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[1]);
    return dfm_gpu_submit_job(env, d->streams[0], job);
}

/* ---------------- GPU Kernel Loading, Streams & Unified Invocation ---------------- */

static ERL_NIF_TERM nif_gpu_load_kernel_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifBinary path_bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_inspect_binary(env, argv[1], &path_bin) || path_bin.size == 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    int bad_path = 0;
    char *path = bin_to_cstr(&path_bin, &bad_path);
    if (!path) return bad_path ? enif_make_badarg(env) : make_error_binary(env, "out of memory");

    void *handle = NULL;
    ERL_NIF_TERM err_term;
    int ok = dlopen_checked(env, path, &handle, &err_term);
    free(path);
    if (!ok) return err_term;

    dfm_gpu_init_fn init_fn = (dfm_gpu_init_fn)dlsym(handle, "dfm_gpu_init");
    dfm_gpu_exec_fn exec_fn = (dfm_gpu_exec_fn)dlsym(handle, "dfm_gpu_exec");
    dfm_gpu_destroy_fn destroy_fn = (dfm_gpu_destroy_fn)dlsym(handle, "dfm_gpu_destroy");
    if (!init_fn || !exec_fn || !destroy_fn) {
        return make_error_binary(env, "missing dfm_gpu_init/dfm_gpu_exec/dfm_gpu_destroy symbols");
    }

    DfmRetiredKernel *retire_node = (DfmRetiredKernel *)calloc(1, sizeof(DfmRetiredKernel));
    DfmGpuJob *job = retire_node ? (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob)) : NULL;
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!retire_node || !job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        free(retire_node);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_LOAD_KERNEL_INIT;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->u.load_kernel.init_fn = init_fn;
    job->u.load_kernel.exec_fn = exec_fn;
    job->u.load_kernel.destroy_fn = destroy_fn;
    job->u.load_kernel.retire_node = retire_node;

    return dfm_gpu_submit_job(env, d->streams[0], job);
}

static ERL_NIF_TERM nif_gpu_stream_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    DfmGpuKernel *k = NULL;
    if (enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) && d != NULL) {
        /* direct device handle */
    } else if (enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) && k != NULL && k->dev != NULL) {
        d = k->dev;
    } else {
        return enif_make_badarg(env);
    }
    return enif_make_int(env, atomic_load_explicit(&d->num_streams, memory_order_acquire));
}

static ERL_NIF_TERM nif_gpu_max_streams(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    return enif_make_int(env, d->max_streams);
}

static ERL_NIF_TERM nif_gpu_get_stream(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }
    DfmGpuStreamHandle *sh = (DfmGpuStreamHandle *)enif_alloc_resource(DFM_GPU_STREAM_TYPE, sizeof(DfmGpuStreamHandle));
    if (!sh) return make_error_binary(env, "out of memory");
    enif_keep_resource(d);
    sh->dev = d;
    sh->stream_id = (int32_t)stream_idx;
    ERL_NIF_TERM term = enif_make_resource(env, sh);
    enif_release_resource(sh);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static ERL_NIF_TERM nif_gpu_create_stream(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    if (d->max_streams <= 1) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.single_stream_backend);
    }

    /* Allocate BEAM handle BEFORE publishing stream / incrementing num_streams. */
    DfmGpuStreamHandle *sh = (DfmGpuStreamHandle *)enif_alloc_resource(
        DFM_GPU_STREAM_TYPE, sizeof(DfmGpuStreamHandle)
    );
    if (!sh) return make_error_binary(env, "out of memory");
    sh->dev = NULL;
    sh->stream_id = -1;

    pthread_mutex_lock(&d->stream_init_lock);
    int cur_ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (cur_ns >= d->max_streams || cur_ns >= DFM_MAX_STREAMS) {
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    uint64_t new_ctx = d->ctx_create(d->device_id);
    if (new_ctx == 0) {
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "failed to create GPU stream DeviceContext");
    }
    DfmGpuStream *s = dfm_gpu_stream_alloc(d, (int32_t)cur_ns, new_ctx);
    if (!s) {
        d->ctx_destroy(new_ctx);
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "out of memory");
    }
    if (dfm_gpu_stream_start(s) != 0) {
        dfm_gpu_stream_free_unstarted(s);
        d->ctx_destroy(new_ctx);
        pthread_mutex_unlock(&d->stream_init_lock);
        enif_release_resource(sh);
        return make_error_binary(env, "failed to start GPU stream worker thread");
    }
    d->streams[cur_ns] = s;
    atomic_store_explicit(&d->num_streams, cur_ns + 1, memory_order_release);
    pthread_mutex_unlock(&d->stream_init_lock);

    enif_keep_resource(d);
    sh->dev = d;
    sh->stream_id = (int32_t)cur_ns;
    ERL_NIF_TERM term = enif_make_resource(env, sh);
    enif_release_resource(sh);
    return enif_make_tuple3(env, g_atoms.ok, term, enif_make_int(env, cur_ns));
}

static ERL_NIF_TERM nif_gpu_sync_stream_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuStreamHandle *sh = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_STREAM_TYPE, (void **)&sh) || !sh || !sh->dev ||
        !enif_is_ref(env, argv[1])) {
        return enif_make_badarg(env);
    }
    DfmGpuDevice *d = sh->dev;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (sh->stream_id < 0 || sh->stream_id >= ns || !d->streams[sh->stream_id]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }
    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_SYNC;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[1]);
    job->u.sync.target_seq = 0;
    return dfm_gpu_submit_job(env, d->streams[sh->stream_id], job);
}

static size_t align8_sz(size_t n) {
    return (n + 7u) & ~(size_t)7u;
}

/*
 * Normal-scheduler (< 2 us) async GPU kernel invocation:
 *   gpu_invoke_async(gpu_kernel, inputs, out_sizes, scratch_bytes, dims_tuple, mode, donations, stream_idx, ref)
 *
 * - Accepts mixed [DfmGpuBuf | binary | {:scalar, u64}] in ALL modes (:device, :device_async, :host).
 * - Enforces deadlock-free cross-stream causal barrier by returning {:need_sync, [{stream_idx, seq}, ...]}
 *   when num_streams > 1 and an input has unsynced writes/reads on another stream.
 * - Single contiguous allocation for job payload arrays; zero DirtyIo threads consumed.
 */
static ERL_NIF_TERM nif_gpu_invoke_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 9) return enif_make_badarg(env);

    DfmGpuKernel *k = NULL;
    unsigned int in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    int stream_idx = 0;
    DfmGpuInvokeMode mode;

    if (!enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->dev || !k->state_addr ||
        !enif_get_list_length(env, argv[1], &in_len) ||
        !enif_get_list_length(env, argv[2], &out_len) ||
        !enif_get_int64(env, argv[3], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_list_length(env, argv[6], &don_len) ||
        (don_len != 0 && don_len != out_len) ||
        !enif_get_int(env, argv[7], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[8])) {
        return enif_make_badarg(env);
    }

    if (enif_is_identical(argv[5], g_atoms.device)) {
        mode = DFM_GPU_MODE_DEVICE_SYNC;
    } else if (enif_is_identical(argv[5], g_atoms.device_async)) {
        mode = DFM_GPU_MODE_DEVICE_ASYNC;
    } else if (enif_is_identical(argv[5], g_atoms.host)) {
        mode = DFM_GPU_MODE_HOST;
    } else {
        return enif_make_badarg(env);
    }

    DfmGpuDevice *d = k->dev;
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    int dims_arity = 0;
    const ERL_NIF_TERM *dims_elems = NULL;
    if (!enif_get_tuple(env, argv[4], &dims_arity, &dims_elems)) {
        return enif_make_badarg(env);
    }

    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;
    unsigned int dims_n = (dims_arity > 0) ? (unsigned int)dims_arity : 1;

    size_t off_in_bufs = 0;
    size_t off_pinned = align8_sz(off_in_bufs + in_n * sizeof(DfmGpuBuf *));
    size_t off_bin_terms = align8_sz(off_pinned + in_n * sizeof(DfmGpuBacking *));
    size_t off_scalars = align8_sz(off_bin_terms + in_n * sizeof(ERL_NIF_TERM));
    size_t off_in_allocs = align8_sz(off_scalars + in_n * sizeof(uint64_t));
    size_t off_out_sizes = align8_sz(off_in_allocs + in_n * sizeof(int64_t));
    size_t off_out_allocs = align8_sz(off_out_sizes + out_n * sizeof(int64_t));
    size_t off_don_slots = align8_sz(off_out_allocs + out_n * sizeof(int64_t));
    size_t off_dims = align8_sz(off_don_slots + out_n * sizeof(int64_t));
    size_t off_in_is_bin = align8_sz(off_dims + dims_n * sizeof(int64_t));
    size_t off_in_is_scalar = align8_sz(off_in_is_bin + in_n);
    size_t off_don_est = align8_sz(off_in_is_scalar + in_n);
    size_t total_slab = align8_sz(off_don_est + out_n);

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    void *slab_mem = job ? calloc(1, total_slab) : NULL;
    ErlNifEnv *jenv = slab_mem ? enif_alloc_env() : NULL;
    if (!job || !slab_mem || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }

    uint8_t *base = (uint8_t *)slab_mem;
    DfmGpuBuf **in_bufs = (DfmGpuBuf **)(base + off_in_bufs);
    DfmGpuBacking **pinned_ins = (DfmGpuBacking **)(base + off_pinned);
    ERL_NIF_TERM *in_bin_terms = (ERL_NIF_TERM *)(base + off_bin_terms);
    uint64_t *in_scalars = (uint64_t *)(base + off_scalars);
    int64_t *in_allocs = (int64_t *)(base + off_in_allocs);
    int64_t *out_sizes = (int64_t *)(base + off_out_sizes);
    int64_t *out_allocs = (int64_t *)(base + off_out_allocs);
    int64_t *don_slots = (int64_t *)(base + off_don_slots);
    int64_t *dims_arr = (int64_t *)(base + off_dims);
    unsigned char *in_is_bin = (unsigned char *)(base + off_in_is_bin);
    unsigned char *in_is_scalar = (unsigned char *)(base + off_in_is_scalar);
    unsigned char *don_est = (unsigned char *)(base + off_don_est);

    for (unsigned int j = 0; j < out_n; j++) {
        don_slots[j] = -1;
    }

    unsigned char in_don_seen_s[DFM_STACK_IO_CAP];
    unsigned char *in_don_seen = (in_len <= DFM_STACK_IO_CAP)
        ? in_don_seen_s
        : (unsigned char *)calloc(in_n, 1);
    if (!in_don_seen) {
        enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    if (in_don_seen == in_don_seen_s) {
        memset(in_don_seen_s, 0, in_n);
    }

    ERL_NIF_TERM err_result = 0;
    int pinned_any = 0;
    int has_bin_in = 0;

    for (int i = 0; i < dims_arity; i++) {
        ErlNifSInt64 v = 0;
        if (!enif_get_int64(env, dims_elems[i], &v)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        dims_arr[i] = (int64_t)v;
    }

    /* 1. Parse inputs, outputs, and donations outside retire_lock. */
    ERL_NIF_TERM cur = argv[1], head = 0;
    int has_gpu_buf_in = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &cur)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        DfmGpuBuf *b = NULL;
        ErlNifBinary bin = {0};
        int tup_arity = 0;
        const ERL_NIF_TERM *tup_elems = NULL;
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b || b->dev != d) {
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
                goto fail;
            }
            in_bufs[i] = b;
            has_gpu_buf_in = 1;
        } else if (enif_inspect_binary(env, head, &bin)) {
            in_is_bin[i] = 1;
            has_bin_in = 1;
            in_bin_terms[i] = enif_make_copy(jenv, head);
            if (bin.size > 0) {
                in_allocs[i] = quantize_alloc_bytes(d, (int64_t)bin.size);
                if (in_allocs[i] == INT64_MAX) {
                    err_result = make_oom_error(env, 1, in_allocs[i]);
                    goto fail;
                }
            }
        } else if (enif_get_tuple(env, head, &tup_arity, &tup_elems) && tup_arity == 2 &&
                   enif_is_identical(tup_elems[0], g_atoms.scalar)) {
            ErlNifUInt64 uval = 0;
            if (!enif_get_uint64(env, tup_elems[1], &uval)) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            in_is_scalar[i] = 1;
            in_scalars[i] = (uint64_t)uval;
        } else {
            err_result = enif_make_badarg(env);
            goto fail;
        }
    }

    cur = argv[2];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        out_sizes[j] = (int64_t)sz;
        if (sz > 0) {
            out_allocs[j] = quantize_alloc_bytes(d, (int64_t)sz);
            if (out_allocs[j] == INT64_MAX) {
                err_result = make_oom_error(env, 1, out_allocs[j]);
                goto fail;
            }
        }
    }

    int has_donations = 0;
    if (don_len > 0) {
        cur = argv[6];
        for (unsigned int j = 0; j < out_len; j++) {
            ErlNifSInt64 ds = -1;
            if (!enif_get_list_cell(env, cur, &head, &cur) ||
                !enif_get_int64(env, head, &ds) ||
                ds < -1 || ds >= (ErlNifSInt64)in_len) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            if (ds >= 0) {
                if (in_don_seen[ds]) {
                    err_result = enif_make_badarg(env);
                    goto fail;
                }
                in_don_seen[ds] = 1;
                has_donations = 1;
            }
            don_slots[j] = (int64_t)ds;
        }
    }

    /* 2. Pin GPU buffer inputs in < 50 ns under retire_lock & check cross-stream causal barrier. */
    uint64_t need_sync_seq[DFM_MAX_STREAMS];
    memset(need_sync_seq, 0, sizeof(need_sync_seq));
    int any_need_sync = 0;

    if (has_gpu_buf_in) {
        int deallocated = 0;
        pthread_mutex_lock(&d->retire_lock);
        ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
        for (unsigned int i = 0; i < in_len; i++) {
            DfmGpuBuf *b = in_bufs[i];
            if (!b) continue;
            if (b->deallocated) {
                deallocated = 1;
                break;
            }
            if (b->nbytes > 0 && b->backing != NULL) {
                atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
                pinned_ins[i] = b->backing;
                pinned_any = 1;
                if (ns > 1) {
                    int32_t ws = atomic_load_explicit(&b->backing->writer_stream, memory_order_acquire);
                    uint64_t wseq = atomic_load_explicit(&b->backing->writer_seq, memory_order_acquire);
                    if (ws >= 0 && ws < ns && ws != stream_idx &&
                        wseq > atomic_load_explicit(&d->streams[ws]->completed_seq, memory_order_acquire)) {
                        if (wseq > need_sync_seq[ws]) {
                            need_sync_seq[ws] = wseq;
                            any_need_sync = 1;
                        }
                    }
                }
            }
        }
        if (!deallocated && has_donations && mode != DFM_GPU_MODE_HOST) {
            for (unsigned int j = 0; j < out_len; j++) {
                int64_t ds = don_slots[j];
                if (ds < 0 || out_sizes[j] == 0) continue;
                DfmGpuBuf *b = in_bufs[ds];
                if (b != NULL && !b->deallocated && b->backing != NULL &&
                    backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                    atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2) {
                    don_est[j] = 1;
                    if (ns > 1) {
                        for (int t = 0; t < ns; t++) {
                            if (t == stream_idx) continue;
                            uint64_t useq = atomic_load_explicit(&b->backing->used_seq[t], memory_order_acquire);
                            if (useq > atomic_load_explicit(&d->streams[t]->completed_seq, memory_order_acquire)) {
                                if (useq > need_sync_seq[t]) {
                                    need_sync_seq[t] = useq;
                                    any_need_sync = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
        if (deallocated) {
            err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
            goto fail;
        }
        if (any_need_sync) {
            ERL_NIF_TERM sync_list = enif_make_list(env, 0);
            for (int t = ns - 1; t >= 0; t--) {
                if (need_sync_seq[t] > 0) {
                    ERL_NIF_TERM pair = enif_make_tuple2(
                        env, enif_make_int(env, t), enif_make_uint64(env, need_sync_seq[t])
                    );
                    sync_list = enif_make_list_cell(env, pair, sync_list);
                }
            }
            err_result = enif_make_tuple2(env, g_atoms.need_sync, sync_list);
            goto fail;
        }
    }

    /* 3. Fast hard-OOM preflight using pre-quantized sizes. */
    int64_t io_needed = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_bin[i] && in_allocs[i] > 0) io_needed = add_sat_i64(io_needed, in_allocs[i]);
    }
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_allocs[j] > 0 && !don_est[j]) io_needed = add_sat_i64(io_needed, out_allocs[j]);
    }
    int64_t q_scratch = (scratch_bytes > 0) ? quantize_alloc_bytes(d, (int64_t)scratch_bytes) : 0;
    int64_t hard_needed = add_sat_i64(io_needed, q_scratch);
    if (q_scratch == INT64_MAX || hard_needed == INT64_MAX) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }
    int64_t cur_scratch = atomic_load_explicit(&d->streams[stream_idx]->scratch_bytes_atomic, memory_order_relaxed);
    int64_t retry_needed = (q_scratch > cur_scratch) ? add_sat_i64(io_needed, q_scratch - cur_scratch) : io_needed;
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && hard_needed > mem_limit) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }

    if (in_don_seen != in_don_seen_s) free(in_don_seen);

    /* 4. Pin ERTS resources for worker lifetime OUTSIDE all mutexes and enqueue job. */
    enif_keep_resource(d);
    enif_keep_resource(k);
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_keep_resource(in_bufs[i]);
        }
    }

    job->kind = DFM_JOB_INVOKE;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[8]);
    job->has_bin_in = has_bin_in;

    job->u.invoke.kernel = k;
    job->u.invoke.mode = mode;
    job->u.invoke.scratch_bytes = (int64_t)scratch_bytes;
    job->u.invoke.q_scratch = q_scratch;
    job->u.invoke.hard_needed = hard_needed;
    job->u.invoke.retry_needed = retry_needed;
    job->u.invoke.in_len = in_len;
    job->u.invoke.out_len = out_len;
    job->u.invoke.num_dims = (int64_t)dims_arity;
    job->u.invoke.has_donations = has_donations;
    job->u.invoke.pinned_any = pinned_any;
    job->u.invoke.slab_mem = slab_mem;
    job->u.invoke.in_bufs = in_bufs;
    job->u.invoke.pinned_ins = pinned_ins;
    job->u.invoke.in_bin_terms = in_bin_terms;
    job->u.invoke.in_is_bin = in_is_bin;
    job->u.invoke.in_is_scalar = in_is_scalar;
    job->u.invoke.in_scalars = in_scalars;
    job->u.invoke.in_allocs = in_allocs;
    job->u.invoke.out_sizes = out_sizes;
    job->u.invoke.out_allocs = out_allocs;
    job->u.invoke.don_slots = don_slots;
    job->u.invoke.don_est = don_est;
    job->u.invoke.dims = (dims_arity > 0) ? dims_arr : NULL;

    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);

fail:
    if (pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }
    if (in_don_seen != in_don_seen_s) free(in_don_seen);
    enif_free_env(jenv);
    free(slab_mem);
    free(job);
    return err_result;
}

static ERL_NIF_TERM nif_gpu_metal4_bridge_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argv;
    if (argc != 0) return enif_make_badarg(env);
    DfmRtState *rt_state = get_rt();
    DfmM4Info info;
    memset(&info, 0, sizeof(info));
    dfm_m4_call_global_info(&rt_state->m4_counters, &info);

    pthread_mutex_lock(&rt_state->lock);
    int ctx_state = rt_state->m4_ctx_state;
    int fast_nax = rt_state->m4_fast_nax_ok;
    int staged_w4 = rt_state->m4_staged_w4_ok;
    int prefill_nax = rt_state->m4_prefill_nax_ok;
    char ctx_reason[128];
    snprintf(ctx_reason, sizeof(ctx_reason), "%s", rt_state->m4_ctx_reason);
    pthread_mutex_unlock(&rt_state->lock);

    if (ctx_state == 1) {
        info.context_ready = 1;
        info.fast_nax_ok = fast_nax;
        info.staged_w4_ok = staged_w4;
        info.prefill_nax_ok = prefill_nax;
    } else if (ctx_state == -1) {
        info.enabled = 0;
        info.context_ready = 0;
        info.fast_nax_ok = 0;
        info.staged_w4_ok = 0;
        info.prefill_nax_ok = 0;
        if (ctx_reason[0] != '\0') {
            snprintf(info.reason, sizeof(info.reason), "%s", ctx_reason);
        }
    }

    ERL_NIF_TERM keys[] = {
        g_atoms.k_compiled,
        g_atoms.k_available,
        g_atoms.k_enabled,
        g_atoms.k_apple10_nax,
        g_atoms.k_context_ready,
        g_atoms.k_fast_nax_ok,
        g_atoms.k_staged_w4_ok,
        g_atoms.k_prefill_nax_ok,
        g_atoms.k_bridge_abi,
        g_atoms.k_kernel_count,
        g_atoms.k_metallib_bytes,
        g_atoms.k_exec_count,
        g_atoms.k_fallback_count,
        g_atoms.k_dispatch_count,
        g_atoms.k_cb_commit_count,
        g_atoms.k_queue_switch_count,
        g_atoms.k_gpu_time_ns,
        g_atoms.k_host_encode_ns,
        g_atoms.k_device_name,
        g_atoms.k_reason
    };
    ERL_NIF_TERM vals[] = {
        info.compiled ? g_atoms.true_atom : g_atoms.false_atom,
        info.available ? g_atoms.true_atom : g_atoms.false_atom,
        info.enabled ? g_atoms.true_atom : g_atoms.false_atom,
        info.apple10_nax ? g_atoms.true_atom : g_atoms.false_atom,
        info.context_ready ? g_atoms.true_atom : g_atoms.false_atom,
        info.fast_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.staged_w4_ok ? g_atoms.true_atom : g_atoms.false_atom,
        info.prefill_nax_ok ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_uint(env, info.bridge_abi),
        enif_make_uint(env, info.kernel_count),
        enif_make_uint64(env, info.metallib_bytes),
        enif_make_uint64(env, info.exec_count),
        enif_make_uint64(env, info.fallback_count),
        enif_make_uint64(env, info.dispatch_count),
        enif_make_uint64(env, info.cb_commit_count),
        enif_make_uint64(env, info.queue_switch_count),
        enif_make_uint64(env, info.gpu_time_ns),
        enif_make_uint64(env, info.host_encode_ns),
        make_cstr_binary(env, info.device_name),
        make_cstr_binary(env, info.reason)
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct Metal 4 bridge info map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_reset_metal4_stream_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int stream_idx = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int(env, argv[1], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(d);
    job->kind = DFM_JOB_RESET_M4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);
}

/*
 * Normal-scheduler (< 2 us) async native Metal 4 POD plan execution:
 *   gpu_exec_metal4_async(gpu_ctx, plan_bin, inputs, out_sizes, scratch_bytes, mode, donations, stream_idx, ref)
 */
static ERL_NIF_TERM nif_gpu_exec_metal4_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 9) return enif_make_badarg(env);

    DfmGpuDevice *d = NULL;
    ErlNifBinary plan_bin = {0};
    unsigned int in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    int stream_idx = 0;
    DfmGpuInvokeMode mode;

    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_inspect_binary(env, argv[1], &plan_bin) ||
        !enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len) ||
        !enif_get_int64(env, argv[4], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_list_length(env, argv[6], &don_len) ||
        (don_len != 0 && don_len != out_len) ||
        !enif_get_int(env, argv[7], &stream_idx) || stream_idx < 0 ||
        !enif_is_ref(env, argv[8])) {
        return enif_make_badarg(env);
    }

    if (enif_is_identical(argv[5], g_atoms.device)) {
        mode = DFM_GPU_MODE_DEVICE_SYNC;
    } else if (enif_is_identical(argv[5], g_atoms.device_async)) {
        mode = DFM_GPU_MODE_DEVICE_ASYNC;
    } else if (enif_is_identical(argv[5], g_atoms.host)) {
        mode = DFM_GPU_MODE_HOST;
    } else {
        return enif_make_badarg(env);
    }

    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    if (stream_idx >= ns || !d->streams[stream_idx]) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_stream);
    }

    if (d->m4_ctx == NULL || !d->supports_host_wrap || !g_dfm_priv.pinned) {
        dfm_m4_call_record_fallback();
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
    }
    if (plan_bin.size < sizeof(DfmM4PlanHdr)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_bounds_error);
    }

    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    size_t off_in_bufs = 0;
    size_t off_pinned = align8_sz(off_in_bufs + in_n * sizeof(DfmGpuBuf *));
    size_t off_bin_terms = align8_sz(off_pinned + in_n * sizeof(DfmGpuBacking *));
    size_t off_in_allocs = align8_sz(off_bin_terms + in_n * sizeof(ERL_NIF_TERM));
    size_t off_out_sizes = align8_sz(off_in_allocs + in_n * sizeof(int64_t));
    size_t off_out_allocs = align8_sz(off_out_sizes + out_n * sizeof(int64_t));
    size_t off_don_slots = align8_sz(off_out_allocs + out_n * sizeof(int64_t));
    size_t off_in_is_bin = align8_sz(off_don_slots + out_n * sizeof(int64_t));
    size_t off_don_est = align8_sz(off_in_is_bin + in_n);
    size_t total_slab = align8_sz(off_don_est + out_n);

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    void *slab_mem = job ? calloc(1, total_slab) : NULL;
    ErlNifEnv *jenv = slab_mem ? enif_alloc_env() : NULL;
    if (!job || !slab_mem || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }

    uint8_t *base = (uint8_t *)slab_mem;
    DfmGpuBuf **in_bufs = (DfmGpuBuf **)(base + off_in_bufs);
    DfmGpuBacking **pinned_ins = (DfmGpuBacking **)(base + off_pinned);
    ERL_NIF_TERM *in_bin_terms = (ERL_NIF_TERM *)(base + off_bin_terms);
    int64_t *in_allocs = (int64_t *)(base + off_in_allocs);
    int64_t *out_sizes = (int64_t *)(base + off_out_sizes);
    int64_t *out_allocs = (int64_t *)(base + off_out_allocs);
    int64_t *don_slots = (int64_t *)(base + off_don_slots);
    unsigned char *in_is_bin = (unsigned char *)(base + off_in_is_bin);
    unsigned char *don_est = (unsigned char *)(base + off_don_est);

    for (unsigned int j = 0; j < out_n; j++) {
        don_slots[j] = -1;
    }

    unsigned char in_don_seen_s[DFM_STACK_IO_CAP];
    unsigned char *in_don_seen = (in_len <= DFM_STACK_IO_CAP)
        ? in_don_seen_s
        : (unsigned char *)calloc(in_n, 1);
    if (!in_don_seen) {
        enif_free_env(jenv);
        free(slab_mem);
        free(job);
        return make_error_binary(env, "out of memory");
    }
    if (in_don_seen == in_don_seen_s) {
        memset(in_don_seen_s, 0, in_n);
    }

    ERL_NIF_TERM err_result = 0;
    int pinned_any = 0;
    int has_bin_in = 1; /* plan_term always lives in job->env -> use separate msg_env */

    ERL_NIF_TERM cur = argv[2], head = 0;
    int has_gpu_buf_in = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &cur)) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        DfmGpuBuf *b = NULL;
        ErlNifBinary bin = {0};
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b || b->dev != d) {
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
                goto fail;
            }
            in_bufs[i] = b;
            has_gpu_buf_in = 1;
        } else if (enif_inspect_binary(env, head, &bin)) {
            in_is_bin[i] = 1;
            in_bin_terms[i] = enif_make_copy(jenv, head);
            if (bin.size > 0) {
                in_allocs[i] = quantize_alloc_bytes(d, (int64_t)bin.size);
                if (in_allocs[i] == INT64_MAX) {
                    err_result = make_oom_error(env, 1, in_allocs[i]);
                    goto fail;
                }
            }
        } else {
            int tup_arity = 0;
            const ERL_NIF_TERM *tup_elems = NULL;
            if (enif_get_tuple(env, head, &tup_arity, &tup_elems) && tup_arity == 2 &&
                enif_is_identical(tup_elems[0], g_atoms.scalar)) {
                dfm_m4_call_record_fallback();
                err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
                goto fail;
            }
            err_result = enif_make_badarg(env);
            goto fail;
        }
    }

    cur = argv[3];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            err_result = enif_make_badarg(env);
            goto fail;
        }
        out_sizes[j] = (int64_t)sz;
        if (sz > 0) {
            out_allocs[j] = quantize_alloc_bytes(d, (int64_t)sz);
            if (out_allocs[j] == INT64_MAX) {
                err_result = make_oom_error(env, 1, out_allocs[j]);
                goto fail;
            }
        }
    }

    int has_donations = 0;
    if (don_len > 0) {
        cur = argv[6];
        for (unsigned int j = 0; j < out_len; j++) {
            ErlNifSInt64 ds = -1;
            if (!enif_get_list_cell(env, cur, &head, &cur) ||
                !enif_get_int64(env, head, &ds) ||
                ds < -1 || ds >= (ErlNifSInt64)in_len) {
                err_result = enif_make_badarg(env);
                goto fail;
            }
            if (ds >= 0) {
                if (in_don_seen[ds]) {
                    err_result = enif_make_badarg(env);
                    goto fail;
                }
                in_don_seen[ds] = 1;
                has_donations = 1;
            }
            don_slots[j] = (int64_t)ds;
        }
    }

    uint64_t need_sync_seq[DFM_MAX_STREAMS];
    memset(need_sync_seq, 0, sizeof(need_sync_seq));
    int any_need_sync = 0;

    if (has_gpu_buf_in) {
        int deallocated = 0;
        int foreign_unsupported = 0;
        pthread_mutex_lock(&d->retire_lock);
        ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
        for (unsigned int i = 0; i < in_len; i++) {
            DfmGpuBuf *b = in_bufs[i];
            if (!b) continue;
            if (b->deallocated) {
                deallocated = 1;
                break;
            }
            if (b->nbytes > 0 && b->backing != NULL) {
                if (b->backing->origin != DFM_BACKING_OWNED || b->backing->host_mem == NULL) {
                    foreign_unsupported = 1;
                    break;
                }
                atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
                pinned_ins[i] = b->backing;
                pinned_any = 1;
                if (ns > 1) {
                    int32_t ws = atomic_load_explicit(&b->backing->writer_stream, memory_order_acquire);
                    uint64_t wseq = atomic_load_explicit(&b->backing->writer_seq, memory_order_acquire);
                    if (ws >= 0 && ws < ns && ws != stream_idx &&
                        wseq > atomic_load_explicit(&d->streams[ws]->completed_seq, memory_order_acquire)) {
                        if (wseq > need_sync_seq[ws]) {
                            need_sync_seq[ws] = wseq;
                            any_need_sync = 1;
                        }
                    }
                }
            }
        }
        if (!deallocated && !foreign_unsupported && has_donations && mode != DFM_GPU_MODE_HOST) {
            for (unsigned int j = 0; j < out_len; j++) {
                int64_t ds = don_slots[j];
                if (ds < 0 || out_sizes[j] == 0) continue;
                DfmGpuBuf *b = in_bufs[ds];
                if (b != NULL && !b->deallocated && b->backing != NULL &&
                    b->backing->origin == DFM_BACKING_OWNED &&
                    backing_can_donate(b->backing, b->nbytes, out_sizes[j], out_allocs[j]) &&
                    atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2) {
                    don_est[j] = 1;
                    if (ns > 1) {
                        for (int t = 0; t < ns; t++) {
                            if (t == stream_idx) continue;
                            uint64_t useq = atomic_load_explicit(&b->backing->used_seq[t], memory_order_acquire);
                            if (useq > atomic_load_explicit(&d->streams[t]->completed_seq, memory_order_acquire)) {
                                if (useq > need_sync_seq[t]) {
                                    need_sync_seq[t] = useq;
                                    any_need_sync = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
        if (deallocated) {
            err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
            goto fail;
        }
        if (foreign_unsupported) {
            dfm_m4_call_record_fallback();
            err_result = enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unsupported);
            goto fail;
        }
        if (any_need_sync) {
            ERL_NIF_TERM sync_list = enif_make_list(env, 0);
            for (int t = ns - 1; t >= 0; t--) {
                if (need_sync_seq[t] > 0) {
                    ERL_NIF_TERM pair = enif_make_tuple2(
                        env, enif_make_int(env, t), enif_make_uint64(env, need_sync_seq[t])
                    );
                    sync_list = enif_make_list_cell(env, pair, sync_list);
                }
            }
            err_result = enif_make_tuple2(env, g_atoms.need_sync, sync_list);
            goto fail;
        }
    }

    int64_t io_needed = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_is_bin[i] && in_allocs[i] > 0) io_needed = add_sat_i64(io_needed, in_allocs[i]);
    }
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_allocs[j] > 0 && !don_est[j]) io_needed = add_sat_i64(io_needed, out_allocs[j]);
    }
    int64_t q_scratch = (scratch_bytes > 0) ? quantize_alloc_bytes(d, (int64_t)scratch_bytes) : 0;
    int64_t hard_needed = add_sat_i64(io_needed, q_scratch);
    if (q_scratch == INT64_MAX || hard_needed == INT64_MAX) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }
    int64_t cur_scratch = atomic_load_explicit(&d->streams[stream_idx]->scratch_bytes_atomic, memory_order_relaxed);
    int64_t retry_needed = (q_scratch > cur_scratch) ? add_sat_i64(io_needed, q_scratch - cur_scratch) : io_needed;
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && hard_needed > mem_limit) {
        err_result = make_oom_error(env, 1, hard_needed);
        goto fail;
    }

    if (in_don_seen != in_don_seen_s) free(in_don_seen);

    enif_keep_resource(d);
    for (unsigned int i = 0; i < in_len; i++) {
        if (in_bufs[i] != NULL) {
            enif_keep_resource(in_bufs[i]);
        }
    }

    job->kind = DFM_JOB_METAL4;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[8]);
    job->has_bin_in = has_bin_in;

    job->u.invoke.kernel = NULL;
    job->u.invoke.plan_term = enif_make_copy(jenv, argv[1]);
    job->u.invoke.mode = mode;
    job->u.invoke.scratch_bytes = (int64_t)scratch_bytes;
    job->u.invoke.q_scratch = q_scratch;
    job->u.invoke.hard_needed = hard_needed;
    job->u.invoke.retry_needed = retry_needed;
    job->u.invoke.in_len = in_len;
    job->u.invoke.out_len = out_len;
    job->u.invoke.num_dims = 0;
    job->u.invoke.has_donations = has_donations;
    job->u.invoke.pinned_any = pinned_any;
    job->u.invoke.slab_mem = slab_mem;
    job->u.invoke.in_bufs = in_bufs;
    job->u.invoke.pinned_ins = pinned_ins;
    job->u.invoke.in_bin_terms = in_bin_terms;
    job->u.invoke.in_is_bin = in_is_bin;
    job->u.invoke.in_is_scalar = NULL;
    job->u.invoke.in_scalars = NULL;
    job->u.invoke.in_allocs = in_allocs;
    job->u.invoke.out_sizes = out_sizes;
    job->u.invoke.out_allocs = out_allocs;
    job->u.invoke.don_slots = don_slots;
    job->u.invoke.don_est = don_est;
    job->u.invoke.dims = NULL;

    return dfm_gpu_submit_job(env, d->streams[stream_idx], job);

fail:
    if (pinned_any) {
        pthread_mutex_lock(&d->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(d, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&d->retire_lock);
    }
    if (in_don_seen != in_don_seen_s) free(in_don_seen);
    enif_free_env(jenv);
    free(slab_mem);
    free(job);
    return err_result;
}

/* ---------------- External Pointer, Pinned Staging, & DLPack NIFs ---------------- */

static int parse_bool_term(ERL_NIF_TERM term, int *out) {
    if (enif_is_identical(term, g_atoms.true_atom)) {
        *out = 1;
        return 1;
    }
    if (enif_is_identical(term, g_atoms.false_atom)) {
        *out = 0;
        return 1;
    }
    return 0;
}

static int dlpack_capsule_begin_read(DfmDlpackCapsule *cap) {
    uint32_t cur = atomic_load_explicit(&cap->state, memory_order_acquire);
    while ((cur & (DFM_CAP_CLAIMED_BIT | DFM_CAP_WRITER_WAIT)) == 0u && cur < (1u << 29)) {
        if (atomic_compare_exchange_weak_explicit(
                &cap->state, &cur, cur + 1u,
                memory_order_acq_rel, memory_order_acquire)) {
            return 1;
        }
    }
    return 0;
}

static void dlpack_capsule_end_read(DfmDlpackCapsule *cap) {
    atomic_fetch_sub_explicit(&cap->state, 1u, memory_order_release);
}

/*
 * Starvation-free single-winner capsule claim:
 * - Fast path (0 active readers): CAS 0u -> target_state.
 * - Active readers (> 0): atomically set DFM_CAP_WRITER_WAIT to block new readers
 *   and competing writers, wait for existing readers to finish, then CAS to target_state.
 */
static int dlpack_capsule_try_claim(DfmDlpackCapsule *cap, uint32_t target_state) {
    uint32_t cur = atomic_load_explicit(&cap->state, memory_order_acquire);
    for (;;) {
        if ((cur & (DFM_CAP_CLAIMED_BIT | DFM_CAP_WRITER_WAIT)) != 0u) {
            return 0;
        }
        if (cur == 0u) {
            if (atomic_compare_exchange_weak_explicit(
                    &cap->state, &cur, target_state,
                    memory_order_acq_rel, memory_order_acquire)) {
                return 1;
            }
            continue;
        }
        if (atomic_compare_exchange_weak_explicit(
                &cap->state, &cur, cur | DFM_CAP_WRITER_WAIT,
                memory_order_acq_rel, memory_order_acquire)) {
            unsigned int spins = 0;
            for (;;) {
                uint32_t expected = DFM_CAP_WRITER_WAIT;
                if (atomic_compare_exchange_weak_explicit(
                        &cap->state, &expected, target_state,
                        memory_order_acq_rel, memory_order_acquire)) {
                    return 1;
                }
                if (++spins < 64u) {
                    dfm_cpu_pause();
                } else {
                    sched_yield();
                }
            }
        }
    }
}

/* gpu_is_unified(gpu_ctx): lock-free read of context unified-memory flag. */
static ERL_NIF_TERM nif_gpu_is_unified(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    return d->unified_mem ? g_atoms.true_atom : g_atoms.false_atom;
}

/* gpu_supports_host_wrap(gpu_ctx): lock-free read of immutable host-pointer wrapping flag. */
static ERL_NIF_TERM nif_gpu_supports_host_wrap(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d) {
        return enif_make_badarg(env);
    }
    return d->supports_host_wrap ? g_atoms.true_atom : g_atoms.false_atom;
}

/* gpu_to_pointer_async(gpu_buf, sync_bool, ref) */
static ERL_NIF_TERM nif_gpu_to_pointer_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    int do_sync = 1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->dev ||
        !parse_bool_term(argv[1], &do_sync) || !enif_is_ref(env, argv[2])) {
        return enif_make_badarg(env);
    }

    DfmGpuDevice *d = b->dev;
    pthread_mutex_lock(&d->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&d->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }
    if (b->nbytes == 0 || bk == NULL) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        if (!d->supports_host_wrap && strcmp(d->device_api, "metal") == 0) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
        }
        return enif_make_tuple3(env, g_atoms.ok, enif_make_uint64(env, 0), enif_make_uint64(env, 0));
    }

    if (bk->host_mem == NULL && strcmp(d->device_api, "metal") == 0) {
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
    }

    int32_t ws = atomic_load_explicit(&bk->writer_stream, memory_order_acquire);
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    int32_t target_stream = (ws >= 0 && ws < ns) ? ws : 0;
    uint64_t wseq = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&bk->writer_seq, memory_order_acquire)
        : 0;
    uint64_t comp = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&d->streams[target_stream]->completed_seq, memory_order_acquire)
        : 0;

    if (ws >= 0 && ws < ns && dfm_stream_seq_is_faulted(d, d->streams[target_stream], wseq)) {
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, -DFM_M4_E_GPU));
    }

    /* Fast path on normal scheduler for unified memory when already synced (or non-M4 sync: false). */
    if (bk->host_mem != NULL) {
        int already_comp = (ws < 0) || (ws < ns && wseq <= comp);
        int can_fast_nosync = (!do_sync) && (d->m4_ctx == NULL);
        if (already_comp || can_fast_nosync) {
            uint64_t addr = (uint64_t)(uintptr_t)bk->host_mem;
            int64_t nbytes = b->nbytes;
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
            return enif_make_tuple3(
                env, g_atoms.ok, enif_make_uint64(env, addr), enif_make_uint64(env, (uint64_t)nbytes)
            );
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_TO_POINTER;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[2]);
    job->u.to_ptr.backing = bk;
    job->u.to_ptr.nbytes = b->nbytes;
    job->u.to_ptr.do_sync = do_sync;
    return dfm_gpu_submit_job(env, d->streams[target_stream], job);
}

/* gpu_from_pointer_async(gpu_ctx, addr_u64, nbytes_i64, writable_bool, copy_if_unaligned_bool, ref) */
static ERL_NIF_TERM nif_gpu_from_pointer_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 6) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifUInt64 addr = 0;
    ErlNifSInt64 nbytes = 0;
    int writable = 0, copy_if_unaligned = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_get_uint64(env, argv[1], &addr) ||
        !enif_get_int64(env, argv[2], &nbytes) || nbytes < 0 ||
        !parse_bool_term(argv[3], &writable) ||
        !parse_bool_term(argv[4], &copy_if_unaligned) ||
        !enif_is_ref(env, argv[5])) {
        return enif_make_badarg(env);
    }

    if (!d->supports_host_wrap && strcmp(d->device_api, "metal") == 0) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal_discrete_pointer_unsupported);
    }

    if (nbytes == 0) {
        DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
        if (!b) return make_error_binary(env, "out of memory");
        enif_keep_resource(d);
        b->dev = d;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 0;
        ERL_NIF_TERM term = enif_make_resource(env, b);
        enif_release_resource(b);
        return enif_make_tuple2(env, g_atoms.ok, term);
    }

    if (addr == 0 || (uint64_t)nbytes > UINT64_MAX - (uint64_t)addr) {
        return enif_make_badarg(env);
    }

    if (d->supports_host_wrap) {
        int aligned = (d->page_size <= 1) || (((uint64_t)addr % (uint64_t)d->page_size) == 0);
        if (!aligned && !copy_if_unaligned) {
            return make_error_tagged(env, g_atoms.unaligned_pointer, enif_make_int64(env, d->page_size));
        }
        if (!aligned && copy_if_unaligned) {
            int64_t ab = quantize_alloc_bytes(d, (int64_t)nbytes);
            int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
            if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
                return make_oom_error(env, 1, ab);
            }
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_FROM_POINTER;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[5]);
    job->u.from_ptr.addr = (uint64_t)addr;
    job->u.from_ptr.nbytes = (int64_t)nbytes;
    job->u.from_ptr.writable = writable;
    job->u.from_ptr.copy_if_unaligned = copy_if_unaligned;
    return dfm_gpu_submit_job(env, d->streams[0], job);
}

/* gpu_set_pinned_staging(gpu_ctx, threshold_bytes, chunk_bytes): -1 = unchanged, 0 threshold = disabled. */
static ERL_NIF_TERM nif_gpu_set_pinned_staging(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifSInt64 thresh = -1, chunk = -1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_get_int64(env, argv[1], &thresh) || thresh < -1 ||
        !enif_get_int64(env, argv[2], &chunk) || chunk < -1) {
        return enif_make_badarg(env);
    }
    if (chunk >= 0 && (chunk < DFM_PINNED_STAGING_MIN_CHUNK || chunk > DFM_PINNED_STAGING_MAX_CHUNK)) {
        return enif_make_badarg(env);
    }
    if (thresh >= 0) {
        atomic_store_explicit(&d->pinned_staging_threshold, (int64_t)thresh, memory_order_relaxed);
    }
    if (chunk >= 0) {
        atomic_store_explicit(&d->pinned_staging_chunk_bytes, (int64_t)chunk, memory_order_relaxed);
    }
    return g_atoms.ok;
}

/* dlpack_from_cpu_binary(binary, type_code, bits, shape_tuple, versioned_bool) */
static ERL_NIF_TERM nif_dlpack_from_cpu_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 5) return enif_make_badarg(env);
    ErlNifBinary bin;
    unsigned int type_code = 0, bits = 0;
    int versioned = 0;
    if (!enif_inspect_binary(env, argv[0], &bin) ||
        !enif_get_uint(env, argv[1], &type_code) || type_code > 255u ||
        !enif_get_uint(env, argv[2], &bits) || bits > 255u ||
        !parse_bool_term(argv[4], &versioned)) {
        return enif_make_badarg(env);
    }

    DLDataType dt = { (uint8_t)type_code, (uint8_t)bits, 1u };
    int64_t elem_bytes = 0;
    if (!dlpack_dtype_elem_bytes(dt, &elem_bytes)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.unsupported_dtype);
    }

    int32_t ndim = 0;
    int64_t shape[DFM_DLPACK_MAX_NDIM];
    int64_t total_bytes = 0;
    if (!parse_shape_tuple_checked(env, argv[3], elem_bytes, &ndim, shape, &total_bytes) ||
        (uint64_t)total_bytes != (uint64_t)bin.size) {
        return enif_make_badarg(env);
    }

    if (total_bytes == 0) {
        void *ex = dfm_dl_alloc_export(
            versioned, DFM_DL_EXPORT_EMPTY, NULL, NULL, NULL, NULL,
            kDLCPU, 0, ndim, shape, (uint8_t)type_code, (uint8_t)bits,
            0, DLPACK_FLAG_BITMASK_READ_ONLY
        );
        if (!ex) return make_error_binary(env, "out of memory");
        return dfm_dl_wrap_capsule(env, ex, versioned);
    }

    ErlNifEnv *pin_env = enif_alloc_env();
    if (!pin_env) return make_error_binary(env, "out of memory");
    ERL_NIF_TERM pinned_term = enif_make_copy(pin_env, argv[0]);
    ErlNifBinary pinned_bin;
    if (!enif_inspect_binary(pin_env, pinned_term, &pinned_bin) ||
        (uint64_t)pinned_bin.size != (uint64_t)total_bytes || pinned_bin.data == NULL) {
        enif_free_env(pin_env);
        return make_error_binary(env, "failed to pin CPU binary for DLPack export");
    }

    void *ex = dfm_dl_alloc_export(
        versioned, DFM_DL_EXPORT_CPU, pin_env, NULL, NULL, (void *)pinned_bin.data,
        kDLCPU, 0, ndim, shape, (uint8_t)type_code, (uint8_t)bits,
        total_bytes, DLPACK_FLAG_BITMASK_READ_ONLY
    );
    if (!ex) {
        enif_free_env(pin_env);
        return make_error_binary(env, "out of memory");
    }
    return dfm_dl_wrap_capsule(env, ex, versioned);
}

/* dlpack_from_gpu_async(gpu_buf, type_code, bits, shape_tuple, sync_bool, versioned_bool, ref) */
static ERL_NIF_TERM nif_dlpack_from_gpu_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 7) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    unsigned int type_code = 0, bits = 0;
    int do_sync = 1, versioned = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->dev ||
        !enif_get_uint(env, argv[1], &type_code) || type_code > 255u ||
        !enif_get_uint(env, argv[2], &bits) || bits > 255u ||
        !parse_bool_term(argv[4], &do_sync) ||
        !parse_bool_term(argv[5], &versioned) ||
        !enif_is_ref(env, argv[6])) {
        return enif_make_badarg(env);
    }

    DLDataType dt = { (uint8_t)type_code, (uint8_t)bits, 1u };
    int64_t elem_bytes = 0;
    if (!dlpack_dtype_elem_bytes(dt, &elem_bytes)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.unsupported_dtype);
    }

    int32_t ndim = 0;
    int64_t shape[DFM_DLPACK_MAX_NDIM];
    int64_t total_bytes = 0;
    if (!parse_shape_tuple_checked(env, argv[3], elem_bytes, &ndim, shape, &total_bytes)) {
        return enif_make_badarg(env);
    }

    DfmGpuDevice *d = b->dev;
    pthread_mutex_lock(&d->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&d->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }
    if (total_bytes != b->nbytes) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        return enif_make_badarg(env);
    }

    if (!d->supports_host_wrap && strcmp(d->device_api, "metal") == 0) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal_discrete_dlpack_unsupported);
    }

    if (total_bytes == 0 || bk == NULL) {
        if (bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        int32_t dl_dev_type = kDLCPU;
        int32_t dl_dev_id = 0;
        if (!d->supports_host_wrap) {
            if (strcmp(d->device_api, "cuda") == 0) {
                dl_dev_type = kDLCUDA;
                dl_dev_id = d->device_id;
            } else if (strcmp(d->device_api, "hip") == 0) {
                dl_dev_type = kDLROCM;
                dl_dev_id = d->device_id;
            } else {
                return enif_make_tuple2(env, g_atoms.error, g_atoms.unsupported_device);
            }
        }
        void *ex = dfm_dl_alloc_export(
            versioned, DFM_DL_EXPORT_EMPTY, NULL, NULL, NULL, NULL,
            dl_dev_type, dl_dev_id, ndim, shape, (uint8_t)type_code, (uint8_t)bits,
            0, DLPACK_FLAG_BITMASK_READ_ONLY
        );
        if (!ex) return make_error_binary(env, "out of memory");
        return dfm_dl_wrap_capsule(env, ex, versioned);
    }

    int32_t ws = atomic_load_explicit(&bk->writer_stream, memory_order_acquire);
    int ns = atomic_load_explicit(&d->num_streams, memory_order_acquire);
    int32_t target_stream = (ws >= 0 && ws < ns) ? ws : 0;
    uint64_t wseq = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&bk->writer_seq, memory_order_acquire)
        : 0;
    uint64_t comp = (ws >= 0 && ws < ns)
        ? atomic_load_explicit(&d->streams[target_stream]->completed_seq, memory_order_acquire)
        : 0;

    if (ws >= 0 && ws < ns && dfm_stream_seq_is_faulted(d, d->streams[target_stream], wseq)) {
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, -DFM_M4_E_GPU));
    }

    /* Fast path on normal scheduler for unified memory when already synced (or non-M4 sync: false). */
    if (bk->host_mem != NULL) {
        int already_comp = (ws < 0) || (ws < ns && wseq <= comp);
        int can_fast_nosync = (!do_sync) && (d->m4_ctx == NULL);
        if (already_comp || can_fast_nosync) {
            /* Immutable Elixir tensors always export read-only in DLPack v1.0. */
            uint64_t v1_flags = DLPACK_FLAG_BITMASK_READ_ONLY;
            void *ex = dfm_dl_alloc_export(
                versioned, DFM_DL_EXPORT_GPU, NULL, d, bk, bk->host_mem,
                kDLCPU, 0, ndim, shape, (uint8_t)type_code, (uint8_t)bits,
                total_bytes, v1_flags
            );
            if (!ex) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
                return make_error_binary(env, "out of memory");
            }
            enif_keep_resource(d);
            return dfm_dl_wrap_capsule(env, ex, versioned);
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        pthread_mutex_lock(&d->retire_lock);
        backing_unref_locked(d, bk);
        pthread_mutex_unlock(&d->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_TO_DLPACK;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[6]);
    job->u.to_dlpack.backing = bk;
    job->u.to_dlpack.nbytes = total_bytes;
    job->u.to_dlpack.do_sync = do_sync;
    job->u.to_dlpack.versioned = versioned;
    job->u.to_dlpack.type_code = (uint8_t)type_code;
    job->u.to_dlpack.bits = (uint8_t)bits;
    job->u.to_dlpack.ndim = ndim;
    if (ndim > 0) {
        memcpy(job->u.to_dlpack.shape, shape, (size_t)ndim * sizeof(int64_t));
    }
    return dfm_gpu_submit_job(env, d->streams[target_stream], job);
}

static ERL_NIF_TERM nif_dlpack_capsule_address(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmDlpackCapsule *cap = NULL;
    if (!enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) || !cap) {
        return enif_make_badarg(env);
    }
    if (!dlpack_capsule_begin_read(cap)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
    }
    uint64_t addr = (uint64_t)(uintptr_t)cap->ptr;
    dlpack_capsule_end_read(cap);
    if (addr == 0) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
    }
    return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, addr));
}

static ERL_NIF_TERM nif_dlpack_capsule_take(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmDlpackCapsule *cap = NULL;
    if (!enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) || !cap) {
        return enif_make_badarg(env);
    }
    if (!dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
    }
    uint64_t addr = (uint64_t)(uintptr_t)cap->ptr;
    cap->ptr = NULL;
    atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
    return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, addr));
}

static ERL_NIF_TERM nif_dlpack_capsule_mark_consumed(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmDlpackCapsule *cap = NULL;
    if (!enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) || !cap) {
        return enif_make_badarg(env);
    }
    if (!dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING)) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
    }
    cap->ptr = NULL;
    atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_dlpack_capsule_consumed(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmDlpackCapsule *cap = NULL;
    if (!enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) || !cap) {
        return enif_make_badarg(env);
    }
    uint32_t st = atomic_load_explicit(&cap->state, memory_order_acquire);
    return ((st & (DFM_CAP_CLAIMED_BIT | DFM_CAP_WRITER_WAIT)) != 0u) ? g_atoms.true_atom : g_atoms.false_atom;
}

/* dlpack_inspect(capsule_or_ptr, versioned_bool) */
static ERL_NIF_TERM nif_dlpack_inspect(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    int req_ver = 0;
    if (!parse_bool_term(argv[1], &req_ver)) {
        return enif_make_badarg(env);
    }

    DfmDlpackCapsule *cap = NULL;
    void *dlm = NULL;
    int ver = req_ver;
    if (enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL) {
        if (!dlpack_capsule_begin_read(cap)) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
        }
        dlm = cap->ptr;
        ver = cap->versioned;
    } else {
        ErlNifUInt64 raw_addr = 0;
        if (!enif_get_uint64(env, argv[0], &raw_addr) || raw_addr == 0) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        dlm = (void *)(uintptr_t)raw_addr;
    }

    DfmDlParsed parsed;
    int rc = dlpack_parse_and_validate(dlm, ver, &parsed);
    ERL_NIF_TERM res;
    if (rc == 1) {
        res = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
    } else if (rc == 2) {
        const DLTensor *t = ver
            ? &((const DLManagedTensorVersioned *)dlm)->dl_tensor
            : &((const DLManagedTensor *)dlm)->dl_tensor;
        ERL_NIF_TERM dt_tup = enif_make_tuple3(
            env,
            enif_make_uint(env, t->dtype.code),
            enif_make_uint(env, t->dtype.bits),
            enif_make_uint(env, t->dtype.lanes)
        );
        res = make_error_tagged(env, g_atoms.unsupported_dtype, dt_tup);
    } else {
        const DLTensor *t = parsed.tensor;
        ERL_NIF_TERM keys[] = {
            g_atoms.k_device_type,
            g_atoms.k_device_id,
            g_atoms.k_ndim,
            g_atoms.k_shape,
            g_atoms.k_dtype_code,
            g_atoms.k_dtype_bits,
            g_atoms.k_dtype_lanes,
            g_atoms.k_byte_offset,
            g_atoms.k_contiguous,
            g_atoms.k_version
        };
        ERL_NIF_TERM vals[] = {
            enif_make_int(env, t->device.device_type),
            enif_make_int(env, t->device.device_id),
            enif_make_int(env, t->ndim),
            make_shape_tuple(env, parsed.shape, parsed.ndim),
            enif_make_uint(env, t->dtype.code),
            enif_make_uint(env, t->dtype.bits),
            enif_make_uint(env, t->dtype.lanes),
            enif_make_uint64(env, t->byte_offset),
            parsed.contiguous ? g_atoms.true_atom : g_atoms.false_atom,
            ver ? enif_make_tuple2(env, enif_make_uint(env, ((const DLManagedTensorVersioned *)dlm)->version.major),
                                        enif_make_uint(env, ((const DLManagedTensorVersioned *)dlm)->version.minor))
                : enif_make_tuple2(env, enif_make_uint(env, 0), enif_make_uint(env, 8))
        };
        ERL_NIF_TERM map;
        if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
            res = make_error_binary(env, "failed to construct DLPack info map");
        } else {
            res = enif_make_tuple2(env, g_atoms.ok, map);
        }
    }

    if (cap != NULL) {
        dlpack_capsule_end_read(cap);
    }
    return res;
}

static ERL_NIF_TERM dlpack_import_cpu_impl(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    int req_ver = 0, copy_if_strided = 0;
    if (!parse_bool_term(argv[1], &req_ver) || !parse_bool_term(argv[2], &copy_if_strided)) {
        return enif_make_badarg(env);
    }

    DfmDlpackCapsule *cap = NULL;
    void *dlm = NULL;
    int ver = req_ver;
    if (enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL) {
        if (!dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING)) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
        }
        dlm = cap->ptr;
        ver = cap->versioned;
    } else {
        ErlNifUInt64 raw_addr = 0;
        if (!enif_get_uint64(env, argv[0], &raw_addr) || raw_addr == 0) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        dlm = (void *)(uintptr_t)raw_addr;
    }

    DfmDlParsed parsed;
    int prc = dlpack_parse_and_validate(dlm, ver, &parsed);
    if (prc != 0) {
        ERL_NIF_TERM err;
        if (prc == 2) {
            const DLTensor *t = ver
                ? &((const DLManagedTensorVersioned *)dlm)->dl_tensor
                : &((const DLManagedTensor *)dlm)->dl_tensor;
            err = make_error_tagged(
                env, g_atoms.unsupported_dtype,
                enif_make_tuple3(env, enif_make_uint(env, t->dtype.code),
                                      enif_make_uint(env, t->dtype.bits),
                                      enif_make_uint(env, t->dtype.lanes))
            );
        } else {
            err = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return err;
    }

    int32_t dev_type = parsed.tensor->device.device_type;
    if (dev_type != kDLCPU) {
        ERL_NIF_TERM tag = (dev_type == kDLCUDA || dev_type == kDLROCM)
            ? g_atoms.device_mismatch
            : g_atoms.unsupported_device;
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return enif_make_tuple2(env, g_atoms.error, tag);
    }

    if (!parsed.contiguous && !copy_if_strided) {
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.non_contiguous);
    }

    ERL_NIF_TERM shape_term = make_shape_tuple(env, parsed.shape, parsed.ndim);
    uint8_t code = parsed.tensor->dtype.code;
    uint8_t bits = parsed.tensor->dtype.bits;

    if (parsed.total_bytes == 0) {
        if (cap) {
            cap->ptr = NULL;
            atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
        }
        dfm_dlpack_call_deleter(dlm, ver);
        return enif_make_tuple5(
            env, g_atoms.ok, make_bin_len(env, "", 0), shape_term,
            enif_make_uint(env, code), enif_make_uint(env, bits)
        );
    }

    if (parsed.contiguous) {
        DfmDlpackCpuBuf *cb = (DfmDlpackCpuBuf *)enif_alloc_resource(
            DFM_DLPACK_CPU_BUF_TYPE, sizeof(DfmDlpackCpuBuf)
        );
        if (!cb) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return make_error_binary(env, "out of memory");
        }
        cb->dlm = dlm;
        cb->versioned = ver;
        ERL_NIF_TERM bin_term = enif_make_resource_binary(
            env, cb, (const void *)(uintptr_t)parsed.eff_addr, (size_t)parsed.total_bytes
        );
        enif_release_resource(cb);
        if (cap) {
            cap->ptr = NULL;
            atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
        }
        return enif_make_tuple5(
            env, g_atoms.ok, bin_term, shape_term,
            enif_make_uint(env, code), enif_make_uint(env, bits)
        );
    }

    /* Non-contiguous copy_if_strided == 1: copy into contiguous BEAM binary and invoke deleter. */
    ERL_NIF_TERM bin_term;
    unsigned char *dst = enif_make_new_binary(env, (size_t)parsed.total_bytes, &bin_term);
    if (!dst) {
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return make_error_binary(env, "out of memory");
    }
#ifdef DFM_NIF_TEST_HOOKS
    dlpack_copy_strided_to_contig(&parsed, dst, NULL);
#else
    dlpack_copy_strided_to_contig(&parsed, dst);
#endif
    if (cap) {
        cap->ptr = NULL;
        atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
    }
    dfm_dlpack_call_deleter(dlm, ver);
    return enif_make_tuple5(
        env, g_atoms.ok, bin_term, shape_term,
        enif_make_uint(env, code), enif_make_uint(env, bits)
    );
}

static ERL_NIF_TERM nif_dlpack_import_cpu(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    return dlpack_import_cpu_impl(env, argc, argv);
}

static ERL_NIF_TERM nif_dlpack_import_cpu_strided(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    return dlpack_import_cpu_impl(env, argc, argv);
}

/*
 * Claim/commit rollback-safe strided kDLCPU copy (DirtyCpu):
 * 1. Claims capsule into non-finishable DFM_CAP_CLAIMING BEFORE parsing or copying so a
 *    concurrent nif_dlpack_finish_claimed/3 cannot free or reset the tensor mid-copy.
 * 2. Transitions DFM_CAP_CLAIMING -> DFM_CAP_CLAIMING_STRIDED_CPU (memory_order_release)
 *    ONLY after dlpack_copy_strided_to_contig completes cleanly (reverts to 0u on error).
 */
static ERL_NIF_TERM nif_dlpack_claim_copy_strided_cpu(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    int req_ver = 0;
    if (!parse_bool_term(argv[1], &req_ver)) {
        return enif_make_badarg(env);
    }

    DfmDlpackCapsule *cap = NULL;
    void *dlm = NULL;
    int ver = req_ver;
    if (enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL) {
        if (!dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING)) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
        }
        dlm = cap->ptr;
        ver = cap->versioned;
    } else {
        ErlNifUInt64 raw_addr = 0;
        if (!enif_get_uint64(env, argv[0], &raw_addr) || raw_addr == 0) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        dlm = (void *)(uintptr_t)raw_addr;
    }

    DfmDlParsed parsed;
    int prc = dlpack_parse_and_validate(dlm, ver, &parsed);
    if (prc != 0) {
        ERL_NIF_TERM err;
        if (prc == 2) {
            const DLTensor *t = ver
                ? &((const DLManagedTensorVersioned *)dlm)->dl_tensor
                : &((const DLManagedTensor *)dlm)->dl_tensor;
            err = make_error_tagged(
                env, g_atoms.unsupported_dtype,
                enif_make_tuple3(env, enif_make_uint(env, t->dtype.code),
                                      enif_make_uint(env, t->dtype.bits),
                                      enif_make_uint(env, t->dtype.lanes))
            );
        } else {
            err = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return err;
    }

    int32_t dev_type = parsed.tensor->device.device_type;
    if (dev_type != kDLCPU) {
        ERL_NIF_TERM tag = (dev_type == kDLCUDA || dev_type == kDLROCM)
            ? g_atoms.device_mismatch
            : g_atoms.unsupported_device;
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return enif_make_tuple2(env, g_atoms.error, tag);
    }

    ERL_NIF_TERM shape_term = make_shape_tuple(env, parsed.shape, parsed.ndim);
    uint8_t code = parsed.tensor->dtype.code;
    uint8_t bits = parsed.tensor->dtype.bits;

    ERL_NIF_TERM bin_term;
    if (parsed.total_bytes == 0) {
        bin_term = make_bin_len(env, "", 0);
    } else {
        unsigned char *dst = enif_make_new_binary(env, (size_t)parsed.total_bytes, &bin_term);
        if (!dst) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return make_error_binary(env, "out of memory");
        }
#ifdef DFM_NIF_TEST_HOOKS
        dlpack_copy_strided_to_contig(&parsed, dst, cap);
#else
        dlpack_copy_strided_to_contig(&parsed, dst);
#endif
    }

    if (cap) {
        atomic_store_explicit(&cap->state, DFM_CAP_CLAIMING_STRIDED_CPU, memory_order_release);
    }

    return enif_make_tuple5(
        env, g_atoms.ok, bin_term, shape_term,
        enif_make_uint(env, code), enif_make_uint(env, bits)
    );
}

/*
 * Finishes a claim from nif_dlpack_claim_copy_strided_cpu/2:
 * - commit_bool == true: transitions CLAIMING_STRIDED_CPU -> FINISHING -> CONSUMED and invokes deleter.
 * - commit_bool == false: rolls back CLAIMING_STRIDED_CPU -> FINISHING -> 0u without calling deleter.
 */
static ERL_NIF_TERM nif_dlpack_finish_claimed(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    int req_ver = 0, commit = 0;
    if (!parse_bool_term(argv[1], &req_ver) || !parse_bool_term(argv[2], &commit)) {
        return enif_make_badarg(env);
    }

    DfmDlpackCapsule *cap = NULL;
    if (enif_get_resource(env, argv[0], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL) {
        uint32_t expected = DFM_CAP_CLAIMING_STRIDED_CPU;
        if (!atomic_compare_exchange_strong_explicit(
                &cap->state, &expected, DFM_CAP_FINISHING,
                memory_order_acq_rel, memory_order_acquire)) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
        }
        if (commit) {
            void *dlm = cap->ptr;
            int ver = cap->versioned;
            cap->ptr = NULL;
            atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
            dfm_dlpack_call_deleter(dlm, ver);
        } else {
            atomic_store_explicit(&cap->state, 0u, memory_order_release);
        }
        return g_atoms.ok;
    }

    ErlNifUInt64 raw_addr = 0;
    if (!enif_get_uint64(env, argv[0], &raw_addr) || raw_addr == 0) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
    }
    if (commit) {
        dfm_dlpack_call_deleter((void *)(uintptr_t)raw_addr, req_ver);
    }
    return g_atoms.ok;
}

/* dlpack_import_gpu_async(gpu_ctx, cap_or_ptr, versioned_bool, copy_if_unaligned_bool, copy_if_host_bool, ref) */
static ERL_NIF_TERM nif_dlpack_import_gpu_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 6) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    int req_ver = 0, copy_if_unaligned = 0, copy_if_host = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !parse_bool_term(argv[2], &req_ver) ||
        !parse_bool_term(argv[3], &copy_if_unaligned) ||
        !parse_bool_term(argv[4], &copy_if_host) ||
        !enif_is_ref(env, argv[5])) {
        return enif_make_badarg(env);
    }

    DfmDlpackCapsule *cap = NULL;
    void *dlm = NULL;
    int ver = req_ver;
    if (enif_get_resource(env, argv[1], DFM_DLPACK_CAPSULE_TYPE, (void **)&cap) && cap != NULL) {
        if (!dlpack_capsule_try_claim(cap, DFM_CAP_CLAIMING)) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.already_consumed);
        }
        dlm = cap->ptr;
        ver = cap->versioned;
    } else {
        ErlNifUInt64 raw_addr = 0;
        if (!enif_get_uint64(env, argv[1], &raw_addr) || raw_addr == 0) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        dlm = (void *)(uintptr_t)raw_addr;
    }

    DfmDlParsed parsed;
    int prc = dlpack_parse_and_validate(dlm, ver, &parsed);
    if (prc != 0) {
        ERL_NIF_TERM err;
        if (prc == 2) {
            const DLTensor *t = ver
                ? &((const DLManagedTensorVersioned *)dlm)->dl_tensor
                : &((const DLManagedTensor *)dlm)->dl_tensor;
            err = make_error_tagged(
                env, g_atoms.unsupported_dtype,
                enif_make_tuple3(env, enif_make_uint(env, t->dtype.code),
                                      enif_make_uint(env, t->dtype.bits),
                                      enif_make_uint(env, t->dtype.lanes))
            );
        } else {
            err = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_dlpack);
        }
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return err;
    }

    int32_t dev_type = parsed.tensor->device.device_type;
    int32_t dev_id = parsed.tensor->device.device_id;

    if (!parsed.contiguous) {
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.non_contiguous);
    }

    int needs_copy = 0;
    if (dev_type == kDLCUDA) {
        if (strcmp(d->device_api, "cuda") != 0 || dev_id != d->device_id) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
        }
    } else if (dev_type == kDLROCM) {
        if (strcmp(d->device_api, "hip") != 0 || dev_id != d->device_id) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
        }
    } else if (dev_type == kDLCPU) {
        if (d->supports_host_wrap) {
            int aligned = (d->page_size <= 1) || ((parsed.eff_addr % (uint64_t)d->page_size) == 0);
            if (parsed.total_bytes > 0 && !aligned) {
                if (!copy_if_unaligned) {
                    if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
                    return make_error_tagged(env, g_atoms.unaligned_pointer, enif_make_int64(env, d->page_size));
                }
                needs_copy = 1;
            }
        } else {
            if (parsed.total_bytes > 0) {
                if (!copy_if_host) {
                    if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
                    return enif_make_tuple2(env, g_atoms.error, g_atoms.host_to_discrete_copy_required);
                }
                needs_copy = 1;
            }
        }
    } else {
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.unsupported_device);
    }

    uint8_t code = parsed.tensor->dtype.code;
    uint8_t bits = parsed.tensor->dtype.bits;

    if (parsed.total_bytes == 0) {
        DfmGpuBuf *b = dfm_alloc_gpu_buf_res();
        if (!b) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(d);
        b->dev = d;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 0;
        ERL_NIF_TERM buf_term = enif_make_resource(env, b);
        enif_release_resource(b);
        ERL_NIF_TERM shape_term = make_shape_tuple(env, parsed.shape, parsed.ndim);
        if (cap) {
            cap->ptr = NULL;
            atomic_store_explicit(&cap->state, DFM_CAP_CONSUMED, memory_order_release);
        }
        dfm_dlpack_call_deleter(dlm, ver);
        return enif_make_tuple5(
            env, g_atoms.ok, buf_term, shape_term,
            enif_make_uint(env, code), enif_make_uint(env, bits)
        );
    }

    if (needs_copy) {
        int64_t ab = quantize_alloc_bytes(d, parsed.total_bytes);
        int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
        if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit)) {
            if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
            return make_oom_error(env, 1, ab);
        }
    }

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        if (cap) atomic_store_explicit(&cap->state, 0u, memory_order_release);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    if (cap != NULL) {
        enif_keep_resource(cap);
    }
    job->kind = DFM_JOB_FROM_DLPACK;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[5]);
    job->u.from_dlpack.cap = cap;
    job->u.from_dlpack.dlm = dlm;
    job->u.from_dlpack.versioned = ver;
    job->u.from_dlpack.eff_addr = parsed.eff_addr;
    job->u.from_dlpack.nbytes = parsed.total_bytes;
    job->u.from_dlpack.dl_device_type = dev_type;
    job->u.from_dlpack.type_code = code;
    job->u.from_dlpack.bits = bits;
    job->u.from_dlpack.ndim = parsed.ndim;
    if (parsed.ndim > 0) {
        memcpy(job->u.from_dlpack.shape, parsed.shape, (size_t)parsed.ndim * sizeof(int64_t));
    }
    job->u.from_dlpack.copy_if_unaligned = copy_if_unaligned;
    job->u.from_dlpack.copy_if_host = copy_if_host;
    return dfm_gpu_submit_job(env, d->streams[0], job);
}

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
    atomic_store_explicit(&d->num_streams, 0, memory_order_release);
    return 0;
}

static int dfm_gpu_test_teardown_device(DfmGpuDevice *d) {
    return dfm_gpu_test_teardown_device_timeout(d, 5000);
}
#endif

/* ---------------- NIF Registration Table ---------------- */

static ErlNifFunc nif_funcs[] = {
    {"geteuid", 0, nif_geteuid, 0},
    {"mkdir_private", 1, nif_mkdir_private, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"libc_abi", 0, nif_libc_abi, 0},
    {"standalone_shared_lib", 1, nif_standalone_shared_lib, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"lock_and_preload_runtime", 2, nif_lock_and_preload_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"runtime_open", 1, nif_runtime_open, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"cpu_init_runtime", 2, nif_cpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_device_count", 1, nif_gpu_device_count, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_device_info_async", 3, nif_gpu_device_info_async, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_init_runtime", 3, nif_gpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"load_kernel", 3, nif_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"cpu_invoke", 8, nif_cpu_invoke, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_load_kernel_async", 3, nif_gpu_load_kernel_async, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_from_binary_async", 3, nif_gpu_from_binary_async, 0},
    {"gpu_from_binary_dirty_cpu", 3, nif_gpu_from_binary_dirty_cpu, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_to_binary_async", 3, nif_gpu_to_binary_async, 0},
    {"gpu_alias", 1, nif_gpu_alias, 0},
    {"gpu_deallocate", 1, nif_gpu_deallocate, 0},
    {"gpu_invoke_async", 9, nif_gpu_invoke_async, 0},
    {"gpu_exec_metal4_async", 9, nif_gpu_exec_metal4_async, 0},
    {"gpu_reset_metal4_stream_async", 3, nif_gpu_reset_metal4_stream_async, 0},
    {"gpu_metal4_bridge_info", 0, nif_gpu_metal4_bridge_info, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_sync_to_seq_async", 4, nif_gpu_sync_to_seq_async, 0},
    {"gpu_clear_cache_async", 3, nif_gpu_clear_cache_async, 0},
    {"gpu_reset_peak_memory", 1, nif_gpu_reset_peak_memory, 0},
    {"gpu_set_limits_async", 4, nif_gpu_set_limits_async, 0},
    {"gpu_counters", 1, nif_gpu_counters, 0},
    {"gpu_memory_info_async", 2, nif_gpu_memory_info_async, 0},
    {"gpu_stream_count", 1, nif_gpu_stream_count, 0},
    {"gpu_max_streams", 1, nif_gpu_max_streams, 0},
    {"gpu_get_stream", 2, nif_gpu_get_stream, 0},
    {"gpu_create_stream", 1, nif_gpu_create_stream, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_sync_stream_async", 2, nif_gpu_sync_stream_async, 0},
    {"gpu_is_unified", 1, nif_gpu_is_unified, 0},
    {"gpu_supports_host_wrap", 1, nif_gpu_supports_host_wrap, 0},
    {"gpu_to_pointer_async", 3, nif_gpu_to_pointer_async, 0},
    {"gpu_from_pointer_async", 6, nif_gpu_from_pointer_async, 0},
    {"gpu_set_pinned_staging", 3, nif_gpu_set_pinned_staging, 0},
    {"dlpack_from_cpu_binary", 5, nif_dlpack_from_cpu_binary, 0},
    {"dlpack_from_gpu_async", 7, nif_dlpack_from_gpu_async, 0},
    {"dlpack_capsule_address", 1, nif_dlpack_capsule_address, 0},
    {"dlpack_capsule_take", 1, nif_dlpack_capsule_take, 0},
    {"dlpack_capsule_mark_consumed", 1, nif_dlpack_capsule_mark_consumed, 0},
    {"dlpack_capsule_consumed", 1, nif_dlpack_capsule_consumed, 0},
    {"dlpack_inspect", 2, nif_dlpack_inspect, 0},
    {"dlpack_import_cpu", 3, nif_dlpack_import_cpu, 0},
    {"dlpack_import_cpu_strided", 3, nif_dlpack_import_cpu_strided, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"dlpack_claim_copy_strided_cpu", 2, nif_dlpack_claim_copy_strided_cpu, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"dlpack_finish_claimed", 3, nif_dlpack_finish_claimed, 0},
    {"dlpack_import_gpu_async", 6, nif_dlpack_import_gpu_async, 0}
};

#if !defined(DFM_NIF_TEST_HARNESS) && !defined(STATIC_ERLANG_NIF) && (defined(__GNUC__) || defined(__clang__))
__attribute__((visibility("default"))) ErlNifEntry *nif_init(void);
#endif
ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, nif_funcs, on_load, NULL, on_upgrade, NULL)
