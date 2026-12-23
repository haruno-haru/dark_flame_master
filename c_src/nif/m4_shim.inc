#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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
        const DfmM4BufBinding *scratch,
        const DfmM4JitView *jit_kernels, uint32_t num_jit_kernels
    );
    int32_t (*stream_exec)(
        DfmM4Stream *stream, const uint8_t *plan_data, size_t plan_len,
        const DfmM4BufBinding *inputs, uint32_t num_inputs,
        const DfmM4BufBinding *outputs, uint32_t num_outputs,
        const DfmM4BufBinding *scratch,
        const DfmM4JitView *jit_kernels, uint32_t num_jit_kernels,
        uint64_t exec_seq, int do_sync,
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
    const DfmM4BufBinding *scr,
    const DfmM4JitView *jit, uint32_t njit
) {
    return g_dfm_m4_test_ops.validate_plan
        ? g_dfm_m4_test_ops.validate_plan(ctx, plan, plan_len, in, nin, out, nout, scr, jit, njit)
        : DFM_M4_OK;
}
static int32_t dfm_m4_call_stream_exec(
    DfmM4Stream *st, const uint8_t *plan, size_t plan_len,
    const DfmM4BufBinding *in, uint32_t nin,
    const DfmM4BufBinding *out, uint32_t nout,
    const DfmM4BufBinding *scr,
    const DfmM4JitView *jit, uint32_t njit,
    uint64_t exec_seq, int do_sync,
    int *out_did_encode, uint64_t *out_completed_seq
) {
    if (out_did_encode) *out_did_encode = 0;
    if (out_completed_seq) *out_completed_seq = 0;
    return g_dfm_m4_test_ops.stream_exec
        ? g_dfm_m4_test_ops.stream_exec(
              st, plan, plan_len, in, nin, out, nout, scr, jit, njit, exec_seq, do_sync,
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
#define dfm_m4_call_validate_plan(c,p,pl,i,ni,o,no,sc,jk,nj) dfm_m4_validate_plan(c,p,pl,i,ni,o,no,sc,jk,nj)
#define dfm_m4_call_stream_exec(st,p,pl,i,ni,o,no,s,jk,nj,sq,ds,de,oc) dfm_m4_stream_exec(st,p,pl,i,ni,o,no,s,jk,nj,sq,ds,de,oc)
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
    const DfmM4BufBinding *sc,
    const DfmM4JitView *jk, uint32_t nj
) {
    (void)c; (void)p; (void)pl; (void)i; (void)ni; (void)o; (void)no; (void)sc; (void)jk; (void)nj;
    return DFM_M4_E_UNSUPPORTED;
}
static inline int32_t dfm_m4_call_stream_exec(
    DfmM4Stream *s, const uint8_t *p, size_t pl,
    const DfmM4BufBinding *i, uint32_t ni,
    const DfmM4BufBinding *o, uint32_t no,
    const DfmM4BufBinding *sc,
    const DfmM4JitView *jk, uint32_t nj,
    uint64_t sq, int ds,
    int *de, uint64_t *oc
) {
    (void)s; (void)p; (void)pl; (void)i; (void)ni; (void)o; (void)no; (void)sc;
    (void)jk; (void)nj; (void)sq; (void)ds;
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
