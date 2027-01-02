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
    int (*ctx_jit_ok)(const DfmM4Ctx *ctx);
    uint32_t (*ctx_jit_lang)(const DfmM4Ctx *ctx);
    int (*ctx_shader_validation)(const DfmM4Ctx *ctx);
    uint32_t (*ctx_api_version)(const DfmM4Ctx *ctx);
    int (*ctx_apple11)(const DfmM4Ctx *ctx);
    int (*ctx_metal41_ok)(const DfmM4Ctx *ctx);
    uint32_t (*ctx_persistent_tg_128)(const DfmM4Ctx *ctx);
    uint32_t (*ctx_gpu_core_count)(const DfmM4Ctx *ctx);
    void (*ctx_identity)(
        const DfmM4Ctx *ctx,
        uint64_t *out_registry_id,
        char *out_device_name, size_t device_name_cap,
        char *out_gpu_arch, size_t gpu_arch_cap,
        char *out_os_build, size_t os_build_cap
    );
    const void *(*ctx_device_ptr)(const DfmM4Ctx *ctx);
    int32_t (*jit_compile)(
        DfmM4Ctx *ctx,
        const char *src, size_t src_len,
        const char *entry, const char *entry_inplace,
        const DfmM4JitKernelDesc *desc,
        const char *archive_read_path, const char *archive_write_path,
        const char *archive_tmp_path,
        void **out_pso, void **out_pso_inplace,
        DfmM4JitCompileInfo *out_info,
        char *err, size_t err_cap
    );
    void (*jit_release)(void *pso);
    void *(*wrap_host)(DfmM4Ctx *ctx, void *ptr, size_t length);
    void (*unwrap_buf)(void *mtl_buf);
    int (*residency_add)(DfmM4Ctx *ctx, void *mtl_buf);
    void (*residency_remove)(DfmM4Ctx *ctx, void *mtl_buf);
    void (*residency_set_cap)(DfmM4Ctx *ctx, uint64_t cap_bytes);
    void (*residency_stats)(
        const DfmM4Ctx *ctx, uint64_t *out_bytes, uint64_t *out_cap_bytes, uint64_t *out_overflow_count
    );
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
    void *(*event_create)(DfmM4Ctx *ctx);
    void (*event_destroy)(void *mtl_event);
    void (*event_signal_host)(void *mtl_event, uint64_t value);
    uint64_t (*event_signaled_value)(void *mtl_event);
    int32_t (*stream_wait_event)(
        DfmM4Stream *stream, void *mtl_event, uint64_t value, uint64_t *out_completed_seq
    );
    int32_t (*prefault_buffers)(
        DfmM4Stream *stream, const DfmM4BufBinding *bufs, uint32_t num_bufs,
        uint64_t *out_pages, uint64_t *out_bytes, uint64_t *out_completed_seq
    );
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
        out->jit_compile_count = atomic_load_explicit(&counters->jit_compile_count, memory_order_relaxed);
        out->jit_compile_error = atomic_load_explicit(&counters->jit_compile_error, memory_order_relaxed);
        out->jit_compile_ns = atomic_load_explicit(&counters->jit_compile_ns, memory_order_relaxed);
        out->jit_archive_hit = atomic_load_explicit(&counters->jit_archive_hit, memory_order_relaxed);
        out->jit_archive_miss = atomic_load_explicit(&counters->jit_archive_miss, memory_order_relaxed);
        out->jit_archive_store_fail = atomic_load_explicit(&counters->jit_archive_store_fail, memory_order_relaxed);
        out->jit_dispatch_count = atomic_load_explicit(&counters->jit_dispatch_count, memory_order_relaxed);
        out->jit_live_kernels = atomic_load_explicit(&counters->jit_live_kernels, memory_order_relaxed);
        out->concurrent_exec_count = atomic_load_explicit(&counters->concurrent_exec_count, memory_order_relaxed);
        out->concurrent_barrier_count = atomic_load_explicit(&counters->concurrent_barrier_count, memory_order_relaxed);
        out->residency_count = atomic_load_explicit(&counters->residency_count, memory_order_relaxed);
        out->residency_renewals = atomic_load_explicit(&counters->residency_renewals, memory_order_relaxed);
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
static int dfm_m4_call_ctx_jit_ok(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    return g_dfm_m4_test_ops.ctx_jit_ok ? g_dfm_m4_test_ops.ctx_jit_ok(ctx) : 1;
}
static uint32_t dfm_m4_call_ctx_jit_lang(const DfmM4Ctx *ctx) {
    if (!ctx) return 0u;
    return g_dfm_m4_test_ops.ctx_jit_lang ? g_dfm_m4_test_ops.ctx_jit_lang(ctx) : 410u;
}
static int dfm_m4_call_ctx_shader_validation(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    return g_dfm_m4_test_ops.ctx_shader_validation ? g_dfm_m4_test_ops.ctx_shader_validation(ctx) : 0;
}
static uint32_t dfm_m4_call_ctx_api_version(const DfmM4Ctx *ctx) {
    if (!ctx) return 0u;
    return g_dfm_m4_test_ops.ctx_api_version ? g_dfm_m4_test_ops.ctx_api_version(ctx) : 3u;
}
static int dfm_m4_call_ctx_apple11(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    return g_dfm_m4_test_ops.ctx_apple11 ? g_dfm_m4_test_ops.ctx_apple11(ctx) : 0;
}
static int dfm_m4_call_ctx_metal41_ok(const DfmM4Ctx *ctx) {
    if (!ctx) return 0;
    return g_dfm_m4_test_ops.ctx_metal41_ok ? g_dfm_m4_test_ops.ctx_metal41_ok(ctx) : 0;
}
static uint32_t dfm_m4_call_ctx_persistent_tg_128(const DfmM4Ctx *ctx) {
    if (!ctx) return 0u;
    return g_dfm_m4_test_ops.ctx_persistent_tg_128 ? g_dfm_m4_test_ops.ctx_persistent_tg_128(ctx) : 0u;
}
static uint32_t dfm_m4_call_ctx_gpu_core_count(const DfmM4Ctx *ctx) {
    if (!ctx) return 0u;
    return g_dfm_m4_test_ops.ctx_gpu_core_count ? g_dfm_m4_test_ops.ctx_gpu_core_count(ctx) : 0u;
}
static void dfm_m4_call_ctx_identity(
    const DfmM4Ctx *ctx,
    uint64_t *out_registry_id,
    char *out_device_name, size_t device_name_cap,
    char *out_gpu_arch, size_t gpu_arch_cap,
    char *out_os_build, size_t os_build_cap
) {
    if (out_registry_id) *out_registry_id = 0u;
    if (out_device_name && device_name_cap > 0) out_device_name[0] = '\0';
    if (out_gpu_arch && gpu_arch_cap > 0) out_gpu_arch[0] = '\0';
    if (out_os_build && os_build_cap > 0) out_os_build[0] = '\0';
    if (ctx && g_dfm_m4_test_ops.ctx_identity) {
        g_dfm_m4_test_ops.ctx_identity(
            ctx, out_registry_id, out_device_name, device_name_cap,
            out_gpu_arch, gpu_arch_cap, out_os_build, os_build_cap
        );
    }
}
static const void *dfm_m4_call_ctx_device_ptr(const DfmM4Ctx *ctx) {
    if (!ctx) return NULL;
    return g_dfm_m4_test_ops.ctx_device_ptr ? g_dfm_m4_test_ops.ctx_device_ptr(ctx) : (const void *)ctx;
}
static int32_t dfm_m4_call_jit_compile(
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
    if (out_pso) *out_pso = NULL;
    if (out_pso_inplace) *out_pso_inplace = NULL;
    if (out_info) memset(out_info, 0, sizeof(*out_info));
    if (err && err_cap > 0) err[0] = '\0';
    return g_dfm_m4_test_ops.jit_compile
        ? g_dfm_m4_test_ops.jit_compile(
              ctx, src, src_len, entry, entry_inplace, desc,
              archive_read_path, archive_write_path, archive_tmp_path,
              out_pso, out_pso_inplace, out_info, err, err_cap
          )
        : DFM_M4_E_UNSUPPORTED;
}
static void dfm_m4_call_jit_release(void *pso) {
    if (pso && g_dfm_m4_test_ops.jit_release) g_dfm_m4_test_ops.jit_release(pso);
}
static void *dfm_m4_call_wrap_host(DfmM4Ctx *ctx, void *ptr, size_t len) {
    return g_dfm_m4_test_ops.wrap_host ? g_dfm_m4_test_ops.wrap_host(ctx, ptr, len) : NULL;
}
static void dfm_m4_call_unwrap_buf(void *buf) {
    if (buf && buf != DFM_M4_NOWRAP && g_dfm_m4_test_ops.unwrap_buf) g_dfm_m4_test_ops.unwrap_buf(buf);
}
static int dfm_m4_call_residency_add(DfmM4Ctx *ctx, void *buf) {
    if (ctx && buf && buf != DFM_M4_NOWRAP && g_dfm_m4_test_ops.residency_add) {
        return g_dfm_m4_test_ops.residency_add(ctx, buf);
    }
    return 0;
}
static void dfm_m4_call_residency_remove(DfmM4Ctx *ctx, void *buf) {
    if (ctx && buf && buf != DFM_M4_NOWRAP && g_dfm_m4_test_ops.residency_remove) {
        g_dfm_m4_test_ops.residency_remove(ctx, buf);
    }
}
static void dfm_m4_call_residency_set_cap(DfmM4Ctx *ctx, uint64_t cap_bytes) {
    if (ctx && g_dfm_m4_test_ops.residency_set_cap) {
        g_dfm_m4_test_ops.residency_set_cap(ctx, cap_bytes);
    }
}
static void dfm_m4_call_residency_stats(
    const DfmM4Ctx *ctx, uint64_t *out_bytes, uint64_t *out_cap_bytes, uint64_t *out_overflow_count
) {
    if (out_bytes) *out_bytes = 0u;
    if (out_cap_bytes) *out_cap_bytes = 0u;
    if (out_overflow_count) *out_overflow_count = 0u;
    if (ctx && g_dfm_m4_test_ops.residency_stats) {
        g_dfm_m4_test_ops.residency_stats(ctx, out_bytes, out_cap_bytes, out_overflow_count);
    }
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
static void *dfm_m4_call_event_create(DfmM4Ctx *ctx) {
    return (ctx && g_dfm_m4_test_ops.event_create) ? g_dfm_m4_test_ops.event_create(ctx) : NULL;
}
static void dfm_m4_call_event_destroy(void *ev) {
    if (ev && g_dfm_m4_test_ops.event_destroy) g_dfm_m4_test_ops.event_destroy(ev);
}
static void dfm_m4_call_event_signal_host(void *ev, uint64_t val) {
    if (ev && g_dfm_m4_test_ops.event_signal_host) g_dfm_m4_test_ops.event_signal_host(ev, val);
}
static uint64_t dfm_m4_call_event_signaled_value(void *ev) {
    return (ev && g_dfm_m4_test_ops.event_signaled_value) ? g_dfm_m4_test_ops.event_signaled_value(ev) : 0u;
}
static int32_t dfm_m4_call_stream_wait_event(
    DfmM4Stream *st, void *ev, uint64_t val, uint64_t *out_comp
) {
    if (out_comp) *out_comp = 0u;
    return (st && ev && g_dfm_m4_test_ops.stream_wait_event)
        ? g_dfm_m4_test_ops.stream_wait_event(st, ev, val, out_comp)
        : DFM_M4_E_UNSUPPORTED;
}
static int32_t dfm_m4_call_prefault_buffers(
    DfmM4Stream *st, const DfmM4BufBinding *bufs, uint32_t num_bufs,
    uint64_t *out_pages, uint64_t *out_bytes, uint64_t *out_comp
) {
    if (out_pages) *out_pages = 0u;
    if (out_bytes) *out_bytes = 0u;
    if (out_comp) *out_comp = 0u;
    return (st && g_dfm_m4_test_ops.prefault_buffers)
        ? g_dfm_m4_test_ops.prefault_buffers(st, bufs, num_bufs, out_pages, out_bytes, out_comp)
        : DFM_M4_E_UNSUPPORTED;
}
#elif defined(DFM_METAL4_BRIDGE)
#define dfm_m4_call_global_info(c, out)                 dfm_m4_global_info(c, out)
#define dfm_m4_call_ctx_create(name, c, er, ec)         dfm_m4_ctx_create(name, c, er, ec)
#define dfm_m4_call_ctx_destroy(ctx)                    dfm_m4_ctx_destroy(ctx)
#define dfm_m4_call_ctx_fast_nax_ok(ctx)                dfm_m4_ctx_fast_nax_ok(ctx)
#define dfm_m4_call_ctx_staged_w4_ok(ctx)               dfm_m4_ctx_staged_w4_ok(ctx)
#define dfm_m4_call_ctx_prefill_nax_ok(ctx)             dfm_m4_ctx_prefill_nax_ok(ctx)
#define dfm_m4_call_ctx_jit_ok(ctx)                     dfm_m4_ctx_jit_ok(ctx)
#define dfm_m4_call_ctx_jit_lang(ctx)                   dfm_m4_ctx_jit_lang(ctx)
#define dfm_m4_call_ctx_shader_validation(ctx)          dfm_m4_ctx_shader_validation(ctx)
#define dfm_m4_call_ctx_api_version(ctx)                dfm_m4_ctx_api_version(ctx)
#define dfm_m4_call_ctx_apple11(ctx)                    dfm_m4_ctx_apple11(ctx)
#define dfm_m4_call_ctx_metal41_ok(ctx)                 dfm_m4_ctx_metal41_ok(ctx)
#define dfm_m4_call_ctx_persistent_tg_128(ctx)          dfm_m4_ctx_persistent_tg_128(ctx)
#define dfm_m4_call_ctx_gpu_core_count(ctx)             dfm_m4_ctx_gpu_core_count(ctx)
#define dfm_m4_call_ctx_identity(c,r,dn,dnc,ga,gac,ob,obc) dfm_m4_ctx_identity(c,r,dn,dnc,ga,gac,ob,obc)
#define dfm_m4_call_ctx_device_ptr(ctx)                 dfm_m4_ctx_device_ptr(ctx)
#define dfm_m4_call_jit_compile(c,s,sl,e,ei,d,ar,aw,at,op,opi,oi,er,ec) dfm_m4_jit_compile(c,s,sl,e,ei,d,ar,aw,at,op,opi,oi,er,ec)
#define dfm_m4_call_jit_release(pso)                    dfm_m4_jit_release(pso)
#define dfm_m4_call_wrap_host(ctx, ptr, len)            dfm_m4_wrap_host(ctx, ptr, len)
#define dfm_m4_call_unwrap_buf(buf)                     dfm_m4_unwrap_buf(buf)
#define dfm_m4_call_residency_add(ctx, buf)             dfm_m4_residency_add(ctx, buf)
#define dfm_m4_call_residency_remove(ctx, buf)          dfm_m4_residency_remove(ctx, buf)
#define dfm_m4_call_residency_set_cap(ctx, cap)         dfm_m4_residency_set_cap(ctx, cap)
#define dfm_m4_call_residency_stats(ctx, ob, oc, oo)    dfm_m4_residency_stats(ctx, ob, oc, oo)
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
#define dfm_m4_call_event_create(ctx)                   dfm_m4_event_create(ctx)
#define dfm_m4_call_event_destroy(ev)                   dfm_m4_event_destroy(ev)
#define dfm_m4_call_event_signal_host(ev, val)          dfm_m4_event_signal_host(ev, val)
#define dfm_m4_call_event_signaled_value(ev)            dfm_m4_event_signaled_value(ev)
#define dfm_m4_call_stream_wait_event(st, ev, val, oc)  dfm_m4_stream_wait_event(st, ev, val, oc)
#define dfm_m4_call_prefault_buffers(st, b, n, op, ob, oc) dfm_m4_prefault_buffers(st, b, n, op, ob, oc)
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
        out->jit_compile_count = atomic_load_explicit(&counters->jit_compile_count, memory_order_relaxed);
        out->jit_compile_error = atomic_load_explicit(&counters->jit_compile_error, memory_order_relaxed);
        out->jit_compile_ns = atomic_load_explicit(&counters->jit_compile_ns, memory_order_relaxed);
        out->jit_archive_hit = atomic_load_explicit(&counters->jit_archive_hit, memory_order_relaxed);
        out->jit_archive_miss = atomic_load_explicit(&counters->jit_archive_miss, memory_order_relaxed);
        out->jit_archive_store_fail = atomic_load_explicit(&counters->jit_archive_store_fail, memory_order_relaxed);
        out->jit_dispatch_count = atomic_load_explicit(&counters->jit_dispatch_count, memory_order_relaxed);
        out->jit_live_kernels = atomic_load_explicit(&counters->jit_live_kernels, memory_order_relaxed);
        out->concurrent_exec_count = atomic_load_explicit(&counters->concurrent_exec_count, memory_order_relaxed);
        out->concurrent_barrier_count = atomic_load_explicit(&counters->concurrent_barrier_count, memory_order_relaxed);
        out->residency_count = atomic_load_explicit(&counters->residency_count, memory_order_relaxed);
        out->residency_renewals = atomic_load_explicit(&counters->residency_renewals, memory_order_relaxed);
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
static inline int dfm_m4_call_ctx_jit_ok(const DfmM4Ctx *c) { (void)c; return 0; }
static inline uint32_t dfm_m4_call_ctx_jit_lang(const DfmM4Ctx *c) { (void)c; return 0u; }
static inline int dfm_m4_call_ctx_shader_validation(const DfmM4Ctx *c) { (void)c; return 0; }
static inline uint32_t dfm_m4_call_ctx_api_version(const DfmM4Ctx *c) { (void)c; return 0u; }
static inline int dfm_m4_call_ctx_apple11(const DfmM4Ctx *c) { (void)c; return 0; }
static inline int dfm_m4_call_ctx_metal41_ok(const DfmM4Ctx *c) { (void)c; return 0; }
static inline uint32_t dfm_m4_call_ctx_persistent_tg_128(const DfmM4Ctx *c) { (void)c; return 0u; }
static inline uint32_t dfm_m4_call_ctx_gpu_core_count(const DfmM4Ctx *c) { (void)c; return 0u; }
static inline void dfm_m4_call_ctx_identity(
    const DfmM4Ctx *c,
    uint64_t *r,
    char *dn, size_t dnc,
    char *ga, size_t gac,
    char *ob, size_t obc
) {
    (void)c;
    if (r) *r = 0u;
    if (dn && dnc > 0) dn[0] = '\0';
    if (ga && gac > 0) ga[0] = '\0';
    if (ob && obc > 0) ob[0] = '\0';
}
static inline const void *dfm_m4_call_ctx_device_ptr(const DfmM4Ctx *c) { (void)c; return NULL; }
static inline int32_t dfm_m4_call_jit_compile(
    DfmM4Ctx *c,
    const char *s, size_t sl,
    const char *e, const char *ei,
    const DfmM4JitKernelDesc *d,
    const char *ar, const char *aw, const char *at,
    void **op, void **opi,
    DfmM4JitCompileInfo *oi,
    char *er, size_t ec
) {
    (void)c; (void)s; (void)sl; (void)e; (void)ei; (void)d; (void)ar; (void)aw; (void)at;
    if (op) *op = NULL;
    if (opi) *opi = NULL;
    if (oi) memset(oi, 0, sizeof(*oi));
    if (er && ec > 0) snprintf(er, ec, "not compiled");
    return DFM_M4_E_UNSUPPORTED;
}
static inline void dfm_m4_call_jit_release(void *pso) { (void)pso; }
static inline void *dfm_m4_call_wrap_host(DfmM4Ctx *c, void *p, size_t l) { (void)c; (void)p; (void)l; return NULL; }
static inline void dfm_m4_call_unwrap_buf(void *b) { (void)b; }
static inline int dfm_m4_call_residency_add(DfmM4Ctx *c, void *b) { (void)c; (void)b; return 0; }
static inline void dfm_m4_call_residency_remove(DfmM4Ctx *c, void *b) { (void)c; (void)b; }
static inline void dfm_m4_call_residency_set_cap(DfmM4Ctx *c, uint64_t cap) { (void)c; (void)cap; }
static inline void dfm_m4_call_residency_stats(
    const DfmM4Ctx *c, uint64_t *ob, uint64_t *oc, uint64_t *oo
) {
    (void)c;
    if (ob) *ob = 0u;
    if (oc) *oc = 0u;
    if (oo) *oo = 0u;
}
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
static inline void *dfm_m4_call_event_create(DfmM4Ctx *c) { (void)c; return NULL; }
static inline void dfm_m4_call_event_destroy(void *ev) { (void)ev; }
static inline void dfm_m4_call_event_signal_host(void *ev, uint64_t val) { (void)ev; (void)val; }
static inline uint64_t dfm_m4_call_event_signaled_value(void *ev) { (void)ev; return 0u; }
static inline int32_t dfm_m4_call_stream_wait_event(
    DfmM4Stream *s, void *ev, uint64_t val, uint64_t *oc
) {
    (void)s; (void)ev; (void)val;
    if (oc) *oc = 0u;
    return DFM_M4_E_UNSUPPORTED;
}
static inline int32_t dfm_m4_call_prefault_buffers(
    DfmM4Stream *s, const DfmM4BufBinding *b, uint32_t n,
    uint64_t *op, uint64_t *ob, uint64_t *oc
) {
    (void)s; (void)b; (void)n;
    if (op) *op = 0u;
    if (ob) *ob = 0u;
    if (oc) *oc = 0u;
    return DFM_M4_E_UNSUPPORTED;
}
#endif
