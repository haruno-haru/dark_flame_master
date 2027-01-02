#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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
        void *io_bounce = atomic_exchange_explicit(&d->io_bounce_buf, NULL, memory_order_acq_rel);
        free(io_bounce);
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
            atomic_fetch_add_explicit(&d->retired_kernels_count, 1, memory_order_release);
            pthread_mutex_unlock(&d->retire_lock);
        } else {
            free(node);
        }
        enif_release_resource(d);
    } else {
        free(node);
    }
}

/* Lock-free GC dtor: active command buffers hold Metal PSOs independently via CFSet. */
static void dfm_gpu_jit_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuJitKernel *k = (DfmGpuJitKernel *)obj;
    void *h = k->handle;
    void *h_ip = k->handle_inplace;
    k->handle = NULL;
    k->handle_inplace = NULL;
    k->device = NULL;
    k->magic = 0u;
    if (h != NULL) {
        dfm_m4_call_jit_release(h);
        atomic_fetch_sub_explicit(&get_rt()->m4_counters.jit_live_kernels, 1, memory_order_relaxed);
    }
    if (h_ip != NULL) {
        dfm_m4_call_jit_release(h_ip);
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
    g_atoms.readonly_input_mutated = enif_make_atom(env, "readonly_input_mutated");
    g_atoms.desc_invalid = enif_make_atom(env, "desc_invalid");
    g_atoms.metal4_unavailable = enif_make_atom(env, "metal4_unavailable");
    g_atoms.compile = enif_make_atom(env, "compile");
    g_atoms.off = enif_make_atom(env, "off");
    g_atoms.hit = enif_make_atom(env, "hit");
    g_atoms.miss_stored = enif_make_atom(env, "miss_stored");
    g_atoms.miss_unstored = enif_make_atom(env, "miss_unstored");
    g_atoms.default_atom = enif_make_atom(env, "default");
    g_atoms.persistent_weight = enif_make_atom(env, "persistent_weight");
    g_atoms.invalid_range = enif_make_atom(env, "invalid_range");
    g_atoms.not_regular_file = enif_make_atom(env, "not_regular_file");
    g_atoms.symlink_not_allowed = enif_make_atom(env, "symlink_not_allowed");
    g_atoms.unexpected_eof = enif_make_atom(env, "unexpected_eof");
    g_atoms.closed = enif_make_atom(env, "closed");
    g_atoms.affine = enif_make_atom(env, "affine");
    g_atoms.symmetric = enif_make_atom(env, "symmetric");
    g_atoms.bf16 = enif_make_atom(env, "bf16");
    g_atoms.f16 = enif_make_atom(env, "f16");
    g_atoms.f32 = enif_make_atom(env, "f32");
    g_atoms.s32 = enif_make_atom(env, "s32");
    g_atoms.u32 = enif_make_atom(env, "u32");
    g_atoms.s64 = enif_make_atom(env, "s64");

    g_atoms.k_device_id = enif_make_atom(env, "device_id");
    g_atoms.k_device_name = enif_make_atom(env, "device_name");
    g_atoms.k_device_api = enif_make_atom(env, "device_api");
    g_atoms.k_live_bytes = enif_make_atom(env, "live_bytes");
    g_atoms.k_retired_bytes = enif_make_atom(env, "retired_bytes");
    g_atoms.k_pending_retire_bytes = enif_make_atom(env, "pending_retire_bytes");
    g_atoms.k_pooled_bytes = enif_make_atom(env, "pooled_bytes");
    g_atoms.k_scratch_bytes = enif_make_atom(env, "scratch_bytes");
    g_atoms.k_m4_scratch_bytes = enif_make_atom(env, "m4_scratch_bytes");
    g_atoms.k_scratch_cap_bytes = enif_make_atom(env, "scratch_cap_bytes");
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
    g_atoms.k_apple11 = enif_make_atom(env, "apple11");
    g_atoms.k_metal41_ok = enif_make_atom(env, "metal41_ok");
    g_atoms.k_persistent_tg_128 = enif_make_atom(env, "persistent_tg_128");
    g_atoms.k_gpu_core_count = enif_make_atom(env, "gpu_core_count");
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
    g_atoms.k_jit_ok = enif_make_atom(env, "jit_ok");
    g_atoms.k_jit_lang = enif_make_atom(env, "jit_lang");
    g_atoms.k_api_version = enif_make_atom(env, "api_version");
    g_atoms.k_jit_compile_count = enif_make_atom(env, "jit_compile_count");
    g_atoms.k_jit_compile_error = enif_make_atom(env, "jit_compile_error");
    g_atoms.k_jit_compile_ns = enif_make_atom(env, "jit_compile_ns");
    g_atoms.k_jit_archive_hit = enif_make_atom(env, "jit_archive_hit");
    g_atoms.k_jit_archive_miss = enif_make_atom(env, "jit_archive_miss");
    g_atoms.k_jit_archive_store_fail = enif_make_atom(env, "jit_archive_store_fail");
    g_atoms.k_jit_dispatch_count = enif_make_atom(env, "jit_dispatch_count");
    g_atoms.k_jit_live_kernels = enif_make_atom(env, "jit_live_kernels");
    g_atoms.k_concurrent_exec_count = enif_make_atom(env, "concurrent_exec_count");
    g_atoms.k_concurrent_barrier_count = enif_make_atom(env, "concurrent_barrier_count");
    g_atoms.k_residency_count = enif_make_atom(env, "residency_count");
    g_atoms.k_residency_renewals = enif_make_atom(env, "residency_renewals");
    g_atoms.k_residency_bytes = enif_make_atom(env, "residency_bytes");
    g_atoms.k_residency_cap_bytes = enif_make_atom(env, "residency_cap_bytes");
    g_atoms.k_residency_overflow_count = enif_make_atom(env, "residency_overflow_count");
    g_atoms.k_gpu_arch = enif_make_atom(env, "gpu_arch");
    g_atoms.k_os_build = enif_make_atom(env, "os_build");
    g_atoms.k_registry_id = enif_make_atom(env, "registry_id");
    g_atoms.k_shader_validation = enif_make_atom(env, "shader_validation");
    g_atoms.k_archive = enif_make_atom(env, "archive");
    g_atoms.k_lang_version = enif_make_atom(env, "lang_version");
    g_atoms.k_lib_ns = enif_make_atom(env, "lib_ns");
    g_atoms.k_pso_ns = enif_make_atom(env, "pso_ns");
    g_atoms.k_max_tg = enif_make_atom(env, "max_tg");
    g_atoms.k_max_tg_inplace = enif_make_atom(env, "max_tg_inplace");
    g_atoms.k_cache_bytes = enif_make_atom(env, "cache_bytes");
    g_atoms.k_capacity_bytes = enif_make_atom(env, "capacity_bytes");
    g_atoms.k_hits = enif_make_atom(env, "hits");
    g_atoms.k_misses = enif_make_atom(env, "misses");
    g_atoms.k_disk_read_bytes = enif_make_atom(env, "disk_read_bytes");
    g_atoms.k_open_fds = enif_make_atom(env, "open_fds");
    g_atoms.k_prefetches = enif_make_atom(env, "prefetches");
    g_atoms.k_protected_bytes = enif_make_atom(env, "protected_bytes");
    g_atoms.k_probationary_bytes = enif_make_atom(env, "probationary_bytes");
    g_atoms.k_io_uring_enabled = enif_make_atom(env, "io_uring_enabled");
    g_atoms.k_io_uring_reads = enif_make_atom(env, "io_uring_reads");
    g_atoms.k_buffers = enif_make_atom(env, "buffers");
    g_atoms.k_pages = enif_make_atom(env, "pages");
    g_atoms.k_bytes = enif_make_atom(env, "bytes");
    g_atoms.k_skipped = enif_make_atom(env, "skipped");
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
    ErlNifResourceType *t_gpu_jit = enif_open_resource_type(env, NULL, "dfm_gpu_jit_kernel", dfm_gpu_jit_kernel_dtor, flags, NULL);
    ErlNifResourceType *t_dlpack_cap = enif_open_resource_type(env, NULL, "dfm_dlpack_capsule", dfm_dlpack_capsule_dtor, flags, NULL);
    ErlNifResourceType *t_dlpack_cpu = enif_open_resource_type(env, NULL, "dfm_dlpack_cpu_buf", dfm_dlpack_cpu_buf_dtor, flags, NULL);
    ErlNifResourceType *t_tiered = enif_open_resource_type(env, NULL, "dfm_tiered_table", dfm_tiered_table_dtor, flags, NULL);
    ErlNifResourceType *t_tt_async = enif_open_resource_type(env, NULL, "dfm_tiered_async_ticket", dfm_tt_async_ticket_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_event = enif_open_resource_type(env, NULL, "dfm_gpu_event", dfm_gpu_event_dtor, flags, NULL);

    if (!t_kernel || !t_rt || !t_cpu_ctx || !t_gpu_ctx || !t_gpu_stream ||
        !t_gpu_buf || !t_gpu_kernel || !t_gpu_jit || !t_dlpack_cap || !t_dlpack_cpu ||
        !t_tiered || !t_tt_async || !t_gpu_event) {
        return -1;
    }

    if (DFM_KERNEL_TYPE != t_kernel) DFM_KERNEL_TYPE = t_kernel;
    if (DFM_RUNTIME_TYPE != t_rt) DFM_RUNTIME_TYPE = t_rt;
    if (DFM_CPU_CTX_TYPE != t_cpu_ctx) DFM_CPU_CTX_TYPE = t_cpu_ctx;
    if (DFM_GPU_CTX_TYPE != t_gpu_ctx) DFM_GPU_CTX_TYPE = t_gpu_ctx;
    if (DFM_GPU_STREAM_TYPE != t_gpu_stream) DFM_GPU_STREAM_TYPE = t_gpu_stream;
    if (DFM_GPU_BUF_TYPE != t_gpu_buf) DFM_GPU_BUF_TYPE = t_gpu_buf;
    if (DFM_GPU_KERNEL_TYPE != t_gpu_kernel) DFM_GPU_KERNEL_TYPE = t_gpu_kernel;
    if (DFM_GPU_JIT_KERNEL_TYPE != t_gpu_jit) DFM_GPU_JIT_KERNEL_TYPE = t_gpu_jit;
    if (DFM_DLPACK_CAPSULE_TYPE != t_dlpack_cap) DFM_DLPACK_CAPSULE_TYPE = t_dlpack_cap;
    if (DFM_DLPACK_CPU_BUF_TYPE != t_dlpack_cpu) DFM_DLPACK_CPU_BUF_TYPE = t_dlpack_cpu;
    if (DFM_TIERED_TABLE_TYPE != t_tiered) DFM_TIERED_TABLE_TYPE = t_tiered;
    if (DFM_TIERED_ASYNC_TICKET_TYPE != t_tt_async) DFM_TIERED_ASYNC_TICKET_TYPE = t_tt_async;
    if (DFM_GPU_EVENT_TYPE != t_gpu_event) DFM_GPU_EVENT_TYPE = t_gpu_event;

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
