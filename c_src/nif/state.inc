#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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
    uint32_t alloc_flags;   /* DFM_ALLOC_DEFAULT or DFM_ALLOC_PERSISTENT_WEIGHT */
    _Atomic uint64_t writer_seq;
    _Atomic uint64_t used_seq[DFM_MAX_STREAMS];
    struct DfmGpuBacking *next;
    void *m4_buf;           /* Standalone OWNED retained id<MTLBuffer> (or DFM_M4_NOWRAP) */
    int64_t host_cap;       /* Page-aligned capacity of standalone host_mem (0 if slab/discrete) */
    int m4_resident;        /* Worker-only: 1 iff m4_buf is in device persistent residency set */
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
    int shutdown_atexit;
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
    _Atomic int64_t residency_cap_bytes;
    _Atomic int64_t scratch_cap_bytes;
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
    _Atomic int64_t m4_scratch_bytes;
    _Atomic int64_t quarantined_bytes;
    _Atomic uint64_t quarantined_buf_count;
    _Atomic int64_t peak_bytes;
    _Atomic uint64_t alloc_seq;
    _Atomic uint64_t retired_count;
    _Atomic uint64_t retired_kernels_count;
    _Atomic uint64_t pending_retire_kernels_count;
    _Atomic uint64_t destroyed_kernels_count;

    /* Lock-free 1-slot reusable page-aligned bounce buffer for unaligned F_NOCACHE reads. */
    _Atomic(void *) io_bounce_buf;
    size_t io_bounce_cap;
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

#define DFM_GPU_JIT_MAGIC 0x54494A44u /* "DJIT" */

typedef struct {
    uint32_t magic;
    uint32_t backend;        /* 1 = Metal 4 */
    const void *device;      /* Unretained MTLDevice identity pointer (process-pinned) */
    DfmM4JitKernelDesc desc;
    void *handle;            /* CFBridgingRetain(id<MTLComputePipelineState>) */
    void *handle_inplace;    /* Optional in-place PSO (NULL if none) */
    uint32_t max_tg;
    uint32_t max_tg_inplace;
} DfmGpuJitKernel;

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

typedef struct {
    uint32_t file_idx;
    uint32_t reserved;
    uint64_t file_offset;
    uint64_t dst_offset;
    uint64_t row_bytes;
    uint64_t dst_stride;
    uint64_t row_count;
} DfmFileRange;

typedef struct {
    DfmGpuDevice *dev;
    void *m4_event;          /* Retained id<MTLSharedEvent> (NULL on non-Metal4) */
    _Atomic uint64_t soft_val;
    pthread_mutex_t wait_lock;
    pthread_cond_t wait_cv;
    int sync_init;
} DfmGpuEvent;

static inline void dfm_gpu_event_signal_internal(DfmGpuEvent *ev, uint64_t value) {
    if (!ev) return;
    uint64_t cur = atomic_load_explicit(&ev->soft_val, memory_order_relaxed);
    while (value > cur &&
           !atomic_compare_exchange_weak_explicit(
               &ev->soft_val, &cur, value, memory_order_acq_rel, memory_order_relaxed)) {
    }
    if (ev->m4_event != NULL) {
        (void)atomic_fetch_or_explicit(&ev->soft_val, 0u, memory_order_release);
        dfm_m4_call_event_signal_host(ev->m4_event, value);
    }
    if (ev->sync_init) {
        pthread_mutex_lock(&ev->wait_lock);
        pthread_cond_broadcast(&ev->wait_cv);
        pthread_mutex_unlock(&ev->wait_lock);
    }
}

static inline uint64_t dfm_gpu_event_signaled_internal(const DfmGpuEvent *ev) {
    if (!ev) return 0u;
    if (ev->m4_event != NULL) {
        return dfm_m4_call_event_signaled_value(ev->m4_event);
    }
    return atomic_load_explicit(&ev->soft_val, memory_order_acquire);
}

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
    DFM_JOB_RESET_M4 = 14,
    DFM_JOB_FROM_FILE_RANGES = 15,
    DFM_JOB_WAIT_EVENT_M4 = 16,
    DFM_JOB_PREFAULT_M4 = 17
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
            uint32_t alloc_flags;
        } from_bin;

        struct {
            int64_t total_bytes;
            int64_t ab;
            uint32_t alloc_flags;
            int fully_covered;
            int *fds;
            uint32_t num_files;
            DfmFileRange *ranges;
            uint32_t num_ranges;
        } from_file_ranges;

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
            unsigned int num_jit;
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
            DfmGpuJitKernel **jit_res;
            DfmM4JitView *jit_views;
        } invoke;

        struct {
            uint64_t target_seq; /* 0 = full sync + drain */
        } sync;

        struct {
            DfmGpuEvent *event;
            uint64_t value;
        } wait_event;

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

        struct {
            DfmGpuBuf **bufs;
            DfmGpuBacking **pinned;
            uint32_t count;
            uint32_t skipped_init;
        } prefault;
    } u;
};

static ErlNifResourceType *DFM_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_RUNTIME_TYPE = NULL;
static ErlNifResourceType *DFM_CPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_STREAM_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_JIT_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_DLPACK_CAPSULE_TYPE = NULL;
static ErlNifResourceType *DFM_DLPACK_CPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_TIERED_TABLE_TYPE = NULL;
static ErlNifResourceType *DFM_TIERED_ASYNC_TICKET_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_EVENT_TYPE = NULL;

static void dfm_tiered_table_dtor(ErlNifEnv *env, void *obj);
static void dfm_tt_async_ticket_dtor(ErlNifEnv *env, void *obj);
static void dfm_gpu_event_dtor(ErlNifEnv *env, void *obj);

/*
 * Process-lifetime Mojo runtime lock & hot-upgrade ABI contract.
 * Bump DFM_NIF_STATE_ABI whenever ANY resource struct layout, dtor contract,
 * DfmRtState, DfmNifPriv, DfmCpuPool, DfmStackTrampolinePool, DfmRangeJob,
 * DfmGpuDevice, DfmGpuStream, DfmGpuBacking, DfmGpuJob, DfmGpuJitKernel,
 * DfmMetalSlab, DfmDlpackCapsule, DfmDlpackCpuBuf, or synchronization protocol changes.
 */
#define DFM_NIF_PRIV_MAGIC 0x44464d4eu
#define DFM_NIF_STATE_ABI  26u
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
    int m4_jit_ok;
    uint32_t m4_jit_lang;
    uint32_t m4_api_version;
    int m4_apple11;
    int m4_metal41_ok;
    uint32_t m4_persistent_tg_128;
    uint32_t m4_gpu_core_count;
    char m4_ctx_reason[128];
    int m4_shader_validation;
    uint64_t m4_registry_id;
    char m4_device_name[128];
    char m4_gpu_arch[64];
    char m4_os_build[32];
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

/* Compile-time ABI v26 layout & constant pins (portable across LP64 targets). */
_Static_assert(DFM_NIF_STATE_ABI == 26u, "Update ABI layout pins when bumping DFM_NIF_STATE_ABI");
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
_Static_assert(sizeof(DfmM4Counters) == 152, "DfmM4Counters ABI size mismatch");
_Static_assert(offsetof(DfmM4Counters, concurrent_exec_count) == 120, "DfmM4Counters.concurrent_exec_count offset mismatch");
_Static_assert(offsetof(DfmM4Counters, concurrent_barrier_count) == 128, "DfmM4Counters.concurrent_barrier_count offset mismatch");
_Static_assert(offsetof(DfmM4Counters, residency_count) == 136, "DfmM4Counters.residency_count offset mismatch");
_Static_assert(offsetof(DfmM4Counters, residency_renewals) == 144, "DfmM4Counters.residency_renewals offset mismatch");
_Static_assert(
    offsetof(DfmRtState, m4_ctx_state) ==
        offsetof(DfmRtState, m4_counters) + sizeof(DfmM4Counters),
    "DfmRtState.m4_ctx_state offset mismatch"
);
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
_Static_assert(sizeof(DfmGpuJitKernel) == 400, "DfmGpuJitKernel 64-bit ABI size mismatch");
_Static_assert(sizeof(DfmGpuBacking) == 176, "DfmGpuBacking 64-bit ABI size mismatch");
_Static_assert(offsetof(DfmGpuBacking, alloc_flags) == 68, "DfmGpuBacking.alloc_flags 64-bit offset mismatch");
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
