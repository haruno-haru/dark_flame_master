#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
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
#define DFM_ALLOC_DEFAULT 0u
#define DFM_ALLOC_PERSISTENT_WEIGHT 1u
#define DFM_FILE_LOAD_CHUNK_BYTES (4 * 1024 * 1024)
#define DFM_FILE_LOAD_MAX_OPEN_FILES 256u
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

#include "../dfm_dlpack_abi.h"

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
