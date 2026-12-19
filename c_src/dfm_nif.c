#define _GNU_SOURCE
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
#include <unistd.h>

#ifndef RTLD_NODELETE
#error "DarkFlameMaster NIF requires RTLD_NODELETE"
#endif

#define DFM_DLOPEN_FLAGS (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE)
#define DFM_STACK_IO_CAP 64
#define DFM_STACK_DIMS_CAP 16
#define DFM_STACK_THREADS_CAP 16
#define DFM_DISCRETE_MIN_ALIGN 256
#define DFM_WORKER_STACK_BYTES (2 * 1024 * 1024)
#define DFM_MEM_MODE_AUTO 0
#define DFM_MEM_MODE_DISCRETE 1
#define DFM_MEM_MODE_UNIFIED 2
#define DFM_MEM_MODE_AUTO_UNIFIED 3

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

typedef uint64_t (*dfm_gpu_init_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_exec_fn)(
    uint64_t ctx_addr,
    uint64_t state_addr,
    uint64_t scratch_addr,
    const uint64_t *dev_ins,
    const uint64_t *dev_outs,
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
    ERL_NIF_TERM oom_hard;
    ERL_NIF_TERM oom_retry;
    ERL_NIF_TERM dlopen_failed;
    ERL_NIF_TERM runtime_mismatch;
    ERL_NIF_TERM foreign_runtime;
    ERL_NIF_TERM runtime_not_locked;
    ERL_NIF_TERM kernel_error;
    /* Map key atoms for counters / memory_info / device_info */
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
    ERL_NIF_TERM k_alloc_seq;
    ERL_NIF_TERM k_retired_kernels;
    ERL_NIF_TERM k_pending_retire_kernels;
    ERL_NIF_TERM k_destroyed_kernels;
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
} DfmRuntime;

typedef struct {
    uint64_t ctx_addr;
    dfm_cpu_ctx_destroy_fn ctx_destroy;
} DfmCpuCtx;

typedef struct DfmGpuCtx DfmGpuCtx;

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
} DfmMetalSlab;

typedef struct {
    uint64_t buf_addr;
    void *host_mem;
    DfmMetalSlab *slab;
    int64_t alloc_bytes;
} PooledGpuBuf;

typedef struct DfmGpuBacking {
    DfmGpuCtx *ctx;
    uint64_t buf_addr;
    void *host_mem;
    DfmMetalSlab *slab;
    int64_t alloc_bytes;
    _Atomic int32_t refcount;
    _Atomic uint64_t last_used_seq;
    struct DfmGpuBacking *next;
} DfmGpuBacking;

typedef struct DfmRetiredKernel {
    uint64_t state_addr;
    dfm_gpu_destroy_fn destroy_fn;
    uint64_t last_used_seq;
    struct DfmRetiredKernel *next;
} DfmRetiredKernel;

/*
 * Lock ordering & scheduler discipline for DfmGpuCtx:
 *   1. Strict hierarchy: exec_lock -> retire_lock (NEVER acquire exec_lock while holding retire_lock).
 *   2. exec_lock is STRICTLY Dirty NIFs only (never acquired on normal schedulers or GC dtors).
 *   3. retire_lock guards < 50 ns pointer/list mutations only (zero ERTS term parsing or GPU calls).
 *   4. NEVER call enif_release_resource while holding either lock.
 *   5. DfmGpuCtx is pinned for OS process lifetime (singleton per physical GPU), matching
 *      RTLD_NODELETE runtime/kernel libraries so ctx teardown never races with exit() or normal schedulers.
 */
struct DfmGpuCtx {
    uint64_t ctx_addr;
    uint64_t empty_buf_addr;
    int locks_initialized;

    pthread_mutex_t exec_lock;
    pthread_mutex_t retire_lock;

    dfm_gpu_ctx_sync_fn ctx_sync;
    dfm_gpu_mem_info_fn mem_info;
    dfm_gpu_buf_alloc_fn buf_alloc;
    dfm_gpu_buf_wrap_host_fn buf_wrap_host;
    dfm_gpu_buf_subview_fn buf_subview;
    dfm_gpu_buf_upload_fn buf_upload;
    dfm_gpu_buf_to_host_fn buf_to_host;
    dfm_gpu_buf_destroy_fn buf_destroy;

    int32_t device_id;
    int unified_mem;
    int use_metal_slabs;
    int is_hip;
    int64_t page_size;
    int64_t total_vram;
    int64_t slab_max_bytes;
    char device_name[128];
    char device_api[32];

    DfmMetalSlab *slabs;
    int slab_count;
    int64_t slab_total_bytes;

    _Atomic int64_t memory_limit;
    _Atomic int64_t cache_limit;

    uint64_t scratch_addr;
    _Atomic int64_t scratch_bytes;

    uint64_t submitted_seq;
    uint64_t completed_seq;

    /* Dynamically sized pool of idle ready-to-reuse buffers (bounded by cache_limit bytes). */
    PooledGpuBuf *pool;
    int pool_count;
    int pool_cap;
    int64_t pool_bytes;

    /* Buffers/kernels whose BEAM refs hit 0 while still in-flight on the GPU stream (exec_lock). */
    DfmGpuBacking *pending_retire;
    int64_t pending_retire_bytes;
    DfmRetiredKernel *pending_retire_kernels;
    uint64_t pending_retire_kernels_count;

    /* Retired lists populated by non-blocking dtors under retire_lock. */
    DfmGpuBacking *retired;
    DfmRetiredKernel *retired_kernels;

    /* Atomic telemetry counters (read lock-free on normal schedulers). */
    _Atomic int64_t live_bytes;
    _Atomic int64_t retired_bytes;
    _Atomic int64_t peak_bytes;
    _Atomic uint64_t alloc_seq;
    _Atomic uint64_t retired_kernels_count;
    _Atomic uint64_t destroyed_kernels_count;
};

typedef struct {
    DfmGpuCtx *ctx;
    DfmGpuBacking *backing; /* NULL for zero-byte buffers or once deallocated */
    int64_t nbytes;
    int deallocated;
} DfmGpuBuf;

typedef struct {
    DfmGpuCtx *ctx;
    uint64_t state_addr;
    dfm_gpu_exec_fn exec_fn;
    dfm_gpu_destroy_fn destroy_fn;
    DfmRetiredKernel *retire_node; /* Pre-allocated at load time so dtor never mallocs */
    _Atomic uint64_t last_used_seq;
} DfmGpuKernel;

static ErlNifResourceType *DFM_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_RUNTIME_TYPE = NULL;
static ErlNifResourceType *DFM_CPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_KERNEL_TYPE = NULL;

/*
 * Process-lifetime Mojo runtime lock & hot-upgrade ABI contract.
 * Bump DFM_NIF_STATE_ABI whenever ANY resource struct layout, dtor contract,
 * DfmRtState, DfmNifPriv, DfmCpuPool, DfmRangeJob, or the CPU worker pool
 * synchronization protocol changes.
 */
#define DFM_NIF_PRIV_MAGIC 0x44464d4eu
#define DFM_NIF_STATE_ABI  8u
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
#else
    sched_yield();
#endif
}

typedef struct {
    int32_t device_id;
    DfmGpuCtx *ctx; /* pinned for process lifetime via enif_keep_resource */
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
    DfmCpuPool cpu_pool;
} DfmRtState;

typedef struct {
    uint32_t magic;
    uint32_t abi;
    int pinned;
    DfmRtState *rt;
} DfmNifPriv;

static DfmRtState g_local_rt_state = {
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .locked = 0,
    .tainted = 0,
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
    }
};
static _Atomic(DfmRtState *) g_rt_ptr = &g_local_rt_state;
static DfmNifPriv g_dfm_priv = {
    .magic = DFM_NIF_PRIV_MAGIC,
    .abi = DFM_NIF_STATE_ABI,
    .pinned = 0,
    .rt = &g_local_rt_state
};

static inline DfmRtState *get_rt(void) {
    return atomic_load_explicit(&g_rt_ptr, memory_order_acquire);
}

static inline int is_runtime_locked(void) {
    return atomic_load_explicit(&get_rt()->locked, memory_order_acquire) != 0;
}

/* ---------------- Common Term & Allocation Helpers ---------------- */

static ERL_NIF_TERM make_bin_len(ErlNifEnv *env, const char *s, size_t len) {
    ERL_NIF_TERM term;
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

/*
 * Strict binary dependency verification for zero-Modular-runtime standalone CPU libraries.
 * Returns 1 ONLY when `path` is a valid regular native shared library whose dynamic
 * dependencies are exclusively allowlisted OS C/math runtime libraries.
 */
static int pread_exact(int fd, void *buf, size_t len, off_t off) {
    unsigned char *dst = (unsigned char *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

static int has_prefix(const char *s, const char *prefix) {
    size_t plen = strlen(prefix);
    return strncmp(s, prefix, plen) == 0;
}

static int is_modular_runtime_basename(const char *bn) {
    if (!bn || bn[0] == '\0') return 0;
    static const char *const k_mod_prefixes[] = {
        "libKGENCompilerRTShared",
        "libKGENPassCLOptions",
        "libAsyncRTMojoBindings",
        "libAsyncRTRuntimeGlobals",
        "libMSupportGlobals",
        "libLLVMSupport",
        "libMDriverCompilation",
        "libMDriver",
        "libMGPRT",
        "libmax_profiler_shim",
        "libmax"
    };
    for (size_t i = 0; i < sizeof(k_mod_prefixes) / sizeof(k_mod_prefixes[0]); i++) {
        size_t plen = strlen(k_mod_prefixes[i]);
        if (strncmp(bn, k_mod_prefixes[i], plen) == 0 &&
            (bn[plen] == '.' || bn[plen] == '\0')) {
            return 1;
        }
    }
    return 0;
}

#if defined(__linux__)
static int is_versioned_so_dep(const char *dep, const char *stem) {
    if (!has_prefix(dep, stem)) return 0;
    size_t plen = strlen(stem);
    const char *p = dep + plen;
    if (*p == '\0') return 1;
    if (*p != '.') return 0;
    p++;
    if (*p < '0' || *p > '9') return 0;
    int prev_dot = 0;
    while (*p != '\0') {
        if (*p >= '0' && *p <= '9') {
            prev_dot = 0;
        } else if (*p == '.' && !prev_dot) {
            prev_dot = 1;
        } else {
            return 0;
        }
        p++;
    }
    return !prev_dot;
}

static int is_safe_prefixed_so_dep(const char *dep, const char *prefix) {
    if (!has_prefix(dep, prefix)) return 0;
    size_t plen = strlen(prefix);
    size_t len = strlen(dep);
    size_t suffix_len = 0;
    if (len > plen + 5 && strcmp(dep + len - 5, ".so.1") == 0) {
        suffix_len = 5;
    } else if (len > plen + 5 && strcmp(dep + len - 5, ".so.2") == 0) {
        suffix_len = 5;
    } else if (len > plen + 3 && strcmp(dep + len - 3, ".so") == 0) {
        suffix_len = 3;
    } else {
        return 0;
    }
    size_t mid_end = len - suffix_len;
    if (mid_end <= plen) return 0;
    for (size_t i = 0; i < len; i++) {
        char c = dep[i];
        int ok_ch = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                    c == '_' || c == '.' || c == '-';
        if (!ok_ch) return 0;
    }
    return 1;
}
#endif

static int is_allowed_standalone_dep(const char *dep) {
    if (!dep || dep[0] == '\0') return 0;
#if defined(__APPLE__)
    if (strstr(dep, "..") != NULL) return 0;
    if (!has_prefix(dep, "/usr/lib/libSystem.")) return 0;
    if (strchr(dep + 9, '/') != NULL) return 0;
    return 1;
#elif defined(__linux__)
    if (strchr(dep, '/') != NULL || strstr(dep, "..") != NULL) return 0;
    return is_versioned_so_dep(dep, "libc.so") ||
           is_versioned_so_dep(dep, "libm.so") ||
           is_versioned_so_dep(dep, "libgcc_s.so") ||
           is_versioned_so_dep(dep, "libpthread.so") ||
           is_versioned_so_dep(dep, "libdl.so") ||
           is_versioned_so_dep(dep, "librt.so") ||
           is_versioned_so_dep(dep, "libatomic.so") ||
           is_versioned_so_dep(dep, "ld-linux.so") ||
           is_safe_prefixed_so_dep(dep, "libc.musl-") ||
           is_safe_prefixed_so_dep(dep, "ld-musl-") ||
           is_safe_prefixed_so_dep(dep, "ld-linux-");
#else
    (void)dep;
    return 0;
#endif
}

#if defined(__APPLE__)
static int verify_macho_cmds(const struct mach_header_64 *hdr, const unsigned char *cmds) {
    if (!hdr || !cmds) return 0;
    if (hdr->magic != MH_MAGIC_64 ||
        hdr->filetype != MH_DYLIB ||
        hdr->ncmds == 0 ||
        hdr->sizeofcmds == 0 ||
        hdr->sizeofcmds > 16u * 1024u * 1024u) {
        return 0;
    }
    size_t off = 0;
    for (uint32_t i = 0; i < hdr->ncmds; i++) {
        if (off + sizeof(struct load_command) > hdr->sizeofcmds) {
            return 0;
        }
        struct load_command lc;
        memcpy(&lc, cmds + off, sizeof(lc));
        if (lc.cmdsize < sizeof(struct load_command) ||
            (lc.cmdsize % 4u) != 0 ||
            lc.cmdsize > hdr->sizeofcmds - off) {
            return 0;
        }
        int is_dep_cmd =
            (lc.cmd == LC_LOAD_DYLIB ||
             lc.cmd == LC_LOAD_WEAK_DYLIB ||
             lc.cmd == LC_REEXPORT_DYLIB ||
             lc.cmd == LC_LAZY_LOAD_DYLIB
#ifdef LC_LOAD_UPWARD_DYLIB
             || lc.cmd == LC_LOAD_UPWARD_DYLIB
#endif
            );
        if (is_dep_cmd) {
            if (lc.cmdsize < sizeof(struct dylib_command)) {
                return 0;
            }
            struct dylib_command dc;
            memcpy(&dc, cmds + off, sizeof(dc));
            uint32_t noff = dc.dylib.name.offset;
            if (noff < sizeof(struct dylib_command) || noff >= lc.cmdsize) {
                return 0;
            }
            const char *name = (const char *)(cmds + off + noff);
            size_t max_len = lc.cmdsize - noff;
            if (memchr(name, '\0', max_len) == NULL || !is_allowed_standalone_dep(name)) {
                return 0;
            }
        } else if (lc.cmd == LC_LOAD_DYLINKER ||
                   lc.cmd == LC_SUB_FRAMEWORK ||
                   lc.cmd == LC_SUB_UMBRELLA ||
                   lc.cmd == LC_SUB_CLIENT ||
                   lc.cmd == LC_SUB_LIBRARY ||
                   lc.cmd == LC_RPATH ||
                   lc.cmd == LC_DYLD_ENVIRONMENT ||
                   lc.cmd == LC_LOADFVMLIB ||
                   lc.cmd == LC_PREBOUND_DYLIB) {
            return 0;
        }
        off += lc.cmdsize;
    }
    return 1;
}
#elif defined(__linux__)
#ifndef DT_DEPAUDIT
#define DT_DEPAUDIT 0x6ffffefb
#endif
#ifndef DT_AUDIT
#define DT_AUDIT 0x6ffffefc
#endif

static int elf64_validate_loads(const Elf64_Phdr *phdrs, uint16_t phnum, uint64_t fsize) {
    for (uint16_t i = 0; i < phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        if (phdrs[i].p_filesz > phdrs[i].p_memsz ||
            phdrs[i].p_offset > fsize ||
            phdrs[i].p_filesz > fsize - phdrs[i].p_offset ||
            phdrs[i].p_vaddr > UINT64_MAX - phdrs[i].p_memsz) {
            return 0;
        }
        if (phdrs[i].p_memsz == 0) continue;
        uint64_t v0 = phdrs[i].p_vaddr;
        uint64_t e0 = v0 + phdrs[i].p_memsz;
        for (uint16_t j = (uint16_t)(i + 1); j < phnum; j++) {
            if (phdrs[j].p_type != PT_LOAD || phdrs[j].p_memsz == 0) continue;
            if (phdrs[j].p_vaddr > UINT64_MAX - phdrs[j].p_memsz) return 0;
            uint64_t v1 = phdrs[j].p_vaddr;
            uint64_t e1 = v1 + phdrs[j].p_memsz;
            if (v0 < e1 && v1 < e0) {
                return 0;
            }
        }
    }
    return 1;
}

static int elf64_vaddr_to_offset(
    const Elf64_Phdr *phdrs,
    uint16_t phnum,
    uint64_t fsize,
    uint64_t vaddr,
    uint64_t len,
    uint64_t *off_out
) {
    if (len == 0 || vaddr > UINT64_MAX - len) return 0;
    for (uint16_t i = 0; i < phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        if (vaddr >= phdrs[i].p_vaddr &&
            vaddr - phdrs[i].p_vaddr <= phdrs[i].p_filesz &&
            len <= phdrs[i].p_filesz - (vaddr - phdrs[i].p_vaddr)) {
            uint64_t off_in_seg = vaddr - phdrs[i].p_vaddr;
            if (phdrs[i].p_offset <= fsize &&
                off_in_seg <= fsize - phdrs[i].p_offset &&
                len <= fsize - phdrs[i].p_offset - off_in_seg) {
                *off_out = phdrs[i].p_offset + off_in_seg;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}
#endif

static int verify_binary_fd_is_standalone(int fd, uint64_t fsize) {
    int ok = 0;
#if defined(__APPLE__)
    if (fsize < sizeof(struct mach_header_64)) {
        return 0;
    }
    struct mach_header_64 hdr;
    if (!pread_exact(fd, &hdr, sizeof(hdr), 0) ||
        hdr.magic != MH_MAGIC_64 ||
        hdr.filetype != MH_DYLIB ||
        hdr.ncmds == 0 ||
        hdr.sizeofcmds == 0 ||
        hdr.sizeofcmds > 16u * 1024u * 1024u ||
        (uint64_t)hdr.sizeofcmds > fsize - sizeof(hdr)) {
        return 0;
    }
    unsigned char *cmds = (unsigned char *)malloc(hdr.sizeofcmds);
    if (!cmds || !pread_exact(fd, cmds, hdr.sizeofcmds, (off_t)sizeof(hdr))) {
        free(cmds);
        return 0;
    }
    ok = verify_macho_cmds(&hdr, cmds);
    free(cmds);
#elif defined(__linux__)
    if (fsize < sizeof(Elf64_Ehdr)) {
        return 0;
    }
    Elf64_Ehdr ehdr;
    if (!pread_exact(fd, &ehdr, sizeof(ehdr), 0) ||
        memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
        ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
        ehdr.e_ident[EI_DATA] != ELFDATA2LSB ||
        ehdr.e_type != ET_DYN ||
        ehdr.e_phentsize != sizeof(Elf64_Phdr) ||
        ehdr.e_phnum == 0 || ehdr.e_phnum > 256) {
        return 0;
    }
    uint64_t ph_bytes = (uint64_t)ehdr.e_phnum * sizeof(Elf64_Phdr);
    if (ehdr.e_phoff > fsize || ph_bytes > fsize - ehdr.e_phoff) {
        return 0;
    }
    Elf64_Phdr *phdrs = (Elf64_Phdr *)malloc((size_t)ph_bytes);
    if (!phdrs || !pread_exact(fd, phdrs, (size_t)ph_bytes, (off_t)ehdr.e_phoff)) {
        free(phdrs);
        return 0;
    }
    if (!elf64_validate_loads(phdrs, ehdr.e_phnum, fsize)) {
        free(phdrs);
        return 0;
    }
    int dyn_idx = -1;
    int dyn_count_ph = 0;
    for (uint16_t i = 0; i < ehdr.e_phnum; i++) {
        if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn_idx = (int)i;
            dyn_count_ph++;
        }
    }
    if (dyn_count_ph != 1) {
        free(phdrs);
        return 0;
    }
    Elf64_Phdr dyn_ph = phdrs[dyn_idx];
    uint64_t dyn_resolved_off = 0;
    if (dyn_ph.p_filesz == 0 ||
        dyn_ph.p_filesz > 4u * 1024u * 1024u ||
        (dyn_ph.p_filesz % sizeof(Elf64_Dyn)) != 0 ||
        dyn_ph.p_memsz != dyn_ph.p_filesz ||
        !elf64_vaddr_to_offset(phdrs, ehdr.e_phnum, fsize, dyn_ph.p_vaddr, dyn_ph.p_filesz, &dyn_resolved_off) ||
        dyn_resolved_off != dyn_ph.p_offset) {
        free(phdrs);
        return 0;
    }
    Elf64_Dyn *dyns = (Elf64_Dyn *)malloc((size_t)dyn_ph.p_filesz);
    if (!dyns || !pread_exact(fd, dyns, (size_t)dyn_ph.p_filesz, (off_t)dyn_ph.p_offset)) {
        free(dyns);
        free(phdrs);
        return 0;
    }
    size_t ndyns = (size_t)(dyn_ph.p_filesz / sizeof(Elf64_Dyn));
    int saw_dt_null = 0, strtab_count = 0, strsz_count = 0, has_needed = 0, disallowed_tag = 0;
    uint64_t strtab_vaddr = 0, strsz = 0;
    for (size_t i = 0; i < ndyns; i++) {
        Elf64_Sxword tag = dyns[i].d_tag;
        if (tag == DT_NULL) {
            saw_dt_null = 1;
            break;
        }
        if (tag == DT_STRTAB) {
            strtab_count++;
            if (strtab_count > 1) {
                disallowed_tag = 1;
                break;
            }
            strtab_vaddr = (uint64_t)dyns[i].d_un.d_ptr;
        } else if (tag == DT_STRSZ) {
            strsz_count++;
            if (strsz_count > 1) {
                disallowed_tag = 1;
                break;
            }
            strsz = (uint64_t)dyns[i].d_un.d_val;
        } else if (tag == DT_NEEDED) {
            has_needed = 1;
        } else if (tag == DT_RPATH ||
                   tag == DT_RUNPATH ||
                   tag == (Elf64_Sxword)DT_AUDIT ||
                   tag == (Elf64_Sxword)DT_DEPAUDIT ||
                   tag == DT_AUXILIARY ||
                   tag == DT_FILTER) {
            disallowed_tag = 1;
            break;
        }
    }
    if (disallowed_tag || !saw_dt_null) {
        ok = 0;
    } else if (!has_needed) {
        ok = 1;
    } else if (strtab_count == 1 && strsz_count == 1 && strsz > 0 && strsz <= 16u * 1024u * 1024u) {
        uint64_t strtab_off = 0;
        if (elf64_vaddr_to_offset(phdrs, ehdr.e_phnum, fsize, strtab_vaddr, strsz, &strtab_off)) {
            char *strtab = (char *)malloc((size_t)strsz);
            if (strtab && pread_exact(fd, strtab, (size_t)strsz, (off_t)strtab_off)) {
                ok = 1;
                for (size_t i = 0; i < ndyns; i++) {
                    if (dyns[i].d_tag == DT_NULL) break;
                    if (dyns[i].d_tag == DT_NEEDED) {
                        uint64_t idx = (uint64_t)dyns[i].d_un.d_val;
                        if (idx >= strsz ||
                            memchr(strtab + idx, '\0', (size_t)(strsz - idx)) == NULL ||
                            !is_allowed_standalone_dep(strtab + idx)) {
                            ok = 0;
                            break;
                        }
                    }
                }
            }
            free(strtab);
        }
    }
    free(dyns);
    free(phdrs);
#else
    (void)fd;
    (void)fsize;
#endif
    return ok;
}

static int open_and_verify_standalone(const char *path, struct stat *st_out) {
    if (!path || path[0] == '\0') return -1;
#ifdef O_CLOEXEC
    int fd = open(path, O_RDONLY | O_CLOEXEC);
#else
    int fd = open(path, O_RDONLY);
#endif
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close(fd);
        return -1;
    }
    if (!verify_binary_fd_is_standalone(fd, (uint64_t)st.st_size)) {
        close(fd);
        return -1;
    }
    if (st_out) {
        *st_out = st;
    }
    return fd;
}

static int verify_binary_is_standalone(const char *path) {
    int fd = open_and_verify_standalone(path, NULL);
    if (fd < 0) return 0;
    close(fd);
    return 1;
}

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
 * shared library even before any Modular runtime is locked, while keeping strict
 * runtime-lock, TOCTOU, and post-dlopen verification guarantees for every binary.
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

static void update_peak_bytes(DfmGpuCtx *c, int64_t current) {
    int64_t prev = atomic_load_explicit(&c->peak_bytes, memory_order_relaxed);
    while (current > prev) {
        if (atomic_compare_exchange_weak_explicit(
                &c->peak_bytes, &prev, current, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static int64_t add_sat_i64(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) return INT64_MAX;
    if (b < 0 && a < INT64_MIN - b) return INT64_MIN;
    return a + b;
}

/* Quantize allocation sizes into 1/8 power-of-2 buckets (<= 12.5% waste) for exact-bucket pool reuse. */
static int64_t quantize_alloc_bytes(DfmGpuCtx *c, int64_t nbytes) {
    int64_t min_unit = (c->unified_mem && !c->use_metal_slabs && c->page_size > 0)
        ? c->page_size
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

static int32_t gpu_sync_locked(DfmGpuCtx *c) {
    int32_t rc = c->ctx_sync(c->ctx_addr);
    if (rc == 0) {
        c->completed_seq = c->submitted_seq;
    }
    return rc;
}

static void free_slab_spans(DfmSlabSpan *sp) {
    while (sp != NULL) {
        DfmSlabSpan *next = sp->next;
        free(sp);
        sp = next;
    }
}

static void destroy_metal_slab_locked(DfmGpuCtx *c, DfmMetalSlab *slab, int already_synced) {
    if (!slab) return;
    /* Wait for in-flight Metal command buffers before unmapping a wrapped host slab. */
    if (!already_synced && c->submitted_seq != c->completed_seq) {
        gpu_sync_locked(c);
    }
    DfmMetalSlab **pp = &c->slabs;
    while (*pp != NULL) {
        if (*pp == slab) {
            *pp = slab->next;
            c->slab_count--;
            c->slab_total_bytes -= slab->capacity;
            break;
        }
        pp = &(*pp)->next;
    }
    free_slab_spans(slab->free_list);
    if (slab->slab_buf_addr != 0) {
        c->buf_destroy(slab->slab_buf_addr);
    }
    free(slab->base_host);
    free(slab);
}

static void slab_release_slice_locked(DfmGpuCtx *c, DfmMetalSlab *slab, void *host_mem, int64_t alloc_bytes, int already_synced) {
    if (!slab) return;
    /* Wait for in-flight Metal command buffers before returning a slice to free_list or unmapping. */
    if (!already_synced && c->submitted_seq != c->completed_seq) {
        gpu_sync_locked(c);
        already_synced = 1;
    }
    slab->alloc_count--;
    if (slab->alloc_count <= 0) {
        destroy_metal_slab_locked(c, slab, already_synced);
        return;
    }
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
        /* On host malloc OOM, span stays unrecycled until slab->alloc_count reaches 0 (bounded to slab lifetime). */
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

static uint64_t slab_alloc_locked(
    DfmGpuCtx *c,
    int64_t ab,
    int64_t mem_limit,
    void **out_host_mem,
    DfmMetalSlab **out_slab
) {
    *out_host_mem = NULL;
    *out_slab = NULL;
    if (!c->use_metal_slabs || ab <= 0 || ab > c->slab_max_bytes) {
        return 0;
    }

    /* Best-fit scan across existing slabs (typically <= 25 slabs total). */
    DfmMetalSlab *best_slab = NULL;
    DfmSlabSpan *best_prev = NULL;
    DfmSlabSpan *best_span = NULL;
    for (DfmMetalSlab *s = c->slabs; s != NULL; s = s->next) {
        DfmSlabSpan *prev = NULL;
        for (DfmSlabSpan *sp = s->free_list; sp != NULL; prev = sp, sp = sp->next) {
            if (sp->len >= ab && (best_span == NULL || sp->len < best_span->len)) {
                best_slab = s;
                best_prev = prev;
                best_span = sp;
                if (sp->len == ab) break;
            }
        }
        if (best_span != NULL && best_span->len == ab) break;
    }

    if (best_span != NULL) {
        int64_t off = best_span->offset;
        uint64_t view = c->buf_subview(c->ctx_addr, best_slab->slab_buf_addr, off, ab);
        if (view == 0) {
            return 0;
        }
        if (best_span->len == ab) {
            if (best_prev != NULL) {
                best_prev->next = best_span->next;
            } else {
                best_slab->free_list = best_span->next;
            }
            free(best_span);
        } else {
            best_span->offset += ab;
            best_span->len -= ab;
        }
        best_slab->alloc_count++;
        *out_host_mem = (uint8_t *)best_slab->base_host + off;
        *out_slab = best_slab;
        return view;
    }

    /* Geometric slab growth: 16 MiB -> 64 MiB -> 256 MiB -> 512 MiB -> slab_max_bytes. */
    int64_t geom;
    if (c->slab_count == 0) {
        geom = (int64_t)16 * 1024 * 1024;
    } else if (c->slab_count == 1) {
        geom = (int64_t)64 * 1024 * 1024;
    } else if (c->slab_count == 2) {
        geom = (int64_t)256 * 1024 * 1024;
    } else if (c->slab_count == 3) {
        geom = (int64_t)512 * 1024 * 1024;
    } else {
        geom = c->slab_max_bytes;
    }
    if (geom > c->slab_max_bytes) geom = c->slab_max_bytes;
    int64_t cap;
    if (mem_limit > 0) {
        int64_t remaining = (mem_limit > c->slab_total_bytes) ? (mem_limit - c->slab_total_bytes) : 0;
        if (geom > remaining) geom = remaining;
        if (geom < ab) geom = ab;
        if (geom > ab && remaining >= ab) {
            cap = (geom / c->page_size) * c->page_size;
            if (cap < ab) cap = align_up_i64(ab, c->page_size);
        } else {
            cap = align_up_i64(geom, c->page_size);
        }
    } else {
        if (geom < ab) geom = ab;
        cap = align_up_i64(geom, c->page_size);
    }
    if (cap <= 0 || cap == INT64_MAX) return 0;

    void *base = NULL;
    if (posix_memalign(&base, (size_t)c->page_size, (size_t)cap) != 0 || base == NULL) {
        return 0;
    }
    uint64_t slab_buf = c->buf_wrap_host(c->ctx_addr, (uint64_t)(uintptr_t)base, cap);
    if (slab_buf == 0) {
        free(base);
        return 0;
    }
    DfmMetalSlab *slab = (DfmMetalSlab *)calloc(1, sizeof(DfmMetalSlab));
    DfmSlabSpan *rem = (cap > ab) ? (DfmSlabSpan *)malloc(sizeof(DfmSlabSpan)) : NULL;
    if (!slab || (cap > ab && !rem)) {
        free(rem);
        free(slab);
        c->buf_destroy(slab_buf);
        free(base);
        return 0;
    }
    uint64_t view = c->buf_subview(c->ctx_addr, slab_buf, 0, ab);
    if (view == 0) {
        free(rem);
        free(slab);
        c->buf_destroy(slab_buf);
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
    slab->next = c->slabs;
    c->slabs = slab;
    c->slab_count++;
    c->slab_total_bytes += cap;
    *out_host_mem = base;
    *out_slab = slab;
    return view;
}

static void destroy_raw_buf(DfmGpuCtx *c, uint64_t buf_addr, void *host_mem, DfmMetalSlab *slab, int64_t alloc_bytes) {
    if (slab != NULL) {
        int synced = 0;
        if (c->submitted_seq != c->completed_seq) {
            gpu_sync_locked(c);
            synced = 1;
        }
        if (buf_addr != 0) {
            c->buf_destroy(buf_addr);
        }
        slab_release_slice_locked(c, slab, host_mem, alloc_bytes, synced);
    } else {
        if (c->unified_mem && host_mem != NULL && c->submitted_seq != c->completed_seq) {
            gpu_sync_locked(c);
        }
        if (buf_addr != 0) {
            c->buf_destroy(buf_addr);
        }
        free(host_mem);
    }
}

static void pool_push_idle_locked(
    DfmGpuCtx *c,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes
) {
    int64_t cap = atomic_load_explicit(&c->cache_limit, memory_order_relaxed);
    if (buf_addr == 0) {
        if (slab == NULL) free(host_mem);
        return;
    }
    if (cap <= 0 || alloc_bytes > cap) {
        destroy_raw_buf(c, buf_addr, host_mem, slab, alloc_bytes);
        return;
    }
    /* Evict oldest entries until this buffer fits under cache_limit. */
    while (c->pool_count > 0 && add_sat_i64(c->pool_bytes, alloc_bytes) > cap) {
        destroy_raw_buf(c, c->pool[0].buf_addr, c->pool[0].host_mem, c->pool[0].slab, c->pool[0].alloc_bytes);
        c->pool_bytes -= c->pool[0].alloc_bytes;
        c->pool_count--;
        if (c->pool_count > 0) {
            memmove(&c->pool[0], &c->pool[1], (size_t)c->pool_count * sizeof(PooledGpuBuf));
        }
    }
    if (c->pool_count == c->pool_cap) {
        int new_cap = (c->pool_cap > 0) ? (c->pool_cap * 2) : 16;
        PooledGpuBuf *grown = (PooledGpuBuf *)realloc(c->pool, (size_t)new_cap * sizeof(PooledGpuBuf));
        if (!grown) {
            destroy_raw_buf(c, buf_addr, host_mem, slab, alloc_bytes);
            return;
        }
        c->pool = grown;
        c->pool_cap = new_cap;
    }
    c->pool[c->pool_count].buf_addr = buf_addr;
    c->pool[c->pool_count].host_mem = host_mem;
    c->pool[c->pool_count].slab = slab;
    c->pool[c->pool_count].alloc_bytes = alloc_bytes;
    c->pool_count++;
    c->pool_bytes += alloc_bytes;
}

static void trim_pool_to_limit_locked(DfmGpuCtx *c) {
    int64_t cap = atomic_load_explicit(&c->cache_limit, memory_order_relaxed);
    if (cap <= 0) {
        for (int i = 0; i < c->pool_count; i++) {
            destroy_raw_buf(c, c->pool[i].buf_addr, c->pool[i].host_mem, c->pool[i].slab, c->pool[i].alloc_bytes);
        }
        c->pool_count = 0;
        c->pool_bytes = 0;
        return;
    }
    while (c->pool_count > 0 && c->pool_bytes > cap) {
        destroy_raw_buf(c, c->pool[0].buf_addr, c->pool[0].host_mem, c->pool[0].slab, c->pool[0].alloc_bytes);
        c->pool_bytes -= c->pool[0].alloc_bytes;
        c->pool_count--;
        if (c->pool_count > 0) {
            memmove(&c->pool[0], &c->pool[1], (size_t)c->pool_count * sizeof(PooledGpuBuf));
        }
    }
}

static void flush_pool_locked(DfmGpuCtx *c) {
    for (int i = 0; i < c->pool_count; i++) {
        destroy_raw_buf(c, c->pool[i].buf_addr, c->pool[i].host_mem, c->pool[i].slab, c->pool[i].alloc_bytes);
    }
    c->pool_count = 0;
    c->pool_bytes = 0;
}

static void free_scratch_locked(DfmGpuCtx *c) {
    if (c->scratch_addr != 0) {
        if (c->submitted_seq != c->completed_seq) {
            gpu_sync_locked(c);
        }
        c->buf_destroy(c->scratch_addr);
        c->scratch_addr = 0;
        atomic_store_explicit(&c->scratch_bytes, 0, memory_order_relaxed);
    }
}

/*
 * Must be called with c->exec_lock held.
 * Drains retired buffers and retired kernels once per GPU operation.
 */
static void drain_retired_locked(DfmGpuCtx *c, int force_sync) {
    pthread_mutex_lock(&c->retire_lock);
    DfmGpuBacking *incoming = c->retired;
    c->retired = NULL;
    DfmRetiredKernel *incoming_k = c->retired_kernels;
    c->retired_kernels = NULL;
    pthread_mutex_unlock(&c->retire_lock);

    DfmGpuBacking *work = c->pending_retire;
    c->pending_retire = NULL;
    c->pending_retire_bytes = 0;

    if (incoming != NULL) {
        int64_t popped_bytes = 0;
        DfmGpuBacking *tail = incoming;
        popped_bytes += tail->alloc_bytes;
        while (tail->next != NULL) {
            tail = tail->next;
            popped_bytes += tail->alloc_bytes;
        }
        atomic_fetch_sub_explicit(&c->retired_bytes, popped_bytes, memory_order_relaxed);
        tail->next = work;
        work = incoming;
    }

    DfmRetiredKernel *work_k = c->pending_retire_kernels;
    c->pending_retire_kernels = NULL;

    if (incoming_k != NULL) {
        uint64_t popped_k = 1;
        DfmRetiredKernel *ktail = incoming_k;
        while (ktail->next != NULL) {
            ktail = ktail->next;
            popped_k++;
        }
        atomic_fetch_sub_explicit(&c->retired_kernels_count, popped_k, memory_order_relaxed);
        ktail->next = work_k;
        work_k = incoming_k;
    }

    if (force_sync && (work != NULL || work_k != NULL) && c->submitted_seq != c->completed_seq) {
        gpu_sync_locked(c);
    }

    DfmGpuBacking *still_pending = NULL;
    int64_t still_pending_bytes = 0;
    while (work != NULL) {
        DfmGpuBacking *b = work;
        work = work->next;
        b->next = NULL;

        uint64_t last_seq = atomic_load_explicit(&b->last_used_seq, memory_order_acquire);
        if (last_seq > c->completed_seq) {
            b->next = still_pending;
            still_pending = b;
            still_pending_bytes += b->alloc_bytes;
        } else {
            pool_push_idle_locked(c, b->buf_addr, b->host_mem, b->slab, b->alloc_bytes);
            free(b);
        }
    }
    c->pending_retire = still_pending;
    c->pending_retire_bytes = still_pending_bytes;

    DfmRetiredKernel *still_pending_k = NULL;
    uint64_t still_pending_k_count = 0;
    while (work_k != NULL) {
        DfmRetiredKernel *rk = work_k;
        work_k = work_k->next;
        rk->next = NULL;

        if (rk->last_used_seq > c->completed_seq) {
            rk->next = still_pending_k;
            still_pending_k = rk;
            still_pending_k_count++;
        } else {
            if (rk->state_addr != 0 && rk->destroy_fn != NULL) {
                rk->destroy_fn(rk->state_addr);
                atomic_fetch_add_explicit(&c->destroyed_kernels_count, 1, memory_order_relaxed);
            }
            free(rk);
        }
    }
    c->pending_retire_kernels = still_pending_k;
    c->pending_retire_kernels_count = still_pending_k_count;
}

/* Must be called with c->retire_lock held! Non-blocking (< 50 ns). */
static void backing_unref_locked(DfmGpuCtx *c, DfmGpuBacking *backing) {
    if (!backing) return;
    int32_t prev = atomic_fetch_sub_explicit(&backing->refcount, 1, memory_order_acq_rel);
    if (prev == 1) {
        backing->next = c->retired;
        c->retired = backing;
        atomic_fetch_sub_explicit(&c->live_bytes, backing->alloc_bytes, memory_order_relaxed);
        atomic_fetch_add_explicit(&c->retired_bytes, backing->alloc_bytes, memory_order_relaxed);
    }
}

static int64_t tracked_total_bytes_locked(DfmGpuCtx *c) {
    int64_t live = atomic_load_explicit(&c->live_bytes, memory_order_relaxed);
    int64_t retired = atomic_load_explicit(&c->retired_bytes, memory_order_relaxed);
    int64_t scratch = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    return add_sat_i64(add_sat_i64(live, retired), add_sat_i64(c->pending_retire_bytes, add_sat_i64(c->pool_bytes, scratch)));
}

static void reclaim_local_locked(DfmGpuCtx *c, int allow_free_scratch) {
    drain_retired_locked(c, 1);
    flush_pool_locked(c);
    if (allow_free_scratch) {
        free_scratch_locked(c);
    }
}

/*
 * Pop an exact size-class bucket from the pool, or allocate fresh VRAM with soft-limit enforcement
 * and one local-reclaim retry. Caller must have already called drain_retired_locked(c, 0) once.
 */
static uint64_t pool_acquire_buf_locked(
    DfmGpuCtx *c,
    int64_t ab,
    int64_t reserved_extra,
    int allow_free_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    int *out_oom_hard
) {
    *out_host_mem = NULL;
    if (out_slab) *out_slab = NULL;
    if (out_oom_hard) *out_oom_hard = 0;

    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && ab > mem_limit) {
        if (out_oom_hard) *out_oom_hard = 1;
        return 0;
    }

    /* Fast exact size-class match when within current memory_limit (pool->live keeps total unchanged). */
    if (mem_limit == 0 || add_sat_i64(tracked_total_bytes_locked(c), reserved_extra) <= mem_limit) {
        for (int i = c->pool_count - 1; i >= 0; i--) {
            if (c->pool[i].alloc_bytes == ab) {
                uint64_t addr = c->pool[i].buf_addr;
                void *hmem = c->pool[i].host_mem;
                DfmMetalSlab *sl = c->pool[i].slab;
                c->pool_bytes -= ab;
                c->pool[i] = c->pool[c->pool_count - 1];
                c->pool_count--;
                *out_host_mem = hmem;
                if (out_slab) *out_slab = sl;
                return addr;
            }
        }
    }

    /* Soft memory limit check: drain retired buffers, evict excess pool entries, try pool reuse, then scratch. */
    if (mem_limit > 0 && add_sat_i64(tracked_total_bytes_locked(c), add_sat_i64(reserved_extra, ab)) > mem_limit) {
        drain_retired_locked(c, 1);

        int match_idx = -1;
        for (int i = c->pool_count - 1; i >= 0; i--) {
            if (c->pool[i].alloc_bytes == ab) {
                match_idx = i;
                break;
            }
        }
        if (match_idx >= 0) {
            /* Evict other oldest pool entries until reusing match_idx fits within memory_limit. */
            int scan = 0;
            while (c->pool_count > 1 &&
                   add_sat_i64(tracked_total_bytes_locked(c), reserved_extra) > mem_limit &&
                   scan < c->pool_count) {
                if (scan == match_idx) {
                    scan++;
                    continue;
                }
                destroy_raw_buf(c, c->pool[scan].buf_addr, c->pool[scan].host_mem, c->pool[scan].slab, c->pool[scan].alloc_bytes);
                c->pool_bytes -= c->pool[scan].alloc_bytes;
                c->pool_count--;
                if (scan < c->pool_count) {
                    memmove(&c->pool[scan], &c->pool[scan + 1], (size_t)(c->pool_count - scan) * sizeof(PooledGpuBuf));
                }
                if (match_idx > scan) match_idx--;
            }
            if (allow_free_scratch &&
                add_sat_i64(tracked_total_bytes_locked(c), reserved_extra) > mem_limit) {
                free_scratch_locked(c);
            }
            if (add_sat_i64(tracked_total_bytes_locked(c), reserved_extra) <= mem_limit) {
                uint64_t addr = c->pool[match_idx].buf_addr;
                void *hmem = c->pool[match_idx].host_mem;
                DfmMetalSlab *sl = c->pool[match_idx].slab;
                c->pool_bytes -= ab;
                c->pool[match_idx] = c->pool[c->pool_count - 1];
                c->pool_count--;
                *out_host_mem = hmem;
                if (out_slab) *out_slab = sl;
                return addr;
            }
            return 0;
        }

        /* No exact match: evict oldest pool entries until fresh allocation fits. */
        while (c->pool_count > 0 &&
               add_sat_i64(tracked_total_bytes_locked(c), add_sat_i64(reserved_extra, ab)) > mem_limit) {
            destroy_raw_buf(c, c->pool[0].buf_addr, c->pool[0].host_mem, c->pool[0].slab, c->pool[0].alloc_bytes);
            c->pool_bytes -= c->pool[0].alloc_bytes;
            c->pool_count--;
            if (c->pool_count > 0) {
                memmove(&c->pool[0], &c->pool[1], (size_t)c->pool_count * sizeof(PooledGpuBuf));
            }
        }
        if (allow_free_scratch &&
            add_sat_i64(tracked_total_bytes_locked(c), add_sat_i64(reserved_extra, ab)) > mem_limit) {
            free_scratch_locked(c);
        }
        if (add_sat_i64(tracked_total_bytes_locked(c), add_sat_i64(reserved_extra, ab)) > mem_limit) {
            return 0;
        }
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        if (c->unified_mem) {
            if (c->use_metal_slabs && ab <= c->slab_max_bytes) {
                DfmMetalSlab *sl = NULL;
                uint64_t view = slab_alloc_locked(c, ab, mem_limit, out_host_mem, &sl);
                if (view != 0) {
                    if (out_slab) *out_slab = sl;
                    return view;
                }
            }
            int64_t wrap_sz = align_up_i64(ab, c->page_size);
            void *mem = NULL;
            if (wrap_sz > 0 && wrap_sz != INT64_MAX &&
                posix_memalign(&mem, (size_t)c->page_size, (size_t)wrap_sz) == 0 && mem != NULL) {
                uint64_t addr = c->buf_wrap_host(c->ctx_addr, (uint64_t)(uintptr_t)mem, wrap_sz);
                if (addr != 0) {
                    *out_host_mem = mem;
                    if (out_slab) *out_slab = NULL;
                    return addr;
                }
                free(mem);
            }
        } else {
            uint64_t addr = c->buf_alloc(c->ctx_addr, ab);
            if (addr != 0) {
                return addr;
            }
        }
        if (attempt == 0) {
            reclaim_local_locked(c, allow_free_scratch);
        }
    }

    return 0;
}

/*
 * Ensure shared scratch capacity without destroying existing scratch if the new allocation cannot
 * fit under memory_limit. Grows geometrically (2x) when feasible to avoid repeated sync+realloc.
 */
static int ensure_scratch_locked(DfmGpuCtx *c, int64_t needed_bytes, int64_t reserved_extra, int *out_oom_hard) {
    if (out_oom_hard) *out_oom_hard = 0;
    if (needed_bytes <= 0) return 0;

    int64_t cur = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    if (c->scratch_addr != 0 && cur >= needed_bytes) {
        return 0;
    }

    int64_t min_ab = quantize_alloc_bytes(c, needed_bytes);
    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && min_ab > mem_limit) {
        if (out_oom_hard) *out_oom_hard = 1;
        return -1;
    }

    /* Check budget assuming old scratch will be freed (without destroying it prematurely!). */
    int64_t projected_without_old = add_sat_i64(tracked_total_bytes_locked(c) - cur, add_sat_i64(reserved_extra, min_ab));
    if (mem_limit > 0 && projected_without_old > mem_limit) {
        drain_retired_locked(c, 1);
        flush_pool_locked(c);
        projected_without_old = add_sat_i64(tracked_total_bytes_locked(c) - cur, add_sat_i64(reserved_extra, min_ab));
        if (projected_without_old > mem_limit) {
            return -1;
        }
    }

    int64_t target_ab = min_ab;
    if (cur > 0) {
        int64_t doubled = quantize_alloc_bytes(c, add_sat_i64(cur, cur));
        if (doubled > target_ab) {
            int64_t proj_doubled = add_sat_i64(tracked_total_bytes_locked(c) - cur, add_sat_i64(reserved_extra, doubled));
            if (mem_limit == 0 || proj_doubled <= mem_limit) {
                target_ab = doubled;
            }
        }
    }

    free_scratch_locked(c);

    for (int attempt = 0; attempt < 2; attempt++) {
        uint64_t addr = c->buf_alloc(c->ctx_addr, target_ab);
        if (addr != 0) {
            c->scratch_addr = addr;
            atomic_store_explicit(&c->scratch_bytes, target_ab, memory_order_relaxed);
            return 0;
        }
        if (attempt == 0) {
            reclaim_local_locked(c, 0);
            target_ab = min_ab;
        }
    }

    return -1;
}

/*
 * Acquire a buffer from the pool/device, shrinking an overgrown scratch buffer back to exact
 * q_scratch (or freeing it before ensure_scratch_locked runs) if memory_limit is tight.
 * Never downgrades an already-determined hard OOM (*out_oom_hard == 1).
 */
static uint64_t acquire_buf_or_shrink_scratch_locked(
    DfmGpuCtx *c,
    int64_t alloc_bytes,
    int64_t reserved_in_call,
    int allow_free_scr,
    int64_t raw_scratch_bytes,
    int64_t q_scratch,
    int keep_exact_scratch,
    void **out_host_mem,
    DfmMetalSlab **out_slab,
    int *out_oom_hard
) {
    uint64_t addr = pool_acquire_buf_locked(
        c, alloc_bytes, reserved_in_call, allow_free_scr, out_host_mem, out_slab, out_oom_hard
    );
    if (addr != 0) return addr;
    if ((out_oom_hard && *out_oom_hard) || raw_scratch_bytes <= 0) return 0;

    int64_t cur_scr = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    if (cur_scr <= q_scratch) return 0;

    free_scratch_locked(c);
    if (keep_exact_scratch) {
        int scr_hard = 0;
        if (ensure_scratch_locked(c, raw_scratch_bytes, add_sat_i64(reserved_in_call, alloc_bytes), &scr_hard) != 0) {
            if (out_oom_hard && scr_hard) *out_oom_hard = 1;
            return 0;
        }
    }
    return pool_acquire_buf_locked(
        c, alloc_bytes, reserved_in_call, allow_free_scr, out_host_mem, out_slab, out_oom_hard
    );
}

static DfmGpuBacking *make_backing(
    DfmGpuCtx *c,
    uint64_t buf_addr,
    void *host_mem,
    DfmMetalSlab *slab,
    int64_t alloc_bytes,
    uint64_t seq
) {
    DfmGpuBacking *bk = (DfmGpuBacking *)malloc(sizeof(DfmGpuBacking));
    if (!bk) return NULL;
    bk->ctx = c;
    bk->buf_addr = buf_addr;
    bk->host_mem = host_mem;
    bk->slab = slab;
    bk->alloc_bytes = alloc_bytes;
    atomic_init(&bk->refcount, 1);
    atomic_init(&bk->last_used_seq, seq);
    bk->next = NULL;
    return bk;
}

static void commit_backing_telemetry(DfmGpuCtx *c, int64_t alloc_bytes) {
    int64_t now_live = atomic_fetch_add_explicit(&c->live_bytes, alloc_bytes, memory_order_relaxed) + alloc_bytes;
    update_peak_bytes(c, now_live);
    atomic_fetch_add_explicit(&c->alloc_seq, 1, memory_order_relaxed);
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

/* Only runs if nif_gpu_init_runtime failed before pinning the singleton ctx. */
static void dfm_gpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuCtx *c = (DfmGpuCtx *)obj;
    if (c->locks_initialized) {
        pthread_mutex_destroy(&c->exec_lock);
        pthread_mutex_destroy(&c->retire_lock);
        c->locks_initialized = 0;
    }
    free(c->pool);
    c->pool = NULL;
}

/* Non-blocking normal-scheduler GC dtor: < 50 ns, zero GPU driver calls. */
static void dfm_gpu_buf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuBuf *b = (DfmGpuBuf *)obj;
    DfmGpuCtx *c = b->ctx;
    if (c != NULL) {
        pthread_mutex_lock(&c->retire_lock);
        DfmGpuBacking *bk = b->backing;
        b->backing = NULL;
        b->deallocated = 1;
        if (bk != NULL) {
            backing_unref_locked(c, bk);
        }
        pthread_mutex_unlock(&c->retire_lock);
        enif_release_resource(c);
        b->ctx = NULL;
    }
}

/* Non-blocking normal-scheduler GC dtor: < 50 ns, zero exec_lock, zero malloc, zero GPU driver calls. */
static void dfm_gpu_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuKernel *k = (DfmGpuKernel *)obj;
    DfmGpuCtx *c = k->ctx;
    DfmRetiredKernel *node = k->retire_node;
    k->retire_node = NULL;
    uint64_t state_addr = k->state_addr;
    dfm_gpu_destroy_fn destroy_fn = k->destroy_fn;
    uint64_t last_seq = atomic_load_explicit(&k->last_used_seq, memory_order_acquire);
    k->state_addr = 0;
    k->destroy_fn = NULL;
    k->ctx = NULL;

    if (c != NULL) {
        if (node != NULL && state_addr != 0 && destroy_fn != NULL) {
            node->state_addr = state_addr;
            node->destroy_fn = destroy_fn;
            node->last_used_seq = last_seq;
            pthread_mutex_lock(&c->retire_lock);
            node->next = c->retired_kernels;
            c->retired_kernels = node;
            atomic_fetch_add_explicit(&c->retired_kernels_count, 1, memory_order_relaxed);
            pthread_mutex_unlock(&c->retire_lock);
        } else {
            free(node);
        }
        enif_release_resource(c);
    } else {
        free(node);
    }
}

/* ---------------- NIF Lifecycle (on_load / on_upgrade) ---------------- */

static void init_atoms(ErlNifEnv *env) {
    g_atoms.ok = enif_make_atom(env, "ok");
    g_atoms.error = enif_make_atom(env, "error");
    g_atoms.nil = enif_make_atom(env, "nil");
    g_atoms.true_atom = enif_make_atom(env, "true");
    g_atoms.false_atom = enif_make_atom(env, "false");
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
    g_atoms.oom_hard = enif_make_atom(env, "oom_hard");
    g_atoms.oom_retry = enif_make_atom(env, "oom_retry");
    g_atoms.dlopen_failed = enif_make_atom(env, "dlopen_failed");
    g_atoms.runtime_mismatch = enif_make_atom(env, "runtime_mismatch");
    g_atoms.foreign_runtime = enif_make_atom(env, "foreign_runtime");
    g_atoms.runtime_not_locked = enif_make_atom(env, "runtime_not_locked");
    g_atoms.kernel_error = enif_make_atom(env, "kernel_error");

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
    g_atoms.k_alloc_seq = enif_make_atom(env, "alloc_seq");
    g_atoms.k_retired_kernels = enif_make_atom(env, "retired_kernels");
    g_atoms.k_pending_retire_kernels = enif_make_atom(env, "pending_retire_kernels");
    g_atoms.k_destroyed_kernels = enif_make_atom(env, "destroyed_kernels");
}

static int init_resource_types(ErlNifEnv *env, int *pinned_out) {
    ErlNifResourceFlags flags = ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER;

    ErlNifResourceType *t_kernel = enif_open_resource_type(env, NULL, "dfm_kernel", NULL, flags, NULL);
    ErlNifResourceType *t_rt = enif_open_resource_type(env, NULL, "dfm_runtime", NULL, flags, NULL);
    ErlNifResourceType *t_cpu_ctx = enif_open_resource_type(env, NULL, "dfm_cpu_ctx", dfm_cpu_ctx_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_ctx = enif_open_resource_type(env, NULL, "dfm_gpu_ctx", dfm_gpu_ctx_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_buf = enif_open_resource_type(env, NULL, "dfm_gpu_buf", dfm_gpu_buf_dtor, flags, NULL);
    ErlNifResourceType *t_gpu_kernel = enif_open_resource_type(env, NULL, "dfm_gpu_kernel", dfm_gpu_kernel_dtor, flags, NULL);

    if (!t_kernel || !t_rt || !t_cpu_ctx || !t_gpu_ctx || !t_gpu_buf || !t_gpu_kernel) {
        return -1;
    }

    if (DFM_KERNEL_TYPE != t_kernel) DFM_KERNEL_TYPE = t_kernel;
    if (DFM_RUNTIME_TYPE != t_rt) DFM_RUNTIME_TYPE = t_rt;
    if (DFM_CPU_CTX_TYPE != t_cpu_ctx) DFM_CPU_CTX_TYPE = t_cpu_ctx;
    if (DFM_GPU_CTX_TYPE != t_gpu_ctx) DFM_GPU_CTX_TYPE = t_gpu_ctx;
    if (DFM_GPU_BUF_TYPE != t_gpu_buf) DFM_GPU_BUF_TYPE = t_gpu_buf;
    if (DFM_GPU_KERNEL_TYPE != t_gpu_kernel) DFM_GPU_KERNEL_TYPE = t_gpu_kernel;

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
            goto fail_unlock;
        }
        basenames[i] = path_basename(paths[i]);
        real_paths[i] = realpath(paths[i], NULL);
        list = tail;
    }
    if (badarg) {
        ret = enif_make_badarg(env);
        goto fail_unlock;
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
        goto fail_unlock;
    }

    dev_t *loaded_devs = (dev_t *)calloc(num_paths, sizeof(dev_t));
    ino_t *loaded_inos = (ino_t *)calloc(num_paths, sizeof(ino_t));
    if (!loaded_devs || !loaded_inos) {
        free(loaded_devs);
        free(loaded_inos);
        ret = make_error_binary(env, "out of memory");
        goto fail_unlock;
    }

    for (unsigned int i = 0; i < num_paths; i++) {
        dlerror();
        void *handle = dlopen(paths[i], DFM_DLOPEN_FLAGS);
        if (!handle) {
            const char *err = dlerror();
            if (i > 0 && (!is_tainted || (size_t)i > rt->lib_count)) {
                char *sha_copy = (char *)malloc(sha_bin.size + 1);
                char **bn_copy = (char **)calloc(i, sizeof(char *));
                dev_t *d_copy = (dev_t *)calloc(i, sizeof(dev_t));
                ino_t *in_copy = (ino_t *)calloc(i, sizeof(ino_t));
                if (sha_copy && bn_copy && d_copy && in_copy) {
                    memcpy(sha_copy, sha_bin.data, sha_bin.size);
                    sha_copy[sha_bin.size] = '\0';
                    size_t copied = 0;
                    for (unsigned int k = 0; k < i; k++) {
                        bn_copy[k] = strdup(basenames[k]);
                        d_copy[k] = loaded_devs[k];
                        in_copy[k] = loaded_inos[k];
                        if (bn_copy[k]) copied++;
                    }
                    if (copied == i) {
                        if (rt->basenames) {
                            for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
                            free(rt->basenames);
                        }
                        free(rt->sha);
                        free(rt->devs);
                        free(rt->inos);
                        rt->sha = sha_copy;
                        rt->sha_len = sha_bin.size;
                        rt->basenames = bn_copy;
                        rt->devs = d_copy;
                        rt->inos = in_copy;
                        rt->lib_count = i;
                        atomic_store_explicit(&rt->tainted, 1, memory_order_release);
                    } else {
                        for (unsigned int k = 0; k < i; k++) free(bn_copy[k]);
                        free(sha_copy); free(bn_copy); free(d_copy); free(in_copy);
                    }
                } else {
                    free(sha_copy); free(bn_copy); free(d_copy); free(in_copy);
                }
            }
            ERL_NIF_TERM detail = enif_make_tuple2(
                env, make_cstr_binary(env, paths[i]), make_cstr_binary(env, err ? err : "dlopen failed")
            );
            free(loaded_devs);
            free(loaded_inos);
            ret = make_error_tagged(env, g_atoms.dlopen_failed, detail);
            goto fail_unlock;
        }
        struct stat st;
        if (stat(paths[i], &st) == 0) {
            loaded_devs[i] = st.st_dev;
            loaded_inos[i] = st.st_ino;
        }
    }

    /* Record permanently mapped basenames & image base addresses for post-dlopen verification. */
    char *sha_final = (char *)malloc(sha_bin.size + 1);
    char **bn_final = (char **)calloc(num_paths, sizeof(char *));
    const void **bases_final = (const void **)calloc(num_paths, sizeof(const void *));
    if (!sha_final || !bn_final || !bases_final) {
        free(sha_final); free(bn_final); free(bases_final);
        free(loaded_devs); free(loaded_inos);
        ret = make_error_binary(env, "out of memory");
        goto fail_unlock;
    }
    memcpy(sha_final, sha_bin.data, sha_bin.size);
    sha_final[sha_bin.size] = '\0';
    for (unsigned int i = 0; i < num_paths; i++) {
        bn_final[i] = strdup(basenames[i]);
        if (!bn_final[i]) {
            for (unsigned int k = 0; k < i; k++) free(bn_final[k]);
            free(sha_final); free(bn_final); free(bases_final);
            free(loaded_devs); free(loaded_inos);
            ret = make_error_binary(env, "out of memory");
            goto fail_unlock;
        }
    }

    unsigned char *found_final = (unsigned char *)calloc(num_paths, sizeof(unsigned char));
    if (!found_final) {
        free(bases_final);
        free(loaded_devs);
        free(loaded_inos);
        for (unsigned int k = 0; k < num_paths; k++) free(bn_final[k]);
        free(bn_final);
        free(sha_final);
        ret = make_error_binary(env, "out of memory");
        goto fail_unlock;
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
    free(found_final);

    if (post.conflict || missing_base) {
        if (rt->basenames) {
            for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
            free(rt->basenames);
        }
        free(rt->sha);
        free(rt->devs);
        free(rt->inos);
        free(bases_final);
        rt->sha = sha_final;
        rt->sha_len = sha_bin.size;
        rt->basenames = bn_final;
        rt->devs = loaded_devs;
        rt->inos = loaded_inos;
        rt->lib_count = num_paths;
        atomic_store_explicit(&rt->tainted, 1, memory_order_release);
        const char *msg = post.conflict
            ? post.conflict_name
            : "preloaded Mojo runtime library not found in OS dynamic loader table";
        ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, msg));
        goto fail_unlock;
    }

    if (is_tainted) {
        free(rt->sha);
        for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
        free(rt->basenames);
        free(rt->devs);
        free(rt->inos);
    }
    free(loaded_devs);
    free(loaded_inos);

    rt->sha = sha_final;
    rt->sha_len = sha_bin.size;
    rt->basenames = bn_final;
    rt->bases = bases_final;
    rt->devs = NULL;
    rt->inos = NULL;
    rt->lib_count = num_paths;
    atomic_store_explicit(&rt->tainted, 0, memory_order_release);
    atomic_store_explicit(&rt->last_loader_gen, current_loader_gen(), memory_order_release);
    atomic_store_explicit(&rt->locked, 1, memory_order_release);

fail_unlock:
    pthread_mutex_unlock(&rt->lock);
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

static DfmGpuCtx *find_pinned_gpu_ctx_locked(DfmRtState *rt_state, int32_t device_id) {
    for (size_t i = 0; i < rt_state->gpu_ctx_count; i++) {
        if (rt_state->gpu_ctxs[i].device_id == device_id) {
            return rt_state->gpu_ctxs[i].ctx;
        }
    }
    return NULL;
}

static ERL_NIF_TERM nif_gpu_device_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmRuntime *rt = NULL;
    int device_id = 0;
    if (!enif_get_resource(env, argv[0], DFM_RUNTIME_TYPE, (void **)&rt) || !rt ||
        !enif_get_int(env, argv[1], &device_id) || device_id < 0) {
        return enif_make_badarg(env);
    }

    DfmRtState *rt_state = get_rt();
    pthread_mutex_lock(&rt_state->lock);
    DfmGpuCtx *existing = find_pinned_gpu_ctx_locked(rt_state, (int32_t)device_id);
    pthread_mutex_unlock(&rt_state->lock);

    char dev_name[128] = {0};
    char dev_api[32] = {0};
    int32_t reported_id = (int32_t)device_id;
    int unified = 0;
    int64_t dev_free = 0, dev_total = 0;

    if (existing != NULL) {
        reported_id = existing->device_id;
        snprintf(dev_name, sizeof(dev_name), "%s", existing->device_name);
        snprintf(dev_api, sizeof(dev_api), "%s", existing->device_api);
        unified = existing->unified_mem;
        dev_total = existing->total_vram;
        pthread_mutex_lock(&existing->exec_lock);
        int64_t f = 0, t = 0;
        if (existing->mem_info(existing->ctx_addr, &f, &t) == 0 && t > 0) {
            dev_free = f;
            dev_total = t;
        }
        pthread_mutex_unlock(&existing->exec_lock);
    } else {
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
        int64_t f = 0, t = 0;
        if (rt->gpu_mem_info(tmp_ctx, &f, &t) == 0 && t > 0) {
            dev_free = f;
            dev_total = t;
        }
        rt->gpu_ctx_destroy(tmp_ctx);
    }

    ERL_NIF_TERM keys[] = {
        g_atoms.k_device_id,
        g_atoms.k_device_name,
        g_atoms.k_device_api,
        g_atoms.k_unified_memory,
        g_atoms.k_device_free,
        g_atoms.k_device_total,
        g_atoms.existing
    };
    ERL_NIF_TERM vals[] = {
        enif_make_int(env, reported_id),
        make_cstr_binary(env, dev_name),
        make_cstr_binary(env, dev_api),
        unified ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_int64(env, dev_free),
        enif_make_int64(env, dev_total),
        existing != NULL ? g_atoms.true_atom : g_atoms.false_atom
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct GPU device info map");
    }
    return enif_make_tuple2(env, g_atoms.ok, map);
}

static int gpu_mode_conflicts(DfmGpuCtx *existing, int requested_mode) {
    if (requested_mode == DFM_MEM_MODE_DISCRETE && existing->unified_mem != 0) return 1;
    if (requested_mode == DFM_MEM_MODE_UNIFIED && existing->unified_mem == 0) return 1;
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
    DfmGpuCtx *existing = find_pinned_gpu_ctx_locked(rt_state, (int32_t)device_id);
    if (existing != NULL) {
        int conflict = gpu_mode_conflicts(existing, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, existing);
        pthread_mutex_unlock(&rt_state->lock);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, existing->unified_mem ? "unified" : "discrete");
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

    DfmGpuCtx *c = (DfmGpuCtx *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuCtx));
    if (!c) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "out of memory");
    }

    memset(c, 0, sizeof(DfmGpuCtx));
    if (pthread_mutex_init(&c->exec_lock, NULL) != 0) {
        enif_release_resource(c);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU exec mutex");
    }
    if (pthread_mutex_init(&c->retire_lock, NULL) != 0) {
        pthread_mutex_destroy(&c->exec_lock);
        enif_release_resource(c);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        return make_error_binary(env, "failed to initialize GPU retire mutex");
    }
    c->locks_initialized = 1;
    c->ctx_addr = ctx_addr;
    c->empty_buf_addr = empty_buf;
    c->device_id = (int32_t)device_id;

    c->ctx_sync = rt->gpu_ctx_sync;
    c->mem_info = rt->gpu_mem_info;
    c->buf_alloc = rt->gpu_buf_alloc;
    c->buf_wrap_host = rt->gpu_buf_wrap_host;
    c->buf_subview = rt->gpu_buf_subview;
    c->buf_upload = rt->gpu_buf_upload;
    c->buf_to_host = rt->gpu_buf_to_host;
    c->buf_destroy = rt->gpu_buf_destroy;

    int32_t reported_id = (int32_t)device_id;
    if (rt->gpu_ctx_info(ctx_addr, c->device_name, (int64_t)sizeof(c->device_name),
                         c->device_api, (int64_t)sizeof(c->device_api), &reported_id) == 0) {
        c->device_name[sizeof(c->device_name) - 1] = '\0';
        c->device_api[sizeof(c->device_api) - 1] = '\0';
        if (reported_id >= 0) c->device_id = reported_id;
    }
    c->is_hip = (strcmp(c->device_api, "hip") == 0);

    long ps = sysconf(_SC_PAGESIZE);
    c->page_size = (ps > 0) ? (int64_t)ps : 4096;

    /*
     * Unified memory detection:
     * - :auto uses native unified memory on Metal (Apple Silicon) and verifies wrap_host_memory.
     *   Discrete CUDA/HIP drivers also succeed on cuMemHostRegister/hipHostRegister by pinning
     *   slow PCIe host RAM, so :auto keeps discrete CUDA/HIP in VRAM.
     * - :auto_unified (from zero-wake unified-memory Linux GPU detection) probes wrap_host_memory
     *   and falls back silently to discrete VRAM if the driver declines host-memory wrapping.
     * - :unified explicitly probes wrap_host_memory and errors if unsupported.
     * - :discrete always allocates native device VRAM buffers.
     */
    int want_unified_probe = (mem_mode == DFM_MEM_MODE_UNIFIED) ||
                             (mem_mode == DFM_MEM_MODE_AUTO_UNIFIED) ||
                             (mem_mode == DFM_MEM_MODE_AUTO && strcmp(c->device_api, "metal") == 0);
    if (want_unified_probe) {
        void *probe_mem = NULL;
        if (posix_memalign(&probe_mem, (size_t)c->page_size, (size_t)c->page_size) == 0 && probe_mem != NULL) {
            uint64_t probe_buf = rt->gpu_buf_wrap_host(ctx_addr, (uint64_t)(uintptr_t)probe_mem, c->page_size);
            if (probe_buf != 0) {
                rt->gpu_buf_destroy(probe_buf);
                c->unified_mem = 1;
            }
            free(probe_mem);
        }
    }
    if (mem_mode == DFM_MEM_MODE_UNIFIED && !c->unified_mem) {
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        c->empty_buf_addr = 0;
        c->ctx_addr = 0;
        enif_release_resource(c);
        return make_error_binary(env, "host-memory wrapping is not supported on this GPU for :unified mode");
    }

    int64_t dev_free = 0, dev_total = 0;
    if (rt->gpu_mem_info(ctx_addr, &dev_free, &dev_total) == 0 && dev_total > 0) {
        c->total_vram = dev_total;
    } else {
        c->total_vram = 0;
    }

    if (c->unified_mem && strcmp(c->device_api, "metal") == 0 && c->buf_subview != NULL) {
        c->use_metal_slabs = 1;
        if (c->total_vram >= (int64_t)24 * 1024 * 1024 * 1024) {
            c->slab_max_bytes = (int64_t)1024 * 1024 * 1024;
        } else if (c->total_vram >= (int64_t)8 * 1024 * 1024 * 1024) {
            c->slab_max_bytes = (int64_t)512 * 1024 * 1024;
        } else {
            c->slab_max_bytes = (int64_t)256 * 1024 * 1024;
        }
    }

    atomic_init(&c->memory_limit, 0);
    atomic_init(&c->cache_limit, 0);
    atomic_init(&c->scratch_bytes, 0);
    atomic_init(&c->live_bytes, 0);
    atomic_init(&c->retired_bytes, 0);
    atomic_init(&c->peak_bytes, 0);
    atomic_init(&c->alloc_seq, 0);
    atomic_init(&c->retired_kernels_count, 0);
    atomic_init(&c->destroyed_kernels_count, 0);

    pthread_mutex_lock(&rt_state->lock);
    DfmGpuCtx *winner = find_pinned_gpu_ctx_locked(rt_state, (int32_t)device_id);
    if (winner != NULL) {
        int conflict = gpu_mode_conflicts(winner, mem_mode);
        ERL_NIF_TERM term = conflict ? 0 : enif_make_resource(env, winner);
        pthread_mutex_unlock(&rt_state->lock);
        rt->gpu_buf_destroy(empty_buf);
        rt->gpu_ctx_destroy(ctx_addr);
        c->empty_buf_addr = 0;
        c->ctx_addr = 0;
        enif_release_resource(c);
        if (conflict) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "GPU context for device_id=%d is already initialized in %s memory mode",
                     device_id, winner->unified_mem ? "unified" : "discrete");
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
            c->empty_buf_addr = 0;
            c->ctx_addr = 0;
            enif_release_resource(c);
            return make_error_binary(env, "out of memory");
        }
        rt_state->gpu_ctxs = grown;
        rt_state->gpu_ctx_cap = new_cap;
    }

    enif_keep_resource(c);
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].device_id = (int32_t)device_id;
    rt_state->gpu_ctxs[rt_state->gpu_ctx_count].ctx = c;
    rt_state->gpu_ctx_count++;
    ERL_NIF_TERM term = enif_make_resource(env, c);
    pthread_mutex_unlock(&rt_state->lock);

    enif_release_resource(c);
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
    int have_attr = (pthread_attr_init(&attr) == 0);
    if (have_attr) {
        pthread_attr_setstacksize(&attr, DFM_WORKER_STACK_BYTES);
    }
    for (int64_t t = 1; t < nthreads; t++) {
        if (pthread_create(&threads[t], have_attr ? &attr : NULL, local_range_worker_entry, job) == 0) {
            spawned_flags[t] = 1;
        }
    }
    if (have_attr) {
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
                int have_attr = (pthread_attr_init(&attr) == 0);
                if (have_attr) {
                    pthread_attr_setstacksize(&attr, DFM_WORKER_STACK_BYTES);
                    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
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

    int64_t dims_stack[DFM_STACK_DIMS_CAP + 3];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[4], dims_stack, DFM_STACK_DIMS_CAP + 3, 3, &dims_ptr, &num_dims);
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

#if defined(__linux__)
    if (!(k->abi_kind == DFM_ABI_RANGE && total_items == 0)) {
        dfm_enter_cpu_affinity(aff_bytes, aff_len, &saved_aff);
    }
#endif

    int32_t rc = 0;
    if (k->abi_kind == DFM_ABI_RAW) {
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
        dims_ptr[num_dims + 0] = resolved_threads;
        dims_ptr[num_dims + 1] = (int64_t)(uintptr_t)&dfm_cpu_par_range;
        dims_ptr[num_dims + 2] = (int64_t)(uintptr_t)&par_ctx;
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

/* ---------------- Persistent GPU Buffer & Governance NIFs ---------------- */

static ERL_NIF_TERM nif_gpu_from_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    ErlNifBinary bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &bin)) {
        return enif_make_badarg(env);
    }

    /* Zero-byte tensors allocate zero VRAM (represented by backing == NULL, nbytes == 0). */
    if (bin.size == 0) {
        DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
        if (!b) return make_error_binary(env, "out of memory");
        enif_keep_resource(c);
        b->ctx = c;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 0;
        ERL_NIF_TERM term = enif_make_resource(env, b);
        enif_release_resource(b);
        return enif_make_tuple2(env, g_atoms.ok, term);
    }

    int64_t ab = quantize_alloc_bytes(c, (int64_t)bin.size);
    void *host_mem = NULL;
    DfmMetalSlab *slab = NULL;
    int oom_hard = 0;
    int32_t rc = 0;
    uint64_t seq = 0;

    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);
    uint64_t buf_addr = pool_acquire_buf_locked(c, ab, 0, 1, &host_mem, &slab, &oom_hard);
    if (buf_addr != 0) {
        if (host_mem != NULL) {
            memcpy(host_mem, bin.data, bin.size);
        } else {
            rc = c->buf_upload(c->ctx_addr, buf_addr, (uint64_t)(uintptr_t)bin.data, (int64_t)bin.size, 1);
            if (rc == 0) {
                c->completed_seq = c->submitted_seq;
            } else {
                pool_push_idle_locked(c, buf_addr, host_mem, slab, ab);
                buf_addr = 0;
            }
        }
        seq = c->completed_seq;
        if (buf_addr != 0) {
            commit_backing_telemetry(c, ab);
        }
    }
    pthread_mutex_unlock(&c->exec_lock);

    if (rc != 0) {
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
    }
    if (buf_addr == 0) {
        return make_oom_error(env, oom_hard, ab);
    }

    DfmGpuBacking *bk = make_backing(c, buf_addr, host_mem, slab, ab, seq);
    DfmGpuBuf *b = bk ? (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf)) : NULL;
    if (!bk || !b) {
        free(bk);
        pthread_mutex_lock(&c->exec_lock);
        atomic_fetch_sub_explicit(&c->live_bytes, ab, memory_order_relaxed);
        pool_push_idle_locked(c, buf_addr, host_mem, slab, ab);
        pthread_mutex_unlock(&c->exec_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    b->ctx = c;
    b->backing = bk;
    b->nbytes = (int64_t)bin.size;
    b->deallocated = 0;

    ERL_NIF_TERM term = enif_make_resource(env, b);
    enif_release_resource(b);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

/*
 * gpu_to_binary(buf, byte_limit) -- byte_limit is :all or non-negative integer.
 * Partial slices copy only copy_len bytes (preventing multi-GB PCIe downloads on discrete GPUs
 * and preventing short sub-binaries from pinning full VRAM backings on unified memory).
 */
static ERL_NIF_TERM nif_gpu_to_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->ctx) {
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

    DfmGpuCtx *c = b->ctx;
    pthread_mutex_lock(&c->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&c->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }

    int64_t copy_len = b->nbytes;
    if (requested_limit >= 0 && requested_limit < copy_len) {
        copy_len = requested_limit;
    }

    if (copy_len == 0 || bk == NULL) {
        if (bk != NULL) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
        }
        return enif_make_tuple2(env, g_atoms.ok, make_bin_len(env, "", 0));
    }

    if (bk->host_mem != NULL) {
        int32_t sync_rc = 0;
        pthread_mutex_lock(&c->exec_lock);
        uint64_t last_seq = atomic_load_explicit(&bk->last_used_seq, memory_order_acquire);
        if (last_seq > c->completed_seq) {
            sync_rc = gpu_sync_locked(c);
        }
        pthread_mutex_unlock(&c->exec_lock);

        if (sync_rc != 0) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
            return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, sync_rc));
        }

        if (copy_len < b->nbytes) {
            ERL_NIF_TERM bin_term;
            unsigned char *dst = enif_make_new_binary(env, (size_t)copy_len, &bin_term);
            if (!dst) {
                pthread_mutex_lock(&c->retire_lock);
                backing_unref_locked(c, bk);
                pthread_mutex_unlock(&c->retire_lock);
                return make_error_binary(env, "out of memory");
            }
            memcpy(dst, bk->host_mem, (size_t)copy_len);
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
            return enif_make_tuple2(env, g_atoms.ok, bin_term);
        }

        DfmGpuBuf *pin = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
        if (!pin) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(c);
        pin->ctx = c;
        pin->backing = bk;
        pin->nbytes = b->nbytes;
        pin->deallocated = 0;

        ERL_NIF_TERM bin_term = enif_make_resource_binary(env, pin, bk->host_mem, (size_t)b->nbytes);
        enif_release_resource(pin);
        return enif_make_tuple2(env, g_atoms.ok, bin_term);
    }

    ERL_NIF_TERM bin_term;
    unsigned char *dst = enif_make_new_binary(env, (size_t)copy_len, &bin_term);
    if (!dst) {
        pthread_mutex_lock(&c->retire_lock);
        backing_unref_locked(c, bk);
        pthread_mutex_unlock(&c->retire_lock);
        return make_error_binary(env, "out of memory");
    }

    pthread_mutex_lock(&c->exec_lock);
    int32_t rc = c->buf_to_host(c->ctx_addr, bk->buf_addr, (uint64_t)(uintptr_t)dst, copy_len);
    if (rc == 0) {
        c->completed_seq = c->submitted_seq;
    }
    pthread_mutex_unlock(&c->exec_lock);

    pthread_mutex_lock(&c->retire_lock);
    backing_unref_locked(c, bk);
    pthread_mutex_unlock(&c->retire_lock);

    if (rc != 0) {
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
    }
    return enif_make_tuple2(env, g_atoms.ok, bin_term);
}

/* Zero-copy, backend_deallocate-safe alias of an existing GPU buffer handle (normal scheduler, < 50 ns). */
static ERL_NIF_TERM nif_gpu_alias(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->ctx) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = b->ctx;

    pthread_mutex_lock(&c->retire_lock);
    int dealloc = b->deallocated;
    DfmGpuBacking *bk = b->backing;
    if (!dealloc && bk != NULL) {
        atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    }
    pthread_mutex_unlock(&c->retire_lock);

    if (dealloc) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
    }

    DfmGpuBuf *alias = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
    if (!alias) {
        if (bk != NULL) {
            pthread_mutex_lock(&c->retire_lock);
            backing_unref_locked(c, bk);
            pthread_mutex_unlock(&c->retire_lock);
        }
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    alias->ctx = c;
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
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->ctx) {
        return enif_make_badarg(env);
    }

    DfmGpuCtx *c = b->ctx;
    pthread_mutex_lock(&c->retire_lock);
    int was_dealloc = b->deallocated;
    b->deallocated = 1;
    DfmGpuBacking *bk = b->backing;
    b->backing = NULL;
    if (bk != NULL) {
        backing_unref_locked(c, bk);
    }
    pthread_mutex_unlock(&c->retire_lock);

    return was_dealloc ? g_atoms.already_deallocated : g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_sync(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }
    pthread_mutex_lock(&c->exec_lock);
    int32_t rc = gpu_sync_locked(c);
    if (rc == 0) {
        drain_retired_locked(c, 0);
    }
    pthread_mutex_unlock(&c->exec_lock);
    if (rc != 0) {
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
    }
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_clear_cache(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }
    pthread_mutex_lock(&c->exec_lock);
    reclaim_local_locked(c, 1);
    pthread_mutex_unlock(&c->exec_lock);
    return g_atoms.ok;
}

static ERL_NIF_TERM nif_gpu_reset_peak_memory(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c) {
        return enif_make_badarg(env);
    }
    int64_t live = atomic_load_explicit(&c->live_bytes, memory_order_relaxed);
    atomic_store_explicit(&c->peak_bytes, live, memory_order_relaxed);
    return g_atoms.ok;
}

/* gpu_set_limits(ctx, memory_limit, cache_limit): -1 = unchanged, 0 = unlimited/disabled. */
static ERL_NIF_TERM nif_gpu_set_limits(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    ErlNifSInt64 mem_lim = -1, cache_lim = -1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c ||
        !enif_get_int64(env, argv[1], &mem_lim) || mem_lim < -1 ||
        !enif_get_int64(env, argv[2], &cache_lim) || cache_lim < -1) {
        return enif_make_badarg(env);
    }
    if (mem_lim >= 0) {
        atomic_store_explicit(&c->memory_limit, (int64_t)mem_lim, memory_order_relaxed);
    }
    if (cache_lim >= 0) {
        atomic_store_explicit(&c->cache_limit, (int64_t)cache_lim, memory_order_relaxed);
        pthread_mutex_lock(&c->exec_lock);
        drain_retired_locked(c, 0);
        trim_pool_to_limit_locked(c);
        pthread_mutex_unlock(&c->exec_lock);
    }
    return g_atoms.ok;
}

/* Lock-free normal-scheduler atomic telemetry snapshot for Coordinator (never blocks on exec_lock). */
static ERL_NIF_TERM nif_gpu_counters(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c) {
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
        enif_make_int64(env, atomic_load_explicit(&c->live_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->retired_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->peak_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->memory_limit, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->cache_limit, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&c->alloc_seq, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&c->retired_kernels_count, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&c->destroyed_kernels_count, memory_order_relaxed))
    };
    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct GPU counters map");
    }
    return map;
}

static ERL_NIF_TERM nif_gpu_memory_info(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }

    int64_t dev_free = 0, dev_total = c->total_vram;
    int64_t pool_bytes = 0, pending_retire_bytes = 0;
    uint64_t pending_retire_kernels = 0;

    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);
    int64_t f = 0, t = 0;
    if (c->mem_info(c->ctx_addr, &f, &t) == 0 && t > 0) {
        dev_free = f;
        dev_total = t;
    }
    pool_bytes = c->pool_bytes;
    pending_retire_bytes = c->pending_retire_bytes;
    pending_retire_kernels = c->pending_retire_kernels_count;
    pthread_mutex_unlock(&c->exec_lock);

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
        g_atoms.k_alloc_seq,
        g_atoms.k_retired_kernels,
        g_atoms.k_pending_retire_kernels,
        g_atoms.k_destroyed_kernels
    };
    ERL_NIF_TERM vals[] = {
        enif_make_int(env, c->device_id),
        make_cstr_binary(env, c->device_name),
        make_cstr_binary(env, c->device_api),
        enif_make_int64(env, atomic_load_explicit(&c->live_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->retired_bytes, memory_order_relaxed)),
        enif_make_int64(env, pending_retire_bytes),
        enif_make_int64(env, pool_bytes),
        enif_make_int64(env, atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->peak_bytes, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->memory_limit, memory_order_relaxed)),
        enif_make_int64(env, atomic_load_explicit(&c->cache_limit, memory_order_relaxed)),
        enif_make_int64(env, dev_free),
        enif_make_int64(env, dev_total),
        c->unified_mem ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_uint64(env, atomic_load_explicit(&c->alloc_seq, memory_order_relaxed)),
        enif_make_uint64(env, atomic_load_explicit(&c->retired_kernels_count, memory_order_relaxed)),
        enif_make_uint64(env, pending_retire_kernels),
        enif_make_uint64(env, atomic_load_explicit(&c->destroyed_kernels_count, memory_order_relaxed))
    };

    ERL_NIF_TERM map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &map)) {
        return make_error_binary(env, "failed to construct memory info map");
    }
    return map;
}

/* ---------------- GPU Kernel Loading & Unified Invocation ---------------- */

static ERL_NIF_TERM nif_gpu_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) return enif_make_badarg(env);
    DfmGpuCtx *c = NULL;
    ErlNifBinary path_bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &path_bin) || path_bin.size == 0) {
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
    if (!retire_node) return make_error_binary(env, "out of memory");

    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);
    int32_t sync_rc = 0;
    uint64_t state_addr = 0;
    uint64_t init_seq = c->submitted_seq;
    if (c->is_hip && c->submitted_seq != c->completed_seq) {
        sync_rc = gpu_sync_locked(c);
    }
    if (sync_rc == 0) {
        state_addr = init_fn(c->ctx_addr);
        if (state_addr != 0) {
            sync_rc = gpu_sync_locked(c);
            if (sync_rc != 0) {
                destroy_fn(state_addr);
                state_addr = 0;
            } else {
                init_seq = c->submitted_seq;
            }
        }
    }
    pthread_mutex_unlock(&c->exec_lock);

    if (sync_rc != 0) {
        free(retire_node);
        return make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, sync_rc));
    }
    if (state_addr == 0) {
        free(retire_node);
        return make_error_binary(env, "dfm_gpu_init failed");
    }

    DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
    if (!k) {
        free(retire_node);
        pthread_mutex_lock(&c->exec_lock);
        destroy_fn(state_addr);
        pthread_mutex_unlock(&c->exec_lock);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    k->ctx = c;
    k->state_addr = state_addr;
    k->exec_fn = exec_fn;
    k->destroy_fn = destroy_fn;
    k->retire_node = retire_node;
    atomic_init(&k->last_used_seq, init_seq);

    ERL_NIF_TERM term = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

typedef enum {
    DFM_GPU_MODE_DEVICE_SYNC = 0,
    DFM_GPU_MODE_DEVICE_ASYNC = 1,
    DFM_GPU_MODE_HOST = 2
} DfmGpuInvokeMode;

/*
 * Unified GPU kernel invocation:
 *   gpu_invoke(gpu_kernel, inputs, out_sizes, scratch_bytes, dims_tuple, mode, donations)
 *
 * - Uses k->ctx directly (no redundant ctx arg).
 * - Accepts mixed [DfmGpuBuf | binary] in ALL modes (:device, :device_async, :host),
 *   so embedded GPU weights are never re-uploaded on :host calls.
 * - Supports safe in-place buffer donation when `donations` maps output j -> input i
 *   and the input buffer has exclusive ownership (refcount == 1 prior to call pinning).
 * - Zero heap allocations on hot path when in_len <= 16 && out_len <= 16.
 * - Unified memory :host outputs return zero-copy resource binaries (zero memcpy).
 */
static ERL_NIF_TERM nif_gpu_invoke(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 7) return enif_make_badarg(env);

    DfmGpuKernel *k = NULL;
    unsigned int in_len = 0, out_len = 0, don_len = 0;
    ErlNifSInt64 scratch_bytes = 0;
    DfmGpuInvokeMode mode;

    if (!enif_get_resource(env, argv[0], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->ctx || !k->state_addr ||
        !enif_get_list_length(env, argv[1], &in_len) ||
        !enif_get_list_length(env, argv[2], &out_len) ||
        !enif_get_int64(env, argv[3], &scratch_bytes) || scratch_bytes < 0 ||
        !enif_get_list_length(env, argv[6], &don_len) ||
        (don_len != 0 && don_len != out_len)) {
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

    DfmGpuCtx *c = k->ctx;
    int do_sync = (mode != DFM_GPU_MODE_DEVICE_ASYNC) ? 1 : 0;

    int64_t dims_stack[DFM_STACK_DIMS_CAP];
    int64_t *dims_ptr = NULL;
    int64_t num_dims = 0;
    int dims_rc = parse_dims_tuple(env, argv[4], dims_stack, DFM_STACK_DIMS_CAP, 0, &dims_ptr, &num_dims);
    if (dims_rc <= 0) {
        return dims_rc < 0 ? make_error_binary(env, "out of memory") : enif_make_badarg(env);
    }

    /* Stack fast-path arrays (zero mallocs for typical <= 64-input/output calls). */
    DfmGpuBuf *in_bufs_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *pinned_s[DFM_STACK_IO_CAP];
    ErlNifBinary in_bins_s[DFM_STACK_IO_CAP];
    unsigned char in_is_bin_s[DFM_STACK_IO_CAP];
    unsigned char in_don_seen_s[DFM_STACK_IO_CAP];
    uint64_t in_addrs_s[DFM_STACK_IO_CAP];
    void *in_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *in_slabs_s[DFM_STACK_IO_CAP];
    int64_t in_allocs_s[DFM_STACK_IO_CAP];

    uint64_t out_addrs_s[DFM_STACK_IO_CAP];
    void *out_hosts_s[DFM_STACK_IO_CAP];
    DfmMetalSlab *out_slabs_s[DFM_STACK_IO_CAP];
    int64_t out_sizes_s[DFM_STACK_IO_CAP];
    int64_t out_allocs_s[DFM_STACK_IO_CAP];
    ERL_NIF_TERM out_terms_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *out_bks_s[DFM_STACK_IO_CAP];
    DfmGpuBuf *out_res_s[DFM_STACK_IO_CAP];
    int64_t don_slots_s[DFM_STACK_IO_CAP];
    unsigned char don_est_s[DFM_STACK_IO_CAP];
    DfmGpuBacking *donated_bks_s[DFM_STACK_IO_CAP];

    int heap_in = (in_len > DFM_STACK_IO_CAP);
    int heap_out = (out_len > DFM_STACK_IO_CAP);
    unsigned int in_n = (in_len > 0) ? in_len : 1;
    unsigned int out_n = (out_len > 0) ? out_len : 1;

    DfmGpuBuf **in_bufs = heap_in ? (DfmGpuBuf **)calloc(in_n, sizeof(*in_bufs)) : in_bufs_s;
    DfmGpuBacking **pinned_ins = heap_in ? (DfmGpuBacking **)calloc(in_n, sizeof(*pinned_ins)) : pinned_s;
    ErlNifBinary *in_bins = heap_in ? (ErlNifBinary *)calloc(in_n, sizeof(*in_bins)) : in_bins_s;
    unsigned char *in_is_bin = heap_in ? (unsigned char *)calloc(in_n, sizeof(*in_is_bin)) : in_is_bin_s;
    unsigned char *in_don_seen = heap_in ? (unsigned char *)calloc(in_n, sizeof(*in_don_seen)) : in_don_seen_s;
    uint64_t *in_addrs = heap_in ? (uint64_t *)calloc(in_n, sizeof(*in_addrs)) : in_addrs_s;
    void **in_hosts = heap_in ? (void **)calloc(in_n, sizeof(*in_hosts)) : in_hosts_s;
    DfmMetalSlab **in_slabs = heap_in ? (DfmMetalSlab **)calloc(in_n, sizeof(*in_slabs)) : in_slabs_s;
    int64_t *in_allocs = heap_in ? (int64_t *)calloc(in_n, sizeof(*in_allocs)) : in_allocs_s;

    uint64_t *out_addrs = heap_out ? (uint64_t *)calloc(out_n, sizeof(*out_addrs)) : out_addrs_s;
    void **out_hosts = heap_out ? (void **)calloc(out_n, sizeof(*out_hosts)) : out_hosts_s;
    DfmMetalSlab **out_slabs = heap_out ? (DfmMetalSlab **)calloc(out_n, sizeof(*out_slabs)) : out_slabs_s;
    int64_t *out_sizes = heap_out ? (int64_t *)calloc(out_n, sizeof(*out_sizes)) : out_sizes_s;
    int64_t *out_allocs = heap_out ? (int64_t *)calloc(out_n, sizeof(*out_allocs)) : out_allocs_s;
    ERL_NIF_TERM *out_terms = heap_out ? (ERL_NIF_TERM *)calloc(out_n, sizeof(*out_terms)) : out_terms_s;
    DfmGpuBacking **out_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*out_bks)) : out_bks_s;
    DfmGpuBuf **out_res = heap_out ? (DfmGpuBuf **)calloc(out_n, sizeof(*out_res)) : out_res_s;
    int64_t *don_slots = heap_out ? (int64_t *)calloc(out_n, sizeof(*don_slots)) : don_slots_s;
    unsigned char *don_est = heap_out ? (unsigned char *)calloc(out_n, sizeof(*don_est)) : don_est_s;
    DfmGpuBacking **donated_bks = heap_out ? (DfmGpuBacking **)calloc(out_n, sizeof(*donated_bks)) : donated_bks_s;

    ERL_NIF_TERM result = g_atoms.ok;
    int pinned_any = 0;

    if (!heap_in) {
        memset(in_bufs_s, 0, in_n * sizeof(*in_bufs_s));
        memset(pinned_s, 0, in_n * sizeof(*pinned_s));
        memset(in_is_bin_s, 0, in_n * sizeof(*in_is_bin_s));
        memset(in_don_seen_s, 0, in_n * sizeof(*in_don_seen_s));
        memset(in_addrs_s, 0, in_n * sizeof(*in_addrs_s));
        memset(in_hosts_s, 0, in_n * sizeof(*in_hosts_s));
        memset(in_slabs_s, 0, in_n * sizeof(*in_slabs_s));
        memset(in_allocs_s, 0, in_n * sizeof(*in_allocs_s));
    }
    if (!heap_out) {
        memset(out_addrs_s, 0, out_n * sizeof(*out_addrs_s));
        memset(out_hosts_s, 0, out_n * sizeof(*out_hosts_s));
        memset(out_slabs_s, 0, out_n * sizeof(*out_slabs_s));
        memset(out_sizes_s, 0, out_n * sizeof(*out_sizes_s));
        memset(out_allocs_s, 0, out_n * sizeof(*out_allocs_s));
        memset(out_bks_s, 0, out_n * sizeof(*out_bks_s));
        memset(out_res_s, 0, out_n * sizeof(*out_res_s));
        memset(don_est_s, 0, out_n * sizeof(*don_est_s));
        memset(donated_bks_s, 0, out_n * sizeof(*donated_bks_s));
    }

    if (!in_bufs || !pinned_ins || !in_bins || !in_is_bin || !in_don_seen || !in_addrs || !in_hosts ||
        !in_slabs || !in_allocs || !out_addrs || !out_hosts || !out_slabs || !out_sizes || !out_allocs ||
        !out_terms || !out_bks || !out_res || !don_slots || !don_est || !donated_bks) {
        result = make_error_binary(env, "out of memory");
        goto out;
    }

    for (unsigned int j = 0; j < out_n; j++) {
        don_slots[j] = -1;
    }

    /* 1. Parse all ERTS inputs, outputs & donations completely outside retire_lock. */
    ERL_NIF_TERM cur = argv[1], head;
    int has_gpu_buf_in = 0;
    for (unsigned int i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        DfmGpuBuf *b = NULL;
        if (enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b)) {
            if (!b || b->ctx != c) {
                result = enif_make_tuple2(env, g_atoms.error, g_atoms.device_mismatch);
                goto out;
            }
            in_bufs[i] = b;
            has_gpu_buf_in = 1;
        } else if (enif_inspect_binary(env, head, &in_bins[i])) {
            in_is_bin[i] = 1;
            if (in_bins[i].size > 0) {
                in_allocs[i] = quantize_alloc_bytes(c, (int64_t)in_bins[i].size);
            }
        } else {
            result = enif_make_badarg(env);
            goto out;
        }
    }

    cur = argv[2];
    for (unsigned int j = 0; j < out_len; j++) {
        ErlNifSInt64 sz = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) || !enif_get_int64(env, head, &sz) || sz < 0) {
            result = enif_make_badarg(env);
            goto out;
        }
        out_sizes[j] = (int64_t)sz;
        if (sz > 0) {
            out_allocs[j] = quantize_alloc_bytes(c, (int64_t)sz);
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
                result = enif_make_badarg(env);
                goto out;
            }
            if (ds >= 0) {
                if (in_don_seen[ds]) {
                    result = enif_make_badarg(env);
                    goto out;
                }
                in_don_seen[ds] = 1;
                has_donations = 1;
            }
            don_slots[j] = (int64_t)ds;
        }
    }

    /* 2. Pin GPU buffer inputs in < 50 ns under retire_lock and check donation eligibility. */
    if (has_gpu_buf_in) {
        int deallocated = 0;
        pthread_mutex_lock(&c->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            DfmGpuBuf *b = in_bufs[i];
            if (!b) continue;
            if (b->deallocated) {
                deallocated = 1;
                break;
            }
            if (b->nbytes == 0 || b->backing == NULL) {
                in_addrs[i] = c->empty_buf_addr;
            } else {
                atomic_fetch_add_explicit(&b->backing->refcount, 1, memory_order_relaxed);
                pinned_ins[i] = b->backing;
                in_addrs[i] = b->backing->buf_addr;
                pinned_any = 1;
            }
        }
        if (!deallocated && has_donations && mode != DFM_GPU_MODE_HOST) {
            for (unsigned int j = 0; j < out_len; j++) {
                int64_t ds = don_slots[j];
                if (ds < 0 || out_sizes[j] == 0) continue;
                DfmGpuBuf *b = in_bufs[ds];
                if (b != NULL && !b->deallocated && b->backing != NULL &&
                    b->nbytes == out_sizes[j] && b->backing->alloc_bytes >= out_allocs[j] &&
                    atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2) {
                    don_est[j] = 1;
                }
            }
        }
        pthread_mutex_unlock(&c->retire_lock);
        if (deallocated) {
            result = enif_make_tuple2(env, g_atoms.error, g_atoms.buffer_deallocated);
            goto out;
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
    int64_t q_scratch = (scratch_bytes > 0) ? quantize_alloc_bytes(c, (int64_t)scratch_bytes) : 0;
    int64_t hard_needed = add_sat_i64(io_needed, q_scratch);
    int64_t cur_scratch = atomic_load_explicit(&c->scratch_bytes, memory_order_relaxed);
    int64_t retry_needed = (q_scratch > cur_scratch) ? add_sat_i64(io_needed, q_scratch - cur_scratch) : io_needed;
    int64_t mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
    if (mem_limit > 0 && hard_needed > mem_limit) {
        result = make_oom_error(env, 1, hard_needed);
        goto out;
    }

    /* 4. Acquire buffers, execute kernel, and manage stream under exec_lock. */
    pthread_mutex_lock(&c->exec_lock);
    drain_retired_locked(c, 0);

    int alloc_ok = 1;
    int oom_hard = 0;
    int32_t rc = 0;
    int64_t reserved_in_call = 0;
    int allow_free_scr = (scratch_bytes == 0) ? 1 : 0;
    int did_discrete_upload = 0;
    int claimed_any_donation = 0;

    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i]) continue;
        if (in_bins[i].size == 0) {
            in_addrs[i] = c->empty_buf_addr;
            continue;
        }
        in_addrs[i] = acquire_buf_or_shrink_scratch_locked(
            c, in_allocs[i], reserved_in_call, allow_free_scr,
            (int64_t)scratch_bytes, q_scratch, 0, &in_hosts[i], &in_slabs[i], &oom_hard
        );
        if (in_addrs[i] == 0) {
            alloc_ok = 0;
            break;
        }
        reserved_in_call = add_sat_i64(reserved_in_call, in_allocs[i]);
        if (in_hosts[i] != NULL) {
            memcpy(in_hosts[i], in_bins[i].data, in_bins[i].size);
        } else {
            /* Single-stream ordering: defer sync until after all binary uploads (sync immediately on HIP). */
            rc = c->buf_upload(c->ctx_addr, in_addrs[i], (uint64_t)(uintptr_t)in_bins[i].data,
                               (int64_t)in_bins[i].size, c->is_hip ? 1 : 0);
            if (rc != 0) {
                alloc_ok = 0;
                break;
            }
            did_discrete_upload = 1;
            if (c->is_hip) {
                c->completed_seq = c->submitted_seq;
            }
        }
    }

    /* If async mode uploaded discrete host binaries, sync once so BEAM binaries stay valid after return. */
    if (alloc_ok && did_discrete_upload && !do_sync && !c->is_hip) {
        rc = gpu_sync_locked(c);
        if (rc != 0) alloc_ok = 0;
    }

    /* Pre-allocate all non-donated and already-known-fallback outputs BEFORE scratch growth. */
    if (alloc_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_addrs[j] = c->empty_buf_addr;
                continue;
            }
            if (don_est[j]) {
                continue;
            }
            out_addrs[j] = acquire_buf_or_shrink_scratch_locked(
                c, out_allocs[j], reserved_in_call, allow_free_scr,
                (int64_t)scratch_bytes, q_scratch, 0, &out_hosts[j], &out_slabs[j], &oom_hard
            );
            if (out_addrs[j] == 0) {
                alloc_ok = 0;
                break;
            }
            reserved_in_call = add_sat_i64(reserved_in_call, out_allocs[j]);
        }
    }

    if (alloc_ok && scratch_bytes > 0) {
        if (ensure_scratch_locked(c, (int64_t)scratch_bytes, reserved_in_call, &oom_hard) != 0) {
            alloc_ok = 0;
        }
    }

    /*
     * Atomically verify and commit all remaining exclusive donated buffers right before launch.
     * Never mutate any DfmGpuBuf before all required fallback allocations have succeeded, so
     * pre-launch OOM never leaves a partially-deallocated or resurrected buffer handle.
     */
    if (alloc_ok && has_donations && mode != DFM_GPU_MODE_HOST) {
        while (alloc_ok) {
            int need_fallback = 0;
            pthread_mutex_lock(&c->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || !don_est[j]) continue;
                int64_t ds = don_slots[j];
                DfmGpuBuf *b = in_bufs[ds];
                if (!(b != NULL && !b->deallocated && b->backing != NULL &&
                      b->nbytes == out_sizes[j] && b->backing->alloc_bytes >= out_allocs[j] &&
                      atomic_load_explicit(&b->backing->refcount, memory_order_acquire) == 2)) {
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
                pthread_mutex_unlock(&c->retire_lock);
                break;
            }
            pthread_mutex_unlock(&c->retire_lock);

            /* Account all newly-demoted fallback outputs before attempting allocation. */
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                hard_needed = add_sat_i64(hard_needed, out_allocs[j]);
                retry_needed = add_sat_i64(retry_needed, out_allocs[j]);
            }
            int64_t cur_mem_limit = atomic_load_explicit(&c->memory_limit, memory_order_relaxed);
            if (cur_mem_limit > 0 && hard_needed > cur_mem_limit) {
                oom_hard = 1;
                alloc_ok = 0;
                break;
            }
            for (unsigned int j = 0; j < out_len; j++) {
                if (out_sizes[j] == 0 || out_addrs[j] != 0 || don_est[j] || don_slots[j] < 0) continue;
                out_addrs[j] = acquire_buf_or_shrink_scratch_locked(
                    c, out_allocs[j], reserved_in_call, allow_free_scr,
                    (int64_t)scratch_bytes, q_scratch, 1, &out_hosts[j], &out_slabs[j], &oom_hard
                );
                if (out_addrs[j] == 0) {
                    alloc_ok = 0;
                    break;
                }
                reserved_in_call = add_sat_i64(reserved_in_call, out_allocs[j]);
            }
        }
    }

    uint64_t ticket = 0;
    if (alloc_ok) {
        ticket = ++c->submitted_seq;
        atomic_store_explicit(&k->last_used_seq, ticket, memory_order_release);
        uint64_t exec_scratch = (c->scratch_addr != 0) ? c->scratch_addr : c->empty_buf_addr;
        rc = k->exec_fn(c->ctx_addr, k->state_addr, exec_scratch, in_addrs, out_addrs, dims_ptr, num_dims, do_sync);
        if (rc == 0) {
            if (do_sync) {
                c->completed_seq = ticket;
            }
        } else {
            gpu_sync_locked(c);
        }
    }

    if (alloc_ok && rc == 0) {
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                uint64_t prev = atomic_load_explicit(&pinned_ins[i]->last_used_seq, memory_order_relaxed);
                if (ticket > prev) {
                    atomic_store_explicit(&pinned_ins[i]->last_used_seq, ticket, memory_order_release);
                }
            }
        }
    }

    /* Ensure any async discrete host uploads completed before recycling input buffers or returning on error. */
    if (!alloc_ok && did_discrete_upload && !c->is_hip) {
        gpu_sync_locked(c);
    }

    /* Return transient host-binary input buffers to ready pool (or pending retire if async). */
    for (unsigned int i = 0; i < in_len; i++) {
        if (!in_is_bin[i] || in_addrs[i] == 0 || in_addrs[i] == c->empty_buf_addr) continue;
        if (alloc_ok && rc == 0 && !do_sync) {
            DfmGpuBacking *tbk = make_backing(c, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i], ticket);
            if (tbk) {
                tbk->next = c->pending_retire;
                c->pending_retire = tbk;
                c->pending_retire_bytes += in_allocs[i];
            } else {
                gpu_sync_locked(c);
                pool_push_idle_locked(c, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
            }
        } else {
            pool_push_idle_locked(c, in_addrs[i], in_hosts[i], in_slabs[i], in_allocs[i]);
        }
        in_addrs[i] = 0;
        in_hosts[i] = NULL;
        in_slabs[i] = NULL;
    }

    if (!alloc_ok || rc != 0) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != c->empty_buf_addr) {
                pool_push_idle_locked(c, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
                out_addrs[j] = 0;
                out_hosts[j] = NULL;
                out_slabs[j] = NULL;
            }
        }
        if (claimed_any_donation) {
            /* Only reachable when kernel failed after launch (already synced): retire donated backings. */
            pthread_mutex_lock(&c->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(c, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&c->retire_lock);
        }
        pthread_mutex_unlock(&c->exec_lock);
        result = (rc != 0)
            ? make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc))
            : make_oom_error(env, oom_hard, oom_hard ? hard_needed : retry_needed);
        goto out;
    }

    /* 5. Materialize outputs based on mode. */
    if (mode == DFM_GPU_MODE_HOST && !c->unified_mem) {
        int host_oom = 0;
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_sizes[j] == 0) {
                out_terms[j] = make_bin_len(env, "", 0);
                continue;
            }
            unsigned char *dst = enif_make_new_binary(env, (size_t)out_sizes[j], &out_terms[j]);
            if (!dst) {
                host_oom = 1;
                break;
            }
            rc = c->buf_to_host(c->ctx_addr, out_addrs[j], (uint64_t)(uintptr_t)dst, out_sizes[j]);
            if (rc != 0) break;
        }
        if (rc == 0 && !host_oom) {
            c->completed_seq = c->submitted_seq;
        }
        for (unsigned int j = 0; j < out_len; j++) {
            if (out_addrs[j] != 0 && out_addrs[j] != c->empty_buf_addr) {
                pool_push_idle_locked(c, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
            }
        }
        pthread_mutex_unlock(&c->exec_lock);

        if (host_oom) {
            result = make_error_binary(env, "out of memory");
        } else if (rc != 0) {
            result = make_error_tagged(env, g_atoms.kernel_error, enif_make_int(env, rc));
        } else {
            result = enif_make_tuple2(env, g_atoms.ok, enif_make_list_from_array(env, out_terms, out_len));
        }
        goto out;
    }

    /* Commit newly allocated output VRAM telemetry while STILL holding exec_lock. */
    int64_t total_out_alloc = 0;
    uint64_t nonempty_outs = 0;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] > 0 && donated_bks[j] == NULL) {
            total_out_alloc = add_sat_i64(total_out_alloc, out_allocs[j]);
            nonempty_outs++;
        }
    }
    if (total_out_alloc > 0) {
        int64_t now_live = atomic_fetch_add_explicit(&c->live_bytes, total_out_alloc, memory_order_relaxed) + total_out_alloc;
        update_peak_bytes(c, now_live);
        atomic_fetch_add_explicit(&c->alloc_seq, nonempty_outs, memory_order_relaxed);
    }

    pthread_mutex_unlock(&c->exec_lock);

    int wrap_ok = 1;
    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode != DFM_GPU_MODE_HOST) {
                DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
                if (!b) { wrap_ok = 0; break; }
                b->ctx = NULL;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 1;
                out_res[j] = b;
            }
            continue;
        }
        DfmGpuBacking *bk = (donated_bks[j] != NULL)
            ? donated_bks[j]
            : make_backing(c, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j], ticket);
        DfmGpuBuf *b = bk ? (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf)) : NULL;
        if (!bk || !b) {
            if (donated_bks[j] == NULL) free(bk);
            wrap_ok = 0;
            break;
        }
        b->ctx = NULL;
        b->backing = NULL;
        b->nbytes = 0;
        b->deallocated = 1;
        out_bks[j] = bk;
        out_res[j] = b;
    }

    if (!wrap_ok) {
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL) {
                free(out_bks[j]);
            }
            out_bks[j] = NULL;
            if (out_res[j] != NULL) {
                enif_release_resource(out_res[j]);
                out_res[j] = NULL;
            }
        }
        pthread_mutex_lock(&c->exec_lock);
        if (total_out_alloc > 0) {
            atomic_fetch_sub_explicit(&c->live_bytes, total_out_alloc, memory_order_relaxed);
        }
        if (!do_sync) gpu_sync_locked(c);
        for (unsigned int j = 0; j < out_len; j++) {
            if (donated_bks[j] == NULL && out_addrs[j] != 0 && out_addrs[j] != c->empty_buf_addr) {
                pool_push_idle_locked(c, out_addrs[j], out_hosts[j], out_slabs[j], out_allocs[j]);
            }
        }
        if (claimed_any_donation) {
            pthread_mutex_lock(&c->retire_lock);
            for (unsigned int j = 0; j < out_len; j++) {
                if (donated_bks[j] != NULL) {
                    backing_unref_locked(c, donated_bks[j]);
                    donated_bks[j] = NULL;
                }
            }
            pthread_mutex_unlock(&c->retire_lock);
        }
        pthread_mutex_unlock(&c->exec_lock);
        result = make_error_binary(env, "out of memory");
        goto out;
    }

    for (unsigned int j = 0; j < out_len; j++) {
        if (out_sizes[j] == 0) {
            if (mode == DFM_GPU_MODE_HOST) {
                out_terms[j] = make_bin_len(env, "", 0);
            } else {
                DfmGpuBuf *b = out_res[j];
                enif_keep_resource(c);
                b->ctx = c;
                b->backing = NULL;
                b->nbytes = 0;
                b->deallocated = 0;
                out_terms[j] = enif_make_resource(env, b);
                enif_release_resource(b);
            }
            continue;
        }
        DfmGpuBuf *b = out_res[j];
        enif_keep_resource(c);
        b->ctx = c;
        b->backing = out_bks[j];
        b->nbytes = out_sizes[j];
        b->deallocated = 0;
        if (mode == DFM_GPU_MODE_HOST && out_hosts[j] != NULL) {
            out_terms[j] = enif_make_resource_binary(env, b, out_hosts[j], (size_t)out_sizes[j]);
        } else {
            out_terms[j] = enif_make_resource(env, b);
        }
        enif_release_resource(b);
    }

    result = enif_make_tuple2(env, g_atoms.ok, enif_make_list_from_array(env, out_terms, out_len));

out:
    if (pinned_any) {
        pthread_mutex_lock(&c->retire_lock);
        for (unsigned int i = 0; i < in_len; i++) {
            if (pinned_ins[i] != NULL) {
                backing_unref_locked(c, pinned_ins[i]);
            }
        }
        pthread_mutex_unlock(&c->retire_lock);
    }
    if (dims_ptr && dims_ptr != dims_stack) free(dims_ptr);
    if (heap_in) {
        free(in_bufs); free(pinned_ins); free(in_bins);
        free(in_is_bin); free(in_don_seen); free(in_addrs); free(in_hosts); free(in_slabs); free(in_allocs);
    }
    if (heap_out) {
        free(out_addrs); free(out_hosts); free(out_slabs); free(out_sizes);
        free(out_allocs); free(out_terms); free(out_bks); free(out_res);
        free(don_slots); free(don_est); free(donated_bks);
    }
    return result;
}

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
    {"gpu_device_info", 2, nif_gpu_device_info, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_init_runtime", 3, nif_gpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"load_kernel", 3, nif_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"cpu_invoke", 8, nif_cpu_invoke, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_load_kernel", 2, nif_gpu_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_from_binary", 2, nif_gpu_from_binary, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_to_binary", 2, nif_gpu_to_binary, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_alias", 1, nif_gpu_alias, 0},
    {"gpu_deallocate", 1, nif_gpu_deallocate, 0},
    {"gpu_invoke", 7, nif_gpu_invoke, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_sync", 1, nif_gpu_sync, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_clear_cache", 1, nif_gpu_clear_cache, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_reset_peak_memory", 1, nif_gpu_reset_peak_memory, 0},
    {"gpu_set_limits", 3, nif_gpu_set_limits, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_counters", 1, nif_gpu_counters, 0},
    {"gpu_memory_info", 1, nif_gpu_memory_info, ERL_NIF_DIRTY_JOB_IO_BOUND}
};

ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, nif_funcs, on_load, NULL, on_upgrade, NULL)
