#include <dlfcn.h>
#include <erl_nif.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* CPU kernel function signatures */
typedef int32_t (*dfm_entry_fn)(const uint64_t *inputs, const uint64_t *outputs);
typedef int32_t (*dfm_range_fn)(
    const uint64_t *inputs,
    const uint64_t *outputs,
    int64_t start_idx,
    int64_t end_idx
);

/* Persistent GPU runtime function signatures (exported by libdfm_gpu_rt) */
typedef uint64_t (*dfm_gpu_ctx_create_fn)(void);
typedef int32_t (*dfm_gpu_ctx_destroy_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_ctx_sync_fn)(uint64_t ctx_addr);
typedef uint64_t (*dfm_gpu_buf_alloc_fn)(uint64_t ctx_addr, int64_t nbytes);
typedef uint64_t (*dfm_gpu_buf_wrap_host_fn)(uint64_t ctx_addr, uint64_t host_ptr, int64_t nbytes);
typedef uint64_t (*dfm_gpu_buf_from_host_fn)(uint64_t ctx_addr, uint64_t host_ptr, int64_t nbytes);
typedef int32_t (*dfm_gpu_buf_upload_fn)(uint64_t ctx_addr, uint64_t buf_addr, uint64_t host_ptr, int64_t nbytes, int32_t do_sync);
typedef int32_t (*dfm_gpu_buf_to_host_fn)(uint64_t ctx_addr, uint64_t buf_addr, uint64_t host_ptr, int64_t nbytes);
typedef int32_t (*dfm_gpu_buf_destroy_fn)(uint64_t buf_addr);

/* Compiled GPU graph kernel function signatures */
typedef uint64_t (*dfm_gpu_init_fn)(uint64_t ctx_addr);
typedef int32_t (*dfm_gpu_exec_fn)(
    uint64_t ctx_addr,
    uint64_t state_addr,
    const uint64_t *dev_ins,
    const uint64_t *dev_outs,
    int32_t do_sync
);
typedef int32_t (*dfm_gpu_destroy_fn)(uint64_t state_addr);

typedef struct {
    void *dl_handle;
    void *fn_ptr;
} DfmKernel;

#define DFM_GPU_POOL_MAX_ENTRIES 64
#define DFM_GPU_POOL_MAX_BYTES ((int64_t)512 * 1024 * 1024)

typedef struct {
    uint64_t buf_addr;
    void *host_mem;
    int64_t alloc_bytes;
} PooledGpuBuf;

typedef struct {
    void *rt_handle;
    uint64_t ctx_addr;
    pthread_mutex_t lock;
    dfm_gpu_ctx_destroy_fn ctx_destroy;
    dfm_gpu_ctx_sync_fn ctx_sync;
    dfm_gpu_buf_alloc_fn buf_alloc;
    dfm_gpu_buf_wrap_host_fn buf_wrap_host;
    dfm_gpu_buf_from_host_fn buf_from_host;
    dfm_gpu_buf_upload_fn buf_upload;
    dfm_gpu_buf_to_host_fn buf_to_host;
    dfm_gpu_buf_destroy_fn buf_destroy;
    int unified_mem;
    int64_t page_size;
    int pending_async;
    PooledGpuBuf pool[DFM_GPU_POOL_MAX_ENTRIES];
    int pool_count;
    int64_t pool_bytes;
} DfmGpuCtx;

static int64_t calc_alloc_bytes(const DfmGpuCtx *c, int64_t nbytes) {
    if (c->unified_mem && c->page_size > 0) {
        int64_t sz = nbytes > 0 ? nbytes : 1;
        return ((sz + c->page_size - 1) / c->page_size) * c->page_size;
    }
    return nbytes;
}

/* Must be called with c->lock held. */
static void destroy_gpu_buf_raw(DfmGpuCtx *c, uint64_t buf_addr, void *host_mem) {
    if (c->pending_async && c->ctx_addr != 0 && c->ctx_sync != NULL) {
        c->ctx_sync(c->ctx_addr);
        c->pending_async = 0;
    }
    if (buf_addr != 0 && c->buf_destroy != NULL) {
        c->buf_destroy(buf_addr);
    }
    if (host_mem != NULL) {
        free(host_mem);
    }
}

/* Must be called with c->lock held. */
static uint64_t pool_acquire_buf(
    DfmGpuCtx *c,
    int64_t nbytes,
    void **out_host_mem,
    int64_t *out_alloc_bytes,
    int for_cpu_write
) {
    int64_t ab = calc_alloc_bytes(c, nbytes);
    *out_host_mem = NULL;
    *out_alloc_bytes = ab;

    for (int i = c->pool_count - 1; i >= 0; i--) {
        if (c->pool[i].alloc_bytes == ab) {
            uint64_t addr = c->pool[i].buf_addr;
            void *hmem = c->pool[i].host_mem;
            c->pool_bytes -= ab;
            c->pool[i] = c->pool[c->pool_count - 1];
            c->pool_count--;
            if (for_cpu_write && hmem != NULL && c->pending_async && c->ctx_sync != NULL) {
                c->ctx_sync(c->ctx_addr);
                c->pending_async = 0;
            }
            *out_host_mem = hmem;
            return addr;
        }
    }

    if (c->unified_mem && c->buf_wrap_host != NULL) {
        void *mem = NULL;
        if (posix_memalign(&mem, (size_t)c->page_size, (size_t)ab) != 0 || mem == NULL) {
            return 0;
        }
        uint64_t addr = c->buf_wrap_host(c->ctx_addr, (uint64_t)(uintptr_t)mem, ab);
        if (addr == 0) {
            free(mem);
            return 0;
        }
        *out_host_mem = mem;
        return addr;
    }

    return c->buf_alloc(c->ctx_addr, nbytes);
}

/* Must be called with c->lock held. */
static void pool_release_buf(DfmGpuCtx *c, uint64_t buf_addr, void *host_mem, int64_t alloc_bytes) {
    if (buf_addr == 0) {
        if (host_mem != NULL) {
            free(host_mem);
        }
        return;
    }
    if (c->ctx_addr != 0 &&
        c->pool_count < DFM_GPU_POOL_MAX_ENTRIES &&
        c->pool_bytes + alloc_bytes <= DFM_GPU_POOL_MAX_BYTES) {
        c->pool[c->pool_count].buf_addr = buf_addr;
        c->pool[c->pool_count].host_mem = host_mem;
        c->pool[c->pool_count].alloc_bytes = alloc_bytes;
        c->pool_count++;
        c->pool_bytes += alloc_bytes;
    } else {
        destroy_gpu_buf_raw(c, buf_addr, host_mem);
    }
}

typedef struct {
    DfmGpuCtx *ctx;
    uint64_t buf_addr;
    void *host_mem;
    int64_t nbytes;
    int64_t alloc_bytes;
} DfmGpuBuf;

typedef struct {
    DfmGpuCtx *ctx;
    void *dl_handle;
    uint64_t state_addr;
    dfm_gpu_exec_fn exec_fn;
    dfm_gpu_destroy_fn destroy_fn;
} DfmGpuKernel;

static ErlNifResourceType *DFM_KERNEL_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_CTX_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_BUF_TYPE = NULL;
static ErlNifResourceType *DFM_GPU_KERNEL_TYPE = NULL;

static void dfm_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmKernel *k = (DfmKernel *)obj;
    if (k->dl_handle != NULL) {
        dlclose(k->dl_handle);
        k->dl_handle = NULL;
        k->fn_ptr = NULL;
    }
}

static void dfm_gpu_ctx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuCtx *c = (DfmGpuCtx *)obj;
    pthread_mutex_lock(&c->lock);
    if (c->ctx_addr != 0 && c->ctx_sync != NULL) {
        c->ctx_sync(c->ctx_addr);
        c->pending_async = 0;
    }
    for (int i = 0; i < c->pool_count; i++) {
        destroy_gpu_buf_raw(c, c->pool[i].buf_addr, c->pool[i].host_mem);
    }
    c->pool_count = 0;
    c->pool_bytes = 0;
    if (c->ctx_addr != 0 && c->ctx_destroy != NULL) {
        c->ctx_destroy(c->ctx_addr);
        c->ctx_addr = 0;
    }
    pthread_mutex_unlock(&c->lock);
    pthread_mutex_destroy(&c->lock);
    if (c->rt_handle != NULL) {
        dlclose(c->rt_handle);
        c->rt_handle = NULL;
    }
}

static void dfm_gpu_buf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuBuf *b = (DfmGpuBuf *)obj;
    if (b->ctx != NULL) {
        if (b->buf_addr != 0 || b->host_mem != NULL) {
            pthread_mutex_lock(&b->ctx->lock);
            pool_release_buf(b->ctx, b->buf_addr, b->host_mem, b->alloc_bytes);
            b->buf_addr = 0;
            b->host_mem = NULL;
            pthread_mutex_unlock(&b->ctx->lock);
        }
        enif_release_resource(b->ctx);
        b->ctx = NULL;
    }
}

static void dfm_gpu_kernel_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmGpuKernel *k = (DfmGpuKernel *)obj;
    if (k->ctx != NULL) {
        pthread_mutex_lock(&k->ctx->lock);
        if (k->state_addr != 0 && k->destroy_fn != NULL) {
            k->destroy_fn(k->state_addr);
            k->state_addr = 0;
        }
        pthread_mutex_unlock(&k->ctx->lock);
    }
    if (k->dl_handle != NULL) {
        dlclose(k->dl_handle);
        k->dl_handle = NULL;
    }
    if (k->ctx != NULL) {
        enif_release_resource(k->ctx);
        k->ctx = NULL;
    }
}

static int on_load(ErlNifEnv *env, void **priv_data, ERL_NIF_TERM load_info) {
    (void)priv_data;
    (void)load_info;
    ErlNifResourceFlags flags = ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER;

    DFM_KERNEL_TYPE = enif_open_resource_type(env, NULL, "dfm_kernel", dfm_kernel_dtor, flags, NULL);
    DFM_GPU_CTX_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_ctx", dfm_gpu_ctx_dtor, flags, NULL);
    DFM_GPU_BUF_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_buf", dfm_gpu_buf_dtor, flags, NULL);
    DFM_GPU_KERNEL_TYPE = enif_open_resource_type(env, NULL, "dfm_gpu_kernel", dfm_gpu_kernel_dtor, flags, NULL);

    if (!DFM_KERNEL_TYPE || !DFM_GPU_CTX_TYPE || !DFM_GPU_BUF_TYPE || !DFM_GPU_KERNEL_TYPE) {
        return -1;
    }
    return 0;
}

static ERL_NIF_TERM make_error_binary(ErlNifEnv *env, const char *msg) {
    size_t len = msg ? strlen(msg) : 0;
    ERL_NIF_TERM bin_term;
    unsigned char *buf = enif_make_new_binary(env, len, &bin_term);
    if (buf && len > 0) {
        memcpy(buf, msg, len);
    }
    return enif_make_tuple2(env, enif_make_atom(env, "error"), bin_term);
}

static char *bin_to_cstr(const ErlNifBinary *bin) {
    char *s = (char *)malloc(bin->size + 1);
    if (!s) {
        return NULL;
    }
    memcpy(s, bin->data, bin->size);
    s[bin->size] = '\0';
    return s;
}

static ERL_NIF_TERM nif_cpu_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    (void)argc;
    (void)argv;
    long count = sysconf(_SC_NPROCESSORS_ONLN);
    if (count < 1) {
        count = 1;
    }
    return enif_make_int64(env, (int64_t)count);
}

static ERL_NIF_TERM nif_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }

    ErlNifBinary path_bin;
    ErlNifBinary sym_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin) ||
        !enif_inspect_binary(env, argv[1], &sym_bin)) {
        return enif_make_badarg(env);
    }

    char *path = bin_to_cstr(&path_bin);
    char *sym = bin_to_cstr(&sym_bin);
    if (!path || !sym) {
        free(path);
        free(sym);
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char *err = dlerror();
        ERL_NIF_TERM res = make_error_binary(env, err ? err : "dlopen failed");
        free(path);
        free(sym);
        return res;
    }

    dlerror();
    void *fn_ptr = dlsym(handle, sym);
    const char *dlsym_err = dlerror();
    if (!fn_ptr || dlsym_err) {
        ERL_NIF_TERM res = make_error_binary(env, dlsym_err ? dlsym_err : "dlsym failed");
        dlclose(handle);
        free(path);
        free(sym);
        return res;
    }

    free(path);
    free(sym);

    DfmKernel *res_obj = (DfmKernel *)enif_alloc_resource(DFM_KERNEL_TYPE, sizeof(DfmKernel));
    if (!res_obj) {
        dlclose(handle);
        return make_error_binary(env, "failed to allocate kernel resource");
    }
    res_obj->dl_handle = handle;
    res_obj->fn_ptr = fn_ptr;

    ERL_NIF_TERM res_term = enif_make_resource(env, res_obj);
    enif_release_resource(res_obj);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), res_term);
}

static int parse_inputs_and_outputs(
    ErlNifEnv *env,
    ERL_NIF_TERM inputs_list,
    ERL_NIF_TERM output_sizes_list,
    uint64_t **out_in_ptrs,
    unsigned *out_in_len,
    uint64_t **out_out_ptrs,
    ERL_NIF_TERM **out_out_terms,
    unsigned *out_out_len
) {
    unsigned in_len = 0;
    unsigned out_len = 0;
    if (!enif_get_list_length(env, inputs_list, &in_len) ||
        !enif_get_list_length(env, output_sizes_list, &out_len)) {
        return -1;
    }

    uint64_t *in_ptrs = (uint64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(uint64_t));
    uint64_t *out_ptrs = (uint64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(uint64_t));
    ERL_NIF_TERM *out_terms = (ERL_NIF_TERM *)calloc(out_len > 0 ? out_len : 1, sizeof(ERL_NIF_TERM));
    if (!in_ptrs || !out_ptrs || !out_terms) {
        free(in_ptrs);
        free(out_ptrs);
        free(out_terms);
        return -2;
    }

    ERL_NIF_TERM cur = inputs_list;
    ERL_NIF_TERM head;
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifBinary bin;
        if (!enif_inspect_binary(env, head, &bin)) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -1;
        }
        in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
    }

    cur = output_sizes_list;
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifUInt64 sz = 0;
        if (!enif_get_uint64(env, head, &sz)) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -1;
        }
        unsigned char *buf = enif_make_new_binary(env, (size_t)sz, &out_terms[j]);
        if (!buf && sz > 0) {
            free(in_ptrs);
            free(out_ptrs);
            free(out_terms);
            return -2;
        }
        out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    *out_in_ptrs = in_ptrs;
    *out_in_len = in_len;
    *out_out_ptrs = out_ptrs;
    *out_out_terms = out_terms;
    *out_out_len = out_len;
    return 0;
}

static ERL_NIF_TERM nif_invoke_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 3) {
        return enif_make_badarg(env);
    }

    DfmKernel *k = NULL;
    if (!enif_get_resource(env, argv[0], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr) {
        return enif_make_badarg(env);
    }

    uint64_t *in_ptrs = NULL;
    uint64_t *out_ptrs = NULL;
    ERL_NIF_TERM *out_terms = NULL;
    unsigned in_len = 0, out_len = 0;

    int parse_rc = parse_inputs_and_outputs(
        env, argv[1], argv[2],
        &in_ptrs, &in_len, &out_ptrs, &out_terms, &out_len
    );
    if (parse_rc == -1) {
        return enif_make_badarg(env);
    }
    if (parse_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    dfm_entry_fn fn = (dfm_entry_fn)k->fn_ptr;
    int32_t rc = fn(in_ptrs, out_ptrs);

    ERL_NIF_TERM result;
    if (rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    free(in_ptrs);
    free(out_ptrs);
    free(out_terms);
    return result;
}

typedef struct {
    dfm_range_fn fn;
    const uint64_t *inputs;
    const uint64_t *outputs;
    int64_t start_idx;
    int64_t end_idx;
    int32_t rc;
} RangeWorkerArg;

static void *range_worker_main(void *arg) {
    RangeWorkerArg *w = (RangeWorkerArg *)arg;
    w->rc = w->fn(w->inputs, w->outputs, w->start_idx, w->end_idx);
    return NULL;
}

static ERL_NIF_TERM nif_invoke_parallel_range(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 5) {
        return enif_make_badarg(env);
    }

    DfmKernel *k = NULL;
    ErlNifSInt64 total_items = 0;
    ErlNifSInt64 req_threads = 0;
    if (!enif_get_resource(env, argv[0], DFM_KERNEL_TYPE, (void **)&k) || !k || !k->fn_ptr ||
        !enif_get_int64(env, argv[3], &total_items) ||
        !enif_get_int64(env, argv[4], &req_threads)) {
        return enif_make_badarg(env);
    }
    if (total_items < 0) {
        return enif_make_badarg(env);
    }

    uint64_t *in_ptrs = NULL;
    uint64_t *out_ptrs = NULL;
    ERL_NIF_TERM *out_terms = NULL;
    unsigned in_len = 0, out_len = 0;

    int parse_rc = parse_inputs_and_outputs(
        env, argv[1], argv[2],
        &in_ptrs, &in_len, &out_ptrs, &out_terms, &out_len
    );
    if (parse_rc == -1) {
        return enif_make_badarg(env);
    }
    if (parse_rc != 0) {
        return make_error_binary(env, "out of memory");
    }

    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1) {
        ncpus = 1;
    }
    int64_t nthreads = req_threads > 0 ? req_threads : (int64_t)ncpus;
    if (nthreads > total_items) {
        nthreads = total_items;
    }
    if (nthreads < 1) {
        nthreads = 1;
    }
    if (nthreads > 128) {
        nthreads = 128;
    }

    dfm_range_fn fn = (dfm_range_fn)k->fn_ptr;
    int32_t rc = 0;

    if (total_items == 0) {
        rc = 0;
    } else if (nthreads == 1 || total_items < 16384) {
        rc = fn(in_ptrs, out_ptrs, 0, (int64_t)total_items);
    } else {
        pthread_t threads[128];
        RangeWorkerArg args[128];
        int64_t base = (int64_t)total_items / nthreads;
        int64_t rem = (int64_t)total_items % nthreads;
        int64_t offset = 0;

        for (int64_t t = 0; t < nthreads; t++) {
            int64_t chunk = base + (t < rem ? 1 : 0);
            args[t].fn = fn;
            args[t].inputs = in_ptrs;
            args[t].outputs = out_ptrs;
            args[t].start_idx = offset;
            args[t].end_idx = offset + chunk;
            args[t].rc = 0;
            offset += chunk;
        }

        int64_t spawned = 0;
        for (int64_t t = 1; t < nthreads; t++) {
            if (pthread_create(&threads[t], NULL, range_worker_main, &args[t]) != 0) {
                for (int64_t u = t; u < nthreads; u++) {
                    args[u].rc = fn(in_ptrs, out_ptrs, args[u].start_idx, args[u].end_idx);
                }
                break;
            }
            spawned = t;
        }

        args[0].rc = fn(in_ptrs, out_ptrs, args[0].start_idx, args[0].end_idx);

        for (int64_t t = 1; t <= spawned; t++) {
            pthread_join(threads[t], NULL);
        }

        for (int64_t t = 0; t < nthreads; t++) {
            if (args[t].rc != 0) {
                rc = args[t].rc;
                break;
            }
        }
    }

    ERL_NIF_TERM result;
    if (rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    free(in_ptrs);
    free(out_ptrs);
    free(out_terms);
    return result;
}

/* ---------------- Persistent GPU Runtime & Resource NIFs ---------------- */

static ERL_NIF_TERM nif_gpu_init_runtime(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    ErlNifBinary path_bin;
    if (!enif_inspect_binary(env, argv[0], &path_bin)) {
        return enif_make_badarg(env);
    }
    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *rt = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!rt) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "failed to dlopen GPU runtime");
    }

    dfm_gpu_ctx_create_fn ctx_create = (dfm_gpu_ctx_create_fn)dlsym(rt, "dfm_gpu_ctx_create");
    dfm_gpu_ctx_destroy_fn ctx_destroy = (dfm_gpu_ctx_destroy_fn)dlsym(rt, "dfm_gpu_ctx_destroy");
    dfm_gpu_ctx_sync_fn ctx_sync = (dfm_gpu_ctx_sync_fn)dlsym(rt, "dfm_gpu_ctx_sync");
    dfm_gpu_buf_alloc_fn buf_alloc = (dfm_gpu_buf_alloc_fn)dlsym(rt, "dfm_gpu_buf_alloc");
    dfm_gpu_buf_wrap_host_fn buf_wrap_host = (dfm_gpu_buf_wrap_host_fn)dlsym(rt, "dfm_gpu_buf_wrap_host");
    dfm_gpu_buf_from_host_fn buf_from_host = (dfm_gpu_buf_from_host_fn)dlsym(rt, "dfm_gpu_buf_from_host");
    dfm_gpu_buf_upload_fn buf_upload = (dfm_gpu_buf_upload_fn)dlsym(rt, "dfm_gpu_buf_upload");
    dfm_gpu_buf_to_host_fn buf_to_host = (dfm_gpu_buf_to_host_fn)dlsym(rt, "dfm_gpu_buf_to_host");
    dfm_gpu_buf_destroy_fn buf_destroy = (dfm_gpu_buf_destroy_fn)dlsym(rt, "dfm_gpu_buf_destroy");

    if (!ctx_create || !ctx_destroy || !ctx_sync || !buf_alloc || !buf_from_host || !buf_upload || !buf_to_host || !buf_destroy) {
        dlclose(rt);
        return make_error_binary(env, "missing required symbols in GPU runtime library");
    }

    uint64_t ctx_addr = ctx_create();
    if (ctx_addr == 0) {
        dlclose(rt);
        return make_error_binary(env, "failed to create GPU DeviceContext");
    }

    DfmGpuCtx *c = (DfmGpuCtx *)enif_alloc_resource(DFM_GPU_CTX_TYPE, sizeof(DfmGpuCtx));
    if (!c) {
        ctx_destroy(ctx_addr);
        dlclose(rt);
        return make_error_binary(env, "out of memory");
    }

    c->rt_handle = rt;
    c->ctx_addr = ctx_addr;
    pthread_mutex_init(&c->lock, NULL);
    c->ctx_destroy = ctx_destroy;
    c->ctx_sync = ctx_sync;
    c->buf_alloc = buf_alloc;
    c->buf_wrap_host = buf_wrap_host;
    c->buf_from_host = buf_from_host;
    c->buf_upload = buf_upload;
    c->buf_to_host = buf_to_host;
    c->buf_destroy = buf_destroy;
    c->unified_mem = 0;
    c->page_size = (int64_t)sysconf(_SC_PAGESIZE);
    if (c->page_size <= 0) {
        c->page_size = 4096;
    }
    c->pending_async = 0;
    c->pool_count = 0;
    c->pool_bytes = 0;

#if defined(__APPLE__)
    /* Probe zero-copy cached unified memory wrapping on Apple Silicon Metal. */
    if (buf_wrap_host != NULL) {
        void *probe_mem = NULL;
        if (posix_memalign(&probe_mem, (size_t)c->page_size, (size_t)c->page_size) == 0 && probe_mem != NULL) {
            uint64_t probe_buf = buf_wrap_host(ctx_addr, (uint64_t)(uintptr_t)probe_mem, c->page_size);
            if (probe_buf != 0) {
                buf_destroy(probe_buf);
                c->unified_mem = 1;
            }
            free(probe_mem);
        }
    }
#endif

    ERL_NIF_TERM term = enif_make_resource(env, c);
    enif_release_resource(c);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM wrap_gpu_buf(
    ErlNifEnv *env,
    DfmGpuCtx *c,
    uint64_t buf_addr,
    void *host_mem,
    int64_t nbytes,
    int64_t alloc_bytes
) {
    DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
    if (!b) {
        pthread_mutex_lock(&c->lock);
        destroy_gpu_buf_raw(c, buf_addr, host_mem);
        pthread_mutex_unlock(&c->lock);
        return make_error_binary(env, "out of memory");
    }
    enif_keep_resource(c);
    b->ctx = c;
    b->buf_addr = buf_addr;
    b->host_mem = host_mem;
    b->nbytes = nbytes;
    b->alloc_bytes = alloc_bytes;

    ERL_NIF_TERM term = enif_make_resource(env, b);
    enif_release_resource(b);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM nif_gpu_from_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifBinary bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &bin)) {
        return enif_make_badarg(env);
    }

    void *host_mem = NULL;
    int64_t alloc_bytes = 0;

    pthread_mutex_lock(&c->lock);
    uint64_t buf_addr = pool_acquire_buf(c, (int64_t)bin.size, &host_mem, &alloc_bytes, 1);
    int32_t rc = 0;
    if (buf_addr != 0 && bin.size > 0) {
        if (host_mem != NULL) {
            memcpy(host_mem, bin.data, bin.size);
        } else {
            rc = c->buf_upload(c->ctx_addr, buf_addr, (uint64_t)(uintptr_t)bin.data, (int64_t)bin.size, 1);
            if (rc == 0) {
                c->pending_async = 0;
            } else {
                pool_release_buf(c, buf_addr, host_mem, alloc_bytes);
                buf_addr = 0;
                host_mem = NULL;
            }
        }
    }
    pthread_mutex_unlock(&c->lock);

    if (buf_addr == 0) {
        return make_error_binary(env, "gpu_from_binary failed");
    }
    return wrap_gpu_buf(env, c, buf_addr, host_mem, (int64_t)bin.size, alloc_bytes);
}

static ERL_NIF_TERM nif_gpu_to_binary(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->buf_addr) {
        return enif_make_badarg(env);
    }

    if (b->nbytes == 0) {
        ERL_NIF_TERM empty_term;
        enif_make_new_binary(env, 0, &empty_term);
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), empty_term);
    }

    if (b->host_mem != NULL) {
        int32_t rc = 0;
        pthread_mutex_lock(&c->lock);
        if (c->pending_async) {
            rc = c->ctx_sync(c->ctx_addr);
            if (rc == 0) {
                c->pending_async = 0;
            }
        }
        pthread_mutex_unlock(&c->lock);
        if (rc != 0) {
            return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
        }
        /* DfmGpuBuf is immutable; expose unified memory directly as a zero-copy BEAM resource binary. */
        ERL_NIF_TERM out_term = enif_make_resource_binary(env, b, b->host_mem, (size_t)b->nbytes);
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), out_term);
    }

    ERL_NIF_TERM out_term;
    unsigned char *out_ptr = enif_make_new_binary(env, (size_t)b->nbytes, &out_term);
    if (!out_ptr) {
        return make_error_binary(env, "out of memory");
    }

    pthread_mutex_lock(&c->lock);
    int32_t rc = c->buf_to_host(c->ctx_addr, b->buf_addr, (uint64_t)(uintptr_t)out_ptr, b->nbytes);
    if (rc == 0) {
        c->pending_async = 0;
    }
    pthread_mutex_unlock(&c->lock);

    if (rc != 0) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), out_term);
}

static ERL_NIF_TERM nif_gpu_buf_size(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuBuf *b = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_BUF_TYPE, (void **)&b) || !b) {
        return enif_make_badarg(env);
    }
    return enif_make_int64(env, b->nbytes);
}

static ERL_NIF_TERM nif_gpu_sync(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 1) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr) {
        return enif_make_badarg(env);
    }
    pthread_mutex_lock(&c->lock);
    int32_t rc = c->ctx_sync(c->ctx_addr);
    if (rc == 0) {
        c->pending_async = 0;
    }
    pthread_mutex_unlock(&c->lock);
    if (rc != 0) {
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM nif_gpu_load_kernel(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 2) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    ErlNifBinary path_bin;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_inspect_binary(env, argv[1], &path_bin)) {
        return enif_make_badarg(env);
    }

    char *path = bin_to_cstr(&path_bin);
    if (!path) {
        return make_error_binary(env, "out of memory");
    }

    dlerror();
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    free(path);
    if (!handle) {
        const char *err = dlerror();
        return make_error_binary(env, err ? err : "dlopen failed");
    }

    dfm_gpu_init_fn init_fn = (dfm_gpu_init_fn)dlsym(handle, "dfm_gpu_init");
    dfm_gpu_exec_fn exec_fn = (dfm_gpu_exec_fn)dlsym(handle, "dfm_gpu_exec");
    dfm_gpu_destroy_fn destroy_fn = (dfm_gpu_destroy_fn)dlsym(handle, "dfm_gpu_destroy");
    if (!init_fn || !exec_fn || !destroy_fn) {
        dlclose(handle);
        return make_error_binary(env, "missing dfm_gpu_init/dfm_gpu_exec/dfm_gpu_destroy symbols");
    }

    pthread_mutex_lock(&c->lock);
    uint64_t state_addr = init_fn(c->ctx_addr);
    pthread_mutex_unlock(&c->lock);

    if (state_addr == 0) {
        dlclose(handle);
        return make_error_binary(env, "dfm_gpu_init failed");
    }

    DfmGpuKernel *k = (DfmGpuKernel *)enif_alloc_resource(DFM_GPU_KERNEL_TYPE, sizeof(DfmGpuKernel));
    if (!k) {
        pthread_mutex_lock(&c->lock);
        destroy_fn(state_addr);
        pthread_mutex_unlock(&c->lock);
        dlclose(handle);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(c);
    k->ctx = c;
    k->dl_handle = handle;
    k->state_addr = state_addr;
    k->exec_fn = exec_fn;
    k->destroy_fn = destroy_fn;

    ERL_NIF_TERM term = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM nif_gpu_invoke_device(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 5) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuKernel *k = NULL;
    int do_sync = 1;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->exec_fn ||
        !enif_get_int(env, argv[4], &do_sync)) {
        return enif_make_badarg(env);
    }

    unsigned in_len = 0, out_len = 0;
    if (!enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len)) {
        return enif_make_badarg(env);
    }

    uint64_t *in_addrs = (uint64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(uint64_t));
    uint64_t *out_addrs = (uint64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(uint64_t));
    void **out_hosts = (void **)calloc(out_len > 0 ? out_len : 1, sizeof(void *));
    int64_t *out_sizes = (int64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(int64_t));
    int64_t *out_allocs = (int64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(int64_t));
    ERL_NIF_TERM *out_terms = (ERL_NIF_TERM *)calloc(out_len > 0 ? out_len : 1, sizeof(ERL_NIF_TERM));
    if (!in_addrs || !out_addrs || !out_hosts || !out_sizes || !out_allocs || !out_terms) {
        free(in_addrs);
        free(out_addrs);
        free(out_hosts);
        free(out_sizes);
        free(out_allocs);
        free(out_terms);
        return make_error_binary(env, "out of memory");
    }

    ERL_NIF_TERM cur = argv[2], head;
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        DfmGpuBuf *b = NULL;
        if (!enif_get_resource(env, head, DFM_GPU_BUF_TYPE, (void **)&b) || !b || !b->buf_addr) {
            free(in_addrs);
            free(out_addrs);
            free(out_hosts);
            free(out_sizes);
            free(out_allocs);
            free(out_terms);
            return enif_make_badarg(env);
        }
        in_addrs[i] = b->buf_addr;
    }

    cur = argv[3];
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifSInt64 sz = 0;
        if (!enif_get_int64(env, head, &sz) || sz < 0) {
            free(in_addrs);
            free(out_addrs);
            free(out_hosts);
            free(out_sizes);
            free(out_allocs);
            free(out_terms);
            return enif_make_badarg(env);
        }
        out_sizes[j] = (int64_t)sz;
    }

    pthread_mutex_lock(&c->lock);
    int alloc_ok = 1;
    for (unsigned j = 0; j < out_len; j++) {
        out_addrs[j] = pool_acquire_buf(c, out_sizes[j], &out_hosts[j], &out_allocs[j], 0);
        if (out_addrs[j] == 0) {
            alloc_ok = 0;
            break;
        }
    }

    int32_t rc = -1;
    if (alloc_ok) {
        rc = k->exec_fn(c->ctx_addr, k->state_addr, in_addrs, out_addrs, do_sync);
        if (rc == 0) {
            c->pending_async = (do_sync == 0) ? 1 : 0;
        }
    }

    if (!alloc_ok || rc != 0) {
        for (unsigned j = 0; j < out_len; j++) {
            if (out_addrs[j] != 0) {
                pool_release_buf(c, out_addrs[j], out_hosts[j], out_allocs[j]);
            }
        }
        pthread_mutex_unlock(&c->lock);
        free(in_addrs);
        free(out_addrs);
        free(out_hosts);
        free(out_sizes);
        free(out_allocs);
        free(out_terms);
        if (!alloc_ok) {
            return make_error_binary(env, "failed to allocate GPU output buffer");
        }
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }
    pthread_mutex_unlock(&c->lock);

    for (unsigned j = 0; j < out_len; j++) {
        DfmGpuBuf *b = (DfmGpuBuf *)enif_alloc_resource(DFM_GPU_BUF_TYPE, sizeof(DfmGpuBuf));
        if (!b) {
            /* Clean up remaining unowned buffers */
            pthread_mutex_lock(&c->lock);
            for (unsigned u = j; u < out_len; u++) {
                destroy_gpu_buf_raw(c, out_addrs[u], out_hosts[u]);
            }
            pthread_mutex_unlock(&c->lock);
            free(in_addrs);
            free(out_addrs);
            free(out_hosts);
            free(out_sizes);
            free(out_allocs);
            free(out_terms);
            return make_error_binary(env, "out of memory");
        }
        enif_keep_resource(c);
        b->ctx = c;
        b->buf_addr = out_addrs[j];
        b->host_mem = out_hosts[j];
        b->nbytes = out_sizes[j];
        b->alloc_bytes = out_allocs[j];
        out_terms[j] = enif_make_resource(env, b);
        enif_release_resource(b);
    }

    ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
    free(in_addrs);
    free(out_addrs);
    free(out_hosts);
    free(out_sizes);
    free(out_allocs);
    free(out_terms);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
}

static ERL_NIF_TERM nif_gpu_invoke_host(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 4) {
        return enif_make_badarg(env);
    }
    DfmGpuCtx *c = NULL;
    DfmGpuKernel *k = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&c) || !c || !c->ctx_addr ||
        !enif_get_resource(env, argv[1], DFM_GPU_KERNEL_TYPE, (void **)&k) || !k || !k->exec_fn) {
        return enif_make_badarg(env);
    }

    uint64_t *host_in_ptrs = NULL;
    uint64_t *host_out_ptrs = NULL;
    ERL_NIF_TERM *out_terms = NULL;
    unsigned in_len = 0, out_len = 0;

    if (!enif_get_list_length(env, argv[2], &in_len) ||
        !enif_get_list_length(env, argv[3], &out_len)) {
        return enif_make_badarg(env);
    }

    int64_t *in_sizes = (int64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(int64_t));
    int64_t *in_allocs = (int64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(int64_t));
    int64_t *out_sizes = (int64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(int64_t));
    int64_t *out_allocs = (int64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(int64_t));
    uint64_t *dev_ins = (uint64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(uint64_t));
    uint64_t *dev_outs = (uint64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(uint64_t));
    void **in_hosts = (void **)calloc(in_len > 0 ? in_len : 1, sizeof(void *));
    void **out_hosts = (void **)calloc(out_len > 0 ? out_len : 1, sizeof(void *));
    host_in_ptrs = (uint64_t *)calloc(in_len > 0 ? in_len : 1, sizeof(uint64_t));
    host_out_ptrs = (uint64_t *)calloc(out_len > 0 ? out_len : 1, sizeof(uint64_t));
    out_terms = (ERL_NIF_TERM *)calloc(out_len > 0 ? out_len : 1, sizeof(ERL_NIF_TERM));

    if (!in_sizes || !in_allocs || !out_sizes || !out_allocs || !dev_ins || !dev_outs ||
        !in_hosts || !out_hosts || !host_in_ptrs || !host_out_ptrs || !out_terms) {
        free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
        free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
        free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
        return make_error_binary(env, "out of memory");
    }

    ERL_NIF_TERM cur = argv[2], head;
    for (unsigned i = 0; i < in_len; i++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifBinary bin;
        if (!enif_inspect_binary(env, head, &bin)) {
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return enif_make_badarg(env);
        }
        host_in_ptrs[i] = (uint64_t)(uintptr_t)bin.data;
        in_sizes[i] = (int64_t)bin.size;
    }

    cur = argv[3];
    for (unsigned j = 0; j < out_len; j++) {
        enif_get_list_cell(env, cur, &head, &cur);
        ErlNifSInt64 sz = 0;
        if (!enif_get_int64(env, head, &sz) || sz < 0) {
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return enif_make_badarg(env);
        }
        out_sizes[j] = (int64_t)sz;
        unsigned char *buf = enif_make_new_binary(env, (size_t)sz, &out_terms[j]);
        if (!buf && sz > 0) {
            free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
            free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
            free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
            return make_error_binary(env, "out of memory");
        }
        host_out_ptrs[j] = (uint64_t)(uintptr_t)buf;
    }

    pthread_mutex_lock(&c->lock);
    int ok = 1;
    int32_t rc = 0;
    for (unsigned i = 0; i < in_len; i++) {
        dev_ins[i] = pool_acquire_buf(c, in_sizes[i], &in_hosts[i], &in_allocs[i], 1);
        if (dev_ins[i] == 0) { ok = 0; break; }
        if (in_sizes[i] > 0) {
            if (in_hosts[i] != NULL) {
                memcpy(in_hosts[i], (const void *)(uintptr_t)host_in_ptrs[i], (size_t)in_sizes[i]);
            } else {
                rc = c->buf_upload(c->ctx_addr, dev_ins[i], host_in_ptrs[i], in_sizes[i], 0);
                if (rc != 0) { ok = 0; break; }
            }
        }
    }
    if (ok) {
        for (unsigned j = 0; j < out_len; j++) {
            dev_outs[j] = pool_acquire_buf(c, out_sizes[j], &out_hosts[j], &out_allocs[j], 0);
            if (dev_outs[j] == 0) { ok = 0; break; }
        }
    }

    if (ok) {
        if (c->unified_mem) {
            rc = k->exec_fn(c->ctx_addr, k->state_addr, dev_ins, dev_outs, 1);
            if (rc == 0) {
                c->pending_async = 0;
                for (unsigned j = 0; j < out_len; j++) {
                    if (out_sizes[j] > 0 && out_hosts[j] != NULL) {
                        memcpy((void *)(uintptr_t)host_out_ptrs[j], out_hosts[j], (size_t)out_sizes[j]);
                    }
                }
            }
        } else {
            rc = k->exec_fn(c->ctx_addr, k->state_addr, dev_ins, dev_outs, 0);
            if (rc == 0) {
                int copied_any = 0;
                for (unsigned j = 0; j < out_len; j++) {
                    if (out_sizes[j] > 0) {
                        rc = c->buf_to_host(c->ctx_addr, dev_outs[j], host_out_ptrs[j], out_sizes[j]);
                        copied_any = 1;
                        if (rc != 0) break;
                    }
                }
                if (rc == 0 && !copied_any) {
                    rc = c->ctx_sync(c->ctx_addr);
                }
                if (rc == 0) {
                    c->pending_async = 0;
                }
            }
        }
    }

    for (unsigned i = 0; i < in_len; i++) {
        if (dev_ins[i] != 0) pool_release_buf(c, dev_ins[i], in_hosts[i], in_allocs[i]);
    }
    for (unsigned j = 0; j < out_len; j++) {
        if (dev_outs[j] != 0) pool_release_buf(c, dev_outs[j], out_hosts[j], out_allocs[j]);
    }
    pthread_mutex_unlock(&c->lock);

    ERL_NIF_TERM result;
    if (ok && rc == 0) {
        ERL_NIF_TERM list = enif_make_list_from_array(env, out_terms, out_len);
        result = enif_make_tuple2(env, enif_make_atom(env, "ok"), list);
    } else if (!ok) {
        result = make_error_binary(env, "failed to allocate GPU buffer");
    } else {
        result = enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, rc));
    }

    free(in_sizes); free(in_allocs); free(out_sizes); free(out_allocs);
    free(dev_ins); free(dev_outs); free(in_hosts); free(out_hosts);
    free(host_in_ptrs); free(host_out_ptrs); free(out_terms);
    return result;
}

static ErlNifFunc nif_funcs[] = {
    {"cpu_count", 0, nif_cpu_count, 0},
    {"load_kernel", 2, nif_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"invoke_kernel", 3, nif_invoke_kernel, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"invoke_parallel_range", 5, nif_invoke_parallel_range, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_init_runtime", 1, nif_gpu_init_runtime, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_from_binary", 2, nif_gpu_from_binary, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_to_binary", 2, nif_gpu_to_binary, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_buf_size", 1, nif_gpu_buf_size, 0},
    {"gpu_sync", 1, nif_gpu_sync, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_load_kernel", 2, nif_gpu_load_kernel, ERL_NIF_DIRTY_JOB_IO_BOUND},
    {"gpu_invoke_device", 5, nif_gpu_invoke_device, ERL_NIF_DIRTY_JOB_CPU_BOUND},
    {"gpu_invoke_host", 4, nif_gpu_invoke_host, ERL_NIF_DIRTY_JOB_CPU_BOUND}
};

ERL_NIF_INIT(Elixir.DarkFlameMaster.NIF, nif_funcs, on_load, NULL, NULL, NULL)
