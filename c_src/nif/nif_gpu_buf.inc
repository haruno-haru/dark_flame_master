#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- Persistent GPU Buffer & Governance NIFs ---------------- */

static ERL_NIF_TERM dfm_gpu_from_binary_async_impl(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[],
    uint32_t alloc_flags
) {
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

    int is_persistent = ((alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
    int64_t ab = is_persistent
        ? persistent_weight_alloc_bytes(d, (int64_t)bin.size)
        : quantize_alloc_bytes(d, (int64_t)bin.size);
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
    job->u.from_bin.alloc_flags = alloc_flags;

    return dfm_gpu_submit_job(env, d->streams[0], job);
}

static ERL_NIF_TERM nif_gpu_from_binary_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    return dfm_gpu_from_binary_async_impl(env, argc, argv, DFM_ALLOC_DEFAULT);
}

static ERL_NIF_TERM nif_gpu_from_binary_persistent_async(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    return dfm_gpu_from_binary_async_impl(env, argc, argv, DFM_ALLOC_PERSISTENT_WEIGHT);
}

/*
 * DirtyCpu helper for unified memory uploads > 1 MB: performs posix_memalign + memcpy on DirtyCpu
 * so neither DirtyIo nor Stream 0 is stalled by multi-megabyte host copies.
 */
static ERL_NIF_TERM dfm_gpu_from_binary_dirty_cpu_impl(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[],
    uint32_t alloc_flags
) {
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

    int is_persistent = ((alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
    int64_t ab = is_persistent
        ? persistent_weight_alloc_bytes(d, (int64_t)bin.size)
        : quantize_alloc_bytes(d, (int64_t)bin.size);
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
        DfmGpuBacking *pre_bk = is_persistent ? NULL : (DfmGpuBacking *)malloc(sizeof(DfmGpuBacking));
        DfmGpuBuf *pre_b = (!is_persistent && pre_bk)
            ? dfm_alloc_gpu_buf_res()
            : NULL;
        if (!is_persistent && (!pre_bk || !pre_b)) {
            free(pre_bk);
            return make_error_binary(env, "out of memory");
        }
        if (pre_b) {
            pre_b->dev = NULL;
            pre_b->backing = NULL;
            pre_b->nbytes = 0;
            pre_b->deallocated = 1;
        }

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
        if (!is_persistent && (mem_limit == 0 || tracked_total_bytes(d) <= mem_limit)) {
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
            } else if (!is_persistent && d->use_metal_slabs && ab <= d->slab_max_bytes) {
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
        if (pre_b) enif_release_resource(pre_b);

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
            job->u.from_bin.alloc_flags = alloc_flags;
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
                job->u.from_bin.alloc_flags = alloc_flags;
                return dfm_gpu_submit_job(env, d->streams[0], job);
            }
        }

        if (!over_budget && (is_persistent || !d->use_metal_slabs || ab > d->slab_max_bytes)) {
            int64_t wrap_sz = align_up_i64(ab, d->page_size);
            void *mem = NULL;
            if (wrap_sz > 0 && wrap_sz != INT64_MAX &&
                posix_memalign(&mem, (size_t)d->page_size, (size_t)wrap_sz) == 0 && mem != NULL) {
                memcpy(mem, bin.data, bin.size);
                if (wrap_sz > (int64_t)bin.size) {
                    memset((uint8_t *)mem + bin.size, 0, (size_t)(wrap_sz - (int64_t)bin.size));
                }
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
                job->u.from_bin.alloc_flags = alloc_flags;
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
    job->u.from_bin.alloc_flags = alloc_flags;
    return dfm_gpu_submit_job(env, d->streams[0], job);
}

static ERL_NIF_TERM nif_gpu_from_binary_dirty_cpu(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    return dfm_gpu_from_binary_dirty_cpu_impl(env, argc, argv, DFM_ALLOC_DEFAULT);
}

static ERL_NIF_TERM nif_gpu_from_binary_persistent_dirty_cpu(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    return dfm_gpu_from_binary_dirty_cpu_impl(env, argc, argv, DFM_ALLOC_PERSISTENT_WEIGHT);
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
