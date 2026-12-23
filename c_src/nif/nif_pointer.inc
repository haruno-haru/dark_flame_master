#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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
