#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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
