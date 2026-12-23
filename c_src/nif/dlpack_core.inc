#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- DLPack v0.8 / v1.0 Helpers ---------------- */

static int dlpack_dtype_elem_bytes(DLDataType dt, int64_t *out_bytes) {
    if (dt.lanes != 1) return 0;
    switch (dt.code) {
        case kDLInt:
        case kDLUInt:
            if (dt.bits == 8)  { *out_bytes = 1; return 1; }
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            if (dt.bits == 32) { *out_bytes = 4; return 1; }
            if (dt.bits == 64) { *out_bytes = 8; return 1; }
            return 0;
        case kDLFloat:
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            if (dt.bits == 32) { *out_bytes = 4; return 1; }
            if (dt.bits == 64) { *out_bytes = 8; return 1; }
            return 0;
        case kDLBfloat:
            if (dt.bits == 16) { *out_bytes = 2; return 1; }
            return 0;
        case kDLComplex:
            if (dt.bits == 64)  { *out_bytes = 8;  return 1; }
            if (dt.bits == 128) { *out_bytes = 16; return 1; }
            return 0;
        case kDLFloat8_e4m3fn:
        case kDLFloat8_e5m2:
            if (dt.bits == 8) { *out_bytes = 1; return 1; }
            return 0;
        default:
            return 0;
    }
}

static void dfm_dl_export_cleanup(DfmDlExportCtx *ctx) {
    if (ctx->kind == DFM_DL_EXPORT_CPU) {
        ErlNifEnv *pin = ctx->pin_env;
        ctx->pin_env = NULL;
        if (pin != NULL) {
            enif_free_env(pin);
        }
    } else if (ctx->kind == DFM_DL_EXPORT_GPU) {
        DfmGpuDevice *d = ctx->gpu_dev;
        DfmGpuBacking *bk = ctx->gpu_bk;
        ctx->gpu_dev = NULL;
        ctx->gpu_bk = NULL;
        if (d != NULL && bk != NULL) {
            pthread_mutex_lock(&d->retire_lock);
            backing_unref_locked(d, bk);
            pthread_mutex_unlock(&d->retire_lock);
        }
        if (d != NULL) {
            enif_release_resource(d);
        }
    }
}

static void dfm_dl_deleter_v0(DLManagedTensor *self) {
    if (!self) return;
    DfmDlExportV0 *ex = (DfmDlExportV0 *)self;
    dfm_dl_export_cleanup(&ex->ctx);
    free(ex);
}

static void dfm_dl_deleter_v1(DLManagedTensorVersioned *self) {
    if (!self) return;
    DfmDlExportV1 *ex = (DfmDlExportV1 *)self;
    dfm_dl_export_cleanup(&ex->ctx);
    free(ex);
}

static void dfm_dl_fill_tensor(
    DLTensor *t,
    int64_t *dims_storage,
    void *data,
    int32_t device_type,
    int32_t device_id,
    int32_t ndim,
    const int64_t *shape,
    uint8_t type_code,
    uint8_t bits,
    int64_t total_bytes
) {
    t->data = (total_bytes > 0) ? data : NULL;
    t->device.device_type = device_type;
    t->device.device_id = device_id;
    t->ndim = ndim;
    t->dtype.code = type_code;
    t->dtype.bits = bits;
    t->dtype.lanes = 1;
    t->byte_offset = 0;

    if (ndim > 0) {
        int64_t *s_dst = dims_storage;
        memcpy(s_dst, shape, (size_t)ndim * sizeof(int64_t));
        t->shape = s_dst;
        if (total_bytes > 0) {
            int64_t *st_dst = dims_storage + ndim;
            int64_t stride = 1;
            for (int32_t i = ndim - 1; i >= 0; i--) {
                st_dst[i] = stride;
                stride *= shape[i];
            }
            t->strides = st_dst;
        } else {
            t->strides = NULL;
        }
    } else {
        t->shape = NULL;
        t->strides = NULL;
    }
}

static void *dfm_dl_alloc_export(
    int versioned,
    DfmDlExportKind kind,
    ErlNifEnv *pin_env,
    DfmGpuDevice *gpu_dev,
    DfmGpuBacking *gpu_bk,
    void *data,
    int32_t device_type,
    int32_t device_id,
    int32_t ndim,
    const int64_t *shape,
    uint8_t type_code,
    uint8_t bits,
    int64_t total_bytes,
    uint64_t v1_flags
) {
    size_t dims_cnt = (ndim > 0) ? ((size_t)ndim * 2u) : 0u;
    if (versioned) {
        size_t sz = sizeof(DfmDlExportV1) + dims_cnt * sizeof(int64_t);
        DfmDlExportV1 *ex = (DfmDlExportV1 *)calloc(1, sz);
        if (!ex) return NULL;
        ex->ctx.kind = kind;
        ex->ctx.pin_env = pin_env;
        ex->ctx.gpu_dev = gpu_dev;
        ex->ctx.gpu_bk = gpu_bk;
        ex->managed.version.major = 1u;
        ex->managed.version.minor = 0u;
        ex->managed.manager_ctx = &ex->ctx;
        ex->managed.deleter = dfm_dl_deleter_v1;
        ex->managed.flags = v1_flags;
        dfm_dl_fill_tensor(
            &ex->managed.dl_tensor, ex->dims_storage, data,
            device_type, device_id, ndim, shape, type_code, bits, total_bytes
        );
        ex->ctx.shape = ex->managed.dl_tensor.shape;
        ex->ctx.strides = ex->managed.dl_tensor.strides;
        return ex;
    } else {
        size_t sz = sizeof(DfmDlExportV0) + dims_cnt * sizeof(int64_t);
        DfmDlExportV0 *ex = (DfmDlExportV0 *)calloc(1, sz);
        if (!ex) return NULL;
        ex->ctx.kind = kind;
        ex->ctx.pin_env = pin_env;
        ex->ctx.gpu_dev = gpu_dev;
        ex->ctx.gpu_bk = gpu_bk;
        ex->managed.manager_ctx = &ex->ctx;
        ex->managed.deleter = dfm_dl_deleter_v0;
        dfm_dl_fill_tensor(
            &ex->managed.dl_tensor, ex->dims_storage, data,
            device_type, device_id, ndim, shape, type_code, bits, total_bytes
        );
        ex->ctx.shape = ex->managed.dl_tensor.shape;
        ex->ctx.strides = ex->managed.dl_tensor.strides;
        return ex;
    }
}

static ERL_NIF_TERM dfm_dl_wrap_capsule(ErlNifEnv *env, void *managed_ptr, int versioned) {
    DfmDlpackCapsule *cap = (DfmDlpackCapsule *)enif_alloc_resource(
        DFM_DLPACK_CAPSULE_TYPE, sizeof(DfmDlpackCapsule)
    );
    if (!cap) {
        dfm_dlpack_call_deleter(managed_ptr, versioned);
        return make_error_binary(env, "out of memory");
    }
    atomic_init(&cap->state, 0u);
    cap->versioned = versioned;
    cap->ptr = managed_ptr;
    ERL_NIF_TERM term = enif_make_resource(env, cap);
    enif_release_resource(cap);
    return enif_make_tuple2(env, g_atoms.ok, term);
}

static int parse_shape_tuple_checked(
    ErlNifEnv *env,
    ERL_NIF_TERM term,
    int64_t elem_bytes,
    int32_t *out_ndim,
    int64_t out_shape[DFM_DLPACK_MAX_NDIM],
    int64_t *out_total_bytes
) {
    int arity = 0;
    const ERL_NIF_TERM *elems = NULL;
    if (!enif_get_tuple(env, term, &arity, &elems) || arity < 0 || arity > DFM_DLPACK_MAX_NDIM) {
        return 0;
    }
    int64_t total_elems = 1;
    for (int i = 0; i < arity; i++) {
        ErlNifSInt64 dim = 0;
        if (!enif_get_int64(env, elems[i], &dim) || dim < 0) {
            return 0;
        }
        out_shape[i] = (int64_t)dim;
        int64_t next = 0;
        if (__builtin_mul_overflow(total_elems, (int64_t)dim, &next)) {
            return 0;
        }
        total_elems = next;
    }
    int64_t total_bytes = 0;
    if (__builtin_mul_overflow(total_elems, elem_bytes, &total_bytes)) {
        return 0;
    }
    *out_ndim = (int32_t)arity;
    *out_total_bytes = total_bytes;
    return 1;
}

static ERL_NIF_TERM make_shape_tuple(ErlNifEnv *env, const int64_t *shape, int32_t ndim) {
    if (ndim <= 0) {
        return enif_make_tuple(env, 0);
    }
    ERL_NIF_TERM elems[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < ndim; i++) {
        elems[i] = enif_make_int64(env, shape[i]);
    }
    return enif_make_tuple_from_array(env, elems, (unsigned int)ndim);
}

typedef struct {
    const DLTensor *tensor;
    int64_t elem_bytes;
    int64_t total_elems;
    int64_t total_bytes;
    uint64_t eff_addr;
    int contiguous;
    int32_t ndim;
    int64_t shape[DFM_DLPACK_MAX_NDIM];
} DfmDlParsed;

/* Returns 0 on success, 1 = invalid_dlpack, 2 = unsupported_dtype. */
static int dlpack_parse_and_validate(void *managed, int versioned, DfmDlParsed *out) {
    if (!managed) return 1;
    const DLTensor *t = NULL;
    if (versioned) {
        const DLManagedTensorVersioned *v = (const DLManagedTensorVersioned *)managed;
        if (v->version.major != 1u) return 1;
        t = &v->dl_tensor;
    } else {
        const DLManagedTensor *m = (const DLManagedTensor *)managed;
        t = &m->dl_tensor;
    }
    if (t->ndim < 0 || t->ndim > DFM_DLPACK_MAX_NDIM) return 1;
    if (t->ndim > 0 && t->shape == NULL) return 1;

    int64_t elem_bytes = 0;
    if (!dlpack_dtype_elem_bytes(t->dtype, &elem_bytes)) {
        return 2;
    }

    int64_t total_elems = 1;
    for (int32_t i = 0; i < t->ndim; i++) {
        int64_t d = t->shape[i];
        if (d < 0) return 1;
        out->shape[i] = d;
        int64_t next = 0;
        if (__builtin_mul_overflow(total_elems, d, &next)) return 1;
        total_elems = next;
    }
    int64_t total_bytes = 0;
    if (__builtin_mul_overflow(total_elems, elem_bytes, &total_bytes)) return 1;
    if ((uint64_t)total_bytes > (uint64_t)SIZE_MAX) return 1;

    uint64_t eff_addr = 0;
    if (total_bytes > 0) {
        if (t->data == NULL) return 1;
        uint64_t base_addr = (uint64_t)(uintptr_t)t->data;
        if (t->byte_offset > (uint64_t)UINTPTR_MAX - base_addr) return 1;
        eff_addr = base_addr + t->byte_offset;
    }

    int contiguous = 1;
    if (total_elems > 0 && t->ndim > 0 && t->strides != NULL) {
        int64_t expected = 1;
        for (int32_t i = t->ndim - 1; i >= 0; i--) {
            if (t->shape[i] > 1) {
                if (t->strides[i] != expected) {
                    contiguous = 0;
                    break;
                }
                int64_t next = 0;
                if (__builtin_mul_overflow(expected, t->shape[i], &next)) {
                    contiguous = 0;
                    break;
                }
                expected = next;
            }
        }
    }

    if (total_bytes > 0) {
        if (contiguous) {
            if ((uint64_t)total_bytes > (uint64_t)UINTPTR_MAX - eff_addr) return 1;
        } else {
            __int128 min_off = 0;
            __int128 max_off = 0;
            for (int32_t i = 0; i < t->ndim; i++) {
                if (t->shape[i] <= 1) continue;
                __int128 sb = (__int128)t->strides[i] * (__int128)elem_bytes;
                if (sb < (__int128)INT64_MIN || sb > (__int128)INT64_MAX) return 1;
                __int128 span_bytes = (__int128)(t->shape[i] - 1) * sb;
                if (span_bytes < (__int128)INT64_MIN || span_bytes > (__int128)INT64_MAX) return 1;
                if (span_bytes < 0) {
                    min_off += span_bytes;
                } else {
                    max_off += span_bytes;
                }
            }
            if (min_off < (__int128)INT64_MIN || max_off > (__int128)INT64_MAX) return 1;
            __int128 lo = (__int128)eff_addr + min_off;
            __int128 hi = (__int128)eff_addr + max_off + (__int128)elem_bytes;
            if (lo <= 0 || hi > (__int128)UINTPTR_MAX) return 1;
        }
    }

    out->tensor = t;
    out->elem_bytes = elem_bytes;
    out->total_elems = total_elems;
    out->total_bytes = total_bytes;
    out->eff_addr = eff_addr;
    out->contiguous = contiguous;
    out->ndim = t->ndim;
    return 0;
}

#ifdef DFM_NIF_TEST_HOOKS
static void (*g_dfm_test_mid_strided_copy_hook)(DfmDlpackCapsule *cap, size_t copied_bytes) = NULL;
#endif

static void dlpack_copy_strided_to_contig(
    const DfmDlParsed *p,
    uint8_t *dst
#ifdef DFM_NIF_TEST_HOOKS
    , DfmDlpackCapsule *hook_cap
#endif
) {
    if (p->total_bytes <= 0) return;
    if (p->contiguous) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)p->total_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)p->total_bytes);
        }
#endif
        return;
    }
    const DLTensor *t = p->tensor;
    int64_t elem_bytes = p->elem_bytes;

    /* Compact out all singleton dimensions (shape <= 1) without reading their strides. */
    int32_t c_ndim = 0;
    int64_t c_shape[DFM_DLPACK_MAX_NDIM];
    int64_t c_stride_bytes[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < p->ndim; i++) {
        if (p->shape[i] <= 1) continue;
        c_shape[c_ndim] = p->shape[i];
        /* Range-validated in dlpack_parse_and_validate to fit int64_t without overflow. */
        c_stride_bytes[c_ndim] = (int64_t)((__int128)t->strides[i] * (__int128)elem_bytes);
        c_ndim++;
    }

    if (c_ndim == 0) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)elem_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)elem_bytes);
        }
#endif
        return;
    }

    /* Coalesce contiguous innermost compacted dimension when stride == 1 element. */
    int32_t outer_ndim = c_ndim;
    int64_t inner_bytes = elem_bytes;
    if (c_stride_bytes[c_ndim - 1] == elem_bytes) {
        inner_bytes = c_shape[c_ndim - 1] * elem_bytes;
        outer_ndim = c_ndim - 1;
    }

    if (outer_ndim == 0) {
        memcpy(dst, (const void *)(uintptr_t)p->eff_addr, (size_t)inner_bytes);
#ifdef DFM_NIF_TEST_HOOKS
        if (hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)inner_bytes);
        }
#endif
        return;
    }

    int64_t idx[DFM_DLPACK_MAX_NDIM];
    uint64_t reset_bytes[DFM_DLPACK_MAX_NDIM];
    for (int32_t i = 0; i < outer_ndim; i++) {
        idx[i] = 0;
        /* (c_shape[i] - 1) * c_stride_bytes[i] was range-validated to [INT64_MIN, INT64_MAX]. */
        int64_t span = (int64_t)((__int128)(c_shape[i] - 1) * (__int128)c_stride_bytes[i]);
        reset_bytes[i] = (uint64_t)span;
    }

    uintptr_t cur_addr = (uintptr_t)p->eff_addr;
    uint8_t *out_p = dst;
#ifdef DFM_NIF_TEST_HOOKS
    int hook_fired = 0;
#endif

    for (;;) {
        memcpy(out_p, (const void *)cur_addr, (size_t)inner_bytes);
        out_p += inner_bytes;
#ifdef DFM_NIF_TEST_HOOKS
        if (!hook_fired && hook_cap != NULL && g_dfm_test_mid_strided_copy_hook != NULL) {
            hook_fired = 1;
            g_dfm_test_mid_strided_copy_hook(hook_cap, (size_t)(out_p - dst));
        }
#endif

        int32_t ax = outer_ndim - 1;
        while (ax >= 0) {
            if (idx[ax] + 1 < c_shape[ax]) {
                idx[ax]++;
                cur_addr += (uintptr_t)(uint64_t)c_stride_bytes[ax];
                break;
            }
            cur_addr -= (uintptr_t)reset_bytes[ax];
            idx[ax] = 0;
            ax--;
        }
        if (ax < 0) break;
    }
}
