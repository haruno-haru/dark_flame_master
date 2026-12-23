#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/*
 * Dirty-IO-bound runtime MSL compilation with optional atomic MTLBinaryArchive caching:
 *   gpu_jit_compile(
 *     gpu_ctx,
 *     source_bin,
 *     {entry_bin, entry_inplace_bin | nil},
 *     desc_bin,
 *     nil | {final_path, tmp_path} | {read_path | nil, final_path, tmp_path}
 *   ) -> {:ok, jit_ref, meta_map} | {:error, reason}
 */
static ERL_NIF_TERM nif_gpu_jit_compile(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]) {
    if (argc != 5) return enif_make_badarg(env);

    DfmGpuDevice *d = NULL;
    ErlNifBinary src_bin = {0};
    ErlNifBinary entry_bin = {0};
    ErlNifBinary entry_ip_bin = {0};
    ErlNifBinary desc_bin = {0};
    ErlNifBinary arch_read_bin = {0};
    ErlNifBinary arch_final_bin = {0};
    ErlNifBinary arch_tmp_bin = {0};
    int has_inplace = 0;
    int has_arch_read = 0;
    int has_arch_write = 0;

    int ent_arity = 0;
    const ERL_NIF_TERM *ent_elems = NULL;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d ||
        !enif_inspect_binary(env, argv[1], &src_bin) ||
        !enif_get_tuple(env, argv[2], &ent_arity, &ent_elems) || ent_arity != 2 ||
        !enif_inspect_binary(env, ent_elems[0], &entry_bin) || entry_bin.size == 0 ||
        !enif_inspect_binary(env, argv[3], &desc_bin)) {
        return enif_make_badarg(env);
    }

    if (src_bin.size > 0 && memchr(src_bin.data, '\0', src_bin.size) != NULL) {
        return enif_make_badarg(env);
    }

    if (!enif_is_identical(ent_elems[1], g_atoms.nil)) {
        if (!enif_inspect_binary(env, ent_elems[1], &entry_ip_bin) || entry_ip_bin.size == 0) {
            return enif_make_badarg(env);
        }
        has_inplace = 1;
    }

    if (!enif_is_identical(argv[4], g_atoms.nil)) {
        int arch_arity = 0;
        const ERL_NIF_TERM *arch_elems = NULL;
        if (!enif_get_tuple(env, argv[4], &arch_arity, &arch_elems)) {
            return enif_make_badarg(env);
        }
        if (arch_arity == 2) {
            if (!enif_inspect_binary(env, arch_elems[0], &arch_final_bin) || arch_final_bin.size == 0 ||
                !enif_inspect_binary(env, arch_elems[1], &arch_tmp_bin) || arch_tmp_bin.size == 0) {
                return enif_make_badarg(env);
            }
            arch_read_bin = arch_final_bin;
            has_arch_read = 1;
            has_arch_write = 1;
        } else if (arch_arity == 3) {
            if (!enif_is_identical(arch_elems[0], g_atoms.nil)) {
                if (!enif_inspect_binary(env, arch_elems[0], &arch_read_bin) || arch_read_bin.size == 0) {
                    return enif_make_badarg(env);
                }
                has_arch_read = 1;
            }
            if (!enif_inspect_binary(env, arch_elems[1], &arch_final_bin) || arch_final_bin.size == 0 ||
                !enif_inspect_binary(env, arch_elems[2], &arch_tmp_bin) || arch_tmp_bin.size == 0) {
                return enif_make_badarg(env);
            }
            has_arch_write = 1;
        } else {
            return enif_make_badarg(env);
        }
    }

    int badarg = 0;
    char *entry_c = bin_to_cstr(&entry_bin, &badarg);
    if (!entry_c) {
        return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
    }

    char *entry_ip_c = NULL;
    if (has_inplace) {
        entry_ip_c = bin_to_cstr(&entry_ip_bin, &badarg);
        if (!entry_ip_c) {
            free(entry_c);
            return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
        }
    }

    char *arch_read = NULL;
    char *arch_write = NULL;
    char *arch_tmp = NULL;
    if (has_arch_read) {
        arch_read = bin_to_cstr(&arch_read_bin, &badarg);
        if (!arch_read) {
            free(entry_ip_c);
            free(entry_c);
            return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
        }
    }
    if (has_arch_write) {
        arch_write = bin_to_cstr(&arch_final_bin, &badarg);
        if (!arch_write) {
            free(arch_read);
            free(entry_ip_c);
            free(entry_c);
            return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
        }
        arch_tmp = bin_to_cstr(&arch_tmp_bin, &badarg);
        if (!arch_tmp) {
            free(arch_write);
            free(arch_read);
            free(entry_ip_c);
            free(entry_c);
            return badarg ? enif_make_badarg(env) : make_error_binary(env, "out of memory");
        }
    }

    if (d->m4_ctx == NULL || !d->supports_host_wrap || !g_dfm_priv.pinned ||
        !dfm_m4_call_ctx_jit_ok(d->m4_ctx)) {
        free(arch_tmp);
        free(arch_write);
        free(arch_read);
        free(entry_ip_c);
        free(entry_c);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unavailable);
    }

    if (desc_bin.size != sizeof(DfmM4JitKernelDesc)) {
        free(arch_tmp);
        free(arch_write);
        free(arch_read);
        free(entry_ip_c);
        free(entry_c);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.desc_invalid);
    }

    if (src_bin.size == 0) {
        free(arch_tmp);
        free(arch_write);
        free(arch_read);
        free(entry_ip_c);
        free(entry_c);
        return make_error_tagged(env, g_atoms.compile, make_cstr_binary(env, "empty MSL source"));
    }

    DfmM4JitKernelDesc desc;
    memcpy(&desc, desc_bin.data, sizeof(desc));

    void *pso = NULL;
    void *pso_ip = NULL;
    DfmM4JitCompileInfo cinfo;
    memset(&cinfo, 0, sizeof(cinfo));
    char err_buf[512] = {0};

    int32_t rc = dfm_m4_call_jit_compile(
        d->m4_ctx,
        (const char *)src_bin.data,
        src_bin.size,
        entry_c,
        entry_ip_c,
        &desc,
        arch_read,
        arch_write,
        arch_tmp,
        &pso,
        has_inplace ? &pso_ip : NULL,
        &cinfo,
        err_buf,
        sizeof(err_buf)
    );

    free(arch_tmp);
    free(arch_write);
    free(arch_read);
    free(entry_ip_c);
    free(entry_c);

    if (rc == DFM_M4_E_BOUNDS) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.desc_invalid);
    }
    if (rc == DFM_M4_E_UNSUPPORTED) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.metal4_unavailable);
    }
    if (rc == DFM_M4_E_ENCODE) {
        if (pso != NULL) {
            dfm_m4_call_jit_release(pso);
            atomic_fetch_sub_explicit(&get_rt()->m4_counters.jit_live_kernels, 1, memory_order_relaxed);
        }
        if (pso_ip != NULL) {
            dfm_m4_call_jit_release(pso_ip);
        }
        return make_error_tagged(
            env,
            g_atoms.compile,
            make_cstr_binary(env, err_buf[0] ? err_buf : "MSL compile failed")
        );
    }
    if (rc != DFM_M4_OK || pso == NULL || (has_inplace && pso_ip == NULL)) {
        if (pso != NULL) {
            dfm_m4_call_jit_release(pso);
            atomic_fetch_sub_explicit(&get_rt()->m4_counters.jit_live_kernels, 1, memory_order_relaxed);
        }
        if (pso_ip != NULL) {
            dfm_m4_call_jit_release(pso_ip);
        }
        return make_error_binary(env, err_buf[0] ? err_buf : "JIT pipeline creation failed");
    }

    DfmGpuJitKernel *k = (DfmGpuJitKernel *)enif_alloc_resource(
        DFM_GPU_JIT_KERNEL_TYPE, sizeof(DfmGpuJitKernel)
    );
    if (!k) {
        dfm_m4_call_jit_release(pso);
        atomic_fetch_sub_explicit(&get_rt()->m4_counters.jit_live_kernels, 1, memory_order_relaxed);
        if (pso_ip != NULL) {
            dfm_m4_call_jit_release(pso_ip);
        }
        return make_error_binary(env, "out of memory");
    }

    memset(k, 0, sizeof(*k));
    k->magic = DFM_GPU_JIT_MAGIC;
    k->backend = 1u;
    k->device = dfm_m4_call_ctx_device_ptr(d->m4_ctx);
    k->desc = desc;
    k->handle = pso;
    k->handle_inplace = pso_ip;
    k->max_tg = cinfo.max_tg;
    k->max_tg_inplace = cinfo.max_tg_inplace;

    ERL_NIF_TERM arch_atom = g_atoms.off;
    if (cinfo.archive == 1u) {
        arch_atom = g_atoms.hit;
    } else if (cinfo.archive == 2u) {
        arch_atom = g_atoms.miss_stored;
    } else if (cinfo.archive == 3u) {
        arch_atom = g_atoms.miss_unstored;
    }

    ERL_NIF_TERM keys[] = {
        g_atoms.k_archive,
        g_atoms.k_lang_version,
        g_atoms.k_lib_ns,
        g_atoms.k_pso_ns,
        g_atoms.k_max_tg,
        g_atoms.k_max_tg_inplace
    };
    ERL_NIF_TERM vals[] = {
        arch_atom,
        enif_make_uint(env, cinfo.lang_version),
        enif_make_uint64(env, cinfo.lib_ns),
        enif_make_uint64(env, cinfo.pso_ns),
        enif_make_uint(env, cinfo.max_tg),
        enif_make_uint(env, cinfo.max_tg_inplace)
    };
    ERL_NIF_TERM meta_map;
    if (!enif_make_map_from_arrays(env, keys, vals, sizeof(keys) / sizeof(keys[0]), &meta_map)) {
        enif_release_resource(k);
        return make_error_binary(env, "failed to construct JIT compile metadata map");
    }

    ERL_NIF_TERM ref = enif_make_resource(env, k);
    enif_release_resource(k);
    return enif_make_tuple3(env, g_atoms.ok, ref, meta_map);
}
