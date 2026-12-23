#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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

/*
 * Must be called with rt->lock held. Union-merges newly mapped libraries bn_final[0..mapped_count-1]
 * with any previously recorded RTLD_NODELETE libraries in rt, preserving verified (dev, ino)
 * identities whenever a post-dlopen stat() left (loaded_devs[m], loaded_inos[m]) == (0, 0),
 * and transfers ownership of the pre-allocated arrays into rt with rt->tainted = 1.
 */
static void preload_taint_merge_and_commit_locked(
    DfmRtState *rt,
    int is_tainted,
    size_t mapped_count,
    unsigned int num_paths,
    char **sha_final_p,
    size_t sha_len,
    char ***bn_final_p,
    dev_t **loaded_devs_p,
    ino_t **loaded_inos_p
) {
    char **bn_final = *bn_final_p;
    dev_t *loaded_devs = *loaded_devs_p;
    ino_t *loaded_inos = *loaded_inos_p;

    for (size_t k = mapped_count; k < (size_t)num_paths; k++) {
        free(bn_final[k]);
        bn_final[k] = NULL;
    }
    size_t merged_count = mapped_count;
    if (is_tainted && rt->basenames) {
        for (size_t k = 0; k < rt->lib_count; k++) {
            int found_dup = 0;
            if (rt->basenames[k]) {
                for (size_t m = 0; m < merged_count; m++) {
                    if (bn_final[m] && strcmp(bn_final[m], rt->basenames[k]) == 0) {
                        found_dup = 1;
                        /* Preserve previously verified (dev, ino) if post-dlopen stat() failed. */
                        if (loaded_devs[m] == 0 && loaded_inos[m] == 0 &&
                            rt->devs != NULL && rt->inos != NULL &&
                            (rt->devs[k] != 0 || rt->inos[k] != 0)) {
                            loaded_devs[m] = rt->devs[k];
                            loaded_inos[m] = rt->inos[k];
                        }
                    }
                }
            }
            if (found_dup) {
                free(rt->basenames[k]);
                rt->basenames[k] = NULL;
            } else if (rt->basenames[k]) {
                bn_final[merged_count] = rt->basenames[k];
                rt->basenames[k] = NULL;
                loaded_devs[merged_count] = rt->devs ? rt->devs[k] : 0;
                loaded_inos[merged_count] = rt->inos ? rt->inos[k] : 0;
                merged_count++;
            }
        }
        free(rt->basenames);
    } else if (rt->basenames) {
        for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
        free(rt->basenames);
    }
    free(rt->sha);
    free(rt->devs);
    free(rt->inos);
    rt->sha = *sha_final_p;
    rt->sha_len = sha_len;
    rt->basenames = bn_final;
    rt->devs = loaded_devs;
    rt->inos = loaded_inos;
    rt->lib_count = merged_count;
    *sha_final_p = NULL;
    *bn_final_p = NULL;
    *loaded_devs_p = NULL;
    *loaded_inos_p = NULL;
    atomic_store_explicit(&rt->tainted, 1, memory_order_release);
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
    dev_t *loaded_devs = NULL;
    ino_t *loaded_inos = NULL;
    char *sha_final = NULL;
    char **bn_final = NULL;
    const void **bases_final = NULL;
    unsigned char *found_final = NULL;
    size_t merge_cap = (size_t)num_paths + (is_tainted ? rt->lib_count : 0);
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
            goto cleanup;
        }
        basenames[i] = path_basename(paths[i]);
        real_paths[i] = realpath(paths[i], NULL);
        list = tail;
    }
    if (badarg) {
        ret = enif_make_badarg(env);
        goto cleanup;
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
        goto cleanup;
    }

    /*
     * On a tainted retry, every library already mapped with RTLD_NODELETE must
     * remain present in the retry list with matching (dev, ino) BEFORE any new
     * dlopen() runs so a retry can never silently drop or swap mapped libraries.
     */
    if (is_tainted && rt->lib_count > 0) {
        for (size_t k = 0; k < rt->lib_count; k++) {
            int matched = 0;
            if (rt->basenames && rt->basenames[k]) {
                for (unsigned int j = 0; j < num_paths; j++) {
                    if (strcmp(rt->basenames[k], basenames[j]) == 0) {
                        struct stat st;
                        if (stat(paths[j], &st) == 0 &&
                            rt->devs && rt->inos &&
                            st.st_dev == rt->devs[k] && st.st_ino == rt->inos[k]) {
                            matched = 1;
                        }
                        break;
                    }
                }
            }
            if (!matched) {
                const char *missing_bn = (rt->basenames && rt->basenames[k])
                    ? rt->basenames[k]
                    : "previously mapped runtime library";
                ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, missing_bn));
                goto cleanup;
            }
        }
    }

    /*
     * Pre-allocate ALL post-dlopen bookkeeping (including union merge capacity for
     * tainted retries) BEFORE calling dlopen() even once. Once any shared library is
     * mapped with RTLD_NODELETE, recording its identity cannot fail with host OOM.
     */
    loaded_devs = (dev_t *)calloc(merge_cap, sizeof(dev_t));
    loaded_inos = (ino_t *)calloc(merge_cap, sizeof(ino_t));
    sha_final = (char *)malloc(sha_bin.size + 1);
    bn_final = (char **)calloc(merge_cap, sizeof(char *));
    bases_final = (const void **)calloc(num_paths, sizeof(const void *));
    found_final = (unsigned char *)calloc(num_paths, sizeof(unsigned char));
    if (!loaded_devs || !loaded_inos || !sha_final || !bn_final || !bases_final || !found_final) {
        ret = make_error_binary(env, "out of memory");
        goto cleanup;
    }
    memcpy(sha_final, sha_bin.data, sha_bin.size);
    sha_final[sha_bin.size] = '\0';
    for (unsigned int i = 0; i < num_paths; i++) {
        bn_final[i] = strdup(basenames[i]);
        if (!bn_final[i]) {
            ret = make_error_binary(env, "out of memory");
            goto cleanup;
        }
        if (is_tainted && rt->basenames && rt->devs && rt->inos) {
            for (size_t k = 0; k < rt->lib_count; k++) {
                if (rt->basenames[k] && strcmp(rt->basenames[k], basenames[i]) == 0) {
                    loaded_devs[i] = rt->devs[k];
                    loaded_inos[i] = rt->inos[k];
                    break;
                }
            }
        }
    }

    for (unsigned int i = 0; i < num_paths; i++) {
        dlerror();
        void *handle = dlopen(paths[i], DFM_DLOPEN_FLAGS);
        if (!handle) {
            const char *err = dlerror();
            if (i > 0) {
                preload_taint_merge_and_commit_locked(
                    rt, is_tainted, (size_t)i, num_paths,
                    &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
                );
            }
            ERL_NIF_TERM detail = enif_make_tuple2(
                env, make_cstr_binary(env, paths[i]), make_cstr_binary(env, err ? err : "dlopen failed")
            );
            ret = make_error_tagged(env, g_atoms.dlopen_failed, detail);
            goto cleanup;
        }
        struct stat st;
        if (stat(paths[i], &st) == 0) {
            loaded_devs[i] = st.st_dev;
            loaded_inos[i] = st.st_ino;
        } else {
            /*
             * Library is now mapped with RTLD_NODELETE, but post-dlopen stat() failed.
             * Preserve previously verified (dev, ino) identities, taint rt, and fail cleanly.
             */
            preload_taint_merge_and_commit_locked(
                rt, is_tainted, (size_t)i + 1u, num_paths,
                &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
            );
            ERL_NIF_TERM detail = enif_make_tuple2(
                env, make_cstr_binary(env, paths[i]), make_cstr_binary(env, "stat failed after dlopen")
            );
            ret = make_error_tagged(env, g_atoms.dlopen_failed, detail);
            goto cleanup;
        }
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

    if (post.conflict || missing_base) {
        preload_taint_merge_and_commit_locked(
            rt, is_tainted, (size_t)num_paths, num_paths,
            &sha_final, sha_bin.size, &bn_final, &loaded_devs, &loaded_inos
        );
        const char *msg = post.conflict
            ? post.conflict_name
            : "preloaded Mojo runtime library not found in OS dynamic loader table";
        ret = make_error_tagged(env, g_atoms.foreign_runtime, make_cstr_binary(env, msg));
        goto cleanup;
    }

    if (is_tainted) {
        free(rt->sha);
        for (size_t k = 0; k < rt->lib_count; k++) free(rt->basenames[k]);
        free(rt->basenames);
        free(rt->devs);
        free(rt->inos);
    }

    rt->sha = sha_final;
    rt->sha_len = sha_bin.size;
    rt->basenames = bn_final;
    rt->bases = bases_final;
    rt->devs = NULL;
    rt->inos = NULL;
    rt->lib_count = num_paths;
    sha_final = NULL;
    bn_final = NULL;
    bases_final = NULL;
    atomic_store_explicit(&rt->tainted, 0, memory_order_release);
    atomic_store_explicit(&rt->last_loader_gen, current_loader_gen(), memory_order_release);
    atomic_store_explicit(&rt->locked, 1, memory_order_release);

cleanup:
    pthread_mutex_unlock(&rt->lock);
    free(found_final);
    free(bases_final);
    free(loaded_devs);
    free(loaded_inos);
    free(sha_final);
    if (bn_final != NULL) {
        for (size_t i = 0; i < merge_cap; i++) {
            free(bn_final[i]);
        }
        free(bn_final);
    }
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
    tmp.gpu_buf_device_ptr = (dfm_gpu_buf_device_ptr_fn)dlsym(h, "dfm_gpu_buf_device_ptr");
    tmp.gpu_buf_wrap_device = (dfm_gpu_buf_wrap_device_fn)dlsym(h, "dfm_gpu_buf_wrap_device");
    tmp.gpu_host_buf_alloc = (dfm_gpu_host_buf_alloc_fn)dlsym(h, "dfm_gpu_host_buf_alloc");
    tmp.gpu_host_buf_destroy = (dfm_gpu_host_buf_destroy_fn)dlsym(h, "dfm_gpu_host_buf_destroy");
    tmp.gpu_buf_upload_offset = (dfm_gpu_buf_upload_offset_fn)dlsym(h, "dfm_gpu_buf_upload_offset");
    tmp.gpu_buf_to_host_offset = (dfm_gpu_buf_to_host_offset_fn)dlsym(h, "dfm_gpu_buf_to_host_offset");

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
