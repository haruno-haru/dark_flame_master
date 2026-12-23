#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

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

#include "../dfm_standalone_verify.h"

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
 * shared library even before any Modular runtime is locked. On Linux, opens via
 * /proc/self/fd/<fd> for zero-TOCTOU loading; on Darwin (where dlopen takes a path),
 * verifies the open fd pre-load and validates the mapped Mach-O image post-load via dladdr.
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
