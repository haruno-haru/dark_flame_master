#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- DirtyIO Direct File-Range GPU Weight Loader ---------------- */

static inline int dfm_fl_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int dfm_fl_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return 1;
    }
    if (a > UINT64_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static void dfm_free_file_ranges_payload(int *fds, uint32_t num_files, DfmFileRange *ranges) {
    if (fds != NULL) {
        for (uint32_t i = 0; i < num_files; i++) {
            if (fds[i] >= 0) {
                (void)close(fds[i]);
                fds[i] = -1;
            }
        }
        free(fds);
    }
    free(ranges);
}

static size_t dfm_device_page_size(const DfmGpuDevice *d) {
    int64_t ps = (d != NULL) ? d->page_size : 0;
    if (ps > 0 && (ps & (ps - 1)) == 0) {
        return (size_t)ps;
    }
    long sys_ps = sysconf(_SC_PAGESIZE);
    if (sys_ps > 0 && (sys_ps & (sys_ps - 1)) == 0) {
        return (size_t)sys_ps;
    }
    return 4096u;
}

static size_t dfm_device_bounce_cap(const DfmGpuDevice *d) {
    size_t ps = dfm_device_page_size(d);
    size_t cap = (d != NULL && d->io_bounce_cap >= ps && (d->io_bounce_cap % ps) == 0u)
        ? d->io_bounce_cap
        : (size_t)DFM_FILE_LOAD_CHUNK_BYTES;
    if (cap < ps) cap = ps;
    return (cap / ps) * ps;
}

static uint8_t *dfm_io_bounce_acquire(DfmGpuDevice *d, size_t *out_cap, int *out_errno) {
    if (out_errno) *out_errno = 0;
    size_t ps = dfm_device_page_size(d);
    size_t cap = dfm_device_bounce_cap(d);
    if (out_cap) *out_cap = cap;
    void *buf = NULL;
    if (d != NULL) {
        buf = atomic_exchange_explicit(&d->io_bounce_buf, NULL, memory_order_acq_rel);
    }
    if (buf == NULL) {
        int rc = posix_memalign(&buf, ps, cap);
        if (rc != 0 || buf == NULL) {
            if (out_errno) *out_errno = (rc != 0) ? rc : ENOMEM;
            return NULL;
        }
    }
    return (uint8_t *)buf;
}

static void dfm_io_bounce_release(DfmGpuDevice *d, uint8_t *buf) {
    if (buf == NULL) return;
    if (d != NULL) {
        void *expected = NULL;
        if (atomic_compare_exchange_strong_explicit(
                &d->io_bounce_buf, &expected, (void *)buf,
                memory_order_release, memory_order_relaxed)) {
            return;
        }
    }
    free(buf);
}

/*
 * Exact F_NOCACHE-hygienic pread:
 * - Zero-copy direct pread when file offset, destination pointer, and whole-page
 *   chunk length are page-aligned.
 * - Page-aligned reusable bounce buffer for odd file offsets, unaligned
 *   destination pointers (strided/concat writes), or sub-page tails so Darwin
 *   F_NOCACHE reads never fall back into UBC page cache duplication.
 */
static int dfm_pread_exact_ex(
    DfmGpuDevice *d,
    int fd,
    uint8_t *dst,
    uint64_t len,
    uint64_t off,
    uint8_t **io_bounce,
    size_t *io_bounce_cap,
    int *out_errno,
    int *out_eof
) {
    if (out_errno) *out_errno = 0;
    if (out_eof) *out_eof = 0;
    if (len == 0u) return 1;

    size_t page_size = dfm_device_page_size(d);
    uint64_t page_u64 = (uint64_t)page_size;
    uint64_t page_mask = page_u64 - 1u;

    uint64_t done = 0u;
    while (done < len) {
        uint64_t rem = len - done;
        uint64_t cur_off = 0u;
        if (!dfm_fl_add_u64(off, done, &cur_off) || cur_off > (uint64_t)INT64_MAX) {
            if (out_errno) *out_errno = EOVERFLOW;
            return 0;
        }
        uint8_t *cur_dst = dst + done;

        /* Zero-copy fast path: page-aligned offset, pointer, and >= 1 whole page. */
        if ((cur_off & page_mask) == 0u &&
            (((uintptr_t)cur_dst) & (uintptr_t)page_mask) == 0u &&
            rem >= page_u64) {
            uint64_t chunk = (rem > (uint64_t)DFM_FILE_LOAD_CHUNK_BYTES)
                ? (uint64_t)DFM_FILE_LOAD_CHUNK_BYTES
                : rem;
            chunk &= ~page_mask;
            uint64_t max_off_span = (uint64_t)INT64_MAX - cur_off;
            if (chunk > max_off_span) {
                chunk = max_off_span & ~page_mask;
            }
            if (chunk >= page_u64) {
                ssize_t n = pread(fd, cur_dst, (size_t)chunk, (off_t)cur_off);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    if (out_errno) *out_errno = errno;
                    return 0;
                }
                if (n == 0) {
                    if (out_eof) *out_eof = 1;
                    return 0;
                }
                done += (uint64_t)n;
                continue;
            }
        }

        /* Unaligned offset, unaligned dst, or sub-page tail: page-aligned bounce read. */
        uint8_t *bounce = *io_bounce;
        size_t bcap = *io_bounce_cap;
        if (bounce == NULL) {
            int b_err = 0;
            bounce = dfm_io_bounce_acquire(d, &bcap, &b_err);
            if (bounce == NULL) {
                if (out_errno) *out_errno = (b_err != 0) ? b_err : ENOMEM;
                return 0;
            }
            *io_bounce = bounce;
            *io_bounce_cap = bcap;
        }

        uint64_t aligned_off = cur_off & ~page_mask;
        uint64_t head_skip = cur_off - aligned_off;
        uint64_t max_take = (uint64_t)bcap - head_skip;
        uint64_t take = (rem < max_take) ? rem : max_take;
        uint64_t need_end = head_skip + take;
        uint64_t want = (need_end + page_mask) & ~page_mask;
        uint64_t max_aligned_span = (uint64_t)INT64_MAX - aligned_off;
        if (want > max_aligned_span) {
            want = max_aligned_span;
        }
        if (need_end > want) {
            if (out_errno) *out_errno = EOVERFLOW;
            return 0;
        }

        uint64_t got = 0u;
        while (got < need_end) {
            uint64_t step_off = aligned_off + got;
            uint64_t step_want = want - got;
            ssize_t n = pread(fd, bounce + got, (size_t)step_want, (off_t)step_off);
            if (n < 0) {
                if (errno == EINTR) continue;
                if (out_errno) *out_errno = errno;
                return 0;
            }
            if (n == 0) {
                if (out_eof) *out_eof = 1;
                return 0;
            }
            got += (uint64_t)n;
        }
        memcpy(cur_dst, bounce + head_skip, (size_t)take);
        done += take;
    }
    return 1;
}

#ifdef DFM_NIF_TEST_HARNESS
static int dfm_pread_exact(
    DfmGpuDevice *d,
    int fd,
    uint8_t *dst,
    uint64_t len,
    uint64_t off,
    int *out_errno,
    int *out_eof
) {
    uint8_t *bounce = NULL;
    size_t bounce_cap = 0u;
    int ok = dfm_pread_exact_ex(d, fd, dst, len, off, &bounce, &bounce_cap, out_errno, out_eof);
    dfm_io_bounce_release(d, bounce);
    return ok;
}
#endif

static int dfm_pread_ranges_to_mem(
    DfmGpuDevice *d,
    const int *fds,
    const DfmFileRange *ranges,
    uint32_t num_ranges,
    uint8_t *dst,
    int *out_errno,
    int *out_eof
) {
    if (out_errno) *out_errno = 0;
    if (out_eof) *out_eof = 0;
    uint8_t *bounce = NULL;
    size_t bounce_cap = 0u;
    int ok = 1;
    for (uint32_t i = 0; i < num_ranges && ok; i++) {
        const DfmFileRange *r = &ranges[i];
        if (r->row_bytes == 0u || r->row_count == 0u) continue;
        int fd = fds[r->file_idx];
        if (r->row_count == 1u || r->row_bytes == r->dst_stride) {
            uint64_t total_len = r->row_bytes * r->row_count;
            if (!dfm_pread_exact_ex(
                    d, fd, dst + r->dst_offset, total_len, r->file_offset,
                    &bounce, &bounce_cap, out_errno, out_eof)) {
                ok = 0;
            }
        } else {
            for (uint64_t row = 0; row < r->row_count && ok; row++) {
                uint64_t src_off = r->file_offset + row * r->row_bytes;
                uint64_t dst_off = r->dst_offset + row * r->dst_stride;
                if (!dfm_pread_exact_ex(
                        d, fd, dst + dst_off, r->row_bytes, src_off,
                        &bounce, &bounce_cap, out_errno, out_eof)) {
                    ok = 0;
                }
            }
        }
    }
    dfm_io_bounce_release(d, bounce);
    return ok;
}

#define DFM_VM_PRESSURE_DEFAULT_RESERVE_MB 512ULL
#define DFM_VM_PRESSURE_MIN_DEFAULT_BYTES  (16LL * 1024LL * 1024LL)

#if defined(__APPLE__)
static int dfm_parse_vm_reserve_mb(uint64_t *out_mb, int *out_explicit) {
    *out_mb = DFM_VM_PRESSURE_DEFAULT_RESERVE_MB;
    *out_explicit = 0;
    char env_buf[64];
    size_t env_sz = sizeof(env_buf);
    int grc = enif_getenv("DFM_VM_PRESSURE_RESERVE_MB", env_buf, &env_sz);
    if (grc != 0) return 1;
    const char *env = env_buf;
    while (*env == ' ' || *env == '\t') env++;
    if (*env == '\0') return 1;
    if (*env < '0' || *env > '9') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long val = strtoull(env, &end, 10);
    if (end == env) return 0;
    while (*end == ' ' || *end == '\t') end++;
    if (*end != '\0') return 0;
    *out_mb = (errno == ERANGE) ? UINT64_MAX : (uint64_t)val;
    *out_explicit = 1;
    return 1;
}

static int dfm_host_vm_pressure_rejects(int64_t need_bytes, int64_t *out_avail) {
    if (out_avail) *out_avail = 0;
    if (need_bytes <= 0) return 0;

    uint64_t reserve_mb = DFM_VM_PRESSURE_DEFAULT_RESERVE_MB;
    int explicit_env = 0;
    (void)dfm_parse_vm_reserve_mb(&reserve_mb, &explicit_env);
    if (explicit_env && reserve_mb == 0u) {
        return 0;
    }
    if (!explicit_env && need_bytes < DFM_VM_PRESSURE_MIN_DEFAULT_BYTES) {
        return 0;
    }

    mach_port_t host_port = mach_host_self();
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t kr = host_statistics64(
        host_port, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count
    );
    vm_size_t page_sz = 0;
    if (kr == KERN_SUCCESS) {
        if (host_page_size(host_port, &page_sz) != KERN_SUCCESS || page_sz == 0) {
            page_sz = vm_page_size;
        }
    }
    (void)mach_port_deallocate(mach_task_self(), host_port);
    if (kr != KERN_SUCCESS || page_sz == 0) {
        return 0;
    }

    uint64_t pages = 0u;
    if (!dfm_fl_add_u64((uint64_t)vm_stat.free_count, (uint64_t)vm_stat.inactive_count, &pages)) {
        pages = UINT64_MAX;
    }
    if (!dfm_fl_add_u64(pages, (uint64_t)vm_stat.purgeable_count, &pages)) {
        pages = UINT64_MAX;
    }
    uint64_t avail_u64 = 0u;
    if (!dfm_fl_mul_u64(pages, (uint64_t)page_sz, &avail_u64)) {
        avail_u64 = UINT64_MAX;
    }
    if (out_avail) {
        *out_avail = (avail_u64 > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)avail_u64;
    }

    uint64_t reserve_bytes = 0u;
    if (!dfm_fl_mul_u64(reserve_mb, 1024ULL * 1024ULL, &reserve_bytes)) {
        reserve_bytes = UINT64_MAX;
    }
    if (avail_u64 < reserve_bytes || (uint64_t)need_bytes > avail_u64 - reserve_bytes) {
        return 1;
    }
    return 0;
}
#else
static int dfm_host_vm_pressure_rejects(int64_t need_bytes, int64_t *out_avail) {
    (void)need_bytes;
    if (out_avail) *out_avail = 0;
    return 0;
}
#endif

static int dfm_ranges_fully_cover(
    const DfmFileRange *ranges,
    uint32_t num_ranges,
    uint64_t total_bytes
) {
    if (total_bytes == 0u) return 1;
    if (num_ranges == 0u) return 0;

    /* Fast path 1: contiguous ranges covering [0, total_bytes) in order. */
    uint64_t cursor = 0u;
    int all_contig = 1;
    for (uint32_t i = 0; i < num_ranges; i++) {
        const DfmFileRange *r = &ranges[i];
        if (r->row_bytes == 0u || r->row_count == 0u) continue;
        if (r->row_count != 1u && r->row_bytes != r->dst_stride) {
            all_contig = 0;
            break;
        }
        uint64_t seg = r->row_bytes * r->row_count;
        if (r->dst_offset != cursor || seg > total_bytes - cursor) {
            all_contig = 0;
            break;
        }
        cursor += seg;
    }
    if (all_contig && cursor == total_bytes) {
        return 1;
    }

    /* Fast path 2: uniform strided interleave (e.g. 3D [E, N_0 + N_1 + ..., K] axis-1 stack). */
    uint64_t common_rows = 0u;
    uint64_t common_stride = 0u;
    uint64_t row_cursor = 0u;
    int all_strided = 1;
    for (uint32_t i = 0; i < num_ranges; i++) {
        const DfmFileRange *r = &ranges[i];
        if (r->row_bytes == 0u || r->row_count == 0u) continue;
        if (common_rows == 0u) {
            common_rows = r->row_count;
            common_stride = r->dst_stride;
        } else if (r->row_count != common_rows || r->dst_stride != common_stride) {
            all_strided = 0;
            break;
        }
        if (r->dst_offset != row_cursor || r->row_bytes > common_stride - row_cursor) {
            all_strided = 0;
            break;
        }
        row_cursor += r->row_bytes;
    }
    uint64_t prod = 0u;
    if (all_strided && common_rows > 0u && row_cursor == common_stride &&
        dfm_fl_mul_u64(common_rows, common_stride, &prod) && prod == total_bytes) {
        return 1;
    }

    return 0;
}

typedef struct {
    char *path;
    int fd;
    uint64_t size;
} DfmFileTableEntry;

static void dfm_file_table_cleanup(DfmFileTableEntry *entries, uint32_t count) {
    if (!entries) return;
    for (uint32_t i = 0; i < count; i++) {
        if (entries[i].fd >= 0) {
            (void)close(entries[i].fd);
            entries[i].fd = -1;
        }
        free(entries[i].path);
        entries[i].path = NULL;
    }
    free(entries);
}

static int dfm_open_regular_readonly(
    const char *path,
    int *out_fd,
    uint64_t *out_size,
    int *out_symlink,
    int *out_not_regular,
    int *out_errno
) {
    *out_fd = -1;
    *out_size = 0u;
    *out_symlink = 0;
    *out_not_regular = 0;
    *out_errno = 0;

    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    flags |= O_NONBLOCK;
#endif
#ifdef O_NOCTTY
    flags |= O_NOCTTY;
#endif
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#else
    struct stat lst;
    if (lstat(path, &lst) == 0 && S_ISLNK(lst.st_mode)) {
        *out_symlink = 1;
        return 0;
    }
#endif
    int fd = open(path, flags);
    if (fd < 0) {
        int err = errno;
        if (err == ELOOP
#ifdef EFTYPE
            || err == EFTYPE
#endif
        ) {
            *out_symlink = 1;
        } else {
            *out_errno = err;
        }
        return 0;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int err = errno;
        (void)close(fd);
        *out_errno = err;
        return 0;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)close(fd);
        *out_not_regular = 1;
        return 0;
    }
#ifdef O_NONBLOCK
    int cur_fl = fcntl(fd, F_GETFL, 0);
    if (cur_fl < 0) {
        int err = errno;
        (void)close(fd);
        *out_errno = err;
        return 0;
    }
    if ((cur_fl & O_NONBLOCK) != 0 && fcntl(fd, F_SETFL, cur_fl & ~O_NONBLOCK) < 0) {
        int err = errno;
        (void)close(fd);
        *out_errno = err;
        return 0;
    }
#endif
#if defined(__APPLE__) && defined(F_NOCACHE)
    (void)fcntl(fd, F_NOCACHE, 1);
#endif
    *out_fd = fd;
    *out_size = (uint64_t)st.st_size;
    return 1;
}

/*
 * gpu_buf_from_file_ranges_dirty_io(ctx, total_bytes, ranges, alloc_mode, ref)
 *
 * Streams one or more contiguous or strided file ranges directly into page-aligned
 * GPU-owned memory without allocating BEAM refc binaries.
 *
 * Range tuples:
 *   {path_bin, file_offset, dst_offset, byte_len}
 *   {path_bin, file_offset, dst_offset, row_bytes, dst_stride, row_count}
 */
static ERL_NIF_TERM nif_gpu_buf_from_file_ranges_dirty_io(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 5) return enif_make_badarg(env);
    DfmGpuDevice *d = NULL;
    ErlNifSInt64 total_bytes_i64 = 0;
    unsigned int range_list_len = 0;
    if (!enif_get_resource(env, argv[0], DFM_GPU_CTX_TYPE, (void **)&d) || !d || !d->streams[0] ||
        !enif_get_int64(env, argv[1], &total_bytes_i64) || total_bytes_i64 < 0 ||
        !enif_get_list_length(env, argv[2], &range_list_len) ||
        !enif_is_ref(env, argv[4])) {
        return enif_make_badarg(env);
    }

    uint32_t alloc_flags = DFM_ALLOC_DEFAULT;
    if (enif_is_identical(argv[3], g_atoms.persistent_weight)) {
        alloc_flags = DFM_ALLOC_PERSISTENT_WEIGHT;
    } else if (enif_is_identical(argv[3], g_atoms.default_atom)) {
        alloc_flags = DFM_ALLOC_DEFAULT;
    } else {
        return enif_make_badarg(env);
    }

    int is_persistent = ((alloc_flags & DFM_ALLOC_PERSISTENT_WEIGHT) != 0u);
    uint64_t total_bytes = (uint64_t)total_bytes_i64;

    DfmFileRange *ranges = NULL;
    if (range_list_len > 0u) {
        ranges = (DfmFileRange *)calloc((size_t)range_list_len, sizeof(DfmFileRange));
        if (!ranges) {
            return make_error_binary(env, "out of memory");
        }
    }

    DfmFileTableEntry *ftab = NULL;
    uint32_t ftab_count = 0u;
    uint32_t ftab_cap = 0u;

    ERL_NIF_TERM cur = argv[2];
    ERL_NIF_TERM head = 0, tail = 0;
    ERL_NIF_TERM err_term = 0;
    int is_badarg = 0;

    for (unsigned int i = 0; i < range_list_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &tail)) {
            is_badarg = 1;
            break;
        }
        cur = tail;

        int arity = 0;
        const ERL_NIF_TERM *elems = NULL;
        if (!enif_get_tuple(env, head, &arity, &elems) || (arity != 4 && arity != 6)) {
            is_badarg = 1;
            break;
        }

        ErlNifBinary path_bin;
        ErlNifUInt64 file_off_u = 0, dst_off_u = 0;
        ErlNifUInt64 row_bytes_u = 0, dst_stride_u = 0, row_count_u = 1;
        if (!enif_inspect_binary(env, elems[0], &path_bin) || path_bin.size == 0 ||
            !enif_get_uint64(env, elems[1], &file_off_u) ||
            !enif_get_uint64(env, elems[2], &dst_off_u)) {
            is_badarg = 1;
            break;
        }
        if (arity == 4) {
            if (!enif_get_uint64(env, elems[3], &row_bytes_u)) {
                is_badarg = 1;
                break;
            }
            dst_stride_u = row_bytes_u;
            row_count_u = 1u;
        } else {
            if (!enif_get_uint64(env, elems[3], &row_bytes_u) ||
                !enif_get_uint64(env, elems[4], &dst_stride_u) ||
                !enif_get_uint64(env, elems[5], &row_count_u)) {
                is_badarg = 1;
                break;
            }
        }

        int path_badarg = 0;
        char *path_cstr = bin_to_cstr(&path_bin, &path_badarg);
        if (!path_cstr) {
            if (path_badarg) {
                is_badarg = 1;
            } else {
                err_term = make_error_binary(env, "out of memory");
            }
            break;
        }

        uint32_t fidx = UINT32_MAX;
        for (uint32_t f = 0; f < ftab_count; f++) {
            if (strcmp(ftab[f].path, path_cstr) == 0) {
                fidx = f;
                break;
            }
        }
        if (fidx == UINT32_MAX) {
            if (ftab_count >= DFM_FILE_LOAD_MAX_OPEN_FILES) {
                free(path_cstr);
                err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
                break;
            }
            int fd = -1;
            uint64_t fsize = 0u;
            int is_sym = 0, not_reg = 0, open_err = 0;
            if (!dfm_open_regular_readonly(path_cstr, &fd, &fsize, &is_sym, &not_reg, &open_err)) {
                free(path_cstr);
                if (is_sym) {
                    err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.symlink_not_allowed);
                } else if (not_reg) {
                    err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.not_regular_file);
                } else {
                    err_term = make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, open_err));
                }
                break;
            }
            if (ftab_count == ftab_cap) {
                uint32_t ncap = (ftab_cap > 0u) ? (ftab_cap * 2u) : 8u;
                DfmFileTableEntry *grown = (DfmFileTableEntry *)realloc(
                    ftab, (size_t)ncap * sizeof(DfmFileTableEntry)
                );
                if (!grown) {
                    (void)close(fd);
                    free(path_cstr);
                    err_term = make_error_binary(env, "out of memory");
                    break;
                }
                ftab = grown;
                ftab_cap = ncap;
            }
            fidx = ftab_count++;
            ftab[fidx].path = path_cstr;
            ftab[fidx].fd = fd;
            ftab[fidx].size = fsize;
        } else {
            free(path_cstr);
        }

        uint64_t fsize = ftab[fidx].size;
        uint64_t file_off = (uint64_t)file_off_u;
        uint64_t dst_off = (uint64_t)dst_off_u;
        uint64_t row_bytes = (uint64_t)row_bytes_u;
        uint64_t dst_stride = (uint64_t)dst_stride_u;
        uint64_t row_count = (uint64_t)row_count_u;

        /* Checked 64-bit source and destination extent validation. */
        uint64_t src_total = 0u;
        uint64_t src_end = 0u;
        if (file_off > fsize ||
            !dfm_fl_mul_u64(row_bytes, row_count, &src_total) ||
            !dfm_fl_add_u64(file_off, src_total, &src_end) ||
            src_end > fsize ||
            src_end > (uint64_t)INT64_MAX) {
            err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
            break;
        }

        if (dst_off > total_bytes) {
            err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
            break;
        }
        if (row_bytes > 0u && row_count > 0u) {
            if (row_count == 1u) {
                uint64_t dst_end = 0u;
                if (!dfm_fl_add_u64(dst_off, row_bytes, &dst_end) || dst_end > total_bytes) {
                    err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
                    break;
                }
            } else {
                uint64_t stride_span = 0u;
                uint64_t last_span = 0u;
                uint64_t dst_end = 0u;
                if (dst_stride < row_bytes ||
                    !dfm_fl_mul_u64(row_count - 1u, dst_stride, &stride_span) ||
                    !dfm_fl_add_u64(stride_span, row_bytes, &last_span) ||
                    !dfm_fl_add_u64(dst_off, last_span, &dst_end) ||
                    dst_end > total_bytes) {
                    err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
                    break;
                }
            }
        }

        ranges[i].file_idx = fidx;
        ranges[i].reserved = 0u;
        ranges[i].file_offset = file_off;
        ranges[i].dst_offset = dst_off;
        ranges[i].row_bytes = row_bytes;
        ranges[i].dst_stride = dst_stride;
        ranges[i].row_count = row_count;
    }

    if (is_badarg || err_term != 0) {
        dfm_file_table_cleanup(ftab, ftab_count);
        free(ranges);
        return is_badarg ? enif_make_badarg(env) : err_term;
    }

    if (total_bytes == 0u) {
        dfm_file_table_cleanup(ftab, ftab_count);
        free(ranges);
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

    int64_t ab = is_persistent
        ? persistent_weight_alloc_bytes(d, (int64_t)total_bytes)
        : quantize_alloc_bytes(d, (int64_t)total_bytes);
    int64_t mem_limit = atomic_load_explicit(&d->memory_limit, memory_order_relaxed);
    if (ab <= 0 || ab == INT64_MAX || (mem_limit > 0 && ab > mem_limit) ||
        (is_persistent && dfm_host_vm_pressure_rejects(ab, NULL))) {
        dfm_file_table_cleanup(ftab, ftab_count);
        free(ranges);
        return make_oom_error(env, 1, ab);
    }

    int fully_covered = dfm_ranges_fully_cover(ranges, (uint32_t)range_list_len, total_bytes);

    /* Unified host-wrap fast path: match nif_gpu_buf slab routing so small :default buffers use slabs. */
    if (d->supports_host_wrap && (is_persistent || !d->use_metal_slabs || ab > d->slab_max_bytes)) {
        int over_budget = 0;
        int reserved = 0;
        pthread_mutex_lock(&d->pool_lock);
        if (mem_limit > 0 && add_sat_i64(tracked_total_bytes(d), ab) > mem_limit) {
            over_budget = 1;
        } else if (try_reserve_tracked_bytes(d, ab)) {
            atomic_fetch_add_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
            reserved = 1;
        } else {
            over_budget = 1;
        }
        pthread_mutex_unlock(&d->pool_lock);

        if (reserved) {
            int64_t wrap_sz = align_up_i64(ab, d->page_size);
            void *mem = NULL;
            if (wrap_sz <= 0 || wrap_sz == INT64_MAX ||
                posix_memalign(&mem, (size_t)d->page_size, (size_t)wrap_sz) != 0 || mem == NULL) {
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                dfm_file_table_cleanup(ftab, ftab_count);
                free(ranges);
                return make_error_binary(env, "out of memory");
            }

            if (!fully_covered) {
                memset(mem, 0, (size_t)total_bytes);
            }

            int *fds_tmp = (ftab_count > 0u) ? (int *)malloc((size_t)ftab_count * sizeof(int)) : NULL;
            if (ftab_count > 0u && !fds_tmp) {
                free(mem);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                dfm_file_table_cleanup(ftab, ftab_count);
                free(ranges);
                return make_error_binary(env, "out of memory");
            }
            for (uint32_t f = 0; f < ftab_count; f++) {
                fds_tmp[f] = ftab[f].fd;
            }

            int io_errno = 0, io_eof = 0;
            int read_ok = dfm_pread_ranges_to_mem(
                d, fds_tmp, ranges, (uint32_t)range_list_len, (uint8_t *)mem, &io_errno, &io_eof
            );
            free(fds_tmp);
            dfm_file_table_cleanup(ftab, ftab_count);
            free(ranges);

            if (!read_ok) {
                free(mem);
                atomic_fetch_sub_explicit(&d->inflight_upload_bytes, ab, memory_order_relaxed);
                atomic_fetch_sub_explicit(&d->total_tracked_bytes, ab, memory_order_release);
                if (io_eof) {
                    return enif_make_tuple2(env, g_atoms.error, g_atoms.unexpected_eof);
                }
                return make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, io_errno));
            }

            if ((uint64_t)wrap_sz > total_bytes) {
                memset((uint8_t *)mem + total_bytes, 0, (size_t)((uint64_t)wrap_sz - total_bytes));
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
            job->ref = enif_make_copy(jenv, argv[4]);
            job->u.from_bin.submode = DFM_FROM_BIN_PREALLOC_HOST;
            job->u.from_bin.nbytes = (int64_t)total_bytes;
            job->u.from_bin.ab = ab;
            job->u.from_bin.host_mem = mem;
            job->u.from_bin.host_cap = wrap_sz;
            job->u.from_bin.inflight_accounted = 1;
            job->u.from_bin.alloc_flags = alloc_flags;
            return dfm_gpu_submit_job(env, d->streams[0], job);
        }

        /* Soft memory pressure: fall through to Stream 0 job so reclaim_stream can run. */
        (void)over_budget;
    }

    /* Discrete GPU (or unified soft-limit reclaim) path: stream via bounded 4 MiB chunks on Stream 0. */
    int *fds = NULL;
    if (ftab_count > 0u) {
        fds = (int *)malloc((size_t)ftab_count * sizeof(int));
        if (!fds) {
            dfm_file_table_cleanup(ftab, ftab_count);
            free(ranges);
            return make_error_binary(env, "out of memory");
        }
        for (uint32_t f = 0; f < ftab_count; f++) {
            fds[f] = ftab[f].fd;
            ftab[f].fd = -1; /* Transfer fd ownership to job. */
        }
    }
    dfm_file_table_cleanup(ftab, ftab_count);

    DfmGpuJob *job = (DfmGpuJob *)calloc(1, sizeof(DfmGpuJob));
    ErlNifEnv *jenv = job ? enif_alloc_env() : NULL;
    if (!job || !jenv) {
        if (jenv) enif_free_env(jenv);
        free(job);
        dfm_free_file_ranges_payload(fds, ftab_count, ranges);
        return make_error_binary(env, "out of memory");
    }

    enif_keep_resource(d);
    job->kind = DFM_JOB_FROM_FILE_RANGES;
    job->dev = d;
    job->env = jenv;
    enif_self(env, &job->caller);
    job->ref = enif_make_copy(jenv, argv[4]);
    job->u.from_file_ranges.total_bytes = (int64_t)total_bytes;
    job->u.from_file_ranges.ab = ab;
    job->u.from_file_ranges.alloc_flags = alloc_flags;
    job->u.from_file_ranges.fully_covered = fully_covered;
    job->u.from_file_ranges.fds = fds;
    job->u.from_file_ranges.num_files = ftab_count;
    job->u.from_file_ranges.ranges = ranges;
    job->u.from_file_ranges.num_ranges = (uint32_t)range_list_len;
    return dfm_gpu_submit_job(env, d->streams[0], job);
}
