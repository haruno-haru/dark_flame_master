#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- Storage-Backed Quantized Row Store (Host LRU) ---------------- */

#define DFM_TT_PAGE_SHIFT       14u
#define DFM_TT_PAGE_SIZE        (1u << DFM_TT_PAGE_SHIFT)
#define DFM_TT_PAGE_MASK        (DFM_TT_PAGE_SIZE - 1u)
#define DFM_TT_SLAB_PAGES_SHIFT 6u
#define DFM_TT_SLAB_PAGES       (1u << DFM_TT_SLAB_PAGES_SHIFT)
#define DFM_TT_SLAB_PAGES_MASK  (DFM_TT_SLAB_PAGES - 1u)
#define DFM_TT_SLAB_BYTES       ((size_t)DFM_TT_SLAB_PAGES * (size_t)DFM_TT_PAGE_SIZE)
#define DFM_TT_MAX_FILES        256u
#define DFM_TT_MAX_TABLES       1024u
#define DFM_TT_MAX_CACHE_MIB    (64ULL * 1024ULL)

typedef struct {
    char *path;
    int fd;
    uint64_t size;
} DfmTtFile;

typedef struct {
    uint32_t w_fd_idx;
    uint32_t s_fd_idx;
    uint32_t b_fd_idx;
    uint32_t dim;
    uint32_t bits;
    uint32_t group_size;
    uint32_t mode;          /* 0 = affine, 1 = symmetric */
    uint32_t w_row_bytes;
    uint32_t sb_row_bytes;
    uint32_t num_groups;
    uint64_t w_offset;
    uint64_t s_offset;
    uint64_t b_offset;
    uint64_t rows;
    uint64_t out_elem_offset;
} DfmTtTableSpec;

typedef struct {
    uint32_t fd_idx;
    uint32_t valid_bytes;
    uint64_t page_idx;
    int32_t lru_prev;
    int32_t lru_next;
    int32_t hash_slot;
} DfmTtLruNode;

typedef struct {
    pthread_mutex_t lock;
    int lock_initialized;
    int closed;
    int nocache;
    uint32_t dtype;         /* 0 = bf16, 1 = f16 */
    size_t alloc_align;

    DfmTtFile *files;
    uint32_t num_files;
    DfmTtTableSpec *tables;
    uint32_t num_tables;
    uint64_t total_dim;

    uint64_t capacity_bytes;
    uint32_t max_slots;
    uint32_t used_slots;
    uint32_t live_slots;
    uint32_t num_slabs;
    uint8_t **slabs;
    DfmTtLruNode *nodes;
    int32_t *ht;
    uint32_t ht_mask;
    int32_t lru_head;
    int32_t lru_tail;
    int32_t free_head;
    uint8_t *bounce_buf;

    _Atomic uint64_t stat_cache_bytes;
    _Atomic uint64_t stat_hits;
    _Atomic uint64_t stat_misses;
    _Atomic uint64_t stat_disk_read_bytes;
    _Atomic uint64_t stat_open_fds;
} DfmTieredTable;

static inline int dfm_tt_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) return 0;
    *out = a + b;
    return 1;
}

static inline int dfm_tt_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return 1;
    }
    if (a > UINT64_MAX / b) return 0;
    *out = a * b;
    return 1;
}

static size_t dfm_tt_alloc_align(void) {
    size_t align = (size_t)DFM_TT_PAGE_SIZE;
    long sys_ps = sysconf(_SC_PAGESIZE);
    if (sys_ps > 0 && (sys_ps & (sys_ps - 1)) == 0 && (size_t)sys_ps > align) {
        align = (size_t)sys_ps;
    }
    return align;
}

static inline uint64_t dfm_tt_hash_key(uint32_t fd_idx, uint64_t page_idx) {
    uint64_t x = page_idx ^ ((uint64_t)fd_idx * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

static inline uint8_t *dfm_tt_slot_ptr(const DfmTieredTable *t, int32_t slot) {
    uint32_t u = (uint32_t)slot;
    uint32_t slab_idx = u >> DFM_TT_SLAB_PAGES_SHIFT;
    uint32_t off_pages = u & DFM_TT_SLAB_PAGES_MASK;
    return t->slabs[slab_idx] + (size_t)off_pages * (size_t)DFM_TT_PAGE_SIZE;
}

static void dfm_tt_free_cache_locked(DfmTieredTable *t) {
    if (t->slabs != NULL) {
        for (uint32_t i = 0; i < t->num_slabs; i++) {
            free(t->slabs[i]);
            t->slabs[i] = NULL;
        }
        free(t->slabs);
        t->slabs = NULL;
    }
    free(t->nodes);
    t->nodes = NULL;
    free(t->ht);
    t->ht = NULL;
    free(t->bounce_buf);
    t->bounce_buf = NULL;
    t->num_slabs = 0u;
    t->used_slots = 0u;
    t->live_slots = 0u;
    t->ht_mask = 0u;
    t->lru_head = -1;
    t->lru_tail = -1;
    t->free_head = -1;
    atomic_store_explicit(&t->stat_cache_bytes, 0u, memory_order_release);
}

static void dfm_tt_close_files_locked(DfmTieredTable *t) {
    if (t->files != NULL) {
        for (uint32_t i = 0; i < t->num_files; i++) {
            if (t->files[i].fd >= 0) {
                (void)close(t->files[i].fd);
                t->files[i].fd = -1;
            }
        }
    }
    atomic_store_explicit(&t->stat_open_fds, 0u, memory_order_release);
}

static void dfm_tt_destroy_files(DfmTtFile *files, uint32_t num_files) {
    if (files == NULL) return;
    for (uint32_t i = 0; i < num_files; i++) {
        if (files[i].fd >= 0) {
            (void)close(files[i].fd);
            files[i].fd = -1;
        }
        free(files[i].path);
        files[i].path = NULL;
    }
    free(files);
}

static void dfm_tiered_table_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmTieredTable *t = (DfmTieredTable *)obj;
    if (t->lock_initialized) {
        pthread_mutex_lock(&t->lock);
        t->closed = 1;
        dfm_tt_close_files_locked(t);
        dfm_tt_free_cache_locked(t);
        pthread_mutex_unlock(&t->lock);
        pthread_mutex_destroy(&t->lock);
        t->lock_initialized = 0;
    } else {
        dfm_tt_close_files_locked(t);
        dfm_tt_free_cache_locked(t);
    }
    dfm_tt_destroy_files(t->files, t->num_files);
    t->files = NULL;
    t->num_files = 0u;
    free(t->tables);
    t->tables = NULL;
    t->num_tables = 0u;
}

static int dfm_tt_open_file_readonly(
    const char *path,
    int nocache,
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
    if (nocache) {
        (void)fcntl(fd, F_NOCACHE, 1);
    }
#else
    (void)nocache;
#endif
    *out_fd = fd;
    *out_size = (uint64_t)st.st_size;
    return 1;
}

static int dfm_tt_intern_file(
    ErlNifEnv *env,
    const ErlNifBinary *path_bin,
    int nocache,
    DfmTtFile **files_io,
    uint32_t *count_io,
    uint32_t *cap_io,
    uint32_t *out_idx,
    int *is_badarg_out,
    ERL_NIF_TERM *err_out
) {
    int path_badarg = 0;
    char *path_cstr = bin_to_cstr(path_bin, &path_badarg);
    if (!path_cstr) {
        if (path_badarg) {
            *is_badarg_out = 1;
        } else {
            *err_out = make_error_binary(env, "out of memory");
        }
        return 0;
    }

    DfmTtFile *files = *files_io;
    uint32_t count = *count_io;
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(files[i].path, path_cstr) == 0) {
            free(path_cstr);
            *out_idx = i;
            return 1;
        }
    }

    if (count >= DFM_TT_MAX_FILES) {
        free(path_cstr);
        *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
        return 0;
    }

    int fd = -1;
    uint64_t fsize = 0u;
    int is_sym = 0, not_reg = 0, open_err = 0;
    if (!dfm_tt_open_file_readonly(path_cstr, nocache, &fd, &fsize, &is_sym, &not_reg, &open_err)) {
        free(path_cstr);
        if (is_sym) {
            *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.symlink_not_allowed);
        } else if (not_reg) {
            *err_out = enif_make_tuple2(env, g_atoms.error, g_atoms.not_regular_file);
        } else {
            *err_out = make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, open_err));
        }
        return 0;
    }

    if (count == *cap_io) {
        uint32_t ncap = (*cap_io > 0u) ? (*cap_io * 2u) : 8u;
        DfmTtFile *grown = (DfmTtFile *)realloc(files, (size_t)ncap * sizeof(DfmTtFile));
        if (!grown) {
            (void)close(fd);
            free(path_cstr);
            *err_out = make_error_binary(env, "out of memory");
            return 0;
        }
        *files_io = grown;
        *cap_io = ncap;
        files = grown;
    }

    uint32_t idx = count;
    files[idx].path = path_cstr;
    files[idx].fd = fd;
    files[idx].size = fsize;
    *count_io = count + 1u;
    *out_idx = idx;
    return 1;
}

static inline int32_t dfm_tt_ht_find(const DfmTieredTable *t, uint32_t fd_idx, uint64_t page_idx) {
    uint32_t mask = t->ht_mask;
    uint32_t pos = (uint32_t)dfm_tt_hash_key(fd_idx, page_idx) & mask;
    for (;;) {
        int32_t idx = t->ht[pos];
        if (idx < 0) return -1;
        if (t->nodes[idx].fd_idx == fd_idx && t->nodes[idx].page_idx == page_idx) {
            return idx;
        }
        pos = (pos + 1u) & mask;
    }
}

static inline void dfm_tt_ht_insert(DfmTieredTable *t, int32_t idx) {
    uint32_t mask = t->ht_mask;
    uint32_t pos = (uint32_t)dfm_tt_hash_key(t->nodes[idx].fd_idx, t->nodes[idx].page_idx) & mask;
    while (t->ht[pos] >= 0) {
        pos = (pos + 1u) & mask;
    }
    t->ht[pos] = idx;
    t->nodes[idx].hash_slot = (int32_t)pos;
}

static inline void dfm_tt_ht_remove(DfmTieredTable *t, int32_t idx) {
    uint32_t mask = t->ht_mask;
    uint32_t hole = (uint32_t)t->nodes[idx].hash_slot;
    t->ht[hole] = -1;
    t->nodes[idx].hash_slot = -1;
    uint32_t cur = (hole + 1u) & mask;
    while (t->ht[cur] >= 0) {
        int32_t cur_node = t->ht[cur];
        uint32_t home = (uint32_t)dfm_tt_hash_key(
            t->nodes[cur_node].fd_idx, t->nodes[cur_node].page_idx
        ) & mask;
        if (((hole - home) & mask) < ((cur - home) & mask)) {
            t->ht[hole] = cur_node;
            t->nodes[cur_node].hash_slot = (int32_t)hole;
            t->ht[cur] = -1;
            hole = cur;
        }
        cur = (cur + 1u) & mask;
    }
}

static inline void dfm_tt_lru_unlink(DfmTieredTable *t, int32_t idx) {
    int32_t prev = t->nodes[idx].lru_prev;
    int32_t next = t->nodes[idx].lru_next;
    if (prev >= 0) {
        t->nodes[prev].lru_next = next;
    } else {
        t->lru_head = next;
    }
    if (next >= 0) {
        t->nodes[next].lru_prev = prev;
    } else {
        t->lru_tail = prev;
    }
    t->nodes[idx].lru_prev = -1;
    t->nodes[idx].lru_next = -1;
}

static inline void dfm_tt_lru_push_front(DfmTieredTable *t, int32_t idx) {
    t->nodes[idx].lru_prev = -1;
    t->nodes[idx].lru_next = t->lru_head;
    if (t->lru_head >= 0) {
        t->nodes[t->lru_head].lru_prev = idx;
    } else {
        t->lru_tail = idx;
    }
    t->lru_head = idx;
}

static inline void dfm_tt_lru_touch(DfmTieredTable *t, int32_t idx) {
    if (t->lru_head == idx) return;
    dfm_tt_lru_unlink(t, idx);
    dfm_tt_lru_push_front(t, idx);
}

static int dfm_tt_pread_page(
    const DfmTtFile *f,
    uint64_t page_idx,
    uint8_t *dst_aligned,
    uint32_t *out_valid_bytes,
    uint64_t *out_read_bytes,
    int *out_errno,
    int *out_eof
) {
    *out_valid_bytes = 0u;
    *out_read_bytes = 0u;
    *out_errno = 0;
    *out_eof = 0;

    if (page_idx > ((uint64_t)INT64_MAX >> DFM_TT_PAGE_SHIFT)) {
        *out_errno = EOVERFLOW;
        return 0;
    }
    uint64_t aligned_off = page_idx << DFM_TT_PAGE_SHIFT;
    if (aligned_off >= f->size) {
        *out_eof = 1;
        return 0;
    }
    uint64_t rem = f->size - aligned_off;
    uint32_t expect = (rem < (uint64_t)DFM_TT_PAGE_SIZE) ? (uint32_t)rem : (uint32_t)DFM_TT_PAGE_SIZE;

    uint32_t got = 0u;
    while (got < expect) {
        uint64_t step_off = aligned_off + (uint64_t)got;
        size_t step_want = (got == 0u) ? (size_t)DFM_TT_PAGE_SIZE : (size_t)(expect - got);
        ssize_t n = pread(f->fd, dst_aligned + got, step_want, (off_t)step_off);
        if (n < 0) {
            if (errno == EINTR) continue;
            *out_errno = errno;
            return 0;
        }
        if (n == 0) {
            *out_eof = 1;
            return 0;
        }
        if ((uint64_t)n > (uint64_t)(DFM_TT_PAGE_SIZE - got)) {
            got = DFM_TT_PAGE_SIZE;
        } else {
            got += (uint32_t)n;
        }
    }
    if (got < DFM_TT_PAGE_SIZE) {
        memset(dst_aligned + got, 0, (size_t)(DFM_TT_PAGE_SIZE - got));
    }
    *out_valid_bytes = (got > expect) ? expect : got;
    *out_read_bytes = (uint64_t)got;
    return 1;
}

static const uint8_t *dfm_tt_fetch_page_locked(
    DfmTieredTable *t,
    uint32_t fd_idx,
    uint64_t page_idx,
    uint32_t *out_valid_bytes,
    int *out_errno,
    int *out_eof
) {
    *out_valid_bytes = 0u;
    *out_errno = 0;
    *out_eof = 0;

    if (t->max_slots == 0u) {
        /* Host cache disabled: page-aligned pread into reusable bounce buffer. */
        if (t->bounce_buf == NULL) {
            void *buf = NULL;
            int rc = posix_memalign(&buf, t->alloc_align, (size_t)DFM_TT_PAGE_SIZE);
            if (rc != 0 || buf == NULL) {
                *out_errno = (rc != 0) ? rc : ENOMEM;
                return NULL;
            }
            t->bounce_buf = (uint8_t *)buf;
        }
        uint32_t valid = 0u;
        uint64_t read_b = 0u;
        atomic_fetch_add_explicit(&t->stat_misses, 1u, memory_order_relaxed);
        if (!dfm_tt_pread_page(&t->files[fd_idx], page_idx, t->bounce_buf, &valid, &read_b, out_errno, out_eof)) {
            return NULL;
        }
        atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
        *out_valid_bytes = valid;
        return t->bounce_buf;
    }

    int32_t hit = dfm_tt_ht_find(t, fd_idx, page_idx);
    if (hit >= 0) {
        dfm_tt_lru_touch(t, hit);
        atomic_fetch_add_explicit(&t->stat_hits, 1u, memory_order_relaxed);
        *out_valid_bytes = t->nodes[hit].valid_bytes;
        return dfm_tt_slot_ptr(t, hit);
    }

    atomic_fetch_add_explicit(&t->stat_misses, 1u, memory_order_relaxed);

    /* Acquire a slot: orphaned free list -> fresh slab slot -> evict LRU tail. */
    int32_t slot = -1;
    int allocated_from_used = 0;
    if (t->free_head >= 0) {
        slot = t->free_head;
        t->free_head = t->nodes[slot].lru_next;
        t->nodes[slot].lru_next = -1;
    } else if (t->used_slots < t->max_slots) {
        uint32_t cand = t->used_slots;
        uint32_t slab_idx = cand >> DFM_TT_SLAB_PAGES_SHIFT;
        if (t->slabs[slab_idx] == NULL) {
            void *slab_mem = NULL;
            int rc = posix_memalign(&slab_mem, t->alloc_align, DFM_TT_SLAB_BYTES);
            if (rc == 0 && slab_mem != NULL) {
                t->slabs[slab_idx] = (uint8_t *)slab_mem;
            }
        }
        if (t->slabs[slab_idx] != NULL) {
            slot = (int32_t)cand;
            allocated_from_used = 1;
        }
    }

    if (slot < 0 && t->lru_tail >= 0) {
        slot = t->lru_tail;
        dfm_tt_ht_remove(t, slot);
        dfm_tt_lru_unlink(t, slot);
        t->live_slots--;
        atomic_store_explicit(
            &t->stat_cache_bytes,
            (uint64_t)t->live_slots * (uint64_t)DFM_TT_PAGE_SIZE,
            memory_order_release
        );
    }

    if (slot < 0) {
        /* Fallback when cache slab allocation fails before any slot is populated. */
        if (t->bounce_buf == NULL) {
            void *buf = NULL;
            int rc = posix_memalign(&buf, t->alloc_align, (size_t)DFM_TT_PAGE_SIZE);
            if (rc != 0 || buf == NULL) {
                *out_errno = (rc != 0) ? rc : ENOMEM;
                return NULL;
            }
            t->bounce_buf = (uint8_t *)buf;
        }
        uint32_t valid = 0u;
        uint64_t read_b = 0u;
        if (!dfm_tt_pread_page(&t->files[fd_idx], page_idx, t->bounce_buf, &valid, &read_b, out_errno, out_eof)) {
            return NULL;
        }
        atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
        *out_valid_bytes = valid;
        return t->bounce_buf;
    }

    uint8_t *slot_mem = dfm_tt_slot_ptr(t, slot);
    uint32_t valid = 0u;
    uint64_t read_b = 0u;
    if (!dfm_tt_pread_page(&t->files[fd_idx], page_idx, slot_mem, &valid, &read_b, out_errno, out_eof)) {
        if (!allocated_from_used) {
            t->nodes[slot].lru_next = t->free_head;
            t->free_head = slot;
        }
        return NULL;
    }

    if (allocated_from_used) {
        t->used_slots++;
    }
    t->nodes[slot].fd_idx = fd_idx;
    t->nodes[slot].valid_bytes = valid;
    t->nodes[slot].page_idx = page_idx;
    t->nodes[slot].lru_prev = -1;
    t->nodes[slot].lru_next = -1;
    t->nodes[slot].hash_slot = -1;
    dfm_tt_ht_insert(t, slot);
    dfm_tt_lru_push_front(t, slot);
    t->live_slots++;
    atomic_store_explicit(
        &t->stat_cache_bytes,
        (uint64_t)t->live_slots * (uint64_t)DFM_TT_PAGE_SIZE,
        memory_order_release
    );
    atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
    *out_valid_bytes = valid;
    return slot_mem;
}

static int dfm_tt_read_bytes_locked(
    DfmTieredTable *t,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint32_t len,
    int *out_errno,
    int *out_eof
) {
    uint32_t done = 0u;
    while (done < len) {
        uint64_t cur_off = offset + (uint64_t)done;
        uint64_t page_idx = cur_off >> DFM_TT_PAGE_SHIFT;
        uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);
        uint32_t valid = 0u;
        const uint8_t *page_ptr = dfm_tt_fetch_page_locked(t, fd_idx, page_idx, &valid, out_errno, out_eof);
        if (page_ptr == NULL) return 0;
        if (page_off >= valid) {
            *out_eof = 1;
            return 0;
        }
        uint32_t avail = valid - page_off;
        uint32_t rem = len - done;
        uint32_t take = (rem < avail) ? rem : avail;
        memcpy(dst + done, page_ptr + page_off, (size_t)take);
        done += take;
    }
    return 1;
}

/* Exact IEEE-754 float32 <-> bf16 / f16 (RNE) & FMA dequantization. */

static inline float dfm_tt_fmaf(float q, float sc, float bi) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    return __builtin_fmaf(q, sc, bi);
#else
    return (float)((double)q * (double)sc + (double)bi);
#endif
}

static inline float dfm_tt_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t dfm_tt_f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) {
            return (uint16_t)((u >> 16) | 0x0040u);
        }
        return (uint16_t)(u >> 16);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

static inline float dfm_tt_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FFu;
            out = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            out = sign | 0x7F800000u;
        } else {
            out = sign | 0x7FC00000u | (mant << 13);
        }
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static inline uint16_t dfm_tt_f32_to_f16_rne(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp == 128) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        uint32_t qmant = (mant >> 13) | 0x0200u;
        return (uint16_t)(sign | 0x7C00u | qmant);
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp >= -14) {
        uint32_t h_exp = (uint32_t)(exp + 15);
        uint32_t h_mant = mant >> 13;
        uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
            h_mant++;
            if (h_mant == 0x0400u) {
                h_mant = 0u;
                h_exp++;
                if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
            }
        }
        return (uint16_t)(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -25) {
        uint32_t full = 0x00800000u | mant;
        uint32_t shift = (uint32_t)(-1 - exp);
        uint32_t h_mant = full >> shift;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = full & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
            h_mant++;
            if (h_mant == 0x0400u) {
                return (uint16_t)(sign | 0x0400u);
            }
        }
        return (uint16_t)(sign | h_mant);
    }
    return (uint16_t)sign;
}

static void dfm_tt_dequant_row(
    const DfmTtTableSpec *ts,
    uint32_t dtype,
    const uint8_t *w_buf,
    const uint8_t *s_buf,
    const uint8_t *b_buf,
    uint8_t *out_dst
) {
    uint32_t num_groups = ts->num_groups;
    uint32_t gs = ts->group_size;
    int affine = (ts->mode == 0u);
    int is_bf16 = (dtype == 0u);

    if (ts->bits == 4u) {
        uint32_t words_per_group = gs >> 3;
        for (uint32_t g = 0; g < num_groups; g++) {
            uint16_t s_raw = 0u;
            memcpy(&s_raw, s_buf + (size_t)g * 2u, 2u);
            float sc = is_bf16 ? dfm_tt_bf16_to_f32(s_raw) : dfm_tt_f16_to_f32(s_raw);
            float bi = 0.0f;
            if (affine) {
                uint16_t b_raw = 0u;
                memcpy(&b_raw, b_buf + (size_t)g * 2u, 2u);
                bi = is_bf16 ? dfm_tt_bf16_to_f32(b_raw) : dfm_tt_f16_to_f32(b_raw);
            }
            const uint8_t *wg = w_buf + (size_t)g * (size_t)words_per_group * 4u;
            uint8_t *og = out_dst + (size_t)g * (size_t)gs * 2u;
            for (uint32_t wi = 0; wi < words_per_group; wi++) {
                uint32_t word = 0u;
                memcpy(&word, wg + (size_t)wi * 4u, 4u);
                uint8_t *ow = og + (size_t)wi * 16u;
                for (uint32_t ni = 0; ni < 8u; ni++) {
                    uint32_t nib = (word >> (ni * 4u)) & 0xFu;
                    float val = affine
                        ? dfm_tt_fmaf((float)nib, sc, bi)
                        : ((float)((int32_t)nib - 8) * sc);
                    uint16_t enc = is_bf16 ? dfm_tt_f32_to_bf16_rne(val) : dfm_tt_f32_to_f16_rne(val);
                    memcpy(ow + (size_t)ni * 2u, &enc, 2u);
                }
            }
        }
    } else {
        uint32_t words_per_group = gs >> 2;
        for (uint32_t g = 0; g < num_groups; g++) {
            uint16_t s_raw = 0u;
            memcpy(&s_raw, s_buf + (size_t)g * 2u, 2u);
            float sc = is_bf16 ? dfm_tt_bf16_to_f32(s_raw) : dfm_tt_f16_to_f32(s_raw);
            float bi = 0.0f;
            if (affine) {
                uint16_t b_raw = 0u;
                memcpy(&b_raw, b_buf + (size_t)g * 2u, 2u);
                bi = is_bf16 ? dfm_tt_bf16_to_f32(b_raw) : dfm_tt_f16_to_f32(b_raw);
            }
            const uint8_t *wg = w_buf + (size_t)g * (size_t)words_per_group * 4u;
            uint8_t *og = out_dst + (size_t)g * (size_t)gs * 2u;
            for (uint32_t wi = 0; wi < words_per_group; wi++) {
                uint32_t word = 0u;
                memcpy(&word, wg + (size_t)wi * 4u, 4u);
                uint8_t *ow = og + (size_t)wi * 8u;
                for (uint32_t qi = 0; qi < 4u; qi++) {
                    uint32_t q = (word >> (qi * 8u)) & 0xFFu;
                    float val = affine
                        ? dfm_tt_fmaf((float)q, sc, bi)
                        : ((float)((int32_t)q - 128) * sc);
                    uint16_t enc = is_bf16 ? dfm_tt_f32_to_bf16_rne(val) : dfm_tt_f32_to_f16_rne(val);
                    memcpy(ow + (size_t)qi * 2u, &enc, 2u);
                }
            }
        }
    }
}

/*
 * tiered_table_open(table_tuples, cache_mib, nocache)
 *
 * Each table tuple:
 *   {w_path, w_offset, s_path, s_offset, b_path_or_nil, b_offset_or_nil,
 *    rows, dim, bits, group_size, mode_atom, type_atom}
 */
static ERL_NIF_TERM nif_tiered_table_open(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 3) return enif_make_badarg(env);

    unsigned int table_len = 0u;
    ErlNifUInt64 cache_mib_u = 0u;
    if (!enif_get_list_length(env, argv[0], &table_len) ||
        table_len == 0u || table_len > DFM_TT_MAX_TABLES ||
        !enif_get_uint64(env, argv[1], &cache_mib_u) ||
        cache_mib_u > DFM_TT_MAX_CACHE_MIB) {
        return enif_make_badarg(env);
    }

    int nocache = 0;
    if (enif_is_identical(argv[2], g_atoms.true_atom)) {
        nocache = 1;
    } else if (enif_is_identical(argv[2], g_atoms.false_atom)) {
        nocache = 0;
    } else {
        return enif_make_badarg(env);
    }

    DfmTtTableSpec *tables = (DfmTtTableSpec *)calloc((size_t)table_len, sizeof(DfmTtTableSpec));
    if (!tables) return make_error_binary(env, "out of memory");

    DfmTtFile *files = NULL;
    uint32_t num_files = 0u;
    uint32_t files_cap = 0u;
    int is_badarg = 0;
    ERL_NIF_TERM err_term = 0;
    uint32_t common_dtype = UINT32_MAX;
    uint64_t total_dim = 0u;

    ERL_NIF_TERM cur = argv[0];
    ERL_NIF_TERM head = 0, tail = 0;

    for (unsigned int i = 0; i < table_len; i++) {
        if (!enif_get_list_cell(env, cur, &head, &tail)) {
            is_badarg = 1;
            break;
        }
        cur = tail;

        int arity = 0;
        const ERL_NIF_TERM *e = NULL;
        if (!enif_get_tuple(env, head, &arity, &e) || arity != 12) {
            is_badarg = 1;
            break;
        }

        ErlNifBinary w_path_bin, s_path_bin, b_path_bin;
        ErlNifUInt64 w_off_u = 0, s_off_u = 0, b_off_u = 0, rows_u = 0;
        unsigned int dim_u = 0, bits_u = 0, gs_u = 0;
        if (!enif_inspect_binary(env, e[0], &w_path_bin) || w_path_bin.size == 0 ||
            !enif_get_uint64(env, e[1], &w_off_u) ||
            !enif_inspect_binary(env, e[2], &s_path_bin) || s_path_bin.size == 0 ||
            !enif_get_uint64(env, e[3], &s_off_u) ||
            !enif_get_uint64(env, e[6], &rows_u) ||
            !enif_get_uint(env, e[7], &dim_u) ||
            !enif_get_uint(env, e[8], &bits_u) ||
            !enif_get_uint(env, e[9], &gs_u)) {
            is_badarg = 1;
            break;
        }

        uint32_t mode = 0u;
        if (enif_is_identical(e[10], g_atoms.affine)) {
            mode = 0u;
        } else if (enif_is_identical(e[10], g_atoms.symmetric)) {
            mode = 1u;
        } else {
            is_badarg = 1;
            break;
        }

        uint32_t dtype = 0u;
        if (enif_is_identical(e[11], g_atoms.bf16)) {
            dtype = 0u;
        } else if (enif_is_identical(e[11], g_atoms.f16)) {
            dtype = 1u;
        } else {
            is_badarg = 1;
            break;
        }

        if (common_dtype == UINT32_MAX) {
            common_dtype = dtype;
        } else if (common_dtype != dtype) {
            is_badarg = 1;
            break;
        }

        if ((bits_u != 4u && bits_u != 8u) ||
            (gs_u != 32u && gs_u != 64u && gs_u != 128u) ||
            dim_u == 0u || (dim_u % gs_u) != 0u) {
            is_badarg = 1;
            break;
        }

        int has_bias = (mode == 0u);
        if (has_bias) {
            if (!enif_inspect_binary(env, e[4], &b_path_bin) || b_path_bin.size == 0 ||
                !enif_get_uint64(env, e[5], &b_off_u)) {
                is_badarg = 1;
                break;
            }
        } else {
            if (!enif_is_identical(e[4], g_atoms.nil) || !enif_is_identical(e[5], g_atoms.nil)) {
                is_badarg = 1;
                break;
            }
        }

        uint32_t w_fd_idx = 0u, s_fd_idx = 0u, b_fd_idx = 0u;
        if (!dfm_tt_intern_file(env, &w_path_bin, nocache, &files, &num_files, &files_cap,
                                &w_fd_idx, &is_badarg, &err_term)) {
            break;
        }
        if (!dfm_tt_intern_file(env, &s_path_bin, nocache, &files, &num_files, &files_cap,
                                &s_fd_idx, &is_badarg, &err_term)) {
            break;
        }
        if (has_bias) {
            if (!dfm_tt_intern_file(env, &b_path_bin, nocache, &files, &num_files, &files_cap,
                                    &b_fd_idx, &is_badarg, &err_term)) {
                break;
            }
        }

        uint32_t w_row_bytes = (bits_u == 4u) ? (dim_u >> 1) : dim_u;
        uint32_t num_groups = dim_u / gs_u;
        uint32_t sb_row_bytes = num_groups * 2u;

        uint64_t w_bytes = 0u, w_end = 0u;
        uint64_t s_bytes = 0u, s_end = 0u;
        if (!dfm_tt_mul_u64((uint64_t)rows_u, (uint64_t)w_row_bytes, &w_bytes) ||
            !dfm_tt_add_u64((uint64_t)w_off_u, w_bytes, &w_end) ||
            w_end > files[w_fd_idx].size || w_end > (uint64_t)INT64_MAX ||
            !dfm_tt_mul_u64((uint64_t)rows_u, (uint64_t)sb_row_bytes, &s_bytes) ||
            !dfm_tt_add_u64((uint64_t)s_off_u, s_bytes, &s_end) ||
            s_end > files[s_fd_idx].size || s_end > (uint64_t)INT64_MAX) {
            err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
            break;
        }
        if (has_bias) {
            uint64_t b_end = 0u;
            if (!dfm_tt_add_u64((uint64_t)b_off_u, s_bytes, &b_end) ||
                b_end > files[b_fd_idx].size || b_end > (uint64_t)INT64_MAX) {
                err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
                break;
            }
        }

        uint64_t next_total_dim = 0u;
        if (!dfm_tt_add_u64(total_dim, (uint64_t)dim_u, &next_total_dim)) {
            err_term = enif_make_tuple2(env, g_atoms.error, g_atoms.invalid_range);
            break;
        }

        tables[i].w_fd_idx = w_fd_idx;
        tables[i].s_fd_idx = s_fd_idx;
        tables[i].b_fd_idx = has_bias ? b_fd_idx : 0u;
        tables[i].dim = dim_u;
        tables[i].bits = bits_u;
        tables[i].group_size = gs_u;
        tables[i].mode = mode;
        tables[i].w_row_bytes = w_row_bytes;
        tables[i].sb_row_bytes = sb_row_bytes;
        tables[i].num_groups = num_groups;
        tables[i].w_offset = (uint64_t)w_off_u;
        tables[i].s_offset = (uint64_t)s_off_u;
        tables[i].b_offset = has_bias ? (uint64_t)b_off_u : 0u;
        tables[i].rows = (uint64_t)rows_u;
        tables[i].out_elem_offset = total_dim;
        total_dim = next_total_dim;
    }

    if (is_badarg || err_term != 0) {
        dfm_tt_destroy_files(files, num_files);
        free(tables);
        return is_badarg ? enif_make_badarg(env) : err_term;
    }

    DfmTieredTable *t = (DfmTieredTable *)enif_alloc_resource(
        DFM_TIERED_TABLE_TYPE, sizeof(DfmTieredTable)
    );
    if (!t) {
        dfm_tt_destroy_files(files, num_files);
        free(tables);
        return make_error_binary(env, "out of memory");
    }
    memset(t, 0, sizeof(*t));
    t->lru_head = -1;
    t->lru_tail = -1;
    t->free_head = -1;
    t->nocache = nocache;
    t->dtype = common_dtype;
    t->alloc_align = dfm_tt_alloc_align();
    t->files = files;
    t->num_files = num_files;
    t->tables = tables;
    t->num_tables = (uint32_t)table_len;
    t->total_dim = total_dim;
    atomic_init(&t->stat_cache_bytes, 0u);
    atomic_init(&t->stat_hits, 0u);
    atomic_init(&t->stat_misses, 0u);
    atomic_init(&t->stat_disk_read_bytes, 0u);
    atomic_init(&t->stat_open_fds, (uint64_t)num_files);

    if (pthread_mutex_init(&t->lock, NULL) != 0) {
        enif_release_resource(t);
        return make_error_binary(env, "mutex init failed");
    }
    t->lock_initialized = 1;

    uint64_t cap_bytes = (uint64_t)cache_mib_u * 1024ULL * 1024ULL;
    t->capacity_bytes = cap_bytes;

    if (cap_bytes > 0u) {
        uint32_t max_slots = (uint32_t)(cap_bytes >> DFM_TT_PAGE_SHIFT);
        uint32_t num_slabs = max_slots >> DFM_TT_SLAB_PAGES_SHIFT;
        uint32_t ht_cap = 1u;
        uint64_t min_ht = (uint64_t)max_slots * 2ULL;
        while ((uint64_t)ht_cap < min_ht && ht_cap < (1u << 30)) {
            ht_cap <<= 1;
        }
        if ((uint64_t)ht_cap < min_ht) {
            enif_release_resource(t);
            return make_error_binary(env, "cache capacity too large");
        }

        t->slabs = (uint8_t **)calloc((size_t)num_slabs, sizeof(uint8_t *));
        t->nodes = (DfmTtLruNode *)calloc((size_t)max_slots, sizeof(DfmTtLruNode));
        t->ht = (int32_t *)malloc((size_t)ht_cap * sizeof(int32_t));
        if (!t->slabs || !t->nodes || !t->ht) {
            enif_release_resource(t);
            return make_error_binary(env, "out of memory");
        }
        for (uint32_t i = 0; i < ht_cap; i++) {
            t->ht[i] = -1;
        }
        t->max_slots = max_slots;
        t->num_slabs = num_slabs;
        t->ht_mask = ht_cap - 1u;
    }

    ERL_NIF_TERM res_term = enif_make_resource(env, t);
    enif_release_resource(t);
    return enif_make_tuple2(env, g_atoms.ok, res_term);
}

/*
 * tiered_table_gather_rows(handle, indices_bin, idx_dtype_atom, zero_oob_bool)
 */
static ERL_NIF_TERM nif_tiered_table_gather_rows(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 4) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    ErlNifBinary idx_bin;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_inspect_binary(env, argv[1], &idx_bin)) {
        return enif_make_badarg(env);
    }

    uint32_t idx_dtype = 0u; /* 0 = s32, 1 = u32, 2 = s64 */
    size_t idx_elem_bytes = 4u;
    if (enif_is_identical(argv[2], g_atoms.s32)) {
        idx_dtype = 0u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[2], g_atoms.u32)) {
        idx_dtype = 1u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[2], g_atoms.s64)) {
        idx_dtype = 2u;
        idx_elem_bytes = 8u;
    } else {
        return enif_make_badarg(env);
    }

    int zero_oob = 1;
    if (enif_is_identical(argv[3], g_atoms.true_atom)) {
        zero_oob = 1;
    } else if (enif_is_identical(argv[3], g_atoms.false_atom)) {
        zero_oob = 0;
    } else {
        return enif_make_badarg(env);
    }

    uint64_t row_idx_bytes = (uint64_t)t->num_tables * (uint64_t)idx_elem_bytes;
    if (row_idx_bytes == 0u || ((uint64_t)idx_bin.size % row_idx_bytes) != 0u) {
        return enif_make_badarg(env);
    }
    uint64_t n_tok = (uint64_t)idx_bin.size / row_idx_bytes;

    uint64_t out_elems = 0u;
    uint64_t out_bytes_u64 = 0u;
    if (!dfm_tt_mul_u64(n_tok, t->total_dim, &out_elems) ||
        !dfm_tt_mul_u64(out_elems, 2u, &out_bytes_u64) ||
        out_bytes_u64 > (uint64_t)SIZE_MAX) {
        return make_error_binary(env, "output size overflow");
    }

    /* Pre-compute max temporary row buffer sizes across tables. */
    uint32_t max_w_row = 0u;
    uint32_t max_sb_row = 0u;
    for (uint32_t h = 0; h < t->num_tables; h++) {
        if (t->tables[h].w_row_bytes > max_w_row) max_w_row = t->tables[h].w_row_bytes;
        if (t->tables[h].sb_row_bytes > max_sb_row) max_sb_row = t->tables[h].sb_row_bytes;
    }

    uint8_t stack_w[1024];
    uint8_t stack_s[128];
    uint8_t stack_b[128];
    uint8_t *heap_scratch = NULL;
    uint8_t *w_buf = stack_w;
    uint8_t *s_buf = stack_s;
    uint8_t *b_buf = stack_b;

    if (max_w_row > sizeof(stack_w) || max_sb_row > sizeof(stack_s)) {
        size_t need = (size_t)max_w_row + (size_t)max_sb_row * 2u;
        heap_scratch = (uint8_t *)malloc(need > 0u ? need : 1u);
        if (!heap_scratch) {
            return make_error_binary(env, "out of memory");
        }
        w_buf = heap_scratch;
        s_buf = heap_scratch + max_w_row;
        b_buf = s_buf + max_sb_row;
    }

    ERL_NIF_TERM out_term = 0;
    unsigned char *out_raw = enif_make_new_binary(env, (size_t)out_bytes_u64, &out_term);
    if (!out_raw) {
        free(heap_scratch);
        return make_error_binary(env, "out of memory");
    }

    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        free(heap_scratch);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }

    int io_err = 0;
    int io_eof = 0;
    int ok = 1;
    uint32_t dtype = t->dtype;
    uint32_t num_tables = t->num_tables;
    uint64_t total_dim = t->total_dim;

    for (uint64_t tok = 0; tok < n_tok && ok; tok++) {
        const uint8_t *tok_idx_ptr = idx_bin.data + (size_t)(tok * row_idx_bytes);
        uint8_t *tok_out_ptr = out_raw + (size_t)(tok * total_dim * 2u);

        for (uint32_t h = 0; h < num_tables && ok; h++) {
            const DfmTtTableSpec *ts = &t->tables[h];
            uint8_t *dst = tok_out_ptr + (size_t)(ts->out_elem_offset * 2u);

            if (ts->rows == 0u) {
                memset(dst, 0, (size_t)ts->dim * 2u);
                continue;
            }

            const uint8_t *ip = tok_idx_ptr + (size_t)h * idx_elem_bytes;
            uint64_t row_idx = 0u;
            int is_oob = 0;
            if (idx_dtype == 0u) {
                int32_t raw = 0;
                memcpy(&raw, ip, 4u);
                if (raw < 0) {
                    is_oob = 1;
                    row_idx = 0u;
                } else if ((uint64_t)(uint32_t)raw >= ts->rows) {
                    is_oob = 1;
                    row_idx = ts->rows - 1u;
                } else {
                    row_idx = (uint64_t)(uint32_t)raw;
                }
            } else if (idx_dtype == 1u) {
                uint32_t raw = 0u;
                memcpy(&raw, ip, 4u);
                if ((uint64_t)raw >= ts->rows) {
                    is_oob = 1;
                    row_idx = ts->rows - 1u;
                } else {
                    row_idx = (uint64_t)raw;
                }
            } else {
                int64_t raw = 0;
                memcpy(&raw, ip, 8u);
                if (raw < 0) {
                    is_oob = 1;
                    row_idx = 0u;
                } else if ((uint64_t)raw >= ts->rows) {
                    is_oob = 1;
                    row_idx = ts->rows - 1u;
                } else {
                    row_idx = (uint64_t)raw;
                }
            }

            if (is_oob && zero_oob) {
                memset(dst, 0, (size_t)ts->dim * 2u);
                continue;
            }

            uint64_t w_off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
            uint64_t s_off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
            if (!dfm_tt_read_bytes_locked(t, ts->w_fd_idx, w_off, w_buf, ts->w_row_bytes, &io_err, &io_eof) ||
                !dfm_tt_read_bytes_locked(t, ts->s_fd_idx, s_off, s_buf, ts->sb_row_bytes, &io_err, &io_eof)) {
                ok = 0;
                break;
            }
            if (ts->mode == 0u) {
                uint64_t b_off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                if (!dfm_tt_read_bytes_locked(t, ts->b_fd_idx, b_off, b_buf, ts->sb_row_bytes, &io_err, &io_eof)) {
                    ok = 0;
                    break;
                }
            }

            dfm_tt_dequant_row(ts, dtype, w_buf, s_buf, b_buf, dst);
        }
    }

    pthread_mutex_unlock(&t->lock);
    free(heap_scratch);

    if (!ok) {
        if (io_eof) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.unexpected_eof);
        }
        return make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, io_err));
    }

    return enif_make_tuple2(env, g_atoms.ok, out_term);
}

/* Lock-free atomic snapshot of host cache & I/O counters (safe on normal scheduler). */
static ERL_NIF_TERM nif_tiered_table_stats(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 1) return enif_make_badarg(env);
    DfmTieredTable *t = NULL;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t) {
        return enif_make_badarg(env);
    }

    ERL_NIF_TERM keys[6] = {
        g_atoms.k_cache_bytes,
        g_atoms.k_capacity_bytes,
        g_atoms.k_hits,
        g_atoms.k_misses,
        g_atoms.k_disk_read_bytes,
        g_atoms.k_open_fds
    };
    ERL_NIF_TERM vals[6] = {
        enif_make_uint64(env, atomic_load_explicit(&t->stat_cache_bytes, memory_order_acquire)),
        enif_make_uint64(env, t->capacity_bytes),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_hits, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_misses, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_disk_read_bytes, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_open_fds, memory_order_acquire))
    };

    ERL_NIF_TERM map_out = 0;
    if (!enif_make_map_from_arrays(env, keys, vals, 6u, &map_out)) {
        return make_error_binary(env, "failed to build stats map");
    }
    return map_out;
}

static ERL_NIF_TERM nif_tiered_table_close(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 1) return enif_make_badarg(env);
    DfmTieredTable *t = NULL;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t) {
        return enif_make_badarg(env);
    }

    pthread_mutex_lock(&t->lock);
    if (!t->closed) {
        t->closed = 1;
        dfm_tt_close_files_locked(t);
        dfm_tt_free_cache_locked(t);
    }
    pthread_mutex_unlock(&t->lock);
    return g_atoms.ok;
}
