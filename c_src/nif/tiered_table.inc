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
#define DFM_TT_MAX_FILES              256u
#define DFM_TT_MAX_TABLES             1024u
#define DFM_TT_MAX_CACHE_MIB          (64ULL * 1024ULL)
#define DFM_TT_DEFAULT_MAX_IO_THREADS 8u
#define DFM_TT_MAX_IO_THREADS         16u
#define DFM_TT_COALESCE_MIN_MISSES    2u
#define DFM_TT_PARALLEL_MISS_THRESH   4u
#define DFM_TT_COALESCE_MAX_PAGES     16u
#define DFM_TT_MAX_BATCH_PAGES        256u
#define DFM_TT_SEEN_HT_CAP            512u
#define DFM_TT_UNCACHED_BATCH_PAGES   64u
#define DFM_TT_UNCACHED_SEEN_CAP      128u
#define DFM_TT_POLICY_LRU             0u
#define DFM_TT_POLICY_SLRU            1u
#define DFM_TT_NODE_PROTECTED_BIT     0x80000000u
#define DFM_TT_NODE_BG_PREF_BIT       0x40000000u
#define DFM_TT_PREFETCH_SEQ_MASK      0x3FFFFFFFu
#define DFM_TT_PF_QUEUE_CAP           512u
#define DFM_TT_PF_QUEUE_MASK          (DFM_TT_PF_QUEUE_CAP - 1u)
#define DFM_TT_PF_SEEN_CAP            1024u
#define DFM_TT_URING_MAX_BATCH        32u
#define DFM_TT_URING_ENTRIES          64u
#define DFM_TT_URING_FRAG_BUF_PAGES   64u
#define DFM_TT_URING_BG_MAX_PAGES     128u

struct DfmTieredTable;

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
    uint32_t prefetch_seq; /* bit 31: protected, bit 30: bg_prefetched, bits 0..29: gather seq */
} DfmTtLruNode;

typedef struct {
    uint64_t page_idx;
    uint32_t fd_idx;
    uint32_t orig_idx;
} DfmTtPageKey;

typedef struct {
    uint32_t fd_idx;
    uint64_t page_idx;
    uint32_t page_count;
    int fd;
    uint64_t file_size;
} DfmTtPfReq;

typedef struct {
    uint32_t fd_idx;
    uint64_t page_idx;
    uint32_t page_count;
    uint32_t last_valid_bytes;
    uint32_t buf_pages;
    uint64_t read_bytes;
    uint8_t *buf;
    int valid;
} DfmTtPfReady;

typedef struct {
    struct DfmTieredTable *owner;
    uint32_t worker_idx;
} DfmTtWorkerCtx;

typedef struct {
    int fd;
    uint64_t file_size;
    uint64_t page_idx;
    uint32_t page_count;
    uint32_t run_start;
    uint8_t *dst_direct;
    uint8_t **dst_pages;
    uint32_t last_valid_bytes;
    uint64_t read_bytes;
    int err_errno;
    int err_eof;
    int ok;
} DfmTtIoTask;

#ifdef DFM_TT_HAS_IO_URING
typedef struct {
    int ring_fd;
    void *sq_ptr;
    size_t sq_mmap_sz;
    void *cq_ptr;
    size_t cq_mmap_sz;
    int single_mmap;
    struct io_uring_sqe *sqes;
    size_t sqes_mmap_sz;

    uint32_t *sq_head;
    uint32_t *sq_tail;
    uint32_t *sq_array;

    uint32_t *cq_head;
    uint32_t *cq_tail;
    struct io_uring_cqe *cqes;

    uint32_t sq_entries;
    uint32_t sq_mask;
    uint32_t cq_mask;
    int active;
} DfmTtIoUring;
#endif

typedef struct {
    uint32_t fd_idx;
    int fd;
    uint64_t file_size;
    uint64_t start_page;
    uint32_t page_count;
    uint32_t head_skip;
    uint64_t copy_len;
    uint8_t *dst;
} DfmTtDirectChunk;

typedef struct {
    DfmGpuDevice *dev;
    DfmGpuBacking *backing;
} DfmTtHeldBacking;

typedef struct DfmTtAsyncTicket {
    struct DfmTieredTable *table;
    DfmGpuEvent *event;
    uint64_t signal_val;
    DfmTtHeldBacking *held_backings;
    uint32_t num_held_backings;

    DfmTtDirectChunk *chunks;
    uint32_t chunk_count;
    _Atomic uint32_t next_chunk;
    _Atomic uint32_t left_io;
    _Atomic uint32_t left_all;
    _Atomic int done;
    _Atomic int err_errno;
    _Atomic int err_eof;
    _Atomic int err_closed;
    int pool_ref_held;

    pthread_mutex_t done_lock;
    pthread_cond_t done_cv;
    int sync_init;
    struct DfmTtAsyncTicket *next_queued;
} DfmTtAsyncTicket;

typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    int sync_initialized;
    int init_attempted;
    int shutdown;
    pthread_t *threads;
    DfmTtWorkerCtx *worker_ctxs;
    uint32_t num_workers;

    DfmTtIoTask *tasks;
    uint32_t task_count;
    uint64_t generation;
    _Atomic uint32_t next_idx;
    uint32_t done_workers;
    _Atomic int sync_waiting;

    DfmTtAsyncTicket *async_head;
    DfmTtAsyncTicket *async_tail;

    DfmTtPfReq *pf_ring;
    uint32_t pf_head;
    uint32_t pf_tail;
    uint32_t pf_count;
    uint32_t pf_queued_pages;

    DfmTtPfReady *pf_ready;
    _Atomic uint32_t pf_ready_count;
} DfmTtIoPool;

typedef struct DfmTieredTable {
    pthread_mutex_t lock;
    pthread_cond_t close_cv;
    int lock_initialized;
    int closed;
    int teardown_state; /* 0 = open, 1 = shutting_down, 2 = closed_done */
    _Atomic int closing;
    int nocache;
    uint32_t dtype;           /* 0 = bf16, 1 = f16 */
    uint32_t io_threads;
    uint32_t eviction_policy; /* 0 = lru, 1 = slru */
    uint32_t gather_seq;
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
    uint32_t prot_max_slots;
    uint32_t prot_slots;
    uint32_t prob_slots;
    uint32_t num_slabs;
    uint8_t **slabs;
    DfmTtLruNode *nodes;
    int32_t *ht;
    uint32_t ht_mask;
    int32_t lru_head;  /* Protected (SLRU) / main (LRU) MRU head */
    int32_t lru_tail;  /* Protected (SLRU) / main (LRU) LRU tail */
    int32_t prob_head; /* Probationary (SLRU) MRU head */
    int32_t prob_tail; /* Probationary (SLRU) LRU tail */
    int32_t free_head;
    uint8_t *bounce_buf;
    uint8_t *bounce_pool;
    uint32_t bounce_pool_pages;
    uint8_t *coalesce_buf;
    uint32_t coalesce_buf_pages;
    int io_uring_pref;
#ifdef DFM_TT_HAS_IO_URING
    DfmTtIoUring uring;
    uint8_t *uring_frag_buf;
    uint32_t uring_frag_buf_pages;
#endif

    DfmTtIoPool pool;

    _Atomic uint64_t stat_cache_bytes;
    _Atomic uint64_t stat_protected_bytes;
    _Atomic uint64_t stat_probationary_bytes;
    _Atomic uint64_t stat_hits;
    _Atomic uint64_t stat_misses;
    _Atomic uint64_t stat_prefetches;
    _Atomic uint64_t stat_disk_read_bytes;
    _Atomic uint64_t stat_open_fds;
    _Atomic uint64_t stat_io_uring_enabled;
    _Atomic uint64_t stat_io_uring_reads;
} DfmTieredTable;

typedef struct {
    uint64_t page_idx;
    uint32_t fd_idx;
    int32_t val;
} DfmTtSeenEntry;

typedef struct {
    const uint8_t *idx_data;
    uint32_t idx_dtype;
    size_t idx_elem_bytes;
    uint64_t row_idx_bytes;
    uint64_t n_tok;
    int zero_oob;
} DfmTtGatherCtx;

typedef struct {
    const DfmTtGatherCtx *ctx;
    uint32_t prefetch_seq;
    uint64_t skip_until_step;
    uint64_t local_hits;
    int io_err;
    int io_eof;
} DfmTtGatherState;

#if defined(__GNUC__) || defined(__clang__)
#define DFM_TT_LIKELY(x)   __builtin_expect(!!(x), 1)
#define DFM_TT_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define DFM_TT_NOINLINE    __attribute__((noinline))
#else
#define DFM_TT_LIKELY(x)   (x)
#define DFM_TT_UNLIKELY(x) (x)
#define DFM_TT_NOINLINE
#endif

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

static uint32_t dfm_tt_resolve_io_threads(uint64_t req) {
    if (req == 0u) {
        long nproc = sysconf(_SC_NPROCESSORS_ONLN);
        uint32_t n = (nproc > 0) ? (uint32_t)nproc : 1u;
        if (n < 1u) n = 1u;
        if (n > DFM_TT_DEFAULT_MAX_IO_THREADS) n = DFM_TT_DEFAULT_MAX_IO_THREADS;
        return n;
    }
    if (req > (uint64_t)DFM_TT_MAX_IO_THREADS) {
        return DFM_TT_MAX_IO_THREADS;
    }
    return (uint32_t)req;
}

static size_t dfm_tt_alloc_align(void) {
    size_t align = (size_t)DFM_TT_PAGE_SIZE;
    long sys_ps = sysconf(_SC_PAGESIZE);
    if (sys_ps > 0 && (sys_ps & (sys_ps - 1)) == 0 && (size_t)sys_ps > align) {
        align = (size_t)sys_ps;
    }
    return align;
}

static int dfm_tt_io_uring_env_enabled(void) {
    char env_buf[32];
    size_t env_sz = sizeof(env_buf);
    if (enif_getenv("DFM_TIERED_IO_URING", env_buf, &env_sz) != 0) {
        return 1; /* default: auto */
    }
    const char *p = env_buf;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '\0') return 1;
    if ((p[0] == '0' && (p[1] == '\0' || p[1] == ' ' || p[1] == '\t')) ||
        strcmp(p, "off") == 0 || strcmp(p, "OFF") == 0 ||
        strcmp(p, "false") == 0 || strcmp(p, "FALSE") == 0 ||
        strcmp(p, "no") == 0 || strcmp(p, "NO") == 0) {
        return 0;
    }
    return 1;
}

#ifdef DFM_TT_HAS_IO_URING
static inline int dfm_tt_sys_io_uring_setup(uint32_t entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int dfm_tt_sys_io_uring_enter(
    int fd,
    uint32_t to_submit,
    uint32_t min_complete,
    uint32_t flags
) {
    return (int)syscall(
        __NR_io_uring_enter,
        fd,
        to_submit,
        min_complete,
        flags,
        (void *)NULL,
        (size_t)0
    );
}

static void dfm_tt_uring_destroy(DfmTtIoUring *r) {
    if (r == NULL) return;
    if (r->sqes != NULL) {
        (void)munmap(r->sqes, r->sqes_mmap_sz);
        r->sqes = NULL;
    }
    if (r->cq_ptr != NULL && !r->single_mmap) {
        (void)munmap(r->cq_ptr, r->cq_mmap_sz);
    }
    r->cq_ptr = NULL;
    if (r->sq_ptr != NULL) {
        (void)munmap(r->sq_ptr, r->sq_mmap_sz);
        r->sq_ptr = NULL;
    }
    if (r->ring_fd >= 0) {
        (void)close(r->ring_fd);
        r->ring_fd = -1;
    }
    r->sq_head = NULL;
    r->sq_tail = NULL;
    r->sq_array = NULL;
    r->cq_head = NULL;
    r->cq_tail = NULL;
    r->cqes = NULL;
    r->sq_entries = 0u;
    r->sq_mask = 0u;
    r->cq_mask = 0u;
    r->sq_mmap_sz = 0u;
    r->cq_mmap_sz = 0u;
    r->sqes_mmap_sz = 0u;
    r->single_mmap = 0;
    r->active = 0;
}

static int dfm_tt_uring_init(DfmTtIoUring *r) {
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    int fd = dfm_tt_sys_io_uring_setup(DFM_TT_URING_ENTRIES, &p);
    if (fd < 0) {
        return 0;
    }
#ifdef FD_CLOEXEC
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
#endif
    if (p.sq_entries < DFM_TT_URING_MAX_BATCH || p.cq_entries < DFM_TT_URING_MAX_BATCH) {
        (void)close(fd);
        return 0;
    }

    size_t sring_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cring_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    int single_mmap = 0;
#ifdef IORING_FEAT_SINGLE_MMAP
    single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0u;
#endif
    if (single_mmap) {
        if (cring_sz > sring_sz) sring_sz = cring_sz;
        cring_sz = sring_sz;
    }

    void *sq_ptr = mmap(
        NULL, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING
    );
    if (sq_ptr == MAP_FAILED) {
        (void)close(fd);
        return 0;
    }

    void *cq_ptr = sq_ptr;
    if (!single_mmap) {
        cq_ptr = mmap(
            NULL, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING
        );
        if (cq_ptr == MAP_FAILED) {
            (void)munmap(sq_ptr, sring_sz);
            (void)close(fd);
            return 0;
        }
    }

    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    void *sqes_ptr = mmap(
        NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES
    );
    if (sqes_ptr == MAP_FAILED) {
        if (!single_mmap) (void)munmap(cq_ptr, cring_sz);
        (void)munmap(sq_ptr, sring_sz);
        (void)close(fd);
        return 0;
    }

    r->ring_fd = fd;
    r->sq_ptr = sq_ptr;
    r->sq_mmap_sz = sring_sz;
    r->cq_ptr = cq_ptr;
    r->cq_mmap_sz = cring_sz;
    r->single_mmap = single_mmap;
    r->sqes = (struct io_uring_sqe *)sqes_ptr;
    r->sqes_mmap_sz = sqes_sz;

    uint8_t *sq_base = (uint8_t *)sq_ptr;
    uint8_t *cq_base = (uint8_t *)cq_ptr;
    r->sq_head = (uint32_t *)(sq_base + p.sq_off.head);
    r->sq_tail = (uint32_t *)(sq_base + p.sq_off.tail);
    r->sq_array = (uint32_t *)(sq_base + p.sq_off.array);
    r->sq_mask = *(uint32_t *)(sq_base + p.sq_off.ring_mask);
    r->sq_entries = *(uint32_t *)(sq_base + p.sq_off.ring_entries);

    r->cq_head = (uint32_t *)(cq_base + p.cq_off.head);
    r->cq_tail = (uint32_t *)(cq_base + p.cq_off.tail);
    r->cq_mask = *(uint32_t *)(cq_base + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)(cq_base + p.cq_off.cqes);
    r->active = 1;
    return 1;
}

static int dfm_tt_uring_submit_raw(
    DfmTtIoUring *r,
    const int *fds,
    const uint64_t *offs,
    uint8_t *const *bufs,
    const uint32_t *lens,
    uint32_t n,
    int32_t *res_out
) {
    if (!r->active || n == 0u || n > DFM_TT_URING_MAX_BATCH) return -EINVAL;

    uint32_t sq_head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
    uint32_t sq_tail_start = *r->sq_tail;
    if ((sq_tail_start - sq_head) + n > r->sq_entries) {
        return -EBUSY;
    }

    uint32_t sq_tail = sq_tail_start;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t idx = sq_tail & r->sq_mask;
        struct io_uring_sqe *sqe = &r->sqes[idx];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = fds[k];
        sqe->off = offs[k];
        sqe->addr = (uint64_t)(uintptr_t)bufs[k];
        sqe->len = lens[k];
        sqe->user_data = (uint64_t)k;
        r->sq_array[idx] = idx;
        sq_tail++;
        res_out[k] = -EIO;
    }
    __atomic_store_n(r->sq_tail, sq_tail, __ATOMIC_RELEASE);

    uint32_t pending_submit = n;
    uint32_t reaped = 0u;
    while (reaped < n) {
        uint32_t need = n - reaped;
        int rc = dfm_tt_sys_io_uring_enter(
            r->ring_fd,
            pending_submit,
            need,
            IORING_ENTER_GETEVENTS
        );
        if (rc < 0) {
            int err = errno;
            uint32_t cur_sq_head = __atomic_load_n(r->sq_head, __ATOMIC_ACQUIRE);
            uint32_t unconsumed = sq_tail - cur_sq_head;
            if (unconsumed < pending_submit) {
                pending_submit = unconsumed;
            }
            if (err == EINTR || err == EAGAIN || err == EBUSY) {
                /* Reap any completed CQEs and retry wait. */
            } else if (pending_submit == n && reaped == 0u) {
                __atomic_store_n(r->sq_tail, sq_tail_start, __ATOMIC_RELEASE);
                return -err;
            } else {
                sched_yield();
            }
        } else {
            uint32_t submitted_now = (uint32_t)rc;
            if (submitted_now >= pending_submit) {
                pending_submit = 0u;
            } else {
                pending_submit -= submitted_now;
            }
        }

        uint32_t cq_head = *r->cq_head;
        uint32_t cq_tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (cq_head != cq_tail) {
            const struct io_uring_cqe *cqe = &r->cqes[cq_head & r->cq_mask];
            uint64_t ud = cqe->user_data;
            if (ud < (uint64_t)n) {
                res_out[ud] = cqe->res;
            }
            cq_head++;
            reaped++;
        }
        __atomic_store_n(r->cq_head, cq_head, __ATOMIC_RELEASE);
    }
    return 0;
}
#endif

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

static void dfm_tt_async_ticket_abort_remaining(DfmTtAsyncTicket *tk) {
    uint32_t claimed = atomic_exchange_explicit(&tk->next_chunk, tk->chunk_count, memory_order_acq_rel);
    if (claimed >= tk->chunk_count) return;
    uint32_t drop = tk->chunk_count - claimed;
    atomic_store_explicit(&tk->err_closed, 1, memory_order_relaxed);
    if (atomic_fetch_sub_explicit(&tk->left_io, drop, memory_order_acq_rel) == drop) {
        if (tk->event != NULL) {
            dfm_gpu_event_signal_internal(tk->event, tk->signal_val);
        }
    }
    if (atomic_fetch_sub_explicit(&tk->left_all, drop, memory_order_acq_rel) == drop) {
        int release_pool_ref = tk->pool_ref_held;
        pthread_mutex_lock(&tk->done_lock);
        atomic_store_explicit(&tk->done, 1, memory_order_release);
        pthread_cond_broadcast(&tk->done_cv);
        pthread_mutex_unlock(&tk->done_lock);
        if (release_pool_ref) {
            enif_release_resource(tk);
        }
    }
}

static void dfm_tt_io_pool_shutdown(DfmTieredTable *t) {
    DfmTtIoPool *p = &t->pool;
    uint32_t n_workers = 0u;
    if (p->sync_initialized) {
        pthread_mutex_lock(&p->lock);
        p->shutdown = 1;
        DfmTtAsyncTicket *aborted_head = p->async_head;
        p->async_head = NULL;
        p->async_tail = NULL;
        n_workers = p->num_workers;
        pthread_cond_broadcast(&p->work_cv);
        pthread_mutex_unlock(&p->lock);

        while (aborted_head != NULL) {
            DfmTtAsyncTicket *tk = aborted_head;
            aborted_head = tk->next_queued;
            tk->next_queued = NULL;
            dfm_tt_async_ticket_abort_remaining(tk);
        }

        if (p->threads != NULL) {
            for (uint32_t i = 0; i < n_workers; i++) {
                (void)pthread_join(p->threads[i], NULL);
            }
            free(p->threads);
            p->threads = NULL;
        }
        if (p->pf_ready != NULL) {
            for (uint32_t i = 0; i < n_workers; i++) {
                free(p->pf_ready[i].buf);
                p->pf_ready[i].buf = NULL;
            }
            free(p->pf_ready);
            p->pf_ready = NULL;
        }
        atomic_store_explicit(&p->pf_ready_count, 0u, memory_order_release);
        free(p->pf_ring);
        p->pf_ring = NULL;
        p->pf_head = 0u;
        p->pf_tail = 0u;
        p->pf_count = 0u;
        p->pf_queued_pages = 0u;
        free(p->worker_ctxs);
        p->worker_ctxs = NULL;
        p->num_workers = 0u;
        pthread_cond_destroy(&p->done_cv);
        pthread_cond_destroy(&p->work_cv);
        pthread_mutex_destroy(&p->lock);
        p->sync_initialized = 0;
    } else {
        free(p->threads);
        p->threads = NULL;
        free(p->worker_ctxs);
        p->worker_ctxs = NULL;
        free(p->pf_ring);
        p->pf_ring = NULL;
        free(p->pf_ready);
        p->pf_ready = NULL;
        p->num_workers = 0u;
    }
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
    free(t->bounce_pool);
    t->bounce_pool = NULL;
    t->bounce_pool_pages = 0u;
    free(t->coalesce_buf);
    t->coalesce_buf = NULL;
    t->coalesce_buf_pages = 0u;
#ifdef DFM_TT_HAS_IO_URING
    free(t->uring_frag_buf);
    t->uring_frag_buf = NULL;
    t->uring_frag_buf_pages = 0u;
#endif
    t->num_slabs = 0u;
    t->used_slots = 0u;
    t->live_slots = 0u;
    t->prot_slots = 0u;
    t->prob_slots = 0u;
    t->ht_mask = 0u;
    t->lru_head = -1;
    t->lru_tail = -1;
    t->prob_head = -1;
    t->prob_tail = -1;
    t->free_head = -1;
    atomic_store_explicit(&t->stat_cache_bytes, 0u, memory_order_release);
    atomic_store_explicit(&t->stat_protected_bytes, 0u, memory_order_release);
    atomic_store_explicit(&t->stat_probationary_bytes, 0u, memory_order_release);
}

static void dfm_tt_close_files_locked(DfmTieredTable *t) {
#ifdef DFM_TT_HAS_IO_URING
    dfm_tt_uring_destroy(&t->uring);
#endif
    atomic_store_explicit(&t->stat_io_uring_enabled, 0u, memory_order_release);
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
    atomic_store_explicit(&t->closing, 1, memory_order_release);
    if (t->lock_initialized) {
        pthread_mutex_lock(&t->lock);
        t->closed = 1;
        t->teardown_state = 1;
        pthread_mutex_unlock(&t->lock);

        dfm_tt_io_pool_shutdown(t);

        pthread_mutex_lock(&t->lock);
        dfm_tt_close_files_locked(t);
        dfm_tt_free_cache_locked(t);
        t->teardown_state = 2;
        pthread_mutex_unlock(&t->lock);

        pthread_cond_destroy(&t->close_cv);
        pthread_mutex_destroy(&t->lock);
        t->lock_initialized = 0;
    } else {
        dfm_tt_io_pool_shutdown(t);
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
#if defined(__linux__) && defined(O_DIRECT)
    int tried_direct = 0;
    if (nocache) {
        flags |= O_DIRECT;
        tried_direct = 1;
    }
#endif
    int fd = open(path, flags);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && tried_direct && errno == EINVAL) {
        flags &= ~O_DIRECT;
        fd = open(path, flags);
    }
#endif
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

static inline void dfm_tt_prob_unlink(DfmTieredTable *t, int32_t idx) {
    int32_t prev = t->nodes[idx].lru_prev;
    int32_t next = t->nodes[idx].lru_next;
    if (prev >= 0) {
        t->nodes[prev].lru_next = next;
    } else {
        t->prob_head = next;
    }
    if (next >= 0) {
        t->nodes[next].lru_prev = prev;
    } else {
        t->prob_tail = prev;
    }
    t->nodes[idx].lru_prev = -1;
    t->nodes[idx].lru_next = -1;
}

static inline void dfm_tt_prob_push_front(DfmTieredTable *t, int32_t idx) {
    t->nodes[idx].lru_prev = -1;
    t->nodes[idx].lru_next = t->prob_head;
    if (t->prob_head >= 0) {
        t->nodes[t->prob_head].lru_prev = idx;
    } else {
        t->prob_tail = idx;
    }
    t->prob_head = idx;
}

static inline void dfm_tt_update_cache_stats_locked(DfmTieredTable *t) {
    atomic_store_explicit(
        &t->stat_cache_bytes,
        (uint64_t)t->live_slots * (uint64_t)DFM_TT_PAGE_SIZE,
        memory_order_release
    );
    atomic_store_explicit(
        &t->stat_protected_bytes,
        (uint64_t)t->prot_slots * (uint64_t)DFM_TT_PAGE_SIZE,
        memory_order_release
    );
    atomic_store_explicit(
        &t->stat_probationary_bytes,
        (uint64_t)t->prob_slots * (uint64_t)DFM_TT_PAGE_SIZE,
        memory_order_release
    );
}

static DFM_TT_NOINLINE void dfm_tt_slru_touch_prob_locked(DfmTieredTable *t, int32_t idx) {
    uint32_t pseq = t->nodes[idx].prefetch_seq;
    if ((pseq & DFM_TT_NODE_BG_PREF_BIT) != 0u) {
        /* First demand read of a background-prefetched page stays in Probationary MRU. */
        t->nodes[idx].prefetch_seq = pseq & ~DFM_TT_NODE_BG_PREF_BIT;
        if (t->prob_head != idx) {
            dfm_tt_prob_unlink(t, idx);
            dfm_tt_prob_push_front(t, idx);
        }
        return;
    }

    /* Second+ demand access promotes from Probationary to Protected MRU. */
    dfm_tt_prob_unlink(t, idx);
    t->prob_slots--;

    if (t->prot_slots >= t->prot_max_slots && t->lru_tail >= 0) {
        int32_t dem = t->lru_tail;
        dfm_tt_lru_unlink(t, dem);
        t->prot_slots--;
        t->nodes[dem].prefetch_seq &= ~(DFM_TT_NODE_PROTECTED_BIT | DFM_TT_NODE_BG_PREF_BIT);
        dfm_tt_prob_push_front(t, dem);
        t->prob_slots++;
    }

    t->nodes[idx].prefetch_seq |= DFM_TT_NODE_PROTECTED_BIT;
    dfm_tt_lru_push_front(t, idx);
    t->prot_slots++;
    dfm_tt_update_cache_stats_locked(t);
}

static inline void dfm_tt_touch_first_consume_locked(DfmTieredTable *t, int32_t idx, uint32_t pseq) {
    t->nodes[idx].prefetch_seq = pseq & ~DFM_TT_PREFETCH_SEQ_MASK;
    if ((pseq & DFM_TT_NODE_PROTECTED_BIT) != 0u) {
        if (t->lru_head != idx) {
            dfm_tt_lru_unlink(t, idx);
            dfm_tt_lru_push_front(t, idx);
        }
    } else if (t->prob_head != idx) {
        dfm_tt_prob_unlink(t, idx);
        dfm_tt_prob_push_front(t, idx);
    }
}

static inline void dfm_tt_cache_touch_hit_locked(DfmTieredTable *t, int32_t idx) {
    if (DFM_TT_LIKELY((t->nodes[idx].prefetch_seq & DFM_TT_NODE_PROTECTED_BIT) != 0u)) {
        if (t->lru_head != idx) {
            dfm_tt_lru_unlink(t, idx);
            dfm_tt_lru_push_front(t, idx);
        }
        return;
    }
    dfm_tt_slru_touch_prob_locked(t, idx);
}

static inline void dfm_tt_insert_new_slot_locked(
    DfmTieredTable *t,
    int32_t slot,
    uint32_t fd_idx,
    uint64_t page_idx,
    uint32_t valid_bytes,
    uint32_t tag_seq,
    int is_bg_prefetch
) {
    t->nodes[slot].fd_idx = fd_idx;
    t->nodes[slot].valid_bytes = valid_bytes;
    t->nodes[slot].page_idx = page_idx;
    t->nodes[slot].lru_prev = -1;
    t->nodes[slot].lru_next = -1;
    t->nodes[slot].hash_slot = -1;
    if (t->eviction_policy == DFM_TT_POLICY_SLRU) {
        t->nodes[slot].prefetch_seq = (tag_seq & DFM_TT_PREFETCH_SEQ_MASK) |
            (is_bg_prefetch ? DFM_TT_NODE_BG_PREF_BIT : 0u);
        dfm_tt_ht_insert(t, slot);
        dfm_tt_prob_push_front(t, slot);
        t->prob_slots++;
    } else {
        t->nodes[slot].prefetch_seq = (tag_seq & DFM_TT_PREFETCH_SEQ_MASK) |
            DFM_TT_NODE_PROTECTED_BIT;
        dfm_tt_ht_insert(t, slot);
        dfm_tt_lru_push_front(t, slot);
        t->prot_slots++;
    }
    t->live_slots++;
}

static int32_t dfm_tt_acquire_lru_slot_locked(DfmTieredTable *t, int *evicted_out) {
    if (t->free_head >= 0) {
        int32_t slot = t->free_head;
        t->free_head = t->nodes[slot].lru_next;
        t->nodes[slot].lru_next = -1;
        return slot;
    }
    if (t->used_slots < t->max_slots) {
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
            t->used_slots++;
            return (int32_t)cand;
        }
    }
    if (t->prob_tail >= 0) {
        int32_t slot = t->prob_tail;
        dfm_tt_ht_remove(t, slot);
        dfm_tt_prob_unlink(t, slot);
        t->prob_slots--;
        t->live_slots--;
        if (evicted_out != NULL) *evicted_out = 1;
        return slot;
    }
    if (t->lru_tail >= 0) {
        int32_t slot = t->lru_tail;
        dfm_tt_ht_remove(t, slot);
        dfm_tt_lru_unlink(t, slot);
        t->prot_slots--;
        t->live_slots--;
        if (evicted_out != NULL) *evicted_out = 1;
        return slot;
    }
    return -1;
}

static void dfm_tt_commit_bg_page_locked(
    DfmTieredTable *t,
    uint32_t fd_idx,
    uint64_t page_idx,
    const uint8_t *buf,
    uint32_t valid_bytes
) {
    if (t->closed || t->max_slots == 0u) return;
    if (dfm_tt_ht_find(t, fd_idx, page_idx) >= 0) return;

    int evicted = 0;
    int32_t slot = dfm_tt_acquire_lru_slot_locked(t, &evicted);
    if (slot < 0) return;

    uint8_t *slot_mem = dfm_tt_slot_ptr(t, slot);
    memcpy(slot_mem, buf, (size_t)DFM_TT_PAGE_SIZE);
    dfm_tt_insert_new_slot_locked(t, slot, fd_idx, page_idx, valid_bytes, 0u, 1);
    dfm_tt_update_cache_stats_locked(t);
    atomic_fetch_add_explicit(&t->stat_prefetches, 1u, memory_order_relaxed);
}

static void dfm_tt_commit_bg_run_locked(
    DfmTieredTable *t,
    uint32_t fd_idx,
    uint64_t start_page_idx,
    uint32_t page_count,
    const uint8_t *buf,
    uint32_t last_valid_bytes
) {
    for (uint32_t j = 0u; j < page_count; j++) {
        uint32_t v = (j + 1u < page_count) ? (uint32_t)DFM_TT_PAGE_SIZE : last_valid_bytes;
        dfm_tt_commit_bg_page_locked(
            t,
            fd_idx,
            start_page_idx + (uint64_t)j,
            buf + (size_t)j * (size_t)DFM_TT_PAGE_SIZE,
            v
        );
    }
}

static DFM_TT_NOINLINE void dfm_tt_drain_pf_ready_locked(DfmTieredTable *t) {
    DfmTtIoPool *p = &t->pool;
    if (!p->sync_initialized || p->pf_ready == NULL) return;

    pthread_mutex_lock(&p->lock);
    uint32_t n = p->num_workers;
    for (uint32_t i = 0; i < n; i++) {
        if (p->pf_ready[i].valid) {
            DfmTtPfReady item = p->pf_ready[i];
            p->pf_ready[i].valid = 0;
            dfm_tt_commit_bg_run_locked(
                t, item.fd_idx, item.page_idx, item.page_count, item.buf, item.last_valid_bytes
            );
        }
    }
    atomic_store_explicit(&p->pf_ready_count, 0u, memory_order_release);
    pthread_mutex_unlock(&p->lock);
}

static int dfm_tt_ensure_aligned_buf(
    uint8_t **buf_io,
    uint32_t *cap_pages_io,
    uint32_t need_pages,
    size_t alloc_align
) {
    if (*buf_io != NULL && *cap_pages_io >= need_pages) {
        return 1;
    }
    uint32_t target_pages = (need_pages <= 1u) ? 1u : DFM_TT_COALESCE_MAX_PAGES;
    if (target_pages < need_pages) {
        target_pages = need_pages;
    }
    void *mem = NULL;
    size_t bytes = (size_t)target_pages * (size_t)DFM_TT_PAGE_SIZE;
    if (posix_memalign(&mem, alloc_align, bytes) != 0 || mem == NULL) {
        return 0;
    }
    free(*buf_io);
    *buf_io = (uint8_t *)mem;
    *cap_pages_io = target_pages;
    return 1;
}

static void dfm_tt_sort_page_keys(DfmTtPageKey *arr, uint32_t n) {
    if (n <= 1u) return;
    int sorted = 1;
    for (uint32_t i = 1u; i < n; i++) {
        if (arr[i].fd_idx < arr[i - 1u].fd_idx ||
            (arr[i].fd_idx == arr[i - 1u].fd_idx && arr[i].page_idx < arr[i - 1u].page_idx)) {
            sorted = 0;
            break;
        }
    }
    if (sorted) return;

    static const uint32_t gaps[5] = {57u, 23u, 10u, 4u, 1u};
    for (uint32_t gi = 0u; gi < 5u; gi++) {
        uint32_t gap = gaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; i++) {
            DfmTtPageKey tmp = arr[i];
            uint32_t j = i;
            while (j >= gap) {
                const DfmTtPageKey *prev = &arr[j - gap];
                if (prev->fd_idx < tmp.fd_idx ||
                    (prev->fd_idx == tmp.fd_idx && prev->page_idx <= tmp.page_idx)) {
                    break;
                }
                arr[j] = *prev;
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

static int dfm_tt_pread_pages(
    const DfmTtFile *f,
    uint64_t start_page_idx,
    uint32_t page_count,
    uint8_t *dst_aligned,
    uint32_t *out_last_valid_bytes,
    uint64_t *out_read_bytes,
    int *out_errno,
    int *out_eof
) {
    *out_last_valid_bytes = 0u;
    *out_read_bytes = 0u;
    *out_errno = 0;
    *out_eof = 0;

    uint64_t max_pg = (uint64_t)INT64_MAX >> DFM_TT_PAGE_SHIFT;
    if (page_count == 0u || start_page_idx > max_pg ||
        (uint64_t)(page_count - 1u) > max_pg - start_page_idx) {
        *out_errno = EOVERFLOW;
        return 0;
    }
    uint64_t aligned_off = start_page_idx << DFM_TT_PAGE_SHIFT;
    uint64_t last_page_off = (start_page_idx + (uint64_t)(page_count - 1u)) << DFM_TT_PAGE_SHIFT;
    if (last_page_off >= f->size) {
        *out_eof = 1;
        return 0;
    }

    size_t total_bytes = (size_t)page_count * (size_t)DFM_TT_PAGE_SIZE;
    uint64_t rem = f->size - aligned_off;
    size_t expect = (rem < (uint64_t)total_bytes) ? (size_t)rem : total_bytes;

    size_t got = 0u;
    while (got < expect) {
        uint64_t step_off = aligned_off + (uint64_t)got;
        size_t step_want = ((got & 4095u) == 0u) ? (total_bytes - got) : (expect - got);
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
        if ((uint64_t)n > (uint64_t)(total_bytes - got)) {
            got = total_bytes;
        } else {
            got += (size_t)n;
        }
    }
    if (got < total_bytes) {
        memset(dst_aligned + got, 0, total_bytes - got);
    }
    size_t clamped = (got > expect) ? expect : got;
    size_t prefix_bytes = (size_t)(page_count - 1u) * (size_t)DFM_TT_PAGE_SIZE;
    *out_last_valid_bytes = (uint32_t)(clamped - prefix_bytes);
    *out_read_bytes = (uint64_t)got;
    return 1;
}

static inline int dfm_tt_pread_page(
    const DfmTtFile *f,
    uint64_t page_idx,
    uint8_t *dst_aligned,
    uint32_t *out_valid_bytes,
    uint64_t *out_read_bytes,
    int *out_errno,
    int *out_eof
) {
    return dfm_tt_pread_pages(
        f, page_idx, 1u, dst_aligned, out_valid_bytes, out_read_bytes, out_errno, out_eof
    );
}

static inline int32_t dfm_tt_seen_find(
    const DfmTtSeenEntry *tbl,
    uint32_t mask,
    uint32_t fd_idx,
    uint64_t page_idx
) {
    uint32_t pos = (uint32_t)dfm_tt_hash_key(fd_idx, page_idx) & mask;
    for (;;) {
        int32_t v = tbl[pos].val;
        if (v < 0) return -1;
        if (tbl[pos].fd_idx == fd_idx && tbl[pos].page_idx == page_idx) {
            return v;
        }
        pos = (pos + 1u) & mask;
    }
}

static inline void dfm_tt_seen_insert(
    DfmTtSeenEntry *tbl,
    uint32_t mask,
    uint32_t fd_idx,
    uint64_t page_idx,
    int32_t val
) {
    uint32_t pos = (uint32_t)dfm_tt_hash_key(fd_idx, page_idx) & mask;
    while (tbl[pos].val >= 0) {
        pos = (pos + 1u) & mask;
    }
    tbl[pos].fd_idx = fd_idx;
    tbl[pos].page_idx = page_idx;
    tbl[pos].val = val;
}

static inline int dfm_tt_decode_row_idx(
    const DfmTtTableSpec *ts,
    const uint8_t *tok_idx_ptr,
    uint32_t h,
    uint32_t idx_dtype,
    size_t idx_elem_bytes,
    int zero_oob,
    uint64_t *out_row_idx
) {
    if (ts->rows == 0u) return 0;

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

    if (is_oob && zero_oob) return 0;
    *out_row_idx = row_idx;
    return 1;
}

static uint32_t dfm_tt_build_coalesced_tasks(
    const DfmTieredTable *t,
    const DfmTtPageKey *keys,
    uint32_t count,
    uint8_t **page_ptrs,
    DfmTtIoTask *tasks_out
) {
    uint32_t n_tasks = 0u;
    uint32_t i = 0u;
    while (i < count) {
        uint32_t fd_idx = keys[i].fd_idx;
        uint64_t start_pg = keys[i].page_idx;
        uint32_t run = 1u;
        while (i + run < count &&
               run < DFM_TT_COALESCE_MAX_PAGES &&
               keys[i + run].fd_idx == fd_idx &&
               keys[i + run].page_idx == start_pg + (uint64_t)run) {
            run++;
        }

        int contiguous_dst = 1;
        uint8_t *base = page_ptrs[i];
        for (uint32_t j = 1u; j < run; j++) {
            if (page_ptrs[i + j] != base + (size_t)j * (size_t)DFM_TT_PAGE_SIZE) {
                contiguous_dst = 0;
                break;
            }
        }

        const DfmTtFile *f = &t->files[fd_idx];
        DfmTtIoTask *tk = &tasks_out[n_tasks++];
        tk->fd = f->fd;
        tk->file_size = f->size;
        tk->page_idx = start_pg;
        tk->page_count = run;
        tk->run_start = i;
        tk->dst_direct = contiguous_dst ? base : NULL;
        tk->dst_pages = contiguous_dst ? NULL : &page_ptrs[i];
        tk->last_valid_bytes = 0u;
        tk->read_bytes = 0u;
        tk->err_errno = 0;
        tk->err_eof = 0;
        tk->ok = 0;
        i += run;
    }
    return n_tasks;
}

static void dfm_tt_exec_one_task(
    DfmTtIoTask *task,
    uint8_t **scratch_buf_io,
    uint32_t *scratch_pages_io,
    size_t alloc_align
) {
    DfmTtFile f;
    f.path = NULL;
    f.fd = task->fd;
    f.size = task->file_size;

    if (task->dst_direct != NULL) {
        task->ok = dfm_tt_pread_pages(
            &f,
            task->page_idx,
            task->page_count,
            task->dst_direct,
            &task->last_valid_bytes,
            &task->read_bytes,
            &task->err_errno,
            &task->err_eof
        );
        return;
    }

    if (dfm_tt_ensure_aligned_buf(scratch_buf_io, scratch_pages_io, task->page_count, alloc_align)) {
        uint8_t *buf = *scratch_buf_io;
        task->ok = dfm_tt_pread_pages(
            &f,
            task->page_idx,
            task->page_count,
            buf,
            &task->last_valid_bytes,
            &task->read_bytes,
            &task->err_errno,
            &task->err_eof
        );
        if (task->ok) {
            for (uint32_t j = 0u; j < task->page_count; j++) {
                memcpy(
                    task->dst_pages[j],
                    buf + (size_t)j * (size_t)DFM_TT_PAGE_SIZE,
                    (size_t)DFM_TT_PAGE_SIZE
                );
            }
        }
        return;
    }

    /* OOM fallback: read each page directly into its destination slot. */
    uint64_t total_read = 0u;
    uint32_t last_valid = 0u;
    for (uint32_t j = 0u; j < task->page_count; j++) {
        uint32_t v = 0u;
        uint64_t rb = 0u;
        if (!dfm_tt_pread_page(
                &f,
                task->page_idx + (uint64_t)j,
                task->dst_pages[j],
                &v,
                &rb,
                &task->err_errno,
                &task->err_eof)) {
            task->ok = 0;
            return;
        }
        total_read += rb;
        last_valid = v;
    }
    task->last_valid_bytes = last_valid;
    task->read_bytes = total_read;
    task->ok = 1;
}

#ifdef DFM_TT_HAS_IO_URING
static int dfm_tt_uring_exec_tasks_locked(
    DfmTieredTable *t,
    DfmTtIoTask *tasks,
    uint32_t count,
    uint32_t *out_done_idx
) {
    uint32_t idx = 0u;
    uint64_t uring_reads = 0u;
    const uint64_t max_pg = (uint64_t)INT64_MAX >> DFM_TT_PAGE_SHIFT;

    while (idx < count && t->uring.active) {
        int fds[DFM_TT_URING_MAX_BATCH];
        uint64_t offs[DFM_TT_URING_MAX_BATCH];
        uint8_t *bufs[DFM_TT_URING_MAX_BATCH];
        uint32_t lens[DFM_TT_URING_MAX_BATCH];
        uint32_t task_map[DFM_TT_URING_MAX_BATCH];
        uint8_t is_frag[DFM_TT_URING_MAX_BATCH];
        int32_t res[DFM_TT_URING_MAX_BATCH];

        uint32_t batch_n = 0u;
        uint32_t frag_used_pages = 0u;

        while (idx < count && batch_n < DFM_TT_URING_MAX_BATCH) {
            DfmTtIoTask *tk = &tasks[idx];
            if (tk->page_count == 0u || tk->page_idx > max_pg ||
                (uint64_t)(tk->page_count - 1u) > max_pg - tk->page_idx) {
                tk->err_errno = EOVERFLOW;
                tk->ok = 0;
                idx++;
                continue;
            }
            uint64_t last_off = (tk->page_idx + (uint64_t)(tk->page_count - 1u)) << DFM_TT_PAGE_SHIFT;
            if (last_off >= tk->file_size) {
                tk->err_eof = 1;
                tk->ok = 0;
                idx++;
                continue;
            }

            uint8_t *dst_buf = tk->dst_direct;
            uint8_t frag = 0u;
            if (dst_buf == NULL) {
                if (frag_used_pages + tk->page_count > DFM_TT_URING_FRAG_BUF_PAGES) {
                    if (batch_n > 0u) break;
                    /* Single task larger than frag staging cap: run directly via pread helper. */
                    dfm_tt_exec_one_task(
                        tk, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                    );
                    idx++;
                    continue;
                }
                uint32_t need_frag = frag_used_pages + tk->page_count;
                if (t->uring_frag_buf == NULL || t->uring_frag_buf_pages < need_frag) {
                    uint32_t target_pages = DFM_TT_URING_FRAG_BUF_PAGES;
                    if (target_pages < need_frag) target_pages = need_frag;
                    void *mem = NULL;
                    size_t bytes = (size_t)target_pages * (size_t)DFM_TT_PAGE_SIZE;
                    if (posix_memalign(&mem, t->alloc_align, bytes) != 0 || mem == NULL) {
                        if (batch_n > 0u) break;
                        dfm_tt_exec_one_task(
                            tk, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                        );
                        idx++;
                        continue;
                    }
                    free(t->uring_frag_buf);
                    t->uring_frag_buf = (uint8_t *)mem;
                    t->uring_frag_buf_pages = target_pages;
                }
                dst_buf = t->uring_frag_buf + (size_t)frag_used_pages * (size_t)DFM_TT_PAGE_SIZE;
                frag_used_pages += tk->page_count;
                frag = 1u;
            }

            fds[batch_n] = tk->fd;
            offs[batch_n] = tk->page_idx << DFM_TT_PAGE_SHIFT;
            bufs[batch_n] = dst_buf;
            lens[batch_n] = (uint32_t)((size_t)tk->page_count * (size_t)DFM_TT_PAGE_SIZE);
            task_map[batch_n] = idx;
            is_frag[batch_n] = frag;
            batch_n++;
            idx++;
        }

        if (batch_n == 0u) continue;

        int submit_rc = dfm_tt_uring_submit_raw(&t->uring, fds, offs, bufs, lens, batch_n, res);
        if (submit_rc < 0) {
            t->uring.active = 0;
            atomic_store_explicit(&t->stat_io_uring_enabled, 0u, memory_order_release);
            for (uint32_t k = 0u; k < batch_n; k++) {
                dfm_tt_exec_one_task(
                    &tasks[task_map[k]], &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                );
            }
            break;
        }

        for (uint32_t k = 0u; k < batch_n; k++) {
            DfmTtIoTask *tk = &tasks[task_map[k]];
            int32_t r = res[k];
            if (r < 0) {
                int err = -r;
                if (err == EINVAL || err == ENOSYS || err == EOPNOTSUPP) {
                    t->uring.active = 0;
                    atomic_store_explicit(&t->stat_io_uring_enabled, 0u, memory_order_release);
                    dfm_tt_exec_one_task(
                        tk, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                    );
                } else if (err == EAGAIN || err == EINTR) {
                    dfm_tt_exec_one_task(
                        tk, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                    );
                } else {
                    tk->err_errno = err;
                    tk->ok = 0;
                }
                continue;
            }

            size_t total_bytes = (size_t)tk->page_count * (size_t)DFM_TT_PAGE_SIZE;
            uint64_t rem = tk->file_size - (tk->page_idx << DFM_TT_PAGE_SHIFT);
            size_t expect = (rem < (uint64_t)total_bytes) ? (size_t)rem : total_bytes;
            size_t got = (size_t)r;

            if (got == 0u) {
                tk->err_eof = 1;
                tk->ok = 0;
                continue;
            }
            if (got < expect) {
                /* Short read fallback via aligned pread retry loop. */
                dfm_tt_exec_one_task(
                    tk, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
                );
                continue;
            }
            if (got > total_bytes) got = total_bytes;
            if (got < total_bytes) {
                memset(bufs[k] + got, 0, total_bytes - got);
            }
            size_t clamped = (got > expect) ? expect : got;
            size_t prefix_bytes = (size_t)(tk->page_count - 1u) * (size_t)DFM_TT_PAGE_SIZE;
            tk->last_valid_bytes = (uint32_t)(clamped - prefix_bytes);
            tk->read_bytes = (uint64_t)got;
            tk->ok = 1;
            if (is_frag[k]) {
                for (uint32_t j = 0u; j < tk->page_count; j++) {
                    memcpy(
                        tk->dst_pages[j],
                        bufs[k] + (size_t)j * (size_t)DFM_TT_PAGE_SIZE,
                        (size_t)DFM_TT_PAGE_SIZE
                    );
                }
            }
            uring_reads++;
        }
    }

    if (uring_reads > 0u) {
        atomic_fetch_add_explicit(&t->stat_io_uring_reads, uring_reads, memory_order_relaxed);
    }
    *out_done_idx = idx;
    return (idx >= count);
}
#endif

static void dfm_tt_run_io_tasks(
    DfmTtIoTask *tasks,
    uint32_t count,
    _Atomic uint32_t *next_idx,
    uint8_t **scratch_buf_io,
    uint32_t *scratch_pages_io,
    size_t alloc_align
) {
    for (;;) {
        uint32_t i = atomic_fetch_add_explicit(next_idx, 1u, memory_order_relaxed);
        if (i >= count) break;
        dfm_tt_exec_one_task(&tasks[i], scratch_buf_io, scratch_pages_io, alloc_align);
    }
}

static int dfm_tt_trylock_table_for_bg(DfmTieredTable *t) {
    DfmTtIoPool *p = &t->pool;
    for (int attempt = 0; attempt < 64; attempt++) {
        if (atomic_load_explicit(&p->sync_waiting, memory_order_acquire) != 0 ||
            atomic_load_explicit(&t->closing, memory_order_acquire) != 0) {
            return 0;
        }
        if (pthread_mutex_trylock(&t->lock) == 0) {
            return 1;
        }
        if (attempt < 32) {
            sched_yield();
        } else {
            struct timespec ts;
            ts.tv_sec = 0;
            ts.tv_nsec = 50000;
            (void)nanosleep(&ts, NULL);
        }
    }
    return 0;
}

static void dfm_tt_exec_direct_chunk(
    DfmTieredTable *t,
    DfmTtAsyncTicket *tk,
    const DfmTtDirectChunk *ck,
    uint8_t **io_buf_io,
    uint32_t *io_buf_pages_io,
    size_t alloc_align
) {
    int read_ok = 0;
    int direct = 0;
    uint32_t last_valid = 0u;

    if (atomic_load_explicit(&t->closing, memory_order_acquire) != 0) {
        atomic_store_explicit(&tk->err_closed, 1, memory_order_relaxed);
    } else {
        uint64_t aligned_off = ck->start_page << DFM_TT_PAGE_SHIFT;
        size_t want = (size_t)ck->page_count * (size_t)DFM_TT_PAGE_SIZE;
        uint64_t rem_file = (aligned_off < ck->file_size) ? (ck->file_size - aligned_off) : 0u;
        size_t expect = (rem_file < (uint64_t)want) ? (size_t)rem_file : want;

        direct = (((uintptr_t)ck->dst & (uintptr_t)DFM_TT_PAGE_MASK) == 0u &&
                  ck->head_skip == 0u &&
                  ck->copy_len == (uint64_t)want &&
                  expect == want);

        DfmTtFile f;
        f.path = NULL;
        f.fd = ck->fd;
        f.size = ck->file_size;
        uint64_t read_b = 0u;
        int io_err = 0;
        int io_eof = 0;

        if (direct) {
            read_ok = dfm_tt_pread_pages(
                &f, ck->start_page, ck->page_count, ck->dst,
                &last_valid, &read_b, &io_err, &io_eof
            );
        } else if (dfm_tt_ensure_aligned_buf(io_buf_io, io_buf_pages_io, ck->page_count, alloc_align)) {
            read_ok = dfm_tt_pread_pages(
                &f, ck->start_page, ck->page_count, *io_buf_io,
                &last_valid, &read_b, &io_err, &io_eof
            );
            if (read_ok) {
                uint64_t chunk_valid =
                    (uint64_t)(ck->page_count - 1u) * (uint64_t)DFM_TT_PAGE_SIZE + (uint64_t)last_valid;
                if ((uint64_t)ck->head_skip + ck->copy_len > chunk_valid) {
                    read_ok = 0;
                    io_eof = 1;
                } else if (ck->copy_len > 0u) {
                    memcpy(ck->dst, *io_buf_io + ck->head_skip, (size_t)ck->copy_len);
                }
            }
        } else {
            io_err = ENOMEM;
        }

        if (read_b > 0u) {
            atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&t->stat_misses, (uint64_t)ck->page_count, memory_order_relaxed);
        if (!read_ok) {
            if (io_eof) {
                atomic_store_explicit(&tk->err_eof, 1, memory_order_relaxed);
            } else if (io_err != 0) {
                int expected = 0;
                atomic_compare_exchange_strong_explicit(
                    &tk->err_errno, &expected, io_err, memory_order_relaxed, memory_order_relaxed
                );
            }
        }
    }

    /* For zero-copy direct reads, commit to SLRU before signaling so dst is untouched afterward. */
    if (direct && read_ok && t->max_slots > 0u &&
        atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
        if (pthread_mutex_trylock(&t->lock) == 0) {
            dfm_tt_commit_bg_run_locked(
                t, ck->fd_idx, ck->start_page, ck->page_count, ck->dst, last_valid
            );
            pthread_mutex_unlock(&t->lock);
        }
    }

    /* Signal GPU shared event immediately once the last I/O chunk finishes copying to unified memory. */
    if (atomic_fetch_sub_explicit(&tk->left_io, 1u, memory_order_acq_rel) == 1u) {
        if (tk->event != NULL) {
            dfm_gpu_event_signal_internal(tk->event, tk->signal_val);
        }
    }

    /* Best-effort off-critical-path SLRU cache population from worker-private aligned buffer. */
    if (!direct && read_ok && t->max_slots > 0u &&
        atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
        if (pthread_mutex_trylock(&t->lock) == 0) {
            dfm_tt_commit_bg_run_locked(
                t, ck->fd_idx, ck->start_page, ck->page_count, *io_buf_io, last_valid
            );
            pthread_mutex_unlock(&t->lock);
        }
    }

    if (atomic_fetch_sub_explicit(&tk->left_all, 1u, memory_order_acq_rel) == 1u) {
        int release_pool_ref = tk->pool_ref_held;
        pthread_mutex_lock(&tk->done_lock);
        atomic_store_explicit(&tk->done, 1, memory_order_release);
        pthread_cond_broadcast(&tk->done_cv);
        pthread_mutex_unlock(&tk->done_lock);
        if (release_pool_ref) {
            enif_release_resource(tk);
        }
    }
}

static void *dfm_tt_io_worker_main(void *arg) {
    DfmTtWorkerCtx *wctx = (DfmTtWorkerCtx *)arg;
    DfmTieredTable *t = wctx->owner;
    uint32_t worker_idx = wctx->worker_idx;
    DfmTtIoPool *p = &t->pool;
    size_t alloc_align = t->alloc_align;

    uint8_t *io_buf = NULL;
    uint32_t io_buf_pages = 0u;
    uint64_t seen_gen = 0u;
#ifdef DFM_TT_HAS_IO_URING
    DfmTtIoUring w_ring;
    memset(&w_ring, 0, sizeof(w_ring));
    w_ring.ring_fd = -1;
    int w_ring_probed = 0;
#endif

    pthread_mutex_lock(&p->lock);
    for (;;) {
        /* If holding an uncommitted ready run, try to flush it before popping more work. */
        if (!p->shutdown &&
            p->generation == seen_gen &&
            p->pf_ready != NULL &&
            p->pf_ready[worker_idx].valid &&
            atomic_load_explicit(&p->sync_waiting, memory_order_acquire) == 0 &&
            atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
            DfmTtPfReady item = p->pf_ready[worker_idx];
            p->pf_ready[worker_idx].valid = 0;
            uint32_t prev_rc = atomic_load_explicit(&p->pf_ready_count, memory_order_relaxed);
            if (prev_rc > 0u) {
                atomic_fetch_sub_explicit(&p->pf_ready_count, 1u, memory_order_release);
            }
            uint8_t *swap_buf = io_buf;
            uint32_t swap_pages = io_buf_pages;
            io_buf = item.buf;
            io_buf_pages = item.buf_pages;
            p->pf_ready[worker_idx].buf = swap_buf;
            p->pf_ready[worker_idx].buf_pages = swap_pages;
            pthread_mutex_unlock(&p->lock);

            int flushed = 0;
            if (dfm_tt_trylock_table_for_bg(t)) {
                dfm_tt_commit_bg_run_locked(
                    t, item.fd_idx, item.page_idx, item.page_count, io_buf, item.last_valid_bytes
                );
                pthread_mutex_unlock(&t->lock);
                flushed = 1;
            }

            pthread_mutex_lock(&p->lock);
            if (!flushed && !p->shutdown && p->pf_ready != NULL &&
                atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
                uint8_t *back_buf = p->pf_ready[worker_idx].buf;
                uint32_t back_pages = p->pf_ready[worker_idx].buf_pages;
                p->pf_ready[worker_idx].buf = io_buf;
                p->pf_ready[worker_idx].buf_pages = io_buf_pages;
                io_buf = back_buf;
                io_buf_pages = back_pages;
                p->pf_ready[worker_idx].fd_idx = item.fd_idx;
                p->pf_ready[worker_idx].page_idx = item.page_idx;
                p->pf_ready[worker_idx].page_count = item.page_count;
                p->pf_ready[worker_idx].last_valid_bytes = item.last_valid_bytes;
                p->pf_ready[worker_idx].read_bytes = item.read_bytes;
                p->pf_ready[worker_idx].valid = 1;
                atomic_fetch_add_explicit(&p->pf_ready_count, 1u, memory_order_release);
            }
            if (flushed) continue;
        }

        while (!p->shutdown &&
               p->generation == seen_gen &&
               p->async_head == NULL &&
               (p->pf_count == 0u ||
                atomic_load_explicit(&p->sync_waiting, memory_order_acquire) != 0)) {
            pthread_cond_wait(&p->work_cv, &p->lock);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->lock);
#ifdef DFM_TT_HAS_IO_URING
            dfm_tt_uring_destroy(&w_ring);
#endif
            free(io_buf);
            return NULL;
        }

        if (p->generation != seen_gen) {
            seen_gen = p->generation;
            DfmTtIoTask *tasks = p->tasks;
            uint32_t count = p->task_count;
            pthread_mutex_unlock(&p->lock);

            dfm_tt_run_io_tasks(tasks, count, &p->next_idx, &io_buf, &io_buf_pages, alloc_align);

            pthread_mutex_lock(&p->lock);
            p->done_workers++;
            if (p->done_workers == p->num_workers) {
                pthread_cond_signal(&p->done_cv);
            }
            continue;
        }

        if (p->async_head != NULL) {
            DfmTtAsyncTicket *tk = p->async_head;
            uint32_t ci = atomic_fetch_add_explicit(&tk->next_chunk, 1u, memory_order_relaxed);
            if (ci + 1u >= tk->chunk_count) {
                p->async_head = tk->next_queued;
                if (p->async_head == NULL) p->async_tail = NULL;
                tk->next_queued = NULL;
            }
            pthread_mutex_unlock(&p->lock);

            if (ci < tk->chunk_count) {
                dfm_tt_exec_direct_chunk(t, tk, &tk->chunks[ci], &io_buf, &io_buf_pages, alloc_align);
            }

            pthread_mutex_lock(&p->lock);
            continue;
        }

        DfmTtPfReq req = p->pf_ring[p->pf_head];
        p->pf_head = (p->pf_head + 1u) & DFM_TT_PF_QUEUE_MASK;
        p->pf_count--;
        if (p->pf_queued_pages >= req.page_count) {
            p->pf_queued_pages -= req.page_count;
        } else {
            p->pf_queued_pages = 0u;
        }
#ifdef DFM_TT_HAS_IO_URING
        if (t->io_uring_pref && p->pf_count > 0u) {
            DfmTtPfReq batch[DFM_TT_URING_MAX_BATCH];
            uint32_t batch_n = 1u;
            uint32_t batch_pages = req.page_count;
            batch[0] = req;
            while (batch_n < DFM_TT_URING_MAX_BATCH && p->pf_count > 0u) {
                const DfmTtPfReq *next_req = &p->pf_ring[p->pf_head];
                if (batch_pages + next_req->page_count > DFM_TT_URING_BG_MAX_PAGES) {
                    break;
                }
                batch[batch_n++] = *next_req;
                batch_pages += next_req->page_count;
                p->pf_head = (p->pf_head + 1u) & DFM_TT_PF_QUEUE_MASK;
                p->pf_count--;
                if (p->pf_queued_pages >= next_req->page_count) {
                    p->pf_queued_pages -= next_req->page_count;
                } else {
                    p->pf_queued_pages = 0u;
                }
            }
            pthread_mutex_unlock(&p->lock);

            if (atomic_load_explicit(&t->closing, memory_order_acquire) != 0) {
                pthread_mutex_lock(&p->lock);
                continue;
            }

            if (!w_ring_probed) {
                w_ring_probed = 1;
                (void)dfm_tt_uring_init(&w_ring);
            }

            if (w_ring.active &&
                dfm_tt_ensure_aligned_buf(&io_buf, &io_buf_pages, batch_pages, alloc_align)) {
                int fds[DFM_TT_URING_MAX_BATCH];
                uint64_t offs[DFM_TT_URING_MAX_BATCH];
                uint8_t *bufs[DFM_TT_URING_MAX_BATCH];
                uint32_t lens[DFM_TT_URING_MAX_BATCH];
                int32_t res[DFM_TT_URING_MAX_BATCH];
                uint32_t ok_flags[DFM_TT_URING_MAX_BATCH];
                uint32_t last_valids[DFM_TT_URING_MAX_BATCH];
                uint64_t read_bs[DFM_TT_URING_MAX_BATCH];

                uint32_t pg_off = 0u;
                for (uint32_t bi = 0u; bi < batch_n; bi++) {
                    fds[bi] = batch[bi].fd;
                    offs[bi] = batch[bi].page_idx << DFM_TT_PAGE_SHIFT;
                    bufs[bi] = io_buf + (size_t)pg_off * (size_t)DFM_TT_PAGE_SIZE;
                    lens[bi] = (uint32_t)((size_t)batch[bi].page_count * (size_t)DFM_TT_PAGE_SIZE);
                    ok_flags[bi] = 0u;
                    last_valids[bi] = 0u;
                    read_bs[bi] = 0u;
                    pg_off += batch[bi].page_count;
                }

                uint64_t total_read_b = 0u;
                uint64_t uring_ok = 0u;
                int s_rc = dfm_tt_uring_submit_raw(&w_ring, fds, offs, bufs, lens, batch_n, res);
                if (s_rc < 0) {
                    dfm_tt_uring_destroy(&w_ring);
                    for (uint32_t bi = 0u; bi < batch_n; bi++) {
                        DfmTtFile f = { NULL, batch[bi].fd, batch[bi].file_size };
                        int io_err = 0, io_eof = 0;
                        if (dfm_tt_pread_pages(
                                &f, batch[bi].page_idx, batch[bi].page_count, bufs[bi],
                                &last_valids[bi], &read_bs[bi], &io_err, &io_eof)) {
                            ok_flags[bi] = 1u;
                            total_read_b += read_bs[bi];
                        }
                    }
                } else {
                    for (uint32_t bi = 0u; bi < batch_n; bi++) {
                        size_t total_b = (size_t)lens[bi];
                        uint64_t rem = (batch[bi].file_size > offs[bi]) ? (batch[bi].file_size - offs[bi]) : 0u;
                        size_t expect = (rem < (uint64_t)total_b) ? (size_t)rem : total_b;
                        if (res[bi] > 0 && (size_t)res[bi] >= expect && expect > 0u) {
                            size_t got = (size_t)res[bi];
                            if (got > total_b) got = total_b;
                            if (got < total_b) memset(bufs[bi] + got, 0, total_b - got);
                            size_t clamped = (got > expect) ? expect : got;
                            size_t prefix = (size_t)(batch[bi].page_count - 1u) * (size_t)DFM_TT_PAGE_SIZE;
                            last_valids[bi] = (uint32_t)(clamped - prefix);
                            read_bs[bi] = (uint64_t)got;
                            ok_flags[bi] = 1u;
                            total_read_b += (uint64_t)got;
                            uring_ok++;
                        } else {
                            if (res[bi] == -EINVAL || res[bi] == -ENOSYS || res[bi] == -EOPNOTSUPP) {
                                dfm_tt_uring_destroy(&w_ring);
                            }
                            DfmTtFile f = { NULL, batch[bi].fd, batch[bi].file_size };
                            int io_err = 0, io_eof = 0;
                            if (dfm_tt_pread_pages(
                                    &f, batch[bi].page_idx, batch[bi].page_count, bufs[bi],
                                    &last_valids[bi], &read_bs[bi], &io_err, &io_eof)) {
                                ok_flags[bi] = 1u;
                                total_read_b += read_bs[bi];
                            }
                        }
                    }
                }

                if (total_read_b > 0u) {
                    atomic_fetch_add_explicit(&t->stat_disk_read_bytes, total_read_b, memory_order_relaxed);
                }
                if (uring_ok > 0u) {
                    atomic_fetch_add_explicit(&t->stat_io_uring_reads, uring_ok, memory_order_relaxed);
                }

                if (atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
                    if (dfm_tt_trylock_table_for_bg(t)) {
                        for (uint32_t bi = 0u; bi < batch_n; bi++) {
                            if (ok_flags[bi]) {
                                dfm_tt_commit_bg_run_locked(
                                    t, batch[bi].fd_idx, batch[bi].page_idx,
                                    batch[bi].page_count, bufs[bi], last_valids[bi]
                                );
                            }
                        }
                        pthread_mutex_unlock(&t->lock);
                    } else if (ok_flags[0] && atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
                        pthread_mutex_lock(&p->lock);
                        if (!p->shutdown && p->pf_ready != NULL) {
                            uint8_t *tmp_buf = p->pf_ready[worker_idx].buf;
                            uint32_t tmp_pages = p->pf_ready[worker_idx].buf_pages;
                            p->pf_ready[worker_idx].buf = io_buf;
                            p->pf_ready[worker_idx].buf_pages = io_buf_pages;
                            io_buf = tmp_buf;
                            io_buf_pages = tmp_pages;
                            p->pf_ready[worker_idx].fd_idx = batch[0].fd_idx;
                            p->pf_ready[worker_idx].page_idx = batch[0].page_idx;
                            p->pf_ready[worker_idx].page_count = batch[0].page_count;
                            p->pf_ready[worker_idx].last_valid_bytes = last_valids[0];
                            p->pf_ready[worker_idx].read_bytes = read_bs[0];
                            if (!p->pf_ready[worker_idx].valid) {
                                p->pf_ready[worker_idx].valid = 1;
                                atomic_fetch_add_explicit(&p->pf_ready_count, 1u, memory_order_release);
                            }
                        }
                        for (uint32_t bi = 1u; bi < batch_n; bi++) {
                            if (!p->shutdown &&
                                p->pf_count < DFM_TT_PF_QUEUE_CAP &&
                                p->pf_queued_pages + batch[bi].page_count <= DFM_TT_PF_QUEUE_CAP) {
                                p->pf_ring[p->pf_tail] = batch[bi];
                                p->pf_tail = (p->pf_tail + 1u) & DFM_TT_PF_QUEUE_MASK;
                                p->pf_count++;
                                p->pf_queued_pages += batch[bi].page_count;
                            }
                        }
                        continue;
                    }
                }
            } else {
                for (uint32_t bi = 0u; bi < batch_n; bi++) {
                    if (atomic_load_explicit(&t->closing, memory_order_acquire) != 0) break;
                    if (!dfm_tt_ensure_aligned_buf(&io_buf, &io_buf_pages, batch[bi].page_count, alloc_align)) {
                        continue;
                    }
                    DfmTtFile f = { NULL, batch[bi].fd, batch[bi].file_size };
                    uint32_t last_valid = 0u;
                    uint64_t read_b = 0u;
                    int io_err = 0, io_eof = 0;
                    if (dfm_tt_pread_pages(
                            &f, batch[bi].page_idx, batch[bi].page_count, io_buf,
                            &last_valid, &read_b, &io_err, &io_eof)) {
                        if (read_b > 0u) {
                            atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
                        }
                        if (atomic_load_explicit(&t->closing, memory_order_acquire) == 0 &&
                            dfm_tt_trylock_table_for_bg(t)) {
                            dfm_tt_commit_bg_run_locked(
                                t, batch[bi].fd_idx, batch[bi].page_idx,
                                batch[bi].page_count, io_buf, last_valid
                            );
                            pthread_mutex_unlock(&t->lock);
                        }
                    }
                }
            }

            pthread_mutex_lock(&p->lock);
            continue;
        }
#endif
        pthread_mutex_unlock(&p->lock);

        if (atomic_load_explicit(&t->closing, memory_order_acquire) != 0) {
            pthread_mutex_lock(&p->lock);
            continue;
        }

        if (dfm_tt_ensure_aligned_buf(&io_buf, &io_buf_pages, req.page_count, alloc_align)) {
            DfmTtFile f;
            f.path = NULL;
            f.fd = req.fd;
            f.size = req.file_size;
            uint32_t last_valid = 0u;
            uint64_t read_b = 0u;
            int io_err = 0;
            int io_eof = 0;
            if (dfm_tt_pread_pages(
                    &f, req.page_idx, req.page_count, io_buf, &last_valid, &read_b, &io_err, &io_eof)) {
                if (read_b > 0u) {
                    atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
                }
                if (atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
                    int committed = 0;
                    if (dfm_tt_trylock_table_for_bg(t)) {
                        dfm_tt_commit_bg_run_locked(
                            t, req.fd_idx, req.page_idx, req.page_count, io_buf, last_valid
                        );
                        pthread_mutex_unlock(&t->lock);
                        committed = 1;
                    }
                    if (!committed && atomic_load_explicit(&t->closing, memory_order_acquire) == 0) {
                        pthread_mutex_lock(&p->lock);
                        if (!p->shutdown && p->pf_ready != NULL) {
                            uint8_t *tmp_buf = p->pf_ready[worker_idx].buf;
                            uint32_t tmp_pages = p->pf_ready[worker_idx].buf_pages;
                            p->pf_ready[worker_idx].buf = io_buf;
                            p->pf_ready[worker_idx].buf_pages = io_buf_pages;
                            io_buf = tmp_buf;
                            io_buf_pages = tmp_pages;
                            p->pf_ready[worker_idx].fd_idx = req.fd_idx;
                            p->pf_ready[worker_idx].page_idx = req.page_idx;
                            p->pf_ready[worker_idx].page_count = req.page_count;
                            p->pf_ready[worker_idx].last_valid_bytes = last_valid;
                            p->pf_ready[worker_idx].read_bytes = read_b;
                            if (!p->pf_ready[worker_idx].valid) {
                                p->pf_ready[worker_idx].valid = 1;
                                atomic_fetch_add_explicit(&p->pf_ready_count, 1u, memory_order_release);
                            }
                        }
                        continue;
                    }
                }
            }
        }

        pthread_mutex_lock(&p->lock);
    }
}

static void dfm_tt_io_pool_ensure_locked(DfmTieredTable *t, int for_prefetch) {
    DfmTtIoPool *p = &t->pool;
    if (p->init_attempted) return;
    if (!for_prefetch && t->io_threads <= 1u) return;
    p->init_attempted = 1;

    uint32_t want_workers = (t->io_threads > 1u) ? (t->io_threads - 1u) : 1u;
    if (want_workers == 0u) return;

    if (pthread_mutex_init(&p->lock, NULL) != 0) return;
    if (pthread_cond_init(&p->work_cv, NULL) != 0) {
        pthread_mutex_destroy(&p->lock);
        return;
    }
    if (pthread_cond_init(&p->done_cv, NULL) != 0) {
        pthread_cond_destroy(&p->work_cv);
        pthread_mutex_destroy(&p->lock);
        return;
    }
    p->sync_initialized = 1;

    p->threads = (pthread_t *)calloc((size_t)want_workers, sizeof(pthread_t));
    p->worker_ctxs = (DfmTtWorkerCtx *)calloc((size_t)want_workers, sizeof(DfmTtWorkerCtx));
    p->pf_ready = (DfmTtPfReady *)calloc((size_t)want_workers, sizeof(DfmTtPfReady));
    if (!p->threads || !p->worker_ctxs || !p->pf_ready) {
        dfm_tt_io_pool_shutdown(t);
        return;
    }

    p->shutdown = 0;
    p->tasks = NULL;
    p->task_count = 0u;
    p->generation = 0u;
    atomic_init(&p->next_idx, 0u);
    p->done_workers = 0u;
    atomic_init(&p->sync_waiting, 0);
    atomic_init(&p->pf_ready_count, 0u);

    uint32_t spawned = 0u;
    pthread_mutex_lock(&p->lock);
    for (uint32_t i = 0; i < want_workers; i++) {
        p->worker_ctxs[i].owner = t;
        p->worker_ctxs[i].worker_idx = i;
        if (pthread_create(&p->threads[i], NULL, dfm_tt_io_worker_main, &p->worker_ctxs[i]) != 0) {
            break;
        }
        spawned++;
    }
    p->num_workers = spawned;
    pthread_mutex_unlock(&p->lock);

    if (spawned == 0u) {
        dfm_tt_io_pool_shutdown(t);
    }
}

static void dfm_tt_io_pool_execute_locked(
    DfmTieredTable *t,
    DfmTtIoTask *tasks,
    uint32_t count,
    uint32_t total_pages
) {
    if (count == 0u) return;
#ifdef DFM_TT_HAS_IO_URING
    if (t->uring.active) {
        uint32_t done_idx = 0u;
        if (dfm_tt_uring_exec_tasks_locked(t, tasks, count, &done_idx)) {
            return;
        }
        tasks += done_idx;
        count -= done_idx;
        if (count == 0u) return;
    }
#endif
    if (count == 1u || t->io_threads <= 1u || total_pages < DFM_TT_PARALLEL_MISS_THRESH) {
        for (uint32_t i = 0; i < count; i++) {
            dfm_tt_exec_one_task(
                &tasks[i], &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
            );
        }
        return;
    }

    dfm_tt_io_pool_ensure_locked(t, 0);

    DfmTtIoPool *p = &t->pool;
    if (p->num_workers == 0u) {
        for (uint32_t i = 0; i < count; i++) {
            dfm_tt_exec_one_task(
                &tasks[i], &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
            );
        }
        return;
    }

    atomic_store_explicit(&p->sync_waiting, 1, memory_order_release);
    pthread_mutex_lock(&p->lock);
    p->tasks = tasks;
    p->task_count = count;
    atomic_store_explicit(&p->next_idx, 0u, memory_order_relaxed);
    p->done_workers = 0u;
    p->generation++;
    pthread_cond_broadcast(&p->work_cv);
    pthread_mutex_unlock(&p->lock);

    /* Calling dirty-IO thread participates as worker 0. */
    dfm_tt_run_io_tasks(
        tasks, count, &p->next_idx, &t->coalesce_buf, &t->coalesce_buf_pages, t->alloc_align
    );

    pthread_mutex_lock(&p->lock);
    while (p->done_workers < p->num_workers) {
        pthread_cond_wait(&p->done_cv, &p->lock);
    }
    p->tasks = NULL;
    p->task_count = 0u;
    atomic_store_explicit(&p->sync_waiting, 0, memory_order_release);
    if (p->pf_count > 0u) {
        pthread_cond_broadcast(&p->work_cv);
    }
    pthread_mutex_unlock(&p->lock);
}

static const uint8_t *dfm_tt_fetch_page_uncached_locked(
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

static int dfm_tt_read_bytes_uncached_locked(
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
        const uint8_t *page_ptr = dfm_tt_fetch_page_uncached_locked(
            t, fd_idx, page_idx, &valid, out_errno, out_eof
        );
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

static const uint8_t *dfm_tt_fetch_page_miss_locked(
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

    atomic_fetch_add_explicit(&t->stat_misses, 1u, memory_order_relaxed);

    int evicted = 0;
    int32_t slot = dfm_tt_acquire_lru_slot_locked(t, &evicted);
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
        t->nodes[slot].lru_prev = -1;
        t->nodes[slot].lru_next = t->free_head;
        t->nodes[slot].hash_slot = -1;
        t->nodes[slot].prefetch_seq = 0u;
        t->free_head = slot;
        if (evicted) {
            dfm_tt_update_cache_stats_locked(t);
        }
        return NULL;
    }

    dfm_tt_insert_new_slot_locked(t, slot, fd_idx, page_idx, valid, 0u, 0);
    dfm_tt_update_cache_stats_locked(t);
    atomic_fetch_add_explicit(&t->stat_disk_read_bytes, read_b, memory_order_relaxed);
    *out_valid_bytes = valid;
    return slot_mem;
}

/*
 * Bounded sorted & coalesced cold-miss prefetch for LRU/SLRU-cached handles.
 *
 * Scans forward from (start_tok, start_h, start_comp, start_done) collecting
 * distinct pages up to window_cap = min(DFM_TT_MAX_BATCH_PAGES, max_slots).
 * All hit pages in the window are touched to MRU head so reserving M slots
 * for missing pages (H + M <= max_slots) never evicts any page needed by
 * the scanned window. Missing pages are sorted by (fd_idx, page_idx) and
 * contiguous runs (up to DFM_TT_COALESCE_MAX_PAGES) are coalesced into
 * multi-page pread calls.
 *
 * Returns:
 *   1 : batch prefetched (>= 2 misses); starting page is now resident in cache
 *   0 : fewer than 2 misses or slab OOM; caller falls back to serial pread
 *  -1 : I/O error or unexpected EOF (*out_errno / *out_eof set)
 */
static DFM_TT_NOINLINE int dfm_tt_prefetch_batch_locked(
    DfmTieredTable *t,
    const DfmTtGatherCtx *ctx,
    uint64_t start_tok,
    uint32_t start_h,
    uint32_t start_comp,
    uint32_t start_done,
    uint32_t *prefetch_seq_io,
    uint64_t *skip_until_step_io,
    int *out_errno,
    int *out_eof
) {
    uint64_t total_steps = ctx->n_tok * (uint64_t)t->num_tables;
    uint64_t start_step = start_tok * (uint64_t)t->num_tables + (uint64_t)start_h;
    uint32_t window_cap = (t->max_slots < DFM_TT_MAX_BATCH_PAGES)
        ? t->max_slots
        : DFM_TT_MAX_BATCH_PAGES;
    if (window_cap < DFM_TT_COALESCE_MIN_MISSES) {
        *skip_until_step_io = total_steps;
        return 0;
    }

    DfmTtSeenEntry seen[DFM_TT_SEEN_HT_CAP];
    for (uint32_t i = 0; i < DFM_TT_SEEN_HT_CAP; i++) {
        seen[i].val = -1;
    }

    DfmTtPageKey miss_keys[DFM_TT_MAX_BATCH_PAGES];
    uint32_t seen_count = 0u;
    uint32_t miss_count = 0u;
    uint32_t prob_hits = 0u;
    uint32_t slru_non_prot = (t->eviction_policy == DFM_TT_POLICY_SLRU)
        ? (t->max_slots - t->prot_slots)
        : window_cap;
    uint64_t end_step = total_steps;
    int full = 0;

    for (uint64_t tok = start_tok; tok < ctx->n_tok && !full; tok++) {
        const uint8_t *tok_idx_ptr = ctx->idx_data + (size_t)(tok * ctx->row_idx_bytes);
        uint32_t h0 = (tok == start_tok) ? start_h : 0u;
        for (uint32_t h = h0; h < t->num_tables && !full; h++) {
            const DfmTtTableSpec *ts = &t->tables[h];
            uint64_t row_idx = 0u;
            if (!dfm_tt_decode_row_idx(ts, tok_idx_ptr, h, ctx->idx_dtype,
                                       ctx->idx_elem_bytes, ctx->zero_oob, &row_idx)) {
                continue;
            }

            uint32_t num_comps = (ts->mode == 0u) ? 3u : 2u;
            uint32_t c0 = (tok == start_tok && h == start_h) ? start_comp : 0u;
            for (uint32_t c = c0; c < num_comps && !full; c++) {
                uint32_t fd_idx = 0u;
                uint64_t off = 0u;
                uint32_t len = 0u;
                if (c == 0u) {
                    fd_idx = ts->w_fd_idx;
                    off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
                    len = ts->w_row_bytes;
                } else if (c == 1u) {
                    fd_idx = ts->s_fd_idx;
                    off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    len = ts->sb_row_bytes;
                } else {
                    fd_idx = ts->b_fd_idx;
                    off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    len = ts->sb_row_bytes;
                }
                if (len == 0u) continue;
                uint32_t d0 = (tok == start_tok && h == start_h && c == start_comp) ? start_done : 0u;
                if (d0 >= len) continue;

                uint64_t p_first = (off + (uint64_t)d0) >> DFM_TT_PAGE_SHIFT;
                uint64_t p_last = (off + (uint64_t)(len - 1u)) >> DFM_TT_PAGE_SHIFT;
                for (uint64_t p = p_first; p <= p_last; p++) {
                    if (dfm_tt_seen_find(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p) >= 0) {
                        continue;
                    }
                    if (seen_count >= window_cap) {
                        end_step = tok * (uint64_t)t->num_tables + (uint64_t)h;
                        full = 1;
                        break;
                    }
                    int32_t hit = dfm_tt_ht_find(t, fd_idx, p);
                    if (hit >= 0) {
                        if ((t->nodes[hit].prefetch_seq & DFM_TT_NODE_PROTECTED_BIT) != 0u) {
                            if (t->lru_head != hit) {
                                dfm_tt_lru_unlink(t, hit);
                                dfm_tt_lru_push_front(t, hit);
                            }
                        } else {
                            if (t->eviction_policy == DFM_TT_POLICY_SLRU &&
                                miss_count + prob_hits >= slru_non_prot) {
                                end_step = tok * (uint64_t)t->num_tables + (uint64_t)h;
                                full = 1;
                                break;
                            }
                            if (t->prob_head != hit) {
                                dfm_tt_prob_unlink(t, hit);
                                dfm_tt_prob_push_front(t, hit);
                            }
                            prob_hits++;
                        }
                        dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p, 0);
                        seen_count++;
                    } else {
                        if (t->eviction_policy == DFM_TT_POLICY_SLRU &&
                            miss_count + prob_hits >= slru_non_prot) {
                            end_step = tok * (uint64_t)t->num_tables + (uint64_t)h;
                            full = 1;
                            break;
                        }
                        dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p, 1);
                        miss_keys[miss_count].fd_idx = fd_idx;
                        miss_keys[miss_count].page_idx = p;
                        miss_keys[miss_count].orig_idx = miss_count;
                        miss_count++;
                        seen_count++;
                    }
                }
            }
        }
    }

    if (miss_count < DFM_TT_COALESCE_MIN_MISSES) {
        if (end_step <= start_step) end_step = start_step + 1u;
        *skip_until_step_io = end_step;
        return 0;
    }

    /* Sort before reserving slots so fresh slab fills land contiguously for zero-copy pread. */
    dfm_tt_sort_page_keys(miss_keys, miss_count);

    int32_t sorted_slots[DFM_TT_MAX_BATCH_PAGES];
    uint8_t *page_ptrs[DFM_TT_MAX_BATCH_PAGES];
    uint32_t reserved = 0u;
    int evicted_any = 0;

    for (uint32_t s = 0u; s < miss_count; s++) {
        int32_t slot = dfm_tt_acquire_lru_slot_locked(t, &evicted_any);
        if (slot < 0) break;
        sorted_slots[reserved] = slot;
        page_ptrs[reserved] = dfm_tt_slot_ptr(t, slot);
        reserved++;
    }

    if (reserved < miss_count) {
        for (uint32_t s = 0u; s < reserved; s++) {
            int32_t slot = sorted_slots[s];
            t->nodes[slot].lru_prev = -1;
            t->nodes[slot].lru_next = t->free_head;
            t->nodes[slot].hash_slot = -1;
            t->nodes[slot].prefetch_seq = 0u;
            t->free_head = slot;
        }
        if (evicted_any) {
            dfm_tt_update_cache_stats_locked(t);
        }
        *skip_until_step_io = total_steps;
        return 0;
    }

    DfmTtIoTask tasks[DFM_TT_MAX_BATCH_PAGES];
    uint32_t task_count = dfm_tt_build_coalesced_tasks(t, miss_keys, reserved, page_ptrs, tasks);

    dfm_tt_io_pool_execute_locked(t, tasks, task_count, reserved);

    uint8_t page_ok[DFM_TT_MAX_BATCH_PAGES];
    uint32_t page_valid[DFM_TT_MAX_BATCH_PAGES];
    uint32_t orig_to_sorted[DFM_TT_MAX_BATCH_PAGES];
    int first_err = 0;
    int first_eof = 0;
    uint64_t total_read_bytes = 0u;

    for (uint32_t s = 0u; s < reserved; s++) {
        orig_to_sorted[miss_keys[s].orig_idx] = s;
        page_ok[s] = 0u;
        page_valid[s] = 0u;
    }

    for (uint32_t ti = 0u; ti < task_count; ti++) {
        uint32_t rs = tasks[ti].run_start;
        uint32_t rc = tasks[ti].page_count;
        if (!tasks[ti].ok) {
            if (!first_eof && first_err == 0) {
                first_eof = tasks[ti].err_eof;
                first_err = tasks[ti].err_errno;
            }
        } else {
            total_read_bytes += tasks[ti].read_bytes;
            for (uint32_t j = 0u; j < rc; j++) {
                page_ok[rs + j] = 1u;
                page_valid[rs + j] = (j + 1u < rc)
                    ? (uint32_t)DFM_TT_PAGE_SIZE
                    : tasks[ti].last_valid_bytes;
            }
        }
    }

    int batch_ok = (!first_eof && first_err == 0);
    if (batch_ok && *prefetch_seq_io == 0u) {
        t->gather_seq = (t->gather_seq + 1u) & DFM_TT_PREFETCH_SEQ_MASK;
        if (t->gather_seq == 0u) t->gather_seq = 1u;
        *prefetch_seq_io = t->gather_seq;
    }
    uint32_t tag_seq = batch_ok ? *prefetch_seq_io : 0u;

    /* Insert in reverse demand order so orig_idx == 0 sits at MRU head. */
    for (uint32_t k = reserved; k > 0u; k--) {
        uint32_t s = orig_to_sorted[k - 1u];
        int32_t slot = sorted_slots[s];
        if (page_ok[s]) {
            dfm_tt_insert_new_slot_locked(
                t, slot, miss_keys[s].fd_idx, miss_keys[s].page_idx, page_valid[s], tag_seq, 0
            );
        } else {
            t->nodes[slot].lru_prev = -1;
            t->nodes[slot].lru_next = t->free_head;
            t->nodes[slot].hash_slot = -1;
            t->nodes[slot].prefetch_seq = 0u;
            t->free_head = slot;
        }
    }

    dfm_tt_update_cache_stats_locked(t);
    atomic_fetch_add_explicit(&t->stat_misses, (uint64_t)reserved, memory_order_relaxed);
    if (total_read_bytes > 0u) {
        atomic_fetch_add_explicit(&t->stat_disk_read_bytes, total_read_bytes, memory_order_relaxed);
    }

    if (!batch_ok) {
        *out_eof = first_eof;
        *out_errno = first_err;
        return -1;
    }
    return 1;
}

static DFM_TT_NOINLINE int dfm_tt_read_bytes_cached_slow_locked(
    DfmTieredTable *t,
    DfmTtGatherState *st,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint32_t len,
    uint64_t tok,
    uint32_t h,
    uint32_t comp
) {
    if (DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
        dfm_tt_drain_pf_ready_locked(t);
    }

    uint32_t done = 0u;
    while (done < len) {
        uint64_t cur_off = offset + (uint64_t)done;
        uint64_t page_idx = cur_off >> DFM_TT_PAGE_SHIFT;
        uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);

        int32_t hit = dfm_tt_ht_find(t, fd_idx, page_idx);
        if (hit >= 0) {
            uint32_t pseq = t->nodes[hit].prefetch_seq;
            if (st->prefetch_seq == 0u || (pseq & DFM_TT_PREFETCH_SEQ_MASK) != st->prefetch_seq) {
                dfm_tt_cache_touch_hit_locked(t, hit);
                st->local_hits++;
            } else {
                dfm_tt_touch_first_consume_locked(t, hit, pseq);
            }
            uint32_t valid = t->nodes[hit].valid_bytes;
            if (page_off >= valid) {
                st->io_eof = 1;
                return 0;
            }
            uint32_t avail = valid - page_off;
            uint32_t rem = len - done;
            uint32_t take = (rem < avail) ? rem : avail;
            memcpy(dst + done, dfm_tt_slot_ptr(t, hit) + page_off, (size_t)take);
            done += take;
            continue;
        }

        uint64_t step = tok * (uint64_t)t->num_tables + (uint64_t)h;
        if (step >= st->skip_until_step) {
            int pref_rc = dfm_tt_prefetch_batch_locked(
                t, st->ctx, tok, h, comp, done,
                &st->prefetch_seq, &st->skip_until_step,
                &st->io_err, &st->io_eof
            );
            if (pref_rc < 0) return 0;
            if (pref_rc > 0) continue;
        }

        uint32_t valid = 0u;
        const uint8_t *page_ptr = dfm_tt_fetch_page_miss_locked(
            t, fd_idx, page_idx, &valid, &st->io_err, &st->io_eof
        );
        if (page_ptr == NULL) return 0;
        if (page_off >= valid) {
            st->io_eof = 1;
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

static inline int dfm_tt_read_bytes_cached_locked(
    DfmTieredTable *t,
    DfmTtGatherState *st,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint32_t len,
    uint64_t tok,
    uint32_t h,
    uint32_t comp
) {
    uint64_t page_idx = offset >> DFM_TT_PAGE_SHIFT;
    uint32_t page_off = (uint32_t)(offset & (uint64_t)DFM_TT_PAGE_MASK);
    int32_t hit = dfm_tt_ht_find(t, fd_idx, page_idx);
    if (DFM_TT_LIKELY(hit >= 0)) {
        uint32_t valid = t->nodes[hit].valid_bytes;
        if (DFM_TT_LIKELY(page_off <= valid && len <= valid - page_off)) {
            uint32_t pseq = t->nodes[hit].prefetch_seq;
            if (DFM_TT_LIKELY(st->prefetch_seq == 0u ||
                              (pseq & DFM_TT_PREFETCH_SEQ_MASK) != st->prefetch_seq)) {
                dfm_tt_cache_touch_hit_locked(t, hit);
                st->local_hits++;
            } else {
                dfm_tt_touch_first_consume_locked(t, hit, pseq);
            }
            memcpy(dst, dfm_tt_slot_ptr(t, hit) + page_off, (size_t)len);
            return 1;
        }
    }
    return dfm_tt_read_bytes_cached_slow_locked(t, st, fd_idx, offset, dst, len, tok, h, comp);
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

static int dfm_tt_read_bytes_from_bounce(
    const uint8_t *bounce_pool,
    const DfmTtSeenEntry *seen,
    const uint32_t *page_valid,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint32_t len,
    int *out_eof
) {
    uint32_t done = 0u;
    while (done < len) {
        uint64_t cur_off = offset + (uint64_t)done;
        uint64_t page_idx = cur_off >> DFM_TT_PAGE_SHIFT;
        uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);
        int32_t slot = dfm_tt_seen_find(seen, DFM_TT_UNCACHED_SEEN_CAP - 1u, fd_idx, page_idx);
        if (slot < 0) {
            *out_eof = 1;
            return 0;
        }
        uint32_t valid = page_valid[slot];
        if (page_off >= valid) {
            *out_eof = 1;
            return 0;
        }
        uint32_t avail = valid - page_off;
        uint32_t rem = len - done;
        uint32_t take = (rem < avail) ? rem : avail;
        const uint8_t *page_ptr = bounce_pool + (size_t)slot * (size_t)DFM_TT_PAGE_SIZE;
        memcpy(dst + done, page_ptr + page_off, (size_t)take);
        done += take;
    }
    return 1;
}

static int dfm_tt_gather_uncached_serial_range_locked(
    DfmTieredTable *t,
    const DfmTtGatherCtx *ctx,
    uint64_t start_tok,
    uint32_t start_h,
    uint64_t count_steps,
    uint8_t *w_buf,
    uint8_t *s_buf,
    uint8_t *b_buf,
    unsigned char *out_raw,
    int *out_errno,
    int *out_eof
) {
    uint32_t dtype = t->dtype;
    uint32_t num_tables = t->num_tables;
    uint64_t total_dim = t->total_dim;
    uint64_t tok = start_tok;
    uint32_t h = start_h;

    for (uint64_t s = 0; s < count_steps; s++) {
        const DfmTtTableSpec *ts = &t->tables[h];
        const uint8_t *tok_idx_ptr = ctx->idx_data + (size_t)(tok * ctx->row_idx_bytes);
        uint8_t *tok_out_ptr = out_raw + (size_t)(tok * total_dim * 2u);
        uint8_t *dst = tok_out_ptr + (size_t)(ts->out_elem_offset * 2u);

        uint64_t row_idx = 0u;
        if (!dfm_tt_decode_row_idx(ts, tok_idx_ptr, h, ctx->idx_dtype,
                                   ctx->idx_elem_bytes, ctx->zero_oob, &row_idx)) {
            memset(dst, 0, (size_t)ts->dim * 2u);
        } else {
            uint64_t w_off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
            uint64_t s_off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
            if (!dfm_tt_read_bytes_uncached_locked(t, ts->w_fd_idx, w_off, w_buf, ts->w_row_bytes, out_errno, out_eof) ||
                !dfm_tt_read_bytes_uncached_locked(t, ts->s_fd_idx, s_off, s_buf, ts->sb_row_bytes, out_errno, out_eof)) {
                return 0;
            }
            if (ts->mode == 0u) {
                uint64_t b_off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                if (!dfm_tt_read_bytes_uncached_locked(t, ts->b_fd_idx, b_off, b_buf, ts->sb_row_bytes, out_errno, out_eof)) {
                    return 0;
                }
            }
            dfm_tt_dequant_row(ts, dtype, w_buf, s_buf, b_buf, dst);
        }

        h++;
        if (h == num_tables) {
            h = 0u;
            tok++;
        }
    }
    return 1;
}

static int dfm_tt_gather_uncached_parallel_locked(
    DfmTieredTable *t,
    const DfmTtGatherCtx *ctx,
    uint8_t *w_buf,
    uint8_t *s_buf,
    uint8_t *b_buf,
    unsigned char *out_raw,
    int *out_errno,
    int *out_eof
) {
    uint32_t dtype = t->dtype;
    uint32_t num_tables = t->num_tables;
    uint64_t total_dim = t->total_dim;
    uint64_t total_steps = ctx->n_tok * (uint64_t)num_tables;

    uint64_t cur_step = 0u;
    uint64_t cur_tok = 0u;
    uint32_t cur_h = 0u;

    while (cur_step < total_steps) {
        DfmTtSeenEntry seen[DFM_TT_UNCACHED_SEEN_CAP];
        for (uint32_t i = 0; i < DFM_TT_UNCACHED_SEEN_CAP; i++) {
            seen[i].val = -1;
        }
        DfmTtPageKey keys[DFM_TT_UNCACHED_BATCH_PAGES];
        uint32_t page_count = 0u;

        uint64_t scan_step = cur_step;
        uint64_t scan_tok = cur_tok;
        uint32_t scan_h = cur_h;
        int oversized_single = 0;

        while (scan_step < total_steps) {
            const DfmTtTableSpec *ts = &t->tables[scan_h];
            const uint8_t *tok_idx_ptr = ctx->idx_data + (size_t)(scan_tok * ctx->row_idx_bytes);
            uint64_t row_idx = 0u;

            if (dfm_tt_decode_row_idx(ts, tok_idx_ptr, scan_h, ctx->idx_dtype,
                                      ctx->idx_elem_bytes, ctx->zero_oob, &row_idx)) {
                uint32_t num_comps = (ts->mode == 0u) ? 3u : 2u;
                uint64_t row_pages = 0u;
                uint32_t comp_fd[3];
                uint64_t comp_pfirst[3];
                uint64_t comp_plast[3];

                for (uint32_t c = 0; c < num_comps; c++) {
                    uint64_t off = 0u;
                    uint32_t len = 0u;
                    if (c == 0u) {
                        comp_fd[c] = ts->w_fd_idx;
                        off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
                        len = ts->w_row_bytes;
                    } else if (c == 1u) {
                        comp_fd[c] = ts->s_fd_idx;
                        off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                        len = ts->sb_row_bytes;
                    } else {
                        comp_fd[c] = ts->b_fd_idx;
                        off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                        len = ts->sb_row_bytes;
                    }
                    comp_pfirst[c] = off >> DFM_TT_PAGE_SHIFT;
                    comp_plast[c] = (off + (uint64_t)(len - 1u)) >> DFM_TT_PAGE_SHIFT;
                    row_pages += (comp_plast[c] - comp_pfirst[c]) + 1u;
                }

                if (row_pages > (uint64_t)DFM_TT_UNCACHED_BATCH_PAGES) {
                    if (scan_step > cur_step) {
                        break;
                    }
                    oversized_single = 1;
                    break;
                }

                uint32_t new_fd[DFM_TT_UNCACHED_BATCH_PAGES];
                uint64_t new_pg[DFM_TT_UNCACHED_BATCH_PAGES];
                uint32_t new_n = 0u;
                for (uint32_t c = 0; c < num_comps; c++) {
                    for (uint64_t p = comp_pfirst[c]; p <= comp_plast[c]; p++) {
                        if (dfm_tt_seen_find(seen, DFM_TT_UNCACHED_SEEN_CAP - 1u, comp_fd[c], p) >= 0) {
                            continue;
                        }
                        int dup = 0;
                        for (uint32_t j = 0; j < new_n; j++) {
                            if (new_fd[j] == comp_fd[c] && new_pg[j] == p) {
                                dup = 1;
                                break;
                            }
                        }
                        if (!dup) {
                            new_fd[new_n] = comp_fd[c];
                            new_pg[new_n] = p;
                            new_n++;
                        }
                    }
                }

                if (page_count + new_n > DFM_TT_UNCACHED_BATCH_PAGES) {
                    break;
                }

                for (uint32_t j = 0; j < new_n; j++) {
                    uint32_t slot = page_count + j;
                    dfm_tt_seen_insert(seen, DFM_TT_UNCACHED_SEEN_CAP - 1u, new_fd[j], new_pg[j], (int32_t)slot);
                    keys[slot].fd_idx = new_fd[j];
                    keys[slot].page_idx = new_pg[j];
                    keys[slot].orig_idx = slot;
                }
                page_count += new_n;
            }

            scan_step++;
            scan_h++;
            if (scan_h == num_tables) {
                scan_h = 0u;
                scan_tok++;
            }
        }

        if (oversized_single) {
            if (!dfm_tt_gather_uncached_serial_range_locked(
                    t, ctx, cur_tok, cur_h, 1u, w_buf, s_buf, b_buf, out_raw, out_errno, out_eof)) {
                return 0;
            }
            cur_step++;
            cur_h++;
            if (cur_h == num_tables) {
                cur_h = 0u;
                cur_tok++;
            }
            continue;
        }

        uint64_t chunk_steps = scan_step - cur_step;
        if (page_count < DFM_TT_COALESCE_MIN_MISSES) {
            if (!dfm_tt_gather_uncached_serial_range_locked(
                    t, ctx, cur_tok, cur_h, chunk_steps, w_buf, s_buf, b_buf, out_raw, out_errno, out_eof)) {
                return 0;
            }
            cur_step = scan_step;
            cur_tok = scan_tok;
            cur_h = scan_h;
            continue;
        }

        dfm_tt_sort_page_keys(keys, page_count);

        int has_coalesce = 0;
        for (uint32_t s = 1u; s < page_count; s++) {
            if (keys[s].fd_idx == keys[s - 1u].fd_idx &&
                keys[s].page_idx == keys[s - 1u].page_idx + 1u) {
                has_coalesce = 1;
                break;
            }
        }
        if (page_count < DFM_TT_PARALLEL_MISS_THRESH && !has_coalesce) {
            if (!dfm_tt_gather_uncached_serial_range_locked(
                    t, ctx, cur_tok, cur_h, chunk_steps, w_buf, s_buf, b_buf, out_raw, out_errno, out_eof)) {
                return 0;
            }
            cur_step = scan_step;
            cur_tok = scan_tok;
            cur_h = scan_h;
            continue;
        }

        if (t->bounce_pool == NULL) {
            void *pool_mem = NULL;
            size_t pool_bytes = (size_t)DFM_TT_UNCACHED_BATCH_PAGES * (size_t)DFM_TT_PAGE_SIZE;
            int rc = posix_memalign(&pool_mem, t->alloc_align, pool_bytes);
            if (rc == 0 && pool_mem != NULL) {
                t->bounce_pool = (uint8_t *)pool_mem;
                t->bounce_pool_pages = DFM_TT_UNCACHED_BATCH_PAGES;
            }
        }
        if (t->bounce_pool == NULL) {
            if (!dfm_tt_gather_uncached_serial_range_locked(
                    t, ctx, cur_tok, cur_h, chunk_steps, w_buf, s_buf, b_buf, out_raw, out_errno, out_eof)) {
                return 0;
            }
            cur_step = scan_step;
            cur_tok = scan_tok;
            cur_h = scan_h;
            continue;
        }

        /* Map sorted positions into bounce_pool so every coalesced run reads zero-copy. */
        for (uint32_t i = 0; i < DFM_TT_UNCACHED_SEEN_CAP; i++) {
            seen[i].val = -1;
        }
        uint8_t *page_ptrs[DFM_TT_UNCACHED_BATCH_PAGES];
        for (uint32_t s = 0u; s < page_count; s++) {
            dfm_tt_seen_insert(seen, DFM_TT_UNCACHED_SEEN_CAP - 1u, keys[s].fd_idx, keys[s].page_idx, (int32_t)s);
            page_ptrs[s] = t->bounce_pool + (size_t)s * (size_t)DFM_TT_PAGE_SIZE;
        }

        DfmTtIoTask tasks[DFM_TT_UNCACHED_BATCH_PAGES];
        uint32_t task_count = dfm_tt_build_coalesced_tasks(t, keys, page_count, page_ptrs, tasks);

        dfm_tt_io_pool_execute_locked(t, tasks, task_count, page_count);

        uint32_t page_valid[DFM_TT_UNCACHED_BATCH_PAGES];
        for (uint32_t s = 0u; s < page_count; s++) {
            page_valid[s] = 0u;
        }

        int first_err = 0;
        int first_eof = 0;
        uint64_t total_read_bytes = 0u;
        for (uint32_t ti = 0u; ti < task_count; ti++) {
            if (!tasks[ti].ok) {
                if (!first_eof && first_err == 0) {
                    first_eof = tasks[ti].err_eof;
                    first_err = tasks[ti].err_errno;
                }
            } else {
                total_read_bytes += tasks[ti].read_bytes;
                uint32_t rs = tasks[ti].run_start;
                uint32_t rc = tasks[ti].page_count;
                for (uint32_t j = 0u; j < rc; j++) {
                    page_valid[rs + j] = (j + 1u < rc)
                        ? (uint32_t)DFM_TT_PAGE_SIZE
                        : tasks[ti].last_valid_bytes;
                }
            }
        }

        atomic_fetch_add_explicit(&t->stat_misses, (uint64_t)page_count, memory_order_relaxed);
        if (total_read_bytes > 0u) {
            atomic_fetch_add_explicit(&t->stat_disk_read_bytes, total_read_bytes, memory_order_relaxed);
        }

        if (first_eof || first_err != 0) {
            *out_eof = first_eof;
            *out_errno = first_err;
            return 0;
        }

        uint64_t tok = cur_tok;
        uint32_t h = cur_h;
        for (uint64_t s = 0; s < chunk_steps; s++) {
            const DfmTtTableSpec *ts = &t->tables[h];
            const uint8_t *tok_idx_ptr = ctx->idx_data + (size_t)(tok * ctx->row_idx_bytes);
            uint8_t *tok_out_ptr = out_raw + (size_t)(tok * total_dim * 2u);
            uint8_t *dst = tok_out_ptr + (size_t)(ts->out_elem_offset * 2u);

            uint64_t row_idx = 0u;
            if (!dfm_tt_decode_row_idx(ts, tok_idx_ptr, h, ctx->idx_dtype,
                                       ctx->idx_elem_bytes, ctx->zero_oob, &row_idx)) {
                memset(dst, 0, (size_t)ts->dim * 2u);
            } else {
                uint64_t w_off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
                uint64_t s_off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                if (!dfm_tt_read_bytes_from_bounce(t->bounce_pool, seen, page_valid, ts->w_fd_idx, w_off, w_buf, ts->w_row_bytes, out_eof) ||
                    !dfm_tt_read_bytes_from_bounce(t->bounce_pool, seen, page_valid, ts->s_fd_idx, s_off, s_buf, ts->sb_row_bytes, out_eof)) {
                    return 0;
                }
                if (ts->mode == 0u) {
                    uint64_t b_off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    if (!dfm_tt_read_bytes_from_bounce(t->bounce_pool, seen, page_valid, ts->b_fd_idx, b_off, b_buf, ts->sb_row_bytes, out_eof)) {
                        return 0;
                    }
                }
                dfm_tt_dequant_row(ts, dtype, w_buf, s_buf, b_buf, dst);
            }

            h++;
            if (h == num_tables) {
                h = 0u;
                tok++;
            }
        }

        cur_step = scan_step;
        cur_tok = scan_tok;
        cur_h = scan_h;
    }

    return 1;
}

/*
 * tiered_table_open(table_tuples, cache_mib, nocache_or_opts)
 *
 * nocache_or_opts is either boolean() or {boolean(), io_threads_uint}.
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
    ErlNifUInt64 io_threads_req = 0u;
    ErlNifUInt64 policy_req = DFM_TT_POLICY_LRU;
    if (enif_is_identical(argv[2], g_atoms.true_atom)) {
        nocache = 1;
    } else if (enif_is_identical(argv[2], g_atoms.false_atom)) {
        nocache = 0;
    } else {
        int opt_arity = 0;
        const ERL_NIF_TERM *opt_e = NULL;
        if (!enif_get_tuple(env, argv[2], &opt_arity, &opt_e) ||
            (opt_arity != 2 && opt_arity != 3)) {
            return enif_make_badarg(env);
        }
        if (enif_is_identical(opt_e[0], g_atoms.true_atom)) {
            nocache = 1;
        } else if (enif_is_identical(opt_e[0], g_atoms.false_atom)) {
            nocache = 0;
        } else {
            return enif_make_badarg(env);
        }
        if (!enif_get_uint64(env, opt_e[1], &io_threads_req)) {
            return enif_make_badarg(env);
        }
        if (opt_arity == 3) {
            if (!enif_get_uint64(env, opt_e[2], &policy_req) ||
                (policy_req != DFM_TT_POLICY_LRU && policy_req != DFM_TT_POLICY_SLRU)) {
                return enif_make_badarg(env);
            }
        }
    }
    uint32_t io_threads = dfm_tt_resolve_io_threads((uint64_t)io_threads_req);
    uint32_t eviction_policy = (uint32_t)policy_req;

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
        } else if (enif_is_identical(e[11], g_atoms.f32)) {
            dtype = 2u;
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
        uint32_t sb_elem_bytes = (dtype == 2u) ? 4u : 2u;
        uint32_t sb_row_bytes = num_groups * sb_elem_bytes;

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
    t->prob_head = -1;
    t->prob_tail = -1;
    t->free_head = -1;
    t->nocache = nocache;
    t->dtype = common_dtype;
    t->io_threads = io_threads;
    t->eviction_policy = eviction_policy;
    t->alloc_align = dfm_tt_alloc_align();
    t->io_uring_pref = dfm_tt_io_uring_env_enabled();
    t->files = files;
    t->num_files = num_files;
    t->tables = tables;
    t->num_tables = (uint32_t)table_len;
    t->total_dim = total_dim;
    atomic_init(&t->closing, 0);
    atomic_init(&t->pool.sync_waiting, 0);
    atomic_init(&t->pool.pf_ready_count, 0u);
    atomic_init(&t->stat_cache_bytes, 0u);
    atomic_init(&t->stat_protected_bytes, 0u);
    atomic_init(&t->stat_probationary_bytes, 0u);
    atomic_init(&t->stat_hits, 0u);
    atomic_init(&t->stat_misses, 0u);
    atomic_init(&t->stat_prefetches, 0u);
    atomic_init(&t->stat_disk_read_bytes, 0u);
    atomic_init(&t->stat_open_fds, (uint64_t)num_files);
    atomic_init(&t->stat_io_uring_enabled, 0u);
    atomic_init(&t->stat_io_uring_reads, 0u);
#ifdef DFM_TT_HAS_IO_URING
    t->uring.ring_fd = -1;
    if (t->io_uring_pref && dfm_tt_uring_init(&t->uring)) {
        atomic_store_explicit(&t->stat_io_uring_enabled, 1u, memory_order_release);
    }
#endif

    if (pthread_mutex_init(&t->lock, NULL) != 0) {
        enif_release_resource(t);
        return make_error_binary(env, "mutex init failed");
    }
    if (pthread_cond_init(&t->close_cv, NULL) != 0) {
        pthread_mutex_destroy(&t->lock);
        enif_release_resource(t);
        return make_error_binary(env, "cond init failed");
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
        if (eviction_policy == DFM_TT_POLICY_SLRU) {
            uint32_t pcap = (max_slots * 3u) / 4u;
            if (max_slots >= 2u && pcap >= max_slots) pcap = max_slots - 1u;
            t->prot_max_slots = pcap;
        } else {
            t->prot_max_slots = max_slots;
        }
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
        t->dtype == 2u ||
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

    DfmTtGatherCtx ctx;
    ctx.idx_data = idx_bin.data;
    ctx.idx_dtype = idx_dtype;
    ctx.idx_elem_bytes = idx_elem_bytes;
    ctx.row_idx_bytes = row_idx_bytes;
    ctx.n_tok = n_tok;
    ctx.zero_oob = zero_oob;

    if (t->max_slots == 0u) {
        if (n_tok > 0u) {
            ok = dfm_tt_gather_uncached_parallel_locked(
                t, &ctx, w_buf, s_buf, b_buf, out_raw, &io_err, &io_eof
            );
        }
    } else {
        if (DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
            dfm_tt_drain_pf_ready_locked(t);
        }

        DfmTtGatherState st;
        st.ctx = &ctx;
        st.prefetch_seq = 0u;
        st.skip_until_step = 0u;
        st.local_hits = 0u;
        st.io_err = 0;
        st.io_eof = 0;

        for (uint64_t tok = 0; tok < n_tok && ok; tok++) {
            const uint8_t *tok_idx_ptr = idx_bin.data + (size_t)(tok * row_idx_bytes);
            uint8_t *tok_out_ptr = out_raw + (size_t)(tok * total_dim * 2u);

            for (uint32_t h = 0; h < num_tables && ok; h++) {
                const DfmTtTableSpec *ts = &t->tables[h];
                uint8_t *dst = tok_out_ptr + (size_t)(ts->out_elem_offset * 2u);

                uint64_t row_idx = 0u;
                if (!dfm_tt_decode_row_idx(ts, tok_idx_ptr, h, idx_dtype,
                                           idx_elem_bytes, zero_oob, &row_idx)) {
                    memset(dst, 0, (size_t)ts->dim * 2u);
                    continue;
                }

                uint64_t w_off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
                uint64_t s_off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                if (!dfm_tt_read_bytes_cached_locked(
                        t, &st, ts->w_fd_idx, w_off, w_buf, ts->w_row_bytes, tok, h, 0u) ||
                    !dfm_tt_read_bytes_cached_locked(
                        t, &st, ts->s_fd_idx, s_off, s_buf, ts->sb_row_bytes, tok, h, 1u)) {
                    ok = 0;
                    break;
                }
                if (ts->mode == 0u) {
                    uint64_t b_off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    if (!dfm_tt_read_bytes_cached_locked(
                            t, &st, ts->b_fd_idx, b_off, b_buf, ts->sb_row_bytes, tok, h, 2u)) {
                        ok = 0;
                        break;
                    }
                }

                dfm_tt_dequant_row(ts, dtype, w_buf, s_buf, b_buf, dst);
            }
        }

        if (st.local_hits > 0u) {
            atomic_fetch_add_explicit(&t->stat_hits, st.local_hits, memory_order_relaxed);
        }
        io_err = st.io_err;
        io_eof = st.io_eof;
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

static uint64_t dfm_tt_enqueue_prefetch_pages_locked(
    DfmTieredTable *t,
    const uint32_t *cand_fd,
    const uint64_t *cand_page,
    uint32_t cand_count
) {
    if (t->max_slots == 0u || cand_count == 0u) return 0u;

    uint32_t miss_fd[DFM_TT_MAX_BATCH_PAGES];
    uint64_t miss_page[DFM_TT_MAX_BATCH_PAGES];
    uint32_t miss_count = 0u;
    for (uint32_t i = 0; i < cand_count; i++) {
        if (dfm_tt_ht_find(t, cand_fd[i], cand_page[i]) < 0) {
            miss_fd[miss_count] = cand_fd[i];
            miss_page[miss_count] = cand_page[i];
            miss_count++;
        }
    }

    uint64_t enqueued = 0u;
    if (miss_count > 0u) {
        dfm_tt_io_pool_ensure_locked(t, 1);
        DfmTtIoPool *p = &t->pool;
        if (p->sync_initialized && p->num_workers > 0u) {
            pthread_mutex_lock(&p->lock);
            if (!p->shutdown) {
                if (p->pf_ring == NULL) {
                    p->pf_ring = (DfmTtPfReq *)calloc((size_t)DFM_TT_PF_QUEUE_CAP, sizeof(DfmTtPfReq));
                }
                if (p->pf_ring != NULL &&
                    p->pf_count < DFM_TT_PF_QUEUE_CAP &&
                    p->pf_queued_pages < DFM_TT_PF_QUEUE_CAP) {
                    DfmTtSeenEntry qseen[DFM_TT_PF_SEEN_CAP];
                    int use_qseen = (p->pf_count > 0u);
                    if (use_qseen) {
                        for (uint32_t i = 0; i < DFM_TT_PF_SEEN_CAP; i++) {
                            qseen[i].val = -1;
                        }
                        for (uint32_t i = 0; i < p->pf_count; i++) {
                            uint32_t pos = (p->pf_head + i) & DFM_TT_PF_QUEUE_MASK;
                            const DfmTtPfReq *qreq = &p->pf_ring[pos];
                            for (uint32_t j = 0u; j < qreq->page_count; j++) {
                                dfm_tt_seen_insert(
                                    qseen,
                                    DFM_TT_PF_SEEN_CAP - 1u,
                                    qreq->fd_idx,
                                    qreq->page_idx + (uint64_t)j,
                                    1
                                );
                            }
                        }
                    }

                    DfmTtPageKey to_enq[DFM_TT_MAX_BATCH_PAGES];
                    uint32_t to_enq_count = 0u;
                    for (uint32_t i = 0; i < miss_count; i++) {
                        uint32_t fd_idx = miss_fd[i];
                        uint64_t pg = miss_page[i];
                        if (use_qseen &&
                            dfm_tt_seen_find(qseen, DFM_TT_PF_SEEN_CAP - 1u, fd_idx, pg) >= 0) {
                            continue;
                        }
                        to_enq[to_enq_count].fd_idx = fd_idx;
                        to_enq[to_enq_count].page_idx = pg;
                        to_enq[to_enq_count].orig_idx = to_enq_count;
                        to_enq_count++;
                    }

                    dfm_tt_sort_page_keys(to_enq, to_enq_count);

                    uint32_t i = 0u;
                    while (i < to_enq_count &&
                           p->pf_count < DFM_TT_PF_QUEUE_CAP &&
                           p->pf_queued_pages < DFM_TT_PF_QUEUE_CAP) {
                        uint32_t fd_idx = to_enq[i].fd_idx;
                        uint64_t start_pg = to_enq[i].page_idx;
                        uint32_t rem_cap = DFM_TT_PF_QUEUE_CAP - p->pf_queued_pages;
                        uint32_t run_cap = (rem_cap < DFM_TT_COALESCE_MAX_PAGES)
                            ? rem_cap
                            : DFM_TT_COALESCE_MAX_PAGES;
                        uint32_t run = 1u;
                        while (i + run < to_enq_count &&
                               run < run_cap &&
                               to_enq[i + run].fd_idx == fd_idx &&
                               to_enq[i + run].page_idx == start_pg + (uint64_t)run) {
                            run++;
                        }
                        const DfmTtFile *f = &t->files[fd_idx];
                        p->pf_ring[p->pf_tail].fd_idx = fd_idx;
                        p->pf_ring[p->pf_tail].page_idx = start_pg;
                        p->pf_ring[p->pf_tail].page_count = run;
                        p->pf_ring[p->pf_tail].fd = f->fd;
                        p->pf_ring[p->pf_tail].file_size = f->size;
                        p->pf_tail = (p->pf_tail + 1u) & DFM_TT_PF_QUEUE_MASK;
                        p->pf_count++;
                        p->pf_queued_pages += run;
                        enqueued += (uint64_t)run;
                        i += run;
                    }
                    if (enqueued > 0u) {
                        pthread_cond_broadcast(&p->work_cv);
                    }
                }
            }
            pthread_mutex_unlock(&p->lock);
        }
    }
    return enqueued;
}

static ERL_NIF_TERM dfm_tt_enqueue_prefetch_pages(
    ErlNifEnv *env,
    DfmTieredTable *t,
    const uint32_t *cand_fd,
    const uint64_t *cand_page,
    uint32_t cand_count
) {
    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }
    if (t->max_slots == 0u || cand_count == 0u) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, 0u));
    }

    if (DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
        dfm_tt_drain_pf_ready_locked(t);
    }

    uint64_t enqueued = dfm_tt_enqueue_prefetch_pages_locked(t, cand_fd, cand_page, cand_count);
    pthread_mutex_unlock(&t->lock);
    return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, enqueued));
}

typedef struct {
    const DfmTtTableSpec *ts;
    const uint8_t *idx_data;
    uint32_t idx_dtype;
    size_t idx_elem_bytes;
    uint64_t n_slabs;
    uint64_t num_experts;
    uint64_t w_slab_bytes;
    uint64_t sb_slab_bytes;
    int zero_oob;
} DfmTtSlabCtx;

static inline int dfm_tt_decode_slab_idx(
    const uint8_t *idx_data,
    uint64_t pos,
    uint32_t idx_dtype,
    size_t idx_elem_bytes,
    uint64_t num_experts,
    int zero_oob,
    uint64_t *out_eid
) {
    if (num_experts == 0u) return 0;
    const uint8_t *ip = idx_data + (size_t)(pos * (uint64_t)idx_elem_bytes);
    uint64_t eid = 0u;
    int is_oob = 0;
    if (idx_dtype == 0u) {
        int32_t raw = 0;
        memcpy(&raw, ip, 4u);
        if (raw < 0) {
            is_oob = 1;
            eid = 0u;
        } else if ((uint64_t)(uint32_t)raw >= num_experts) {
            is_oob = 1;
            eid = num_experts - 1u;
        } else {
            eid = (uint64_t)(uint32_t)raw;
        }
    } else if (idx_dtype == 1u) {
        uint32_t raw = 0u;
        memcpy(&raw, ip, 4u);
        if ((uint64_t)raw >= num_experts) {
            is_oob = 1;
            eid = num_experts - 1u;
        } else {
            eid = (uint64_t)raw;
        }
    } else {
        int64_t raw = 0;
        memcpy(&raw, ip, 8u);
        if (raw < 0) {
            is_oob = 1;
            eid = 0u;
        } else if ((uint64_t)raw >= num_experts) {
            is_oob = 1;
            eid = num_experts - 1u;
        } else {
            eid = (uint64_t)raw;
        }
    }
    if (is_oob && zero_oob) return 0;
    *out_eid = eid;
    return 1;
}

static DFM_TT_NOINLINE int dfm_tt_prefetch_slab_batch_locked(
    DfmTieredTable *t,
    const DfmTtSlabCtx *sctx,
    uint64_t start_i,
    uint32_t start_comp,
    uint64_t start_done,
    uint32_t *prefetch_seq_io,
    int *out_errno,
    int *out_eof
) {
    uint32_t window_cap = (t->max_slots < DFM_TT_MAX_BATCH_PAGES)
        ? t->max_slots
        : DFM_TT_MAX_BATCH_PAGES;
    if (window_cap < DFM_TT_COALESCE_MIN_MISSES) return 0;

    DfmTtSeenEntry seen[DFM_TT_SEEN_HT_CAP];
    for (uint32_t i = 0u; i < DFM_TT_SEEN_HT_CAP; i++) {
        seen[i].val = -1;
    }

    DfmTtPageKey miss_keys[DFM_TT_MAX_BATCH_PAGES];
    uint32_t seen_count = 0u;
    uint32_t miss_count = 0u;
    uint32_t prob_hits = 0u;
    uint32_t slru_non_prot = (t->eviction_policy == DFM_TT_POLICY_SLRU)
        ? (t->max_slots - t->prot_slots)
        : window_cap;
    const DfmTtTableSpec *ts = sctx->ts;
    uint32_t num_comps = (ts->mode == 0u) ? 3u : 2u;
    int full = 0;

    for (uint64_t si = start_i; si < sctx->n_slabs && !full; si++) {
        uint64_t eid = 0u;
        if (!dfm_tt_decode_slab_idx(
                sctx->idx_data, si, sctx->idx_dtype, sctx->idx_elem_bytes,
                sctx->num_experts, sctx->zero_oob, &eid)) {
            continue;
        }
        uint32_t c0 = (si == start_i) ? start_comp : 0u;
        for (uint32_t c = c0; c < num_comps && !full; c++) {
            uint32_t fd_idx = 0u;
            uint64_t off = 0u;
            uint64_t len = 0u;
            if (c == 0u) {
                fd_idx = ts->w_fd_idx;
                off = ts->w_offset + eid * sctx->w_slab_bytes;
                len = sctx->w_slab_bytes;
            } else if (c == 1u) {
                fd_idx = ts->s_fd_idx;
                off = ts->s_offset + eid * sctx->sb_slab_bytes;
                len = sctx->sb_slab_bytes;
            } else {
                fd_idx = ts->b_fd_idx;
                off = ts->b_offset + eid * sctx->sb_slab_bytes;
                len = sctx->sb_slab_bytes;
            }
            if (len == 0u) continue;
            uint64_t d0 = (si == start_i && c == start_comp) ? start_done : 0u;
            if (d0 >= len) continue;

            uint64_t p_first = (off + d0) >> DFM_TT_PAGE_SHIFT;
            uint64_t p_last = (off + len - 1u) >> DFM_TT_PAGE_SHIFT;
            for (uint64_t p = p_first; p <= p_last; p++) {
                if (dfm_tt_seen_find(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p) >= 0) {
                    continue;
                }
                if (seen_count >= window_cap) {
                    full = 1;
                    break;
                }
                int32_t hit = dfm_tt_ht_find(t, fd_idx, p);
                if (hit >= 0) {
                    if ((t->nodes[hit].prefetch_seq & DFM_TT_NODE_PROTECTED_BIT) != 0u) {
                        if (t->lru_head != hit) {
                            dfm_tt_lru_unlink(t, hit);
                            dfm_tt_lru_push_front(t, hit);
                        }
                    } else {
                        if (t->eviction_policy == DFM_TT_POLICY_SLRU &&
                            miss_count + prob_hits >= slru_non_prot) {
                            full = 1;
                            break;
                        }
                        if (t->prob_head != hit) {
                            dfm_tt_prob_unlink(t, hit);
                            dfm_tt_prob_push_front(t, hit);
                        }
                        prob_hits++;
                    }
                    dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p, 0);
                    seen_count++;
                } else {
                    if (t->eviction_policy == DFM_TT_POLICY_SLRU &&
                        miss_count + prob_hits >= slru_non_prot) {
                        full = 1;
                        break;
                    }
                    dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p, 1);
                    miss_keys[miss_count].fd_idx = fd_idx;
                    miss_keys[miss_count].page_idx = p;
                    miss_keys[miss_count].orig_idx = miss_count;
                    miss_count++;
                    seen_count++;
                }
            }
        }
    }

    if (miss_count < DFM_TT_COALESCE_MIN_MISSES) return 0;

    dfm_tt_sort_page_keys(miss_keys, miss_count);

    int32_t sorted_slots[DFM_TT_MAX_BATCH_PAGES];
    uint8_t *page_ptrs[DFM_TT_MAX_BATCH_PAGES];
    uint32_t reserved = 0u;
    int evicted_any = 0;

    for (uint32_t s = 0u; s < miss_count; s++) {
        int32_t slot = dfm_tt_acquire_lru_slot_locked(t, &evicted_any);
        if (slot < 0) break;
        sorted_slots[reserved] = slot;
        page_ptrs[reserved] = dfm_tt_slot_ptr(t, slot);
        reserved++;
    }

    if (reserved < miss_count) {
        for (uint32_t s = 0u; s < reserved; s++) {
            int32_t slot = sorted_slots[s];
            t->nodes[slot].lru_prev = -1;
            t->nodes[slot].lru_next = t->free_head;
            t->nodes[slot].hash_slot = -1;
            t->nodes[slot].prefetch_seq = 0u;
            t->free_head = slot;
        }
        if (evicted_any) dfm_tt_update_cache_stats_locked(t);
        return 0;
    }

    DfmTtIoTask tasks[DFM_TT_MAX_BATCH_PAGES];
    uint32_t task_count = dfm_tt_build_coalesced_tasks(t, miss_keys, reserved, page_ptrs, tasks);
    dfm_tt_io_pool_execute_locked(t, tasks, task_count, reserved);

    uint8_t page_ok[DFM_TT_MAX_BATCH_PAGES];
    uint32_t page_valid[DFM_TT_MAX_BATCH_PAGES];
    uint32_t orig_to_sorted[DFM_TT_MAX_BATCH_PAGES];
    int first_err = 0;
    int first_eof = 0;
    uint64_t total_read_bytes = 0u;

    for (uint32_t s = 0u; s < reserved; s++) {
        orig_to_sorted[miss_keys[s].orig_idx] = s;
        page_ok[s] = 0u;
        page_valid[s] = 0u;
    }

    for (uint32_t ti = 0u; ti < task_count; ti++) {
        uint32_t rs = tasks[ti].run_start;
        uint32_t rc = tasks[ti].page_count;
        if (!tasks[ti].ok) {
            if (!first_eof && first_err == 0) {
                first_eof = tasks[ti].err_eof;
                first_err = tasks[ti].err_errno;
            }
        } else {
            total_read_bytes += tasks[ti].read_bytes;
            for (uint32_t j = 0u; j < rc; j++) {
                page_ok[rs + j] = 1u;
                page_valid[rs + j] = (j + 1u < rc)
                    ? (uint32_t)DFM_TT_PAGE_SIZE
                    : tasks[ti].last_valid_bytes;
            }
        }
    }

    int batch_ok = (!first_eof && first_err == 0);
    if (batch_ok && *prefetch_seq_io == 0u) {
        t->gather_seq = (t->gather_seq + 1u) & DFM_TT_PREFETCH_SEQ_MASK;
        if (t->gather_seq == 0u) t->gather_seq = 1u;
        *prefetch_seq_io = t->gather_seq;
    }
    uint32_t tag_seq = batch_ok ? *prefetch_seq_io : 0u;

    for (uint32_t k = reserved; k > 0u; k--) {
        uint32_t s = orig_to_sorted[k - 1u];
        int32_t slot = sorted_slots[s];
        if (page_ok[s]) {
            dfm_tt_insert_new_slot_locked(
                t, slot, miss_keys[s].fd_idx, miss_keys[s].page_idx, page_valid[s], tag_seq, 0
            );
        } else {
            t->nodes[slot].lru_prev = -1;
            t->nodes[slot].lru_next = t->free_head;
            t->nodes[slot].hash_slot = -1;
            t->nodes[slot].prefetch_seq = 0u;
            t->free_head = slot;
        }
    }

    dfm_tt_update_cache_stats_locked(t);
    atomic_fetch_add_explicit(&t->stat_misses, (uint64_t)reserved, memory_order_relaxed);
    if (total_read_bytes > 0u) {
        atomic_fetch_add_explicit(&t->stat_disk_read_bytes, total_read_bytes, memory_order_relaxed);
    }

    if (!batch_ok) {
        *out_eof = first_eof;
        *out_errno = first_err;
        return -1;
    }
    return 1;
}

static int dfm_tt_read_slab_span_cached_locked(
    DfmTieredTable *t,
    const DfmTtSlabCtx *sctx,
    uint64_t si,
    uint32_t comp,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint64_t len,
    uint32_t *prefetch_seq_io,
    uint64_t *local_hits_io,
    int *out_errno,
    int *out_eof
) {
    uint64_t done = 0u;
    while (done < len) {
        uint64_t cur_off = offset + done;
        uint64_t page_idx = cur_off >> DFM_TT_PAGE_SHIFT;
        uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);

        int32_t hit = dfm_tt_ht_find(t, fd_idx, page_idx);
        if (hit >= 0) {
            uint32_t pseq = t->nodes[hit].prefetch_seq;
            if (*prefetch_seq_io == 0u || (pseq & DFM_TT_PREFETCH_SEQ_MASK) != *prefetch_seq_io) {
                dfm_tt_cache_touch_hit_locked(t, hit);
                (*local_hits_io)++;
            } else {
                dfm_tt_touch_first_consume_locked(t, hit, pseq);
            }
            uint32_t valid = t->nodes[hit].valid_bytes;
            if (page_off >= valid) {
                *out_eof = 1;
                return 0;
            }
            uint64_t avail = (uint64_t)(valid - page_off);
            uint64_t rem = len - done;
            uint64_t take = (rem < avail) ? rem : avail;
            memcpy(dst + done, dfm_tt_slot_ptr(t, hit) + page_off, (size_t)take);
            done += take;
            continue;
        }

        int pref_rc = dfm_tt_prefetch_slab_batch_locked(
            t, sctx, si, comp, done, prefetch_seq_io, out_errno, out_eof
        );
        if (pref_rc < 0) return 0;
        if (pref_rc > 0) continue;

        uint32_t valid = 0u;
        const uint8_t *page_ptr = dfm_tt_fetch_page_miss_locked(
            t, fd_idx, page_idx, &valid, out_errno, out_eof
        );
        if (page_ptr == NULL) return 0;
        if (page_off >= valid) {
            *out_eof = 1;
            return 0;
        }
        uint64_t avail = (uint64_t)(valid - page_off);
        uint64_t rem = len - done;
        uint64_t take = (rem < avail) ? rem : avail;
        memcpy(dst + done, page_ptr + page_off, (size_t)take);
        done += take;
    }
    return 1;
}

static int dfm_tt_read_slab_span_uncached_locked(
    DfmTieredTable *t,
    uint32_t fd_idx,
    uint64_t offset,
    uint8_t *dst,
    uint64_t len,
    int *out_errno,
    int *out_eof
) {
    uint64_t done = 0u;
    while (done < len) {
        uint64_t cur_off = offset + done;
        uint64_t p_first = cur_off >> DFM_TT_PAGE_SHIFT;
        uint64_t p_last_all = (offset + len - 1u) >> DFM_TT_PAGE_SHIFT;
        uint64_t rem_pages = (p_last_all - p_first) + 1u;
        uint32_t n_pages = (rem_pages > (uint64_t)DFM_TT_UNCACHED_BATCH_PAGES)
            ? DFM_TT_UNCACHED_BATCH_PAGES
            : (uint32_t)rem_pages;

        if (n_pages == 1u) {
            uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);
            uint32_t valid = 0u;
            const uint8_t *page_ptr = dfm_tt_fetch_page_uncached_locked(
                t, fd_idx, p_first, &valid, out_errno, out_eof
            );
            if (page_ptr == NULL) return 0;
            if (page_off >= valid) {
                *out_eof = 1;
                return 0;
            }
            uint64_t avail = (uint64_t)(valid - page_off);
            uint64_t rem = len - done;
            uint64_t take = (rem < avail) ? rem : avail;
            memcpy(dst + done, page_ptr + page_off, (size_t)take);
            done += take;
            continue;
        }

        if (t->bounce_pool == NULL) {
            void *pool_mem = NULL;
            size_t pool_bytes = (size_t)DFM_TT_UNCACHED_BATCH_PAGES * (size_t)DFM_TT_PAGE_SIZE;
            int rc = posix_memalign(&pool_mem, t->alloc_align, pool_bytes);
            if (rc == 0 && pool_mem != NULL) {
                t->bounce_pool = (uint8_t *)pool_mem;
                t->bounce_pool_pages = DFM_TT_UNCACHED_BATCH_PAGES;
            }
        }
        if (t->bounce_pool == NULL) {
            /* Fallback: serial page-by-page read into bounce_buf. */
            uint32_t page_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);
            uint32_t valid = 0u;
            const uint8_t *page_ptr = dfm_tt_fetch_page_uncached_locked(
                t, fd_idx, p_first, &valid, out_errno, out_eof
            );
            if (page_ptr == NULL) return 0;
            if (page_off >= valid) {
                *out_eof = 1;
                return 0;
            }
            uint64_t avail = (uint64_t)(valid - page_off);
            uint64_t rem = len - done;
            uint64_t take = (rem < avail) ? rem : avail;
            memcpy(dst + done, page_ptr + page_off, (size_t)take);
            done += take;
            continue;
        }

        DfmTtPageKey keys[DFM_TT_UNCACHED_BATCH_PAGES];
        uint8_t *page_ptrs[DFM_TT_UNCACHED_BATCH_PAGES];
        for (uint32_t s = 0u; s < n_pages; s++) {
            keys[s].fd_idx = fd_idx;
            keys[s].page_idx = p_first + (uint64_t)s;
            keys[s].orig_idx = s;
            page_ptrs[s] = t->bounce_pool + (size_t)s * (size_t)DFM_TT_PAGE_SIZE;
        }

        DfmTtIoTask tasks[DFM_TT_UNCACHED_BATCH_PAGES];
        uint32_t task_count = dfm_tt_build_coalesced_tasks(t, keys, n_pages, page_ptrs, tasks);
        dfm_tt_io_pool_execute_locked(t, tasks, task_count, n_pages);

        int first_err = 0;
        int first_eof = 0;
        uint64_t total_read_bytes = 0u;
        uint32_t last_page_valid = 0u;
        for (uint32_t ti = 0u; ti < task_count; ti++) {
            if (!tasks[ti].ok) {
                if (!first_eof && first_err == 0) {
                    first_eof = tasks[ti].err_eof;
                    first_err = tasks[ti].err_errno;
                }
            } else {
                total_read_bytes += tasks[ti].read_bytes;
                if (ti + 1u == task_count) {
                    last_page_valid = tasks[ti].last_valid_bytes;
                }
            }
        }
        atomic_fetch_add_explicit(&t->stat_misses, (uint64_t)n_pages, memory_order_relaxed);
        if (total_read_bytes > 0u) {
            atomic_fetch_add_explicit(&t->stat_disk_read_bytes, total_read_bytes, memory_order_relaxed);
        }
        if (first_eof || first_err != 0) {
            *out_eof = first_eof;
            *out_errno = first_err;
            return 0;
        }

        uint64_t head_off = cur_off & (uint64_t)DFM_TT_PAGE_MASK;
        uint64_t chunk_valid_total =
            (uint64_t)(n_pages - 1u) * (uint64_t)DFM_TT_PAGE_SIZE + (uint64_t)last_page_valid;
        if (head_off >= chunk_valid_total) {
            *out_eof = 1;
            return 0;
        }
        uint64_t avail = chunk_valid_total - head_off;
        uint64_t rem = len - done;
        uint64_t take = (rem < avail) ? rem : avail;
        memcpy(dst + done, t->bounce_pool + head_off, (size_t)take);
        done += take;
    }
    return 1;
}

/*
 * tiered_table_gather_slabs(handle, table_idx, indices_bin, idx_dtype_atom, slab_rows, zero_oob_bool)
 *
 * Reads contiguous multi-row quantized slabs (e.g. 3D MoE experts {E, N, K}) without
 * CPU dequantization, returning {:ok, {packed_bin, scales_bin, biases_bin_or_nil}}.
 */
static ERL_NIF_TERM nif_tiered_table_gather_slabs(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 6) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    unsigned int table_idx = 0u;
    ErlNifBinary idx_bin;
    ErlNifUInt64 slab_rows_u = 0u;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_get_uint(env, argv[1], &table_idx) ||
        table_idx >= t->num_tables ||
        !enif_inspect_binary(env, argv[2], &idx_bin) ||
        !enif_get_uint64(env, argv[4], &slab_rows_u) ||
        slab_rows_u == 0u) {
        return enif_make_badarg(env);
    }

    uint32_t idx_dtype = 0u;
    size_t idx_elem_bytes = 4u;
    if (enif_is_identical(argv[3], g_atoms.s32)) {
        idx_dtype = 0u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[3], g_atoms.u32)) {
        idx_dtype = 1u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[3], g_atoms.s64)) {
        idx_dtype = 2u;
        idx_elem_bytes = 8u;
    } else {
        return enif_make_badarg(env);
    }

    int zero_oob = 1;
    if (enif_is_identical(argv[5], g_atoms.true_atom)) {
        zero_oob = 1;
    } else if (enif_is_identical(argv[5], g_atoms.false_atom)) {
        zero_oob = 0;
    } else {
        return enif_make_badarg(env);
    }

    if ((idx_bin.size % idx_elem_bytes) != 0u) {
        return enif_make_badarg(env);
    }
    const DfmTtTableSpec *ts = &t->tables[table_idx];
    uint64_t slab_rows = (uint64_t)slab_rows_u;
    if ((ts->rows % slab_rows) != 0u) {
        return enif_make_badarg(env);
    }
    uint64_t num_experts = ts->rows / slab_rows;
    uint64_t n_slabs = (uint64_t)(idx_bin.size / idx_elem_bytes);

    uint64_t w_slab_bytes = 0u, sb_slab_bytes = 0u;
    uint64_t w_total = 0u, sb_total = 0u;
    if (!dfm_tt_mul_u64(slab_rows, (uint64_t)ts->w_row_bytes, &w_slab_bytes) ||
        !dfm_tt_mul_u64(slab_rows, (uint64_t)ts->sb_row_bytes, &sb_slab_bytes) ||
        !dfm_tt_mul_u64(n_slabs, w_slab_bytes, &w_total) ||
        !dfm_tt_mul_u64(n_slabs, sb_slab_bytes, &sb_total) ||
        w_total > (uint64_t)SIZE_MAX || sb_total > (uint64_t)SIZE_MAX) {
        return make_error_binary(env, "output size overflow");
    }

    int has_bias = (ts->mode == 0u);
    ERL_NIF_TERM w_term = 0, s_term = 0, b_term = g_atoms.nil;
    unsigned char *w_raw = enif_make_new_binary(env, (size_t)w_total, &w_term);
    unsigned char *s_raw = enif_make_new_binary(env, (size_t)sb_total, &s_term);
    unsigned char *b_raw = NULL;
    if (!w_raw || !s_raw) {
        return make_error_binary(env, "out of memory");
    }
    if (has_bias) {
        b_raw = enif_make_new_binary(env, (size_t)sb_total, &b_term);
        if (!b_raw) return make_error_binary(env, "out of memory");
    }

    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }

    int io_err = 0;
    int io_eof = 0;
    int ok = 1;

    DfmTtSlabCtx sctx;
    sctx.ts = ts;
    sctx.idx_data = idx_bin.data;
    sctx.idx_dtype = idx_dtype;
    sctx.idx_elem_bytes = idx_elem_bytes;
    sctx.n_slabs = n_slabs;
    sctx.num_experts = num_experts;
    sctx.w_slab_bytes = w_slab_bytes;
    sctx.sb_slab_bytes = sb_slab_bytes;
    sctx.zero_oob = zero_oob;

    if (t->max_slots > 0u) {
        if (DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
            dfm_tt_drain_pf_ready_locked(t);
        }
        uint32_t prefetch_seq = 0u;
        uint64_t local_hits = 0u;
        for (uint64_t si = 0u; si < n_slabs && ok; si++) {
            uint8_t *w_dst = w_raw + (size_t)(si * w_slab_bytes);
            uint8_t *s_dst = s_raw + (size_t)(si * sb_slab_bytes);
            uint8_t *b_dst = has_bias ? (b_raw + (size_t)(si * sb_slab_bytes)) : NULL;

            uint64_t eid = 0u;
            if (!dfm_tt_decode_slab_idx(
                    idx_bin.data, si, idx_dtype, idx_elem_bytes, num_experts, zero_oob, &eid)) {
                memset(w_dst, 0, (size_t)w_slab_bytes);
                memset(s_dst, 0, (size_t)sb_slab_bytes);
                if (has_bias) memset(b_dst, 0, (size_t)sb_slab_bytes);
                continue;
            }
            if (!dfm_tt_read_slab_span_cached_locked(
                    t, &sctx, si, 0u, ts->w_fd_idx, ts->w_offset + eid * w_slab_bytes,
                    w_dst, w_slab_bytes, &prefetch_seq, &local_hits, &io_err, &io_eof) ||
                !dfm_tt_read_slab_span_cached_locked(
                    t, &sctx, si, 1u, ts->s_fd_idx, ts->s_offset + eid * sb_slab_bytes,
                    s_dst, sb_slab_bytes, &prefetch_seq, &local_hits, &io_err, &io_eof)) {
                ok = 0;
                break;
            }
            if (has_bias) {
                if (!dfm_tt_read_slab_span_cached_locked(
                        t, &sctx, si, 2u, ts->b_fd_idx, ts->b_offset + eid * sb_slab_bytes,
                        b_dst, sb_slab_bytes, &prefetch_seq, &local_hits, &io_err, &io_eof)) {
                    ok = 0;
                    break;
                }
            }
        }
        if (local_hits > 0u) {
            atomic_fetch_add_explicit(&t->stat_hits, local_hits, memory_order_relaxed);
        }
    } else {
        for (uint64_t si = 0u; si < n_slabs && ok; si++) {
            uint8_t *w_dst = w_raw + (size_t)(si * w_slab_bytes);
            uint8_t *s_dst = s_raw + (size_t)(si * sb_slab_bytes);
            uint8_t *b_dst = has_bias ? (b_raw + (size_t)(si * sb_slab_bytes)) : NULL;

            uint64_t eid = 0u;
            if (!dfm_tt_decode_slab_idx(
                    idx_bin.data, si, idx_dtype, idx_elem_bytes, num_experts, zero_oob, &eid)) {
                memset(w_dst, 0, (size_t)w_slab_bytes);
                memset(s_dst, 0, (size_t)sb_slab_bytes);
                if (has_bias) memset(b_dst, 0, (size_t)sb_slab_bytes);
                continue;
            }
            if (!dfm_tt_read_slab_span_uncached_locked(
                    t, ts->w_fd_idx, ts->w_offset + eid * w_slab_bytes,
                    w_dst, w_slab_bytes, &io_err, &io_eof) ||
                !dfm_tt_read_slab_span_uncached_locked(
                    t, ts->s_fd_idx, ts->s_offset + eid * sb_slab_bytes,
                    s_dst, sb_slab_bytes, &io_err, &io_eof)) {
                ok = 0;
                break;
            }
            if (has_bias) {
                if (!dfm_tt_read_slab_span_uncached_locked(
                        t, ts->b_fd_idx, ts->b_offset + eid * sb_slab_bytes,
                        b_dst, sb_slab_bytes, &io_err, &io_eof)) {
                    ok = 0;
                    break;
                }
            }
        }
    }

    pthread_mutex_unlock(&t->lock);

    if (!ok) {
        if (io_eof) {
            return enif_make_tuple2(env, g_atoms.error, g_atoms.unexpected_eof);
        }
        return make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, io_err));
    }

    ERL_NIF_TERM triple = enif_make_tuple3(env, w_term, s_term, b_term);
    return enif_make_tuple2(env, g_atoms.ok, triple);
}

/*
 * tiered_table_prefetch_slabs(handle, table_idx, indices_bin, idx_dtype_atom, slab_rows, zero_oob_bool)
 *
 * Non-blocking: enqueues missing backing pages (weights, scales, and biases) for
 * the requested expert slabs onto the bounded background I/O pool (up to 512 pages).
 */
static ERL_NIF_TERM nif_tiered_table_prefetch_slabs(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 6) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    unsigned int table_idx = 0u;
    ErlNifBinary idx_bin;
    ErlNifUInt64 slab_rows_u = 0u;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_get_uint(env, argv[1], &table_idx) ||
        table_idx >= t->num_tables ||
        !enif_inspect_binary(env, argv[2], &idx_bin) ||
        !enif_get_uint64(env, argv[4], &slab_rows_u) ||
        slab_rows_u == 0u) {
        return enif_make_badarg(env);
    }

    uint32_t idx_dtype = 0u;
    size_t idx_elem_bytes = 4u;
    if (enif_is_identical(argv[3], g_atoms.s32)) {
        idx_dtype = 0u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[3], g_atoms.u32)) {
        idx_dtype = 1u;
        idx_elem_bytes = 4u;
    } else if (enif_is_identical(argv[3], g_atoms.s64)) {
        idx_dtype = 2u;
        idx_elem_bytes = 8u;
    } else {
        return enif_make_badarg(env);
    }

    int zero_oob = 1;
    if (enif_is_identical(argv[5], g_atoms.true_atom)) {
        zero_oob = 1;
    } else if (enif_is_identical(argv[5], g_atoms.false_atom)) {
        zero_oob = 0;
    } else {
        return enif_make_badarg(env);
    }

    if ((idx_bin.size % idx_elem_bytes) != 0u) {
        return enif_make_badarg(env);
    }
    const DfmTtTableSpec *ts = &t->tables[table_idx];
    uint64_t slab_rows = (uint64_t)slab_rows_u;
    if ((ts->rows % slab_rows) != 0u) {
        return enif_make_badarg(env);
    }
    uint64_t num_experts = ts->rows / slab_rows;
    uint64_t n_slabs = (uint64_t)(idx_bin.size / idx_elem_bytes);

    uint64_t w_slab_bytes = 0u, sb_slab_bytes = 0u;
    if (!dfm_tt_mul_u64(slab_rows, (uint64_t)ts->w_row_bytes, &w_slab_bytes) ||
        !dfm_tt_mul_u64(slab_rows, (uint64_t)ts->sb_row_bytes, &sb_slab_bytes)) {
        return enif_make_badarg(env);
    }

    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }
    if (t->max_slots == 0u || n_slabs == 0u) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, 0u));
    }
    if (DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
        dfm_tt_drain_pf_ready_locked(t);
    }

    DfmTtSeenEntry seen[DFM_TT_PF_SEEN_CAP];
    for (uint32_t i = 0u; i < DFM_TT_PF_SEEN_CAP; i++) {
        seen[i].val = -1;
    }
    uint32_t cand_fd[DFM_TT_MAX_BATCH_PAGES];
    uint64_t cand_page[DFM_TT_MAX_BATCH_PAGES];
    uint32_t cand_count = 0u;
    uint32_t total_seen = 0u;
    uint64_t total_enqueued = 0u;
    uint32_t num_comps = (ts->mode == 0u) ? 3u : 2u;
    int full = 0;

    for (uint64_t si = 0u; si < n_slabs && !full; si++) {
        uint64_t eid = 0u;
        if (!dfm_tt_decode_slab_idx(
                idx_bin.data, si, idx_dtype, idx_elem_bytes, num_experts, zero_oob, &eid)) {
            continue;
        }
        for (uint32_t c = 0u; c < num_comps && !full; c++) {
            uint32_t fd_idx = 0u;
            uint64_t off = 0u;
            uint64_t len = 0u;
            if (c == 0u) {
                fd_idx = ts->w_fd_idx;
                off = ts->w_offset + eid * w_slab_bytes;
                len = w_slab_bytes;
            } else if (c == 1u) {
                fd_idx = ts->s_fd_idx;
                off = ts->s_offset + eid * sb_slab_bytes;
                len = sb_slab_bytes;
            } else {
                fd_idx = ts->b_fd_idx;
                off = ts->b_offset + eid * sb_slab_bytes;
                len = sb_slab_bytes;
            }
            if (len == 0u) continue;
            uint64_t p_first = off >> DFM_TT_PAGE_SHIFT;
            uint64_t p_last = (off + len - 1u) >> DFM_TT_PAGE_SHIFT;
            for (uint64_t p = p_first; p <= p_last; p++) {
                if (dfm_tt_seen_find(seen, DFM_TT_PF_SEEN_CAP - 1u, fd_idx, p) >= 0) {
                    continue;
                }
                if (total_seen >= DFM_TT_PF_QUEUE_CAP) {
                    full = 1;
                    break;
                }
                dfm_tt_seen_insert(seen, DFM_TT_PF_SEEN_CAP - 1u, fd_idx, p, 1);
                total_seen++;
                cand_fd[cand_count] = fd_idx;
                cand_page[cand_count] = p;
                cand_count++;
                if (cand_count == DFM_TT_MAX_BATCH_PAGES) {
                    total_enqueued += dfm_tt_enqueue_prefetch_pages_locked(
                        t, cand_fd, cand_page, cand_count
                    );
                    cand_count = 0u;
                }
            }
        }
    }

    if (cand_count > 0u) {
        total_enqueued += dfm_tt_enqueue_prefetch_pages_locked(
            t, cand_fd, cand_page, cand_count
        );
    }

    pthread_mutex_unlock(&t->lock);
    return enif_make_tuple2(env, g_atoms.ok, enif_make_uint64(env, total_enqueued));
}

/*
 * tiered_table_prefetch_rows(handle, indices_bin, idx_dtype_atom, zero_oob_bool)
 *
 * Non-blocking: decodes up to DFM_TT_MAX_BATCH_PAGES unique missing pages and
 * enqueues them onto the handle's bounded DfmTtIoPool.
 */
static ERL_NIF_TERM nif_tiered_table_prefetch_rows(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 4) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    ErlNifBinary idx_bin;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        t->dtype == 2u ||
        !enif_inspect_binary(env, argv[1], &idx_bin)) {
        return enif_make_badarg(env);
    }

    uint32_t idx_dtype = 0u;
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

    DfmTtSeenEntry seen[DFM_TT_SEEN_HT_CAP];
    for (uint32_t i = 0; i < DFM_TT_SEEN_HT_CAP; i++) {
        seen[i].val = -1;
    }
    uint32_t cand_fd[DFM_TT_MAX_BATCH_PAGES];
    uint64_t cand_page[DFM_TT_MAX_BATCH_PAGES];
    uint32_t cand_count = 0u;
    int full = 0;

    for (uint64_t tok = 0; tok < n_tok && !full; tok++) {
        const uint8_t *tok_idx_ptr = idx_bin.data + (size_t)(tok * row_idx_bytes);
        for (uint32_t h = 0; h < t->num_tables && !full; h++) {
            const DfmTtTableSpec *ts = &t->tables[h];
            uint64_t row_idx = 0u;
            if (!dfm_tt_decode_row_idx(ts, tok_idx_ptr, h, idx_dtype,
                                       idx_elem_bytes, zero_oob, &row_idx)) {
                continue;
            }
            uint32_t num_comps = (ts->mode == 0u) ? 3u : 2u;
            for (uint32_t c = 0; c < num_comps && !full; c++) {
                uint32_t fd_idx = 0u;
                uint64_t off = 0u;
                uint32_t len = 0u;
                if (c == 0u) {
                    fd_idx = ts->w_fd_idx;
                    off = ts->w_offset + row_idx * (uint64_t)ts->w_row_bytes;
                    len = ts->w_row_bytes;
                } else if (c == 1u) {
                    fd_idx = ts->s_fd_idx;
                    off = ts->s_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    len = ts->sb_row_bytes;
                } else {
                    fd_idx = ts->b_fd_idx;
                    off = ts->b_offset + row_idx * (uint64_t)ts->sb_row_bytes;
                    len = ts->sb_row_bytes;
                }
                if (len == 0u) continue;
                uint64_t p_first = off >> DFM_TT_PAGE_SHIFT;
                uint64_t p_last = (off + (uint64_t)(len - 1u)) >> DFM_TT_PAGE_SHIFT;
                for (uint64_t p = p_first; p <= p_last; p++) {
                    if (dfm_tt_seen_find(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p) >= 0) {
                        continue;
                    }
                    if (cand_count >= DFM_TT_MAX_BATCH_PAGES) {
                        full = 1;
                        break;
                    }
                    dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, p, 1);
                    cand_fd[cand_count] = fd_idx;
                    cand_page[cand_count] = p;
                    cand_count++;
                }
            }
        }
    }

    return dfm_tt_enqueue_prefetch_pages(env, t, cand_fd, cand_page, cand_count);
}

/*
 * tiered_table_prefetch_pages(handle, pairs_bin)
 *
 * pairs_bin packs little-endian {uint32 table_idx, uint64 page_idx} (12 B/entry).
 * Non-blocking: enqueues up to DFM_TT_MAX_BATCH_PAGES unique valid missing pages.
 */
static ERL_NIF_TERM nif_tiered_table_prefetch_pages(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 2) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    ErlNifBinary pairs_bin;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_inspect_binary(env, argv[1], &pairs_bin) ||
        (pairs_bin.size % 12u) != 0u) {
        return enif_make_badarg(env);
    }

    size_t n_pairs = pairs_bin.size / 12u;
    DfmTtSeenEntry seen[DFM_TT_SEEN_HT_CAP];
    for (uint32_t i = 0; i < DFM_TT_SEEN_HT_CAP; i++) {
        seen[i].val = -1;
    }
    uint32_t cand_fd[DFM_TT_MAX_BATCH_PAGES];
    uint64_t cand_page[DFM_TT_MAX_BATCH_PAGES];
    uint32_t cand_count = 0u;

    for (size_t i = 0; i < n_pairs && cand_count < DFM_TT_MAX_BATCH_PAGES; i++) {
        const uint8_t *p = pairs_bin.data + i * 12u;
        uint32_t table_idx = 0u;
        uint64_t page_idx = 0u;
        memcpy(&table_idx, p, 4u);
        memcpy(&page_idx, p + 4u, 8u);
        if (table_idx >= t->num_tables) {
            return enif_make_badarg(env);
        }
        uint32_t fd_idx = t->tables[table_idx].w_fd_idx;
        if (page_idx > ((uint64_t)INT64_MAX >> DFM_TT_PAGE_SHIFT)) continue;
        uint64_t aligned_off = page_idx << DFM_TT_PAGE_SHIFT;
        if (aligned_off >= t->files[fd_idx].size) continue;

        if (dfm_tt_seen_find(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, page_idx) >= 0) {
            continue;
        }
        dfm_tt_seen_insert(seen, DFM_TT_SEEN_HT_CAP - 1u, fd_idx, page_idx, 1);
        cand_fd[cand_count] = fd_idx;
        cand_page[cand_count] = page_idx;
        cand_count++;
    }

    return dfm_tt_enqueue_prefetch_pages(env, t, cand_fd, cand_page, cand_count);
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

    uint64_t uring_en = atomic_load_explicit(&t->stat_io_uring_enabled, memory_order_acquire);
    ERL_NIF_TERM keys[11] = {
        g_atoms.k_cache_bytes,
        g_atoms.k_capacity_bytes,
        g_atoms.k_hits,
        g_atoms.k_misses,
        g_atoms.k_disk_read_bytes,
        g_atoms.k_open_fds,
        g_atoms.k_prefetches,
        g_atoms.k_protected_bytes,
        g_atoms.k_probationary_bytes,
        g_atoms.k_io_uring_enabled,
        g_atoms.k_io_uring_reads
    };
    ERL_NIF_TERM vals[11] = {
        enif_make_uint64(env, atomic_load_explicit(&t->stat_cache_bytes, memory_order_acquire)),
        enif_make_uint64(env, t->capacity_bytes),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_hits, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_misses, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_disk_read_bytes, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_open_fds, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_prefetches, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_protected_bytes, memory_order_acquire)),
        enif_make_uint64(env, atomic_load_explicit(&t->stat_probationary_bytes, memory_order_acquire)),
        (uring_en != 0u) ? g_atoms.true_atom : g_atoms.false_atom,
        enif_make_uint64(env, atomic_load_explicit(&t->stat_io_uring_reads, memory_order_acquire))
    };

    ERL_NIF_TERM map_out = 0;
    if (!enif_make_map_from_arrays(env, keys, vals, 11u, &map_out)) {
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
    while (t->teardown_state == 1) {
        pthread_cond_wait(&t->close_cv, &t->lock);
    }
    if (t->teardown_state == 2) {
        pthread_mutex_unlock(&t->lock);
        return g_atoms.ok;
    }
    t->teardown_state = 1;
    t->closed = 1;
    atomic_store_explicit(&t->closing, 1, memory_order_release);
    pthread_mutex_unlock(&t->lock);

    dfm_tt_io_pool_shutdown(t);

    pthread_mutex_lock(&t->lock);
    dfm_tt_close_files_locked(t);
    dfm_tt_free_cache_locked(t);
    t->teardown_state = 2;
    pthread_cond_broadcast(&t->close_cv);
    pthread_mutex_unlock(&t->lock);
    return g_atoms.ok;
}

static void dfm_tt_sort_direct_chunks(DfmTtDirectChunk *arr, uint32_t n) {
    if (n <= 1u) return;
    static const uint32_t gaps[6] = {132u, 57u, 23u, 10u, 4u, 1u};
    for (uint32_t gi = 0u; gi < 6u; gi++) {
        uint32_t gap = gaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; i++) {
            DfmTtDirectChunk tmp = arr[i];
            uint32_t j = i;
            while (j >= gap) {
                const DfmTtDirectChunk *prev = &arr[j - gap];
                if (prev->fd_idx < tmp.fd_idx ||
                    (prev->fd_idx == tmp.fd_idx && prev->start_page <= tmp.start_page)) {
                    break;
                }
                arr[j] = *prev;
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

static void dfm_tt_unpin_held_backings(DfmTtHeldBacking *arr, uint32_t count) {
    if (!arr) return;
    for (uint32_t i = 0u; i < count; i++) {
        DfmGpuDevice *d = arr[i].dev;
        DfmGpuBacking *bk = arr[i].backing;
        if (d != NULL) {
            if (bk != NULL) {
                pthread_mutex_lock(&d->retire_lock);
                backing_unref_locked(d, bk);
                pthread_mutex_unlock(&d->retire_lock);
            }
            enif_release_resource(d);
        }
    }
}

static int dfm_tt_pin_gpu_buf_backing(
    DfmGpuBuf *b,
    uint64_t min_bytes,
    uint8_t **out_dst,
    DfmTtHeldBacking *out_held,
    int *out_err_kind
) {
    if (!b || !b->dev) {
        *out_err_kind = 2;
        return 0;
    }
    DfmGpuDevice *d = b->dev;
    pthread_mutex_lock(&d->retire_lock);
    if (b->deallocated || b->backing == NULL) {
        pthread_mutex_unlock(&d->retire_lock);
        *out_err_kind = 1;
        return 0;
    }
    DfmGpuBacking *bk = b->backing;
    if (bk->origin != DFM_BACKING_OWNED || !bk->writable || bk->host_mem == NULL) {
        pthread_mutex_unlock(&d->retire_lock);
        *out_err_kind = 2;
        return 0;
    }
    if ((uint64_t)b->nbytes < min_bytes) {
        pthread_mutex_unlock(&d->retire_lock);
        *out_err_kind = 3;
        return 0;
    }
    atomic_fetch_add_explicit(&bk->refcount, 1, memory_order_relaxed);
    *out_dst = (uint8_t *)bk->host_mem;
    pthread_mutex_unlock(&d->retire_lock);
    enif_keep_resource(d);
    out_held->dev = d;
    out_held->backing = bk;
    return 1;
}

static void dfm_tt_async_ticket_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DfmTtAsyncTicket *tk = (DfmTtAsyncTicket *)obj;
    if (tk->sync_init) {
        pthread_mutex_lock(&tk->done_lock);
        while (atomic_load_explicit(&tk->done, memory_order_acquire) == 0) {
            pthread_cond_wait(&tk->done_cv, &tk->done_lock);
        }
        pthread_mutex_unlock(&tk->done_lock);
        pthread_cond_destroy(&tk->done_cv);
        pthread_mutex_destroy(&tk->done_lock);
        tk->sync_init = 0;
    }
    free(tk->chunks);
    tk->chunks = NULL;
    if (tk->held_backings != NULL) {
        dfm_tt_unpin_held_backings(tk->held_backings, tk->num_held_backings);
        free(tk->held_backings);
        tk->held_backings = NULL;
        tk->num_held_backings = 0u;
    }
    if (tk->event != NULL) {
        enif_release_resource(tk->event);
        tk->event = NULL;
    }
    if (tk->table != NULL) {
        enif_release_resource(tk->table);
        tk->table = NULL;
    }
}

/*
 * tiered_table_classify_slabs(handle, table_indices_bin, expert_ids_bin, slab_rows_bin)
 *
 * Returns {:ok, mask_bin} with 1 byte per expert in expert_ids_bin:
 *   1 = all weight/scale/bias pages across all listed tables are SLRU-resident (or OOB)
 *   0 = at least one backing page requires storage I/O
 */
static ERL_NIF_TERM nif_tiered_table_classify_slabs(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 4) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    ErlNifBinary tbl_bin, eid_bin, rows_bin;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_inspect_binary(env, argv[1], &tbl_bin) ||
        !enif_inspect_binary(env, argv[2], &eid_bin) ||
        !enif_inspect_binary(env, argv[3], &rows_bin) ||
        (tbl_bin.size % 4u) != 0u ||
        (eid_bin.size % 8u) != 0u ||
        (rows_bin.size % 8u) != 0u) {
        return enif_make_badarg(env);
    }

    size_t n_tbl = tbl_bin.size / 4u;
    size_t n_exp = eid_bin.size / 8u;
    if (n_tbl == 0u || rows_bin.size != n_tbl * 8u || n_tbl > DFM_TT_MAX_TABLES) {
        return enif_make_badarg(env);
    }

    uint32_t t_idx[64];
    uint64_t s_rows[64];
    uint64_t num_exp[64];
    uint64_t w_slab[64];
    uint64_t sb_slab[64];
    if (n_tbl > 64u) return enif_make_badarg(env);

    for (size_t i = 0u; i < n_tbl; i++) {
        memcpy(&t_idx[i], tbl_bin.data + i * 4u, 4u);
        memcpy(&s_rows[i], rows_bin.data + i * 8u, 8u);
        if (t_idx[i] >= t->num_tables || s_rows[i] == 0u) {
            return enif_make_badarg(env);
        }
        const DfmTtTableSpec *ts = &t->tables[t_idx[i]];
        if ((ts->rows % s_rows[i]) != 0u) return enif_make_badarg(env);
        num_exp[i] = ts->rows / s_rows[i];
        if (!dfm_tt_mul_u64(s_rows[i], (uint64_t)ts->w_row_bytes, &w_slab[i]) ||
            !dfm_tt_mul_u64(s_rows[i], (uint64_t)ts->sb_row_bytes, &sb_slab[i])) {
            return enif_make_badarg(env);
        }
    }

    ERL_NIF_TERM mask_term = 0;
    unsigned char *mask = enif_make_new_binary(env, n_exp, &mask_term);
    if (!mask) return make_error_binary(env, "out of memory");

    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }
    if (t->max_slots > 0u &&
        DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
        dfm_tt_drain_pf_ready_locked(t);
    }

    if (t->max_slots == 0u) {
        for (size_t ei = 0u; ei < n_exp; ei++) {
            int64_t raw = 0;
            memcpy(&raw, eid_bin.data + ei * 8u, 8u);
            mask[ei] = (raw < 0 || (uint64_t)raw >= num_exp[0]) ? 1u : 0u;
        }
    } else {
        for (size_t ei = 0u; ei < n_exp; ei++) {
            int64_t raw = 0;
            memcpy(&raw, eid_bin.data + ei * 8u, 8u);
            if (raw < 0 || (uint64_t)raw >= num_exp[0]) {
                mask[ei] = 1u;
                continue;
            }
            uint64_t eid = (uint64_t)raw;
            int all_hit = 1;
            for (size_t ti = 0u; ti < n_tbl && all_hit; ti++) {
                const DfmTtTableSpec *ts = &t->tables[t_idx[ti]];
                uint32_t ncomp = (ts->mode == 0u) ? 3u : 2u;
                for (uint32_t c = 0u; c < ncomp && all_hit; c++) {
                    uint32_t fd_idx = (c == 0u) ? ts->w_fd_idx : ((c == 1u) ? ts->s_fd_idx : ts->b_fd_idx);
                    uint64_t off = (c == 0u)
                        ? (ts->w_offset + eid * w_slab[ti])
                        : (((c == 1u) ? ts->s_offset : ts->b_offset) + eid * sb_slab[ti]);
                    uint64_t len = (c == 0u) ? w_slab[ti] : sb_slab[ti];
                    if (len == 0u) continue;
                    uint64_t pf = off >> DFM_TT_PAGE_SHIFT;
                    uint64_t pl = (off + len - 1u) >> DFM_TT_PAGE_SHIFT;
                    for (uint64_t p = pf; p <= pl; p++) {
                        if (dfm_tt_ht_find(t, fd_idx, p) < 0) {
                            all_hit = 0;
                            break;
                        }
                    }
                }
            }
            mask[ei] = all_hit ? 1u : 0u;
        }
    }

    pthread_mutex_unlock(&t->lock);
    return enif_make_tuple2(env, g_atoms.ok, mask_term);
}

static int dfm_tt_append_direct_chunk(
    DfmTtDirectChunk **arr_io,
    uint32_t *count_io,
    uint32_t *cap_io,
    const DfmTtDirectChunk *ck
) {
    if (*count_io == *cap_io) {
        uint32_t new_cap = (*cap_io > 0u) ? (*cap_io * 2u) : 64u;
        DfmTtDirectChunk *grown = (DfmTtDirectChunk *)realloc(
            *arr_io, (size_t)new_cap * sizeof(DfmTtDirectChunk)
        );
        if (!grown) return 0;
        *arr_io = grown;
        *cap_io = new_cap;
    }
    (*arr_io)[(*count_io)++] = *ck;
    return 1;
}

/*
 * tiered_table_gather_slabs_gpu_async(
 *   handle, table_indices_bin, expert_ids_bin, slab_rows_bin, dst_bufs_list, event_or_nil, signal_val
 * )
 *
 * Copies SLRU-resident pages directly into writable unified-memory DfmGpuBufs and
 * dispatches all missing pages onto the handle's F_NOCACHE coalesced pread threadpool,
 * signaling event_or_nil to signal_val immediately upon the last I/O chunk completing.
 */
static ERL_NIF_TERM nif_tiered_table_gather_slabs_gpu_async(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 7) return enif_make_badarg(env);

    DfmTieredTable *t = NULL;
    ErlNifBinary tbl_bin, eid_bin, rows_bin;
    ErlNifUInt64 sig_val = 0u;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_TABLE_TYPE, (void **)&t) || !t ||
        !enif_inspect_binary(env, argv[1], &tbl_bin) ||
        !enif_inspect_binary(env, argv[2], &eid_bin) ||
        !enif_inspect_binary(env, argv[3], &rows_bin) ||
        !enif_get_uint64(env, argv[6], &sig_val) ||
        (tbl_bin.size % 4u) != 0u ||
        (eid_bin.size % 8u) != 0u ||
        (rows_bin.size % 8u) != 0u) {
        return enif_make_badarg(env);
    }

    DfmGpuEvent *ev = NULL;
    if (!enif_is_identical(argv[5], g_atoms.nil)) {
        if (!enif_get_resource(env, argv[5], DFM_GPU_EVENT_TYPE, (void **)&ev) || !ev) {
            return enif_make_badarg(env);
        }
    }

    size_t n_tbl = tbl_bin.size / 4u;
    size_t n_exp = eid_bin.size / 8u;
    unsigned int dst_len = 0u;
    if (n_tbl == 0u || n_tbl > 64u || rows_bin.size != n_tbl * 8u ||
        !enif_get_list_length(env, argv[4], &dst_len) || dst_len != (unsigned int)n_tbl) {
        return enif_make_badarg(env);
    }

    uint32_t t_idx[64];
    uint64_t s_rows[64];
    uint64_t num_exp[64];
    uint64_t w_slab[64];
    uint64_t sb_slab[64];
    uint8_t *dst_w[64];
    uint8_t *dst_s[64];
    uint8_t *dst_b[64];
    DfmTtHeldBacking held_backings_stack[192];
    uint32_t n_held = 0u;
    ERL_NIF_TERM pin_err_term = 0;

    ERL_NIF_TERM cur = argv[4], head = 0;
    for (size_t i = 0u; i < n_tbl; i++) {
        memcpy(&t_idx[i], tbl_bin.data + i * 4u, 4u);
        memcpy(&s_rows[i], rows_bin.data + i * 8u, 8u);
        if (t_idx[i] >= t->num_tables || s_rows[i] == 0u) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }
        const DfmTtTableSpec *ts = &t->tables[t_idx[i]];
        if ((ts->rows % s_rows[i]) != 0u) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }
        num_exp[i] = ts->rows / s_rows[i];
        uint64_t w_tot = 0u, sb_tot = 0u;
        if (!dfm_tt_mul_u64(s_rows[i], (uint64_t)ts->w_row_bytes, &w_slab[i]) ||
            !dfm_tt_mul_u64(s_rows[i], (uint64_t)ts->sb_row_bytes, &sb_slab[i]) ||
            !dfm_tt_mul_u64((uint64_t)n_exp, w_slab[i], &w_tot) ||
            !dfm_tt_mul_u64((uint64_t)n_exp, sb_slab[i], &sb_tot)) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }

        const ERL_NIF_TERM *tup = NULL;
        int arity = 0;
        if (!enif_get_list_cell(env, cur, &head, &cur) ||
            !enif_get_tuple(env, head, &arity, &tup) || arity != 3) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }

        DfmGpuBuf *bw = NULL, *bs = NULL, *bb = NULL;
        if (!enif_get_resource(env, tup[0], DFM_GPU_BUF_TYPE, (void **)&bw) || !bw ||
            !enif_get_resource(env, tup[1], DFM_GPU_BUF_TYPE, (void **)&bs) || !bs) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }
        int has_bias = (ts->mode == 0u);
        if (has_bias) {
            if (!enif_get_resource(env, tup[2], DFM_GPU_BUF_TYPE, (void **)&bb) || !bb) {
                dfm_tt_unpin_held_backings(held_backings_stack, n_held);
                return enif_make_badarg(env);
            }
        } else if (!enif_is_identical(tup[2], g_atoms.nil)) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }

        int err_kind = 0;
        if (!dfm_tt_pin_gpu_buf_backing(bw, w_tot, &dst_w[i], &held_backings_stack[n_held], &err_kind)) {
            pin_err_term = (err_kind == 1) ? g_atoms.buffer_deallocated
                : ((err_kind == 3) ? g_atoms.invalid_range : g_atoms.unsupported_device);
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_tuple2(env, g_atoms.error, pin_err_term);
        }
        n_held++;
        if (!dfm_tt_pin_gpu_buf_backing(bs, sb_tot, &dst_s[i], &held_backings_stack[n_held], &err_kind)) {
            pin_err_term = (err_kind == 1) ? g_atoms.buffer_deallocated
                : ((err_kind == 3) ? g_atoms.invalid_range : g_atoms.unsupported_device);
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_tuple2(env, g_atoms.error, pin_err_term);
        }
        n_held++;
        if (has_bias) {
            if (!dfm_tt_pin_gpu_buf_backing(bb, sb_tot, &dst_b[i], &held_backings_stack[n_held], &err_kind)) {
                pin_err_term = (err_kind == 1) ? g_atoms.buffer_deallocated
                    : ((err_kind == 3) ? g_atoms.invalid_range : g_atoms.unsupported_device);
                dfm_tt_unpin_held_backings(held_backings_stack, n_held);
                return enif_make_tuple2(env, g_atoms.error, pin_err_term);
            }
            n_held++;
        } else {
            dst_b[i] = NULL;
        }
    }

    DfmTtAsyncTicket *tk = (DfmTtAsyncTicket *)enif_alloc_resource(
        DFM_TIERED_ASYNC_TICKET_TYPE, sizeof(DfmTtAsyncTicket)
    );
    if (!tk) {
        dfm_tt_unpin_held_backings(held_backings_stack, n_held);
        return make_error_binary(env, "out of memory");
    }
    memset(tk, 0, sizeof(*tk));
    if (pthread_mutex_init(&tk->done_lock, NULL) != 0) {
        dfm_tt_unpin_held_backings(held_backings_stack, n_held);
        enif_release_resource(tk);
        return make_error_binary(env, "ticket mutex init failed");
    }
    if (pthread_cond_init(&tk->done_cv, NULL) != 0) {
        pthread_mutex_destroy(&tk->done_lock);
        dfm_tt_unpin_held_backings(held_backings_stack, n_held);
        enif_release_resource(tk);
        return make_error_binary(env, "ticket cond init failed");
    }
    tk->sync_init = 1;
    atomic_init(&tk->next_chunk, 0u);
    atomic_init(&tk->left_io, 0u);
    atomic_init(&tk->left_all, 0u);
    atomic_init(&tk->done, 1); /* Starts 1 so early error release won't deadlock dtor */
    atomic_init(&tk->err_errno, 0);
    atomic_init(&tk->err_eof, 0);
    atomic_init(&tk->err_closed, 0);

    tk->held_backings = (DfmTtHeldBacking *)malloc(
        (size_t)(n_held > 0u ? n_held : 1u) * sizeof(DfmTtHeldBacking)
    );
    if (!tk->held_backings) {
        dfm_tt_unpin_held_backings(held_backings_stack, n_held);
        enif_release_resource(tk);
        return make_error_binary(env, "out of memory");
    }
    if (n_held > 0u) {
        memcpy(tk->held_backings, held_backings_stack, (size_t)n_held * sizeof(DfmTtHeldBacking));
    }
    tk->num_held_backings = n_held;
    enif_keep_resource(t);
    tk->table = t;
    if (ev != NULL) {
        enif_keep_resource(ev);
        tk->event = ev;
        tk->signal_val = (uint64_t)sig_val;
    }

    DfmTtDirectChunk *chunks = NULL;
    uint32_t chunk_count = 0u;
    uint32_t chunk_cap = 0u;
    int oom = 0;
    int eof_hit = 0;
    uint64_t local_hits = 0u;

    pthread_mutex_lock(&t->lock);
    if (t->closed) {
        pthread_mutex_unlock(&t->lock);
        enif_release_resource(tk);
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }
    if (t->max_slots > 0u &&
        DFM_TT_UNLIKELY(atomic_load_explicit(&t->pool.pf_ready_count, memory_order_acquire) > 0u)) {
        dfm_tt_drain_pf_ready_locked(t);
    }

    for (size_t ti = 0u; ti < n_tbl && !oom && !eof_hit; ti++) {
        const DfmTtTableSpec *ts = &t->tables[t_idx[ti]];
        uint32_t ncomp = (ts->mode == 0u) ? 3u : 2u;
        for (size_t ei = 0u; ei < n_exp && !oom && !eof_hit; ei++) {
            int64_t raw = 0;
            memcpy(&raw, eid_bin.data + ei * 8u, 8u);
            if (raw < 0 || (uint64_t)raw >= num_exp[ti]) {
                memset(dst_w[ti] + (size_t)(ei * w_slab[ti]), 0, (size_t)w_slab[ti]);
                memset(dst_s[ti] + (size_t)(ei * sb_slab[ti]), 0, (size_t)sb_slab[ti]);
                if (dst_b[ti] != NULL) {
                    memset(dst_b[ti] + (size_t)(ei * sb_slab[ti]), 0, (size_t)sb_slab[ti]);
                }
                continue;
            }
            uint64_t eid = (uint64_t)raw;
            for (uint32_t c = 0u; c < ncomp && !oom && !eof_hit; c++) {
                uint32_t fd_idx = (c == 0u) ? ts->w_fd_idx : ((c == 1u) ? ts->s_fd_idx : ts->b_fd_idx);
                uint64_t base_off = (c == 0u)
                    ? (ts->w_offset + eid * w_slab[ti])
                    : (((c == 1u) ? ts->s_offset : ts->b_offset) + eid * sb_slab[ti]);
                uint64_t span_len = (c == 0u) ? w_slab[ti] : sb_slab[ti];
                uint8_t *dst_base = (c == 0u)
                    ? (dst_w[ti] + (size_t)(ei * w_slab[ti]))
                    : (((c == 1u) ? dst_s[ti] : dst_b[ti]) + (size_t)(ei * sb_slab[ti]));

                uint64_t done = 0u;
                while (done < span_len) {
                    uint64_t cur_off = base_off + done;
                    uint64_t p = cur_off >> DFM_TT_PAGE_SHIFT;
                    uint32_t p_off = (uint32_t)(cur_off & (uint64_t)DFM_TT_PAGE_MASK);

                    int32_t hit = (t->max_slots > 0u) ? dfm_tt_ht_find(t, fd_idx, p) : -1;
                    if (hit >= 0) {
                        dfm_tt_cache_touch_hit_locked(t, hit);
                        local_hits++;
                        uint32_t valid = t->nodes[hit].valid_bytes;
                        if (p_off >= valid) {
                            eof_hit = 1;
                            break;
                        }
                        uint64_t avail = (uint64_t)(valid - p_off);
                        uint64_t rem = span_len - done;
                        uint64_t take = (rem < avail) ? rem : avail;
                        memcpy(dst_base + done, dfm_tt_slot_ptr(t, hit) + p_off, (size_t)take);
                        done += take;
                    } else {
                        /* Coalesce consecutive missing pages in this span up to 16 pages (256 KiB). */
                        uint64_t run_start_done = done;
                        uint64_t run_start_off = cur_off;
                        uint64_t run_first_page = p;
                        uint32_t run_head_skip = p_off;
                        uint32_t run_pages = 0u;
                        uint64_t run_copy = 0u;

                        while (done < span_len && run_pages < DFM_TT_COALESCE_MAX_PAGES) {
                            uint64_t co = base_off + done;
                            uint64_t cp = co >> DFM_TT_PAGE_SHIFT;
                            if (run_pages > 0u && cp != run_first_page + (uint64_t)run_pages) break;
                            if (t->max_slots > 0u && dfm_tt_ht_find(t, fd_idx, cp) >= 0) break;
                            uint32_t co_off = (uint32_t)(co & (uint64_t)DFM_TT_PAGE_MASK);
                            uint64_t avail = (uint64_t)DFM_TT_PAGE_SIZE - (uint64_t)co_off;
                            uint64_t rem = span_len - done;
                            uint64_t take = (rem < avail) ? rem : avail;
                            done += take;
                            run_copy += take;
                            run_pages++;
                        }
                        (void)run_start_off;
                        DfmTtDirectChunk ck;
                        ck.fd_idx = fd_idx;
                        ck.fd = t->files[fd_idx].fd;
                        ck.file_size = t->files[fd_idx].size;
                        ck.start_page = run_first_page;
                        ck.page_count = run_pages;
                        ck.head_skip = run_head_skip;
                        ck.copy_len = run_copy;
                        ck.dst = dst_base + run_start_done;
                        if (!dfm_tt_append_direct_chunk(&chunks, &chunk_count, &chunk_cap, &ck)) {
                            oom = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    if (local_hits > 0u) {
        atomic_fetch_add_explicit(&t->stat_hits, local_hits, memory_order_relaxed);
    }

    if (oom || eof_hit) {
        pthread_mutex_unlock(&t->lock);
        free(chunks);
        enif_release_resource(tk);
        return eof_hit
            ? enif_make_tuple2(env, g_atoms.error, g_atoms.unexpected_eof)
            : make_error_binary(env, "out of memory");
    }

    if (chunk_count == 0u) {
        pthread_mutex_unlock(&t->lock);
        free(chunks);
        if (tk->event != NULL) {
            dfm_gpu_event_signal_internal(tk->event, tk->signal_val);
        }
        ERL_NIF_TERM tk_term = enif_make_resource(env, tk);
        enif_release_resource(tk);
        return enif_make_tuple2(env, g_atoms.ok, tk_term);
    }

    dfm_tt_sort_direct_chunks(chunks, chunk_count);
    tk->chunks = chunks;
    tk->chunk_count = chunk_count;
    atomic_store_explicit(&tk->next_chunk, 0u, memory_order_relaxed);
    atomic_store_explicit(&tk->left_io, chunk_count, memory_order_relaxed);
    atomic_store_explicit(&tk->left_all, chunk_count, memory_order_relaxed);
    atomic_store_explicit(&tk->done, 0, memory_order_release);

    dfm_tt_io_pool_ensure_locked(t, 1);
    DfmTtIoPool *p = &t->pool;
    int queued = 0;
    if (p->sync_initialized && p->num_workers > 0u) {
        pthread_mutex_lock(&p->lock);
        if (!p->shutdown) {
            enif_keep_resource(tk);
            tk->pool_ref_held = 1;
            tk->next_queued = NULL;
            if (p->async_tail != NULL) {
                p->async_tail->next_queued = tk;
                p->async_tail = tk;
            } else {
                p->async_head = tk;
                p->async_tail = tk;
            }
            queued = 1;
            pthread_cond_broadcast(&p->work_cv);
        }
        pthread_mutex_unlock(&p->lock);
    }
    pthread_mutex_unlock(&t->lock);

    if (!queued) {
        /* Fallback when threadpool could not spawn: execute inline so event always signals. */
        uint8_t *local_buf = NULL;
        uint32_t local_pages = 0u;
        for (uint32_t ci = 0u; ci < chunk_count; ci++) {
            dfm_tt_exec_direct_chunk(t, tk, &tk->chunks[ci], &local_buf, &local_pages, t->alloc_align);
        }
        free(local_buf);
    }

    ERL_NIF_TERM tk_term = enif_make_resource(env, tk);
    enif_release_resource(tk);
    return enif_make_tuple2(env, g_atoms.ok, tk_term);
}

static ERL_NIF_TERM nif_tiered_table_async_done(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 1) return enif_make_badarg(env);
    DfmTtAsyncTicket *tk = NULL;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_ASYNC_TICKET_TYPE, (void **)&tk) || !tk) {
        return enif_make_badarg(env);
    }
    return (atomic_load_explicit(&tk->done, memory_order_acquire) != 0)
        ? g_atoms.true_atom
        : g_atoms.false_atom;
}

static ERL_NIF_TERM nif_tiered_table_async_wait(
    ErlNifEnv *env,
    int argc,
    const ERL_NIF_TERM argv[]
) {
    if (argc != 1) return enif_make_badarg(env);
    DfmTtAsyncTicket *tk = NULL;
    if (!enif_get_resource(env, argv[0], DFM_TIERED_ASYNC_TICKET_TYPE, (void **)&tk) || !tk) {
        return enif_make_badarg(env);
    }
    if (atomic_load_explicit(&tk->done, memory_order_acquire) == 0) {
        pthread_mutex_lock(&tk->done_lock);
        while (atomic_load_explicit(&tk->done, memory_order_acquire) == 0) {
            pthread_cond_wait(&tk->done_cv, &tk->done_lock);
        }
        pthread_mutex_unlock(&tk->done_lock);
    }
    if (atomic_load_explicit(&tk->err_closed, memory_order_acquire) != 0) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.closed);
    }
    if (atomic_load_explicit(&tk->err_eof, memory_order_acquire) != 0) {
        return enif_make_tuple2(env, g_atoms.error, g_atoms.unexpected_eof);
    }
    int io_err = atomic_load_explicit(&tk->err_errno, memory_order_acquire);
    if (io_err != 0) {
        return make_error_tagged(env, g_atoms.errno_atom, enif_make_int(env, io_err));
    }
    return g_atoms.ok;
}
