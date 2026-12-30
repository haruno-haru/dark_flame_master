#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- Async Direct-to-GPU Slab Gather & Residency Classification ---------------- */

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

static void dfm_tt_async_pool_abort_list(struct DfmTtAsyncTicket *head) {
    while (head != NULL) {
        DfmTtAsyncTicket *tk = head;
        head = tk->next_queued;
        tk->next_queued = NULL;
        dfm_tt_async_ticket_abort_remaining(tk);
    }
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

    /* Signal GPU shared event once the last I/O chunk completes to prevent GPU wait deadlock. */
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

static void dfm_tt_async_worker_step_locked(
    DfmTieredTable *t,
    uint8_t **io_buf_io,
    uint32_t *io_buf_pages_io,
    size_t alloc_align
) {
    DfmTtIoPool *p = &t->pool;
    DfmTtAsyncTicket *tk = p->async_head;
    uint32_t ci = atomic_fetch_add_explicit(&tk->next_chunk, 1u, memory_order_relaxed);
    if (ci + 1u >= tk->chunk_count) {
        p->async_head = tk->next_queued;
        if (p->async_head == NULL) p->async_tail = NULL;
        tk->next_queued = NULL;
    }
    pthread_mutex_unlock(&p->lock);

    if (ci < tk->chunk_count) {
        dfm_tt_exec_direct_chunk(t, tk, &tk->chunks[ci], io_buf_io, io_buf_pages_io, alloc_align);
    }

    pthread_mutex_lock(&p->lock);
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
    if (n_tbl == 0u || rows_bin.size != n_tbl * 8u || n_tbl > 64u || n_tbl > DFM_TT_MAX_TABLES) {
        return enif_make_badarg(env);
    }

    uint32_t t_idx[64];
    uint64_t s_rows[64];
    uint64_t num_exp[64];
    uint64_t w_slab[64];
    uint64_t sb_slab[64];

    for (size_t i = 0u; i < n_tbl; i++) {
        memcpy(&t_idx[i], tbl_bin.data + i * 4u, 4u);
        memcpy(&s_rows[i], rows_bin.data + i * 8u, 8u);
        if (!dfm_tt_calc_slab_layout(
                t, t_idx[i], s_rows[i], &num_exp[i], &w_slab[i], &sb_slab[i])) {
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
        if (!dfm_tt_calc_slab_layout(
                t, t_idx[i], s_rows[i], &num_exp[i], &w_slab[i], &sb_slab[i])) {
            dfm_tt_unpin_held_backings(held_backings_stack, n_held);
            return enif_make_badarg(env);
        }
        const DfmTtTableSpec *ts = &t->tables[t_idx[i]];
        uint64_t w_tot = 0u, sb_tot = 0u;
        if (!dfm_tt_mul_u64((uint64_t)n_exp, w_slab[i], &w_tot) ||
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
    if (!queued) {
        /* Pin fds open against concurrent close() until inline fallback finishes. */
        t->inline_async_inflight++;
    }
    pthread_mutex_unlock(&t->lock);

    if (!queued) {
        /* Fallback when threadpool could not spawn: execute inline on this dirty-IO thread. */
        uint8_t *local_buf = NULL;
        uint32_t local_pages = 0u;
        for (uint32_t ci = 0u; ci < chunk_count; ci++) {
            dfm_tt_exec_direct_chunk(t, tk, &tk->chunks[ci], &local_buf, &local_pages, t->alloc_align);
        }
        free(local_buf);

        pthread_mutex_lock(&t->lock);
        if (t->inline_async_inflight > 0u) {
            t->inline_async_inflight--;
        }
        if (t->inline_async_inflight == 0u && t->teardown_state == 1) {
            pthread_cond_broadcast(&t->close_cv);
        }
        pthread_mutex_unlock(&t->lock);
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
