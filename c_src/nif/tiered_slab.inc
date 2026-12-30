#ifndef DFM_NIF_SINGLE_TU
#error "Include only from c_src/dfm_nif.c"
#endif

/* ---------------- Quantized Slab Gather & Prefetch (W3/W4/W6/W8) ---------------- */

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

static inline int dfm_tt_calc_slab_layout(
    const DfmTieredTable *t,
    uint32_t table_idx,
    uint64_t slab_rows,
    uint64_t *out_num_experts,
    uint64_t *out_w_slab_bytes,
    uint64_t *out_sb_slab_bytes
) {
    if (table_idx >= t->num_tables || slab_rows == 0u) return 0;
    const DfmTtTableSpec *ts = &t->tables[table_idx];
    if ((ts->rows % slab_rows) != 0u) return 0;

    uint32_t expected_w_row = 0u;
    if (!dfm_tt_packed_row_bytes(ts->dim, ts->bits, &expected_w_row) ||
        expected_w_row != ts->w_row_bytes) {
        return 0;
    }

    uint64_t w_slab = 0u;
    uint64_t sb_slab = 0u;
    if (!dfm_tt_mul_u64(slab_rows, (uint64_t)ts->w_row_bytes, &w_slab) ||
        !dfm_tt_mul_u64(slab_rows, (uint64_t)ts->sb_row_bytes, &sb_slab)) {
        return 0;
    }

    *out_num_experts = ts->rows / slab_rows;
    *out_w_slab_bytes = w_slab;
    *out_sb_slab_bytes = sb_slab;
    return 1;
}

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
    uint64_t num_experts = 0u;
    uint64_t w_slab_bytes = 0u;
    uint64_t sb_slab_bytes = 0u;
    if (!dfm_tt_calc_slab_layout(
            t, (uint32_t)table_idx, (uint64_t)slab_rows_u,
            &num_experts, &w_slab_bytes, &sb_slab_bytes)) {
        return enif_make_badarg(env);
    }
    const DfmTtTableSpec *ts = &t->tables[table_idx];
    uint64_t n_slabs = (uint64_t)(idx_bin.size / idx_elem_bytes);

    uint64_t w_total = 0u, sb_total = 0u;
    if (!dfm_tt_mul_u64(n_slabs, w_slab_bytes, &w_total) ||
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
    uint64_t num_experts = 0u;
    uint64_t w_slab_bytes = 0u;
    uint64_t sb_slab_bytes = 0u;
    if (!dfm_tt_calc_slab_layout(
            t, (uint32_t)table_idx, (uint64_t)slab_rows_u,
            &num_experts, &w_slab_bytes, &sb_slab_bytes)) {
        return enif_make_badarg(env);
    }
    const DfmTtTableSpec *ts = &t->tables[table_idx];
    uint64_t n_slabs = (uint64_t)(idx_bin.size / idx_elem_bytes);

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
