/* Parameter validation for QKV post-processing, key compression, and block-sparse selection kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static int32_t dfm_m4_validate_params_kv_qkv(M4ParamValCtx *vc) {
    const M4KernelMeta *meta = vc->meta;
    const DfmM4Cmd *cmd = vc->cmd;
    uint64_t tg_total = vc->tg_total;
    const DfmM4ResolvedArg *rargs = vc->rargs;
    uint16_t rmask = vc->rmask;
    uint16_t wmask = vc->wmask;
    uint16_t full_wmask = vc->full_wmask;
    uint64_t req = 0u;
    uint64_t eb = meta->elem_bytes;
    uint64_t *out_read_bytes = vc->read_bytes;
    uint64_t *out_write_bytes = vc->write_bytes;

    switch (meta->family) {
        case M4_FAM_QKV_POST: {
            M4QkvPostParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.half_d == 0u) return DFM_M4_E_BOUNDS;
            uint64_t dim = 0, tot_rows = 0;
            if (!dfm_m4_mul_u64(p.half_d, 2u, &dim)) return DFM_M4_E_BOUNDS;
            if (!dfm_m4_add_u64(p.q_rows, (uint64_t)p.kv_rows * 2u, &tot_rows)) return DFM_M4_E_BOUNDS;
            if (tot_rows == 0u || tot_rows > UINT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t gx_need = dfm_m4_ceil_div_u64(tot_rows, 4u);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t k_s = (p.k_seq_dim > 0u) ? p.k_seq_dim : p.S;
            uint64_t sh_q = 0, sh_kv = 0;
            if (!dfm_m4_mul_u64(p.S, p.H_q, &sh_q) || !dfm_m4_mul_u64(k_s, p.H_kv, &sh_kv)) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.q_rows > 0u && (p.S == 0u || p.H_q == 0u || sh_q > UINT32_MAX)) ||
                (p.kv_rows > 0u && (k_s == 0u || p.H_kv == 0u || sh_kv > UINT32_MAX))) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            wmask = 0u;
            if (p.q_rows > 0u) wmask |= (uint16_t)(1u << 5);
            if (p.kv_rows > 0u) wmask |= (uint16_t)((1u << 6) | (1u << 7));
            if ((fl & (1u << 9)) != 0u && p.kv_rows > 0u) wmask |= (uint16_t)(1u << 10);
            if ((fl & (1u << 10)) != 0u && p.kv_rows > 0u) wmask |= (uint16_t)(1u << 11);

            /* Helper checks for q_in (0), k_in (1), v_in (2) */
            const uint32_t in_rows[3] = { p.q_rows, p.kv_rows, p.kv_rows };
            const uint32_t sl_st[3] = { p.q_slice_stride, p.k_slice_stride, p.v_slice_stride };
            const uint32_t sl_of[3] = { p.q_slice_off, p.k_slice_off, p.v_slice_off };
            const uint32_t sl_hd[3] = { p.q_slice_heads, p.k_slice_heads, p.v_slice_heads };
            for (int k = 0; k < 3; k++) {
                if (in_rows[k] == 0u) continue;
                uint64_t max_elems = 0;
                if (sl_st[k] == 0u) {
                    if (!dfm_m4_mul_u64(in_rows[k], dim, &max_elems)) return DFM_M4_E_BOUNDS;
                } else {
                    uint64_t slice_span = 0;
                    if (sl_hd[k] == 0u || !dfm_m4_mul_u64(sl_hd[k], dim, &slice_span) ||
                        (uint64_t)sl_st[k] < slice_span) {
                        return DFM_M4_E_BOUNDS;
                    }
                    uint32_t last = in_rows[k] - 1u;
                    uint64_t tok = last / sl_hd[k];
                    uint64_t hd = last % sl_hd[k];
                    uint64_t t1 = 0, t2 = 0, t3 = 0, cand1 = 0;
                    if (!dfm_m4_mul_u64(tok, sl_st[k], &t1) ||
                        !dfm_m4_add_u64(t1, sl_of[k], &t2) ||
                        !dfm_m4_mul_u64(hd + 1u, dim, &t3) ||
                        !dfm_m4_add_u64(t2, t3, &cand1)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    max_elems = cand1;
                    if (tok > 0u) {
                        uint64_t p1 = 0, p2 = 0, cand2 = 0;
                        if (!dfm_m4_mul_u64(tok - 1u, sl_st[k], &p1) ||
                            !dfm_m4_add_u64(p1, sl_of[k], &p2) ||
                            !dfm_m4_add_u64(p2, slice_span, &cand2)) {
                            return DFM_M4_E_BOUNDS;
                        }
                        if (cand2 > max_elems) max_elems = cand2;
                    }
                }
                if (!dfm_m4_mul_u64(max_elems, eb, &req) || !dfm_m4_need_buf(&rargs[k], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << k);
                out_read_bytes[k] = req;
            }
            /* Validate cos (3) and sin (4) max offsets */
            uint64_t cs_span = ((fl & (1u << 6)) != 0u) ? dim : (uint64_t)p.half_d;
            uint64_t cos_tail = ((fl & (1u << 7)) != 0u) ? 1u : cs_span;
            uint64_t sin_tail = ((fl & (1u << 8)) != 0u) ? 1u : cs_span;
            uint64_t max_cos_req = 0u, max_sin_req = 0u;
            for (int which = 0; which < 2; which++) {
                uint32_t nr = (which == 0) ? p.q_rows : p.kv_rows;
                if (nr == 0u) continue;
                uint32_t S_cur = (which == 0) ? p.S : k_s;
                uint32_t H_cur = (which == 0) ? p.H_q : p.H_kv;
                uint64_t sh_cur = (uint64_t)S_cur * (uint64_t)H_cur;
                uint64_t max_b = (uint64_t)(nr - 1u) / sh_cur;
                uint64_t max_s = (max_b > 0u) ? (uint64_t)(S_cur - 1u) : (((uint64_t)(nr - 1u) % sh_cur) / H_cur);
                uint64_t max_h = (max_b > 0u || max_s > 0u) ? (uint64_t)(H_cur - 1u) : ((uint64_t)(nr - 1u) % H_cur);
                uint64_t c0 = 0, c1 = 0, c2 = 0, cs = 0, ct = 0;
                if (!dfm_m4_mul_u64(max_b, p.cos_sb, &c0) ||
                    !dfm_m4_mul_u64(max_s, p.cos_ss, &c1) ||
                    !dfm_m4_mul_u64(max_h, p.cos_sh, &c2) ||
                    !dfm_m4_add_u64(c0, c1, &cs) || !dfm_m4_add_u64(cs, c2, &cs) ||
                    !dfm_m4_add_u64(cs, cos_tail, &ct) ||
                    !dfm_m4_mul_u64(ct, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (req > max_cos_req) max_cos_req = req;
                if (!dfm_m4_mul_u64(max_b, p.sin_sb, &c0) ||
                    !dfm_m4_mul_u64(max_s, p.sin_ss, &c1) ||
                    !dfm_m4_mul_u64(max_h, p.sin_sh, &c2) ||
                    !dfm_m4_add_u64(c0, c1, &cs) || !dfm_m4_add_u64(cs, c2, &cs) ||
                    !dfm_m4_add_u64(cs, sin_tail, &ct) ||
                    !dfm_m4_mul_u64(ct, eb, &req) || !dfm_m4_need_buf(&rargs[4], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (req > max_sin_req) max_sin_req = req;
            }
            if (max_cos_req > 0u) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = max_cos_req;
            }
            if (max_sin_req > 0u) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = max_sin_req;
            }
            if (p.q_rows > 0u) {
                if (!dfm_m4_mul3_u64(p.q_rows, dim, eb, &req) || !dfm_m4_need_buf(&rargs[5], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)(1u << 5);
                out_write_bytes[5] = req;
            }
            if ((fl & (1u << 2)) != 0u) {
                if (!dfm_m4_mul_u64(dim, eb, &req) || !dfm_m4_need_buf(&rargs[8], req, eb)) return DFM_M4_E_BOUNDS;
                if (p.q_rows > 0u) {
                    rmask |= (uint16_t)(1u << 8);
                    out_read_bytes[8] = req;
                }
            }
            if ((fl & (1u << 3)) != 0u) {
                if (!dfm_m4_mul_u64(dim, eb, &req) || !dfm_m4_need_buf(&rargs[9], req, eb)) return DFM_M4_E_BOUNDS;
                if (p.kv_rows > 0u) {
                    rmask |= (uint16_t)(1u << 9);
                    out_read_bytes[9] = req;
                }
            }
            uint64_t max_tbase = p.static_tbase;
            if ((fl & (1u << 11)) != 0u) {
                uint64_t dsz = ((fl & (1u << 12)) != 0u) ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[12], dsz, dsz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 12);
                out_read_bytes[12] = dsz;
                uint64_t dspan = 0;
                if (!dfm_m4_mul_u64(p.dyn_max_start, p.dyn_stride, &dspan) ||
                    !dfm_m4_add_u64(max_tbase, dspan, &max_tbase)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.kv_rows > 0u) {
                uint64_t kv_elems = 0, kv_end = 0;
                if (!dfm_m4_mul_u64(p.kv_rows, dim, &kv_elems) ||
                    !dfm_m4_add_u64(max_tbase, kv_elems, &kv_end) ||
                    !dfm_m4_mul_u64(kv_end, eb, &req) ||
                    !dfm_m4_need_buf(&rargs[6], req, eb) ||
                    !dfm_m4_need_buf(&rargs[7], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t kv_sl_bytes = 0;
                if (!dfm_m4_mul_u64(kv_elems, eb, &kv_sl_bytes)) return DFM_M4_E_BOUNDS;
                if ((fl & (1u << 9)) != 0u) {
                    if (!dfm_m4_need_buf(&rargs[10], kv_sl_bytes, eb)) return DFM_M4_E_BOUNDS;
                    full_wmask |= (uint16_t)(1u << 10);
                    out_write_bytes[10] = kv_sl_bytes;
                }
                if ((fl & (1u << 10)) != 0u) {
                    if (!dfm_m4_need_buf(&rargs[11], kv_sl_bytes, eb)) return DFM_M4_E_BOUNDS;
                    full_wmask |= (uint16_t)(1u << 11);
                    out_write_bytes[11] = kv_sl_bytes;
                }
            }
            break;
        }
        case M4_FAM_QKV_POST_EX: {
            M4QkvPostExParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.H_q == 0u || p.H_kv == 0u ||
                p.D == 0u || p.D > 512u || p.rotary_dim > p.D || (p.rotary_dim & 1u) != 0u ||
                p.capacity < p.T || (p.flags & ~0x3FFFu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int q_norm = (fl & (1u << 0)) != 0u;
            int k_norm = (fl & (1u << 1)) != 0u;
            int q_has_gam = (fl & (1u << 2)) != 0u;
            int k_has_gam = (fl & (1u << 3)) != 0u;
            int q_cbg = (fl & (1u << 4)) != 0u;
            int k_cbg = (fl & (1u << 5)) != 0u;
            int has_gate = (fl & (1u << 6)) != 0u;
            int has_pos_buf = (fl & (1u << 9)) != 0u;
            int pos_is_s32 = (fl & (1u << 10)) != 0u;
            int pos_tree_depths = (fl & (1u << 13)) != 0u;

            if ((q_has_gam && !q_norm) || (k_has_gam && !k_norm) ||
                (q_cbg && !q_has_gam) || (k_cbg && !k_has_gam) ||
                (!has_pos_buf && (pos_is_s32 || pos_tree_depths))) {
                return DFM_M4_E_BOUNDS;
            }
            if (q_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.q_eps_bits) ||
                    (p.q_gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (k_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.k_eps_bits) ||
                    (p.k_gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_pos_buf) {
                uint64_t end_pos = 0u;
                if (!dfm_m4_add_u64(p.pos_static, p.T, &end_pos) || end_pos > p.capacity) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t min_q_hs = has_gate ? ((uint64_t)p.D * 2u) : (uint64_t)p.D;
            if ((uint64_t)p.q_head_stride < min_q_hs) return DFM_M4_E_BOUNDS;

            uint64_t q_span = 0u, k_span = 0u, v_span = 0u;
            if (!dfm_m4_mul_u64(p.H_q, p.q_head_stride, &q_span) ||
                !dfm_m4_mul_u64(p.H_kv, p.D, &k_span)) {
                return DFM_M4_E_BOUNDS;
            }
            v_span = k_span;

            uint64_t q_ts = (p.q_tok_stride == 0u) ? q_span : (uint64_t)p.q_tok_stride;
            uint64_t k_ts = (p.k_tok_stride == 0u) ? k_span : (uint64_t)p.k_tok_stride;
            uint64_t v_ts = (p.v_tok_stride == 0u) ? v_span : (uint64_t)p.v_tok_stride;
            if ((p.q_tok_stride == 0u && p.q_off != 0u) ||
                (p.k_tok_stride == 0u && p.k_off != 0u) ||
                (p.v_tok_stride == 0u && p.v_off != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_end = 0u, k_end = 0u, v_end = 0u;
            if (!dfm_m4_add_u64(p.q_off, q_span, &q_end) || q_end > q_ts ||
                !dfm_m4_add_u64(p.k_off, k_span, &k_end) || k_end > k_ts ||
                !dfm_m4_add_u64(p.v_off, v_span, &v_end) || v_end > v_ts) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t bt = 0u, q_rows = 0u, kv_rows = 0u, kv2 = 0u, tot_rows = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) ||
                !dfm_m4_mul_u64(bt, p.H_q, &q_rows) ||
                !dfm_m4_mul_u64(bt, p.H_kv, &kv_rows) ||
                !dfm_m4_mul_u64(kv_rows, 2u, &kv2) ||
                !dfm_m4_add_u64(q_rows, kv2, &tot_rows) ||
                tot_rows == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(tot_rows, 4u);
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t q_in_req = 0u, k_in_req = 0u, v_in_req = 0u, q_out_req = 0u, kv_cache_req = 0u;
            if (!dfm_m4_mul3_u64(bt, q_ts, eb, &q_in_req) ||
                !dfm_m4_mul3_u64(bt, k_ts, eb, &k_in_req) ||
                !dfm_m4_mul3_u64(bt, v_ts, eb, &v_in_req) ||
                !dfm_m4_mul3_u64(q_rows, p.D, eb, &q_out_req) ||
                !dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, p.D, &kv_cache_req) ||
                !dfm_m4_mul_u64(kv_cache_req, eb, &kv_cache_req) ||
                !dfm_m4_need_buf(&rargs[0], q_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], k_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], v_in_req, eb) ||
                !dfm_m4_need_buf(&rargs[6], q_out_req, eb) ||
                !dfm_m4_need_buf(&rargs[8], kv_cache_req, eb) ||
                !dfm_m4_need_buf(&rargs[9], kv_cache_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = q_in_req;
            out_read_bytes[1] = k_in_req;
            out_read_bytes[2] = v_in_req;

            if (q_has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            if (k_has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[4], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            }
            if (has_pos_buf) {
                uint64_t elem_sz = pos_is_s32 ? 4u : 8u;
                uint64_t pelems = 1u;
                uint64_t psz = elem_sz;
                if (pos_tree_depths) {
                    if (!dfm_m4_add_u64(1u, p.T, &pelems) ||
                        !dfm_m4_mul_u64(pelems, elem_sz, &psz)) {
                        return DFM_M4_E_BOUNDS;
                    }
                }
                if (!dfm_m4_need_buf(&rargs[5], psz, elem_sz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = psz;
            }

            wmask = (uint16_t)((1u << 6) | (1u << 8) | (1u << 9));
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = q_out_req;
            if (has_gate) {
                if (!dfm_m4_need_buf(&rargs[7], q_out_req, eb)) return DFM_M4_E_BOUNDS;
                wmask |= (uint16_t)(1u << 7);
                full_wmask |= (uint16_t)(1u << 7);
                out_write_bytes[7] = q_out_req;
            }
            /* k_cache (8) and v_cache (9) are partial writes; full def comes from preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_KEY_COMPRESS_APPEND: {
            M4KeyCompressAppendParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 32u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.D == 0u || p.D > 512u ||
                p.rotary_dim > p.D || (p.rotary_dim & 1u) != 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.capacity == 0u || (p.flags & ~0xFFu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_norm = (fl & (1u << 0)) != 0u;
            int has_gam = (fl & (1u << 1)) != 0u;
            int cbg = (fl & (1u << 2)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            int pos_tree_depths = (fl & (1u << 7)) != 0u;
            if ((has_gam && !has_norm) || (cbg && !has_gam) ||
                (!has_pos_buf && (pos_is_s32 || pos_tree_depths))) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                    (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (!has_pos_buf) {
                uint64_t end_pos = 0u;
                if (!dfm_m4_add_u64(p.pos_static, p.T, &end_pos) || end_pos > p.capacity) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t tok_stride = (p.raw_tok_stride == 0u) ? (uint64_t)p.D : (uint64_t)p.raw_tok_stride;
            uint64_t raw_end = 0u;
            if ((p.raw_tok_stride == 0u && p.raw_off != 0u) ||
                !dfm_m4_add_u64(p.raw_off, p.D, &raw_end) || raw_end > tok_stride) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u ||
                !dfm_m4_mul_u64(bt, 32u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != bt || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t raw_req = 0u, cache_req = 0u;
            if (!dfm_m4_mul3_u64(bt, tok_stride, eb, &raw_req) ||
                !dfm_m4_mul4_u64(p.B, p.capacity, p.D, eb, &cache_req) ||
                !dfm_m4_need_buf(&rargs[0], raw_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], cache_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], cache_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 3));
            out_read_bytes[0] = raw_req;
            out_read_bytes[3] = cache_req;
            if (has_gam) {
                if (!dfm_m4_mul_u64(p.D, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            }
            if (has_pos_buf) {
                uint64_t elem_sz = pos_is_s32 ? 4u : 8u;
                uint64_t pelems = 1u;
                uint64_t psz = elem_sz;
                if (pos_tree_depths) {
                    if (!dfm_m4_add_u64(1u, p.T, &pelems) ||
                        !dfm_m4_mul_u64(pelems, elem_sz, &psz)) {
                        return DFM_M4_E_BOUNDS;
                    }
                }
                if (!dfm_m4_need_buf(&rargs[2], psz, elem_sz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = psz;
            }
            /* raw_cache (3) and block_cache (4) are partial writes; defined by preceding COPY_BYTES. */
            break;
        }
        case M4_FAM_BLOCK_SCORE_RELU: {
            M4BlockScoreReluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u || p.H_idx == 0u || p.H_idx > 16u ||
                p.D_idx == 0u || p.D_idx > 256u ||
                p.rotary_dim > p.D_idx || (p.rotary_dim & 1u) != 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.block_topk == 0u || p.capacity < p.compress_ratio ||
                p.max_blocks != (p.capacity / p.compress_ratio) || p.max_blocks == 0u ||
                (p.flags & ~0x7Fu) != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_norm = (fl & (1u << 0)) != 0u;
            int has_gam = (fl & (1u << 1)) != 0u;
            int cbg = (fl & (1u << 2)) != 0u;
            int has_pos_buf = (fl & (1u << 3)) != 0u;
            int pos_is_s32 = (fl & (1u << 4)) != 0u;
            if ((has_gam && !has_norm) || (cbg && !has_gam) || (!has_pos_buf && pos_is_s32)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_norm) {
                if (!dfm_m4_f32_is_nonneg_finite(p.eps_bits) ||
                    (p.gamma_shift_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.rotary_dim > 0u) {
                if ((p.log2_theta_bits & 0x7F800000u) == 0x7F800000u ||
                    (p.rope_scale_bits & 0x7F800000u) == 0x7F800000u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t q_span = 0u, kp1 = 0u, sel_len_chk = 0u;
            if (!dfm_m4_mul_u64(p.H_idx, p.D_idx, &q_span) ||
                !dfm_m4_add_u64(p.block_topk, 1u, &kp1) ||
                !dfm_m4_mul_u64(kp1, p.compress_ratio, &sel_len_chk) ||
                sel_len_chk > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_ts = (p.q_tok_stride == 0u) ? q_span : (uint64_t)p.q_tok_stride;
            uint64_t q_end = 0u;
            if ((p.q_tok_stride == 0u && p.q_off != 0u) ||
                !dfm_m4_add_u64(p.q_off, q_span, &q_end) || q_end > q_ts) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bt = 0u, gx_need = dfm_m4_ceil_div_u64(p.max_blocks, 32u), gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u || bt > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != bt || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t q_req = 0u, bc_req = 0u, sc_req = 0u;
            if (!dfm_m4_mul3_u64(bt, q_ts, eb, &q_req) ||
                !dfm_m4_mul4_u64(p.B, p.capacity, p.D_idx, eb, &bc_req) ||
                !dfm_m4_mul3_u64(bt, p.max_blocks, 4u, &sc_req) ||
                !dfm_m4_need_buf(&rargs[0], q_req, eb) ||
                !dfm_m4_need_buf(&rargs[2], bc_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], sc_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 2));
            out_read_bytes[0] = q_req;
            out_read_bytes[2] = bc_req;
            if (has_gam) {
                if (!dfm_m4_mul_u64(p.D_idx, eb, &req) || !dfm_m4_need_buf(&rargs[1], req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req;
            }
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[3], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = psz;
            }
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = sc_req;
            break;
        }
        case M4_FAM_TOPK_SELECT_LARGE_F32: {
            M4TopkSelectLargeParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 256u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.T == 0u ||
                p.compress_ratio == 0u || p.compress_ratio > 64u ||
                p.block_topk == 0u || p.capacity < p.compress_ratio ||
                p.max_blocks != (p.capacity / p.compress_ratio) || p.max_blocks == 0u ||
                (p.flags & ~3u) != 0u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int has_pos_buf = (p.flags & 1u) != 0u;
            int pos_is_s32 = (p.flags & 2u) != 0u;
            if (!has_pos_buf && pos_is_s32) return DFM_M4_E_BOUNDS;

            uint64_t bt = 0u, gx_tot = 0u, kp1 = 0u, sel_len = 0u;
            if (!dfm_m4_mul_u64(p.B, p.T, &bt) || bt == 0u ||
                !dfm_m4_mul_u64(bt, 256u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != bt || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_add_u64(p.block_topk, 1u, &kp1) ||
                !dfm_m4_mul_u64(kp1, p.compress_ratio, &sel_len) || sel_len > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t sc_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(bt, p.max_blocks, 4u, &sc_req) ||
                !dfm_m4_mul3_u64(bt, sel_len, 4u, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], sc_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], out_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = sc_req;
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[1], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = psz;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_req;
            break;
        }
        case M4_FAM_KV_COMPACT_PATH: {
            M4KvCompactPathParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[0] != 128u || cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.B == 0u || p.H_kv == 0u || p.capacity == 0u || p.D == 0u ||
                p.max_tree == 0u || p.max_tree > 32u || (p.flags & ~0xFFu) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint32_t fl = p.flags;
            int has_v = (fl & (1u << 1)) != 0u;
            int has_pos_buf = (fl & (1u << 2)) != 0u;
            int pos_is_s32 = (fl & (1u << 3)) != 0u;
            int has_len_buf = (fl & (1u << 4)) != 0u;
            int len_is_s32 = (fl & (1u << 5)) != 0u;
            int path_is_u32 = (fl & (1u << 6)) != 0u;
            int path_is_s64 = (fl & (1u << 7)) != 0u;
            if ((!has_pos_buf && pos_is_s32) || (!has_len_buf && len_is_s32) ||
                (path_is_u32 && path_is_s64)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.D, 128u);
            uint64_t gx_tot = 0u, gy_need = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                !dfm_m4_mul3_u64(p.B, p.H_kv, has_v ? 2u : 1u, &gy_need) ||
                gy_need == 0u || gy_need > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t cache_elems = 0u, cache_req = 0u;
            uint64_t path_eb = path_is_s64 ? 8u : 4u;
            uint64_t path_req = 0u;
            if (!dfm_m4_mul4_u64(p.B, p.H_kv, p.capacity, p.D, &cache_elems) ||
                !dfm_m4_mul_u64(cache_elems, eb, &cache_req) ||
                !dfm_m4_mul_u64(p.max_tree, path_eb, &path_req) ||
                !dfm_m4_need_buf(&rargs[1], path_req, path_eb) ||
                !dfm_m4_need_buf(&rargs[3], cache_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 1) | (1u << 3));
            out_read_bytes[1] = path_req;
            out_read_bytes[3] = cache_req;
            wmask = (uint16_t)(1u << 3);
            if (has_v) {
                if (!dfm_m4_need_buf(&rargs[4], cache_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = cache_req;
                wmask |= (uint16_t)(1u << 4);
            }
            if (has_pos_buf) {
                uint64_t psz = pos_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[0], psz, psz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = psz;
            }
            if (has_len_buf) {
                uint64_t lsz = len_is_s32 ? 4u : 8u;
                if (!dfm_m4_need_buf(&rargs[2], lsz, lsz)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = lsz;
            }
            /* k_cache (3) and optional v_cache (4) are partial RW; defined by preceding COPY_BYTES. */
            break;
        }
        default:
            return -1;
    }

    vc->rmask = rmask;
    vc->wmask = wmask;
    vc->full_wmask = full_wmask;
    return DFM_M4_OK;
}
