/* Parameter validation for MoE routing, top-k norm, weighted combine, and gather QMM kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static int32_t dfm_m4_validate_params_moe(M4ParamValCtx *vc) {
    const M4KernelMeta *meta = vc->meta;
    const DfmM4Cmd *cmd = vc->cmd;
    uint64_t tg_total = vc->tg_total;
    const DfmM4ResolvedArg *rargs = vc->rargs;
    uint16_t rmask = vc->rmask;
    uint16_t full_wmask = vc->full_wmask;
    uint64_t eb = meta->elem_bytes;
    uint64_t *out_read_bytes = vc->read_bytes;
    uint64_t *out_write_bytes = vc->write_bytes;

    switch (meta->family) {
        case M4_FAM_TOP_K_NORM: {
            M4TopKParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.cols == 0u || p.k == 0u || p.k > 32u || p.k > p.cols ||
                p.norm_mode > 2u || p.val_dtype > 2u || p.idx_dtype > 1u ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.rows > (uint32_t)INT32_MAX || p.cols > (uint32_t)INT32_MAX) return DFM_M4_E_BOUNDS;
            uint64_t tg_need = 0u, gx_need = 0u;
            if (p.cols <= 256u) {
                tg_need = (p.rows == 1u) ? 32u : 128u;
                uint64_t nwarps = tg_need / 32u;
                gx_need = dfm_m4_ceil_div_u64(p.rows, nwarps);
                if (gx_need > 65535u) gx_need = 65535u;
            } else {
                tg_need = 256u;
                gx_need = (p.rows > 65535u) ? 65535u : (uint64_t)p.rows;
            }
            if (tg_total != tg_need ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t val_eb = (p.val_dtype == 2u) ? 4u : 2u;
            uint64_t idx_eb = (p.idx_dtype == 1u) ? 8u : 4u;
            uint64_t in_bytes = 0u, val_bytes = 0u, idx_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.rows, p.cols, eb, &in_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k, val_eb, &val_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k, idx_eb, &idx_bytes) ||
                !dfm_m4_need_buf(&rargs[0], in_bytes, eb) ||
                !dfm_m4_need_buf(&rargs[1], val_bytes, val_eb) ||
                !dfm_m4_need_buf(&rargs[2], idx_bytes, idx_eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = in_bytes;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2));
            out_write_bytes[1] = val_bytes;
            out_write_bytes[2] = idx_bytes;
            break;
        }
        case M4_FAM_TOP_K_RADIX_ZERO:
        case M4_FAM_TOP_K_RADIX_HIST:
        case M4_FAM_TOP_K_RADIX_COMPACT:
        case M4_FAM_TOP_K_RADIX_SORT: {
            M4TopKRadixParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t min_cap = p.splits * p.k;
            if (min_cap < 512u) min_cap = 512u;
            if (tg_total != 256u ||
                p.rows == 0u || p.rows > 4096u ||
                p.cols == 0u || p.cols > (uint32_t)INT32_MAX ||
                p.k == 0u || p.k > 64u || p.k > p.cols ||
                p.splits == 0u || p.splits > 64u ||
                p.in_dtype > 2u || p.norm_mode > 2u || p.val_dtype > 2u || p.idx_dtype > 1u ||
                p.cand_cap < min_cap || p.cand_cap > 4096u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t in_eb = (p.in_dtype == 2u) ? 4u : 2u;
            uint64_t val_eb = (p.val_dtype == 2u) ? 4u : 2u;
            uint64_t idx_eb = (p.idx_dtype == 1u) ? 8u : 4u;
            uint64_t hist_bytes = 0u, cnt_bytes = 0u, cand_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.rows, 2048u, 4u, &hist_bytes) ||
                !dfm_m4_mul_u64(p.rows, 4u, &cnt_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.cand_cap, 4u, &cand_bytes)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_TOP_K_RADIX_ZERO) {
                if (cmd->grid[0] != (uint32_t)(p.rows * 8u) ||
                    cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                    !dfm_m4_need_buf(&rargs[0], hist_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[1], cnt_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                full_wmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_write_bytes[0] = hist_bytes;
                out_write_bytes[1] = cnt_bytes;
            } else if (meta->family == M4_FAM_TOP_K_RADIX_HIST) {
                uint64_t in_bytes = 0u;
                if (cmd->grid[0] != p.splits || cmd->grid[1] != p.rows || cmd->grid[2] != 1u ||
                    !dfm_m4_mul3_u64(p.rows, p.cols, in_eb, &in_bytes) ||
                    !dfm_m4_need_buf(&rargs[0], in_bytes, in_eb) ||
                    !dfm_m4_need_buf(&rargs[1], hist_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = in_bytes;
                out_read_bytes[1] = hist_bytes;
                out_write_bytes[1] = hist_bytes;
            } else if (meta->family == M4_FAM_TOP_K_RADIX_COMPACT) {
                uint64_t in_bytes = 0u;
                if (cmd->grid[0] != p.splits || cmd->grid[1] != p.rows || cmd->grid[2] != 1u ||
                    !dfm_m4_mul3_u64(p.rows, p.cols, in_eb, &in_bytes) ||
                    !dfm_m4_need_buf(&rargs[0], in_bytes, in_eb) ||
                    !dfm_m4_need_buf(&rargs[1], hist_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[2], cand_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[3], cand_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[4], cnt_bytes, 4u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 4));
                out_read_bytes[0] = in_bytes;
                out_read_bytes[1] = hist_bytes;
                out_read_bytes[4] = cnt_bytes;
                full_wmask |= (uint16_t)((1u << 2) | (1u << 3));
                out_write_bytes[2] = cand_bytes;
                out_write_bytes[3] = cand_bytes;
                out_write_bytes[4] = cnt_bytes;
            } else {
                uint64_t val_bytes = 0u, idx_bytes = 0u;
                if (cmd->grid[0] != p.rows || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                    !dfm_m4_mul3_u64(p.rows, p.k, val_eb, &val_bytes) ||
                    !dfm_m4_mul3_u64(p.rows, p.k, idx_eb, &idx_bytes) ||
                    !dfm_m4_need_buf(&rargs[0], cand_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[1], cand_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[2], cnt_bytes, 4u) ||
                    !dfm_m4_need_buf(&rargs[3], val_bytes, val_eb) ||
                    !dfm_m4_need_buf(&rargs[4], idx_bytes, idx_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
                out_read_bytes[0] = cand_bytes;
                out_read_bytes[1] = cand_bytes;
                out_read_bytes[2] = cnt_bytes;
                full_wmask |= (uint16_t)((1u << 3) | (1u << 4));
                out_write_bytes[3] = val_bytes;
                out_write_bytes[4] = idx_bytes;
            }
            break;
        }
        case M4_FAM_WEIGHTED_COMBINE: {
            M4WeightedCombineParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t rg_fl = p.res_gate_flags;
            uint32_t rg_mode = rg_fl & 3u;
            uint32_t rg_bcast = (rg_fl >> 2) & 1u;
            uint32_t rg_dt = (rg_fl >> 3) & 3u;
            uint32_t rg_round_acc = (rg_fl >> 6) & 1u;
            if (tg_total != 128u || p.m_outer == 0u || p.d == 0u ||
                p.m_outer > (uint32_t)INT32_MAX || p.d > (uint32_t)INT32_MAX ||
                p.k > (uint32_t)INT32_MAX ||
                p.x_dtype > 2u || p.w_dtype > 2u || p.res_dtype > 2u ||
                p.epilogue > 2u || (rg_fl & ~0x7Fu) != 0u || rg_mode > 2u) {
                return DFM_M4_E_BOUNDS;
            }
            if (rg_round_acc != 0u && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (rg_mode == 0u) {
                if ((rg_fl & 0x3Fu) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 0u || rg_dt > 2u) return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                if (p.epilogue == 0u || p.res_dtype != meta->aux0) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 2u) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 1u && p.res_dtype != meta->aux0 && cmd->kernel_inplace != 0xFFFFu) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t d_vec = dfm_m4_ceil_div_u64(p.d, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(d_vec, 128u);
            uint64_t gy_need = (p.m_outer > 65535u) ? 65535u : (uint64_t)p.m_outer;
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_eb = (p.x_dtype == 2u) ? 4u : 2u;
            uint64_t w_eb = (p.w_dtype == 2u) ? 4u : 2u;
            uint64_t r_eb = (p.res_dtype == 2u) ? 4u : 2u;
            if (p.k > 0u) {
                uint64_t x_req = 0u, w_req = 0u;
                if (!dfm_m4_mul4_u64(p.m_outer, p.k, p.d, x_eb, &x_req) ||
                    !dfm_m4_mul3_u64(p.m_outer, p.k, w_eb, &w_req) ||
                    !dfm_m4_need_buf(&rargs[0], x_req, x_eb) ||
                    !dfm_m4_need_buf(&rargs[1], w_req, w_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = x_req;
                out_read_bytes[1] = w_req;
            }
            uint64_t o_req = 0u;
            if (!dfm_m4_mul3_u64(p.m_outer, p.d, eb, &o_req) ||
                !dfm_m4_need_buf(&rargs[3], o_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = o_req;
            } else if (p.epilogue == 1u) {
                uint64_t r_req = 0u;
                if (!dfm_m4_mul3_u64(p.m_outer, p.d, r_eb, &r_req) ||
                    !dfm_m4_need_buf(&rargs[2], r_req, r_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = r_req;
            }
            if (rg_mode != 0u) {
                uint64_t g_eb = (rg_dt == 2u) ? 4u : 2u;
                uint64_t g_req = 0u;
                int ok_g = rg_bcast
                    ? dfm_m4_mul_u64(p.m_outer, g_eb, &g_req)
                    : dfm_m4_mul3_u64(p.m_outer, p.d, g_eb, &g_req);
                if (!ok_g || !dfm_m4_need_buf(&rargs[4], g_req, g_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = g_req;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = o_req;
            break;
        }
        case M4_FAM_GATHER_QMM_DEC: {
            M4GatherQmmDecParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t bits = meta->aux1;
            uint32_t gs = (bits == 4u) ? 64u : p.pad0;
            uint64_t w_align = (bits == 4u) ? 16u : 4u;
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.pairs == 0u || p.E == 0u || p.N == 0u || p.K == 0u ||
                p.m_lhs == 0u || p.x_mode > 2u || p.has_bias > 1u ||
                p.rhs_idx_is_s32 > 1u || p.lhs_idx_is_s32 > 1u) {
                return DFM_M4_E_BOUNDS;
            }
            if (bits == 4u) {
                if ((p.K % 64u) != 0u || p.pad0 != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if ((gs != 32u && gs != 64u && gs != 128u) ||
                    (p.K % 32u) != 0u || (p.K % gs) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.x_mode == 0u && p.t_dim == 0u) return DFM_M4_E_BOUNDS;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.pairs || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, rhs_req = 0u, out_req = 0u;
            uint64_t rhs_eb = p.rhs_idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul3_u64(p.m_lhs, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, k_words, 4u, &w_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / gs, eb, &s_req) ||
                !dfm_m4_mul_u64(p.pairs, rhs_eb, &rhs_req) ||
                !dfm_m4_mul3_u64(p.pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, w_align) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], rhs_req, rhs_eb) ||
                !dfm_m4_need_buf(&rargs[6], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = rhs_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            if (p.x_mode == 2u) {
                uint64_t lhs_eb = p.lhs_idx_is_s32 ? 4u : 8u;
                uint64_t lhs_req = 0u;
                if (!dfm_m4_mul_u64(p.pairs, lhs_eb, &lhs_req) ||
                    !dfm_m4_need_buf(&rargs[5], lhs_req, lhs_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = lhs_req;
            }
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_GLU: {
            M4GatherQmmGluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t bits = meta->aux1;
            uint32_t gs = (bits == 4u) ? 64u : p.pad0;
            uint64_t w_align = (bits == 4u) ? 16u : 4u;
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.M == 0u || p.M > 8u || p.K_top == 0u || p.E == 0u || p.N == 0u ||
                p.K == 0u || p.w_rows == 0u ||
                p.has_bias > 1u || p.is_paired > 1u || p.idx_is_s32 > 1u ||
                (p.flags & ~3u) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (bits == 4u) {
                if ((p.K % 64u) != 0u || p.pad0 != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if ((gs != 32u && gs != 64u && gs != 128u) ||
                    (p.K % 32u) != 0u || (p.K % gs) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.is_paired) {
                if (p.w_rows != p.N || p.gate_off != 0u || p.up_off != 0u) return DFM_M4_E_BOUNDS;
            } else {
                uint64_t g_end = 0u, u_end = 0u;
                if (!dfm_m4_add_u64(p.gate_off, p.N, &g_end) || g_end > p.w_rows ||
                    !dfm_m4_add_u64(p.up_off, p.N, &u_end) || u_end > p.w_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t pairs = 0u;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != pairs || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
            uint64_t x_req = 0u, gw_req = 0u, gs_req = 0u, idx_req = 0u, out_req = 0u;
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, k_words, 4u, &gw_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, p.K / gs, eb, &gs_req) ||
                !dfm_m4_mul_u64(pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul3_u64(pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], gw_req, w_align) ||
                !dfm_m4_need_buf(&rargs[2], gs_req, eb) ||
                !dfm_m4_need_buf(&rargs[7], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[8], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 7));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = gw_req;
            out_read_bytes[2] = gs_req;
            out_read_bytes[7] = idx_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], gs_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = gs_req;
            }
            if (p.is_paired) {
                if (!dfm_m4_need_buf(&rargs[4], gw_req, w_align) ||
                    !dfm_m4_need_buf(&rargs[5], gs_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_read_bytes[4] = gw_req;
                out_read_bytes[5] = gs_req;
                if (p.has_bias) {
                    if (!dfm_m4_need_buf(&rargs[6], gs_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 6);
                    out_read_bytes[6] = gs_req;
                }
            }
            full_wmask |= (uint16_t)(1u << 8);
            out_write_bytes[8] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_COMBINE: {
            M4GatherQmmCombineParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t bits = meta->aux1;
            uint32_t gs = 64u;
            uint32_t has_bias = p.has_bias & 1u;
            uint64_t w_align = (bits == 4u) ? 16u : 4u;
            uint32_t rg_fl = p.res_gate_flags;
            uint32_t rg_mode = rg_fl & 3u;
            uint32_t rg_bcast = (rg_fl >> 2) & 1u;
            uint32_t rg_dt = (rg_fl >> 3) & 3u;
            uint32_t rg_round_acc = (rg_fl >> 6) & 1u;
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.M == 0u || p.M > 8u || p.K_top == 0u || p.E == 0u || p.N == 0u ||
                p.K == 0u || p.idx_is_s32 > 1u ||
                p.w_dtype > 2u || p.res_dtype > 2u || p.epilogue > 2u ||
                (rg_fl & ~0x7Fu) != 0u || rg_mode > 2u) {
                return DFM_M4_E_BOUNDS;
            }
            if (bits == 4u) {
                if (p.has_bias > 1u || (p.K % 64u) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                uint32_t gcode = (p.has_bias >> 1) & 3u;
                if ((p.has_bias & ~7u) != 0u || gcode > 2u) return DFM_M4_E_BOUNDS;
                gs = (gcode == 0u) ? 32u : ((gcode == 1u) ? 64u : 128u);
                if ((p.K % 32u) != 0u || (p.K % gs) != 0u) return DFM_M4_E_BOUNDS;
            }
            if (rg_round_acc != 0u && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (rg_mode == 0u) {
                if ((rg_fl & 0x3Fu) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 0u || rg_dt > 2u) return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                if (p.epilogue == 0u || p.res_dtype != meta->aux0) return DFM_M4_E_BOUNDS;
            } else {
                if (p.epilogue == 2u) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
                if (p.epilogue == 1u && p.res_dtype != meta->aux0 && cmd->kernel_inplace != 0xFFFFu) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t pairs = 0u;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.M || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            uint64_t w_eb = (p.w_dtype == 2u) ? 4u : 2u;
            uint64_t r_eb = (p.res_dtype == 2u) ? 4u : 2u;
            uint64_t mid_req = 0u, dw_req = 0u, ds_req = 0u, idx_req = 0u, wr_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(pairs, p.K, eb, &mid_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, k_words, 4u, &dw_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / gs, eb, &ds_req) ||
                !dfm_m4_mul_u64(pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul_u64(pairs, w_eb, &wr_req) ||
                !dfm_m4_mul3_u64(p.M, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], mid_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], dw_req, w_align) ||
                !dfm_m4_need_buf(&rargs[2], ds_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[5], wr_req, w_eb) ||
                !dfm_m4_need_buf(&rargs[7], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5));
            out_read_bytes[0] = mid_req;
            out_read_bytes[1] = dw_req;
            out_read_bytes[2] = ds_req;
            out_read_bytes[4] = idx_req;
            out_read_bytes[5] = wr_req;
            if (has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], ds_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = ds_req;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = out_req;
            } else if (p.epilogue == 1u) {
                uint64_t r_req = 0u;
                if (!dfm_m4_mul3_u64(p.M, p.N, r_eb, &r_req) ||
                    !dfm_m4_need_buf(&rargs[6], r_req, r_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 6);
                out_read_bytes[6] = r_req;
            }
            if (rg_mode != 0u) {
                uint64_t g_eb = (rg_dt == 2u) ? 4u : 2u;
                uint64_t g_req = 0u;
                int ok_g = rg_bcast
                    ? dfm_m4_mul_u64(p.M, g_eb, &g_req)
                    : dfm_m4_mul3_u64(p.M, p.N, g_eb, &g_req);
                if (!ok_g || !dfm_m4_need_buf(&rargs[8], g_req, g_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 8);
                out_read_bytes[8] = g_req;
            }
            full_wmask |= (uint16_t)(1u << 7);
            out_write_bytes[7] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_COMBINE_SHARED: {
            M4GatherQmmCombineSharedParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t bits = meta->aux1;
            uint32_t gs = 64u;
            uint32_t sh_bits = 4u;
            uint32_t sh_gs = 64u;
            uint64_t w_align = (bits == 4u) ? 16u : 4u;
            uint64_t shw_align = (bits == 4u) ? 16u : 4u;
            uint32_t fl = p.flags;
            uint32_t has_bias = fl & 1u;
            uint32_t sh_has_bias = (fl >> 1) & 1u;
            uint32_t idx_is_s32 = (fl >> 2) & 1u;
            uint32_t has_hc = (fl >> 3) & 1u;
            uint32_t hc_round_act = (fl >> 4) & 1u;
            uint32_t rg_fl = p.res_gate_flags;
            uint32_t rg_mode = rg_fl & 3u;
            uint32_t rg_bcast = (rg_fl >> 2) & 1u;
            uint32_t rg_dt = (rg_fl >> 3) & 3u;
            if ((tg_total != 64u && tg_total != 128u) ||
                (p.lanes_per_row != 8u && p.lanes_per_row != 16u && p.lanes_per_row != 32u) ||
                p.M == 0u || p.M > 8u || p.K_top == 0u || p.E == 0u || p.N == 0u ||
                p.K == 0u || p.K_sh == 0u ||
                p.w_dtype > 2u ||
                (rg_fl & ~0x7Fu) != 0u || rg_mode > 2u) {
                return DFM_M4_E_BOUNDS;
            }
            if (bits == 4u) {
                if ((fl & ~0x1Fu) != 0u || (p.K % 64u) != 0u || (p.K_sh % 64u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                uint32_t r_gcode = (fl >> 5) & 3u;
                uint32_t sh_bcode = (fl >> 7) & 3u;
                uint32_t sh_gcode = (fl >> 9) & 3u;
                if ((fl & ~0x7FFu) != 0u || r_gcode > 2u || sh_gcode > 2u) {
                    return DFM_M4_E_BOUNDS;
                }
                gs = (r_gcode == 0u) ? 32u : ((r_gcode == 1u) ? 64u : 128u);
                sh_bits = (sh_bcode == 0u) ? 3u : ((sh_bcode == 1u) ? 4u : ((sh_bcode == 2u) ? 6u : 8u));
                sh_gs = (sh_gcode == 0u) ? 32u : ((sh_gcode == 1u) ? 64u : 128u);
                if ((p.K % 32u) != 0u || (p.K % gs) != 0u ||
                    (p.K_sh % 32u) != 0u || (p.K_sh % sh_gs) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (rg_mode == 0u) {
                if ((rg_fl & 0x3Fu) != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (rg_dt > 2u) return DFM_M4_E_BOUNDS;
            }
            if (!has_hc) {
                if (meta->is_inplace || cmd->kernel_inplace != 0xFFFFu ||
                    hc_round_act != 0u || p.hc_G != 0u || p.hc_s_stride != 0u ||
                    p.hc_s_off != 0u || p.hc_act_mode != 0u ||
                    p.hc_sdiv_bits != 0u || p.hc_smul_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                uint64_t hc_s_end = 0u;
                if (p.hc_G == 0u || p.hc_G > 64u || p.hc_act_mode > 1u ||
                    !dfm_m4_add_u64(p.hc_s_off, p.hc_G, &hc_s_end) || hc_s_end > p.hc_s_stride) {
                    return DFM_M4_E_BOUNDS;
                }
                if (p.hc_act_mode == 1u) {
                    int is_f16 = (meta->aux0 == 1u);
                    int f16_round = is_f16 && (hc_round_act != 0u);
                    if ((f16_round ? !dfm_m4_f32_is_pos_normal_f16(p.hc_sdiv_bits)
                                   : !dfm_m4_f32_is_pos_finite(p.hc_sdiv_bits)) ||
                        (f16_round ? !dfm_m4_f32_is_finite_f16(p.hc_smul_bits)
                                   : ((p.hc_smul_bits & 0x7F800000u) == 0x7F800000u))) {
                        return DFM_M4_E_BOUNDS;
                    }
                } else if (p.hc_sdiv_bits != 0u || p.hc_smul_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t pairs = 0u;
            uint64_t rows_per_tg = tg_total / (uint64_t)p.lanes_per_row;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, tg_total, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != p.M || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
            uint64_t sh_k_words = ((uint64_t)p.K_sh * (uint64_t)sh_bits) / 32u;
            uint64_t idx_eb = idx_is_s32 ? 4u : 8u;
            uint64_t w_eb = (p.w_dtype == 2u) ? 4u : 2u;
            uint64_t mid_req = 0u, dw_req = 0u, ds_req = 0u, idx_req = 0u, wr_req = 0u;
            uint64_t shx_req = 0u, shw_req = 0u, shs_req = 0u, out_req = 0u;
            int out_ok = has_hc
                ? dfm_m4_mul4_u64(p.M, p.hc_G, p.N, eb, &out_req)
                : dfm_m4_mul3_u64(p.M, p.N, eb, &out_req);
            if (!out_ok ||
                !dfm_m4_mul3_u64(pairs, p.K, eb, &mid_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, k_words, 4u, &dw_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / gs, eb, &ds_req) ||
                !dfm_m4_mul_u64(pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul_u64(pairs, w_eb, &wr_req) ||
                !dfm_m4_mul3_u64(p.M, p.K_sh, eb, &shx_req) ||
                !dfm_m4_mul3_u64(p.N, sh_k_words, 4u, &shw_req) ||
                !dfm_m4_mul3_u64(p.N, p.K_sh / sh_gs, eb, &shs_req) ||
                !dfm_m4_need_buf(&rargs[0], mid_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], dw_req, w_align) ||
                !dfm_m4_need_buf(&rargs[2], ds_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[5], wr_req, w_eb) ||
                !dfm_m4_need_buf(&rargs[6], shx_req, eb) ||
                !dfm_m4_need_buf(&rargs[7], shw_req, shw_align) ||
                !dfm_m4_need_buf(&rargs[8], shs_req, eb) ||
                !dfm_m4_need_buf(&rargs[13], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) |
                                (1u << 6) | (1u << 7) | (1u << 8));
            out_read_bytes[0] = mid_req;
            out_read_bytes[1] = dw_req;
            out_read_bytes[2] = ds_req;
            out_read_bytes[4] = idx_req;
            out_read_bytes[5] = wr_req;
            out_read_bytes[6] = shx_req;
            out_read_bytes[7] = shw_req;
            out_read_bytes[8] = shs_req;
            if (has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], ds_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = ds_req;
            }
            if (sh_has_bias) {
                if (!dfm_m4_need_buf(&rargs[9], shs_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 9);
                out_read_bytes[9] = shs_req;
            }
            if (rg_mode != 0u) {
                uint64_t g_eb = (rg_dt == 2u) ? 4u : 2u;
                uint64_t g_req = 0u;
                int ok_g = rg_bcast
                    ? dfm_m4_mul_u64(p.M, g_eb, &g_req)
                    : dfm_m4_mul3_u64(p.M, p.N, g_eb, &g_req);
                if (!ok_g || !dfm_m4_need_buf(&rargs[10], g_req, g_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 10);
                out_read_bytes[10] = g_req;
            }
            if (has_hc) {
                uint64_t hcs_req = 0u;
                if (!dfm_m4_mul3_u64(p.M, p.hc_s_stride, eb, &hcs_req) ||
                    !dfm_m4_need_buf(&rargs[12], hcs_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 12);
                out_read_bytes[12] = hcs_req;
                if (meta->is_inplace) {
                    rmask |= (uint16_t)(1u << 13);
                    out_read_bytes[13] = out_req;
                } else {
                    if (!dfm_m4_need_buf(&rargs[11], out_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 11);
                    out_read_bytes[11] = out_req;
                }
            }
            full_wmask |= (uint16_t)(1u << 13);
            out_write_bytes[13] = out_req;
            break;
        }
        case M4_FAM_MOE_ROUTE_PLAN: {
            M4MoeRoutePlanParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 256u || cmd->grid[0] != 1u || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                p.pairs == 0u || p.pairs > (uint32_t)INT32_MAX ||
                p.E == 0u || p.E > 1024u || (p.bm != 16u && p.bm != 32u) ||
                p.idx_is_s32 > 1u || p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t expected_max_tiles = (uint64_t)(p.pairs / p.bm) + (uint64_t)p.E + 1u;
            if (expected_max_tiles > UINT32_MAX || p.max_tiles != expected_max_tiles) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t idx_eb = p.idx_is_s32 ? 4u : 8u;
            uint64_t idx_req = 0u, sp_req = 0u, td_req = 0u;
            if (!dfm_m4_mul_u64(p.pairs, idx_eb, &idx_req) ||
                !dfm_m4_mul_u64(p.pairs, 4u, &sp_req) ||
                !dfm_m4_mul_u64(p.max_tiles, 16u, &td_req) ||
                !dfm_m4_need_buf(&rargs[0], idx_req, idx_eb) ||
                !dfm_m4_need_buf(&rargs[1], sp_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], td_req, 16u) ||
                !dfm_m4_need_buf(&rargs[3], 4u, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = idx_req;
            full_wmask |= (uint16_t)((1u << 1) | (1u << 2) | (1u << 3));
            out_write_bytes[1] = sp_req;
            out_write_bytes[2] = td_req;
            out_write_bytes[3] = 4u;
            break;
        }
        case M4_FAM_GATHER_QMM_EXPERT: {
            M4GatherQmmExpertParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t bits = meta->aux1;
            uint32_t gs = (bits == 4u) ? 64u : p.pad0;
            uint64_t w_align = (bits == 4u) ? 16u : 4u;
            if (tg_total != 128u || p.pairs == 0u || p.pairs > (uint32_t)INT32_MAX ||
                p.E == 0u || p.E > 1024u || p.N == 0u ||
                p.K == 0u || p.K > (uint32_t)INT32_MAX ||
                p.m_lhs == 0u || p.x_mode > 2u ||
                p.has_bias > 1u || p.lhs_idx_is_s32 > 1u || (p.bm != 16u && p.bm != 32u) ||
                p.max_tiles == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (bits == 4u) {
                if ((p.K % 64u) != 0u || p.pad0 != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if ((gs != 32u && gs != 64u && gs != 128u) ||
                    (p.K % 32u) != 0u || (p.K % gs) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t expected_max_tiles = (uint64_t)(p.pairs / p.bm) + (uint64_t)p.E + 1u;
            if (expected_max_tiles > UINT32_MAX || p.max_tiles != expected_max_tiles) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.x_mode == 0u && p.t_dim == 0u) return DFM_M4_E_BOUNDS;
            uint64_t gy_need = dfm_m4_ceil_div_u64(p.N, 64u);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.max_tiles, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != p.max_tiles || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, sp_req = 0u, td_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.m_lhs, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, k_words, 4u, &w_req) ||
                !dfm_m4_mul4_u64(p.E, p.N, p.K / gs, eb, &s_req) ||
                !dfm_m4_mul_u64(p.pairs, 4u, &sp_req) ||
                !dfm_m4_mul_u64(p.max_tiles, 16u, &td_req) ||
                !dfm_m4_mul3_u64(p.pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, w_align) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], sp_req, 4u) ||
                !dfm_m4_need_buf(&rargs[5], td_req, 16u) ||
                !dfm_m4_need_buf(&rargs[6], 4u, 4u) ||
                !dfm_m4_need_buf(&rargs[8], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = sp_req;
            out_read_bytes[5] = td_req;
            out_read_bytes[6] = 4u;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            if (p.x_mode == 2u) {
                uint64_t lhs_eb = p.lhs_idx_is_s32 ? 4u : 8u;
                uint64_t lhs_req = 0u;
                if (!dfm_m4_mul_u64(p.pairs, lhs_eb, &lhs_req) ||
                    !dfm_m4_need_buf(&rargs[7], lhs_req, lhs_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 7);
                out_read_bytes[7] = lhs_req;
            }
            full_wmask |= (uint16_t)(1u << 8);
            out_write_bytes[8] = out_req;
            break;
        }
        case M4_FAM_GATHER_QMM_EXPERT_GLU: {
            M4GatherQmmExpertGluParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint64_t pairs = 0u;
            if (tg_total != 128u ||
                p.M == 0u || p.K_top == 0u ||
                !dfm_m4_mul_u64(p.M, p.K_top, &pairs) || pairs == 0u || pairs > (uint32_t)INT32_MAX ||
                p.E == 0u || p.E > 1024u || p.N == 0u ||
                p.K == 0u || p.K > (uint32_t)INT32_MAX || (p.K % 64u) != 0u ||
                p.w_rows == 0u || p.has_bias > 1u || p.is_paired > 1u ||
                (p.flags & ~0xFu) != 0u || (p.bm != 16u && p.bm != 32u) ||
                ((p.flags & 8u) != 0u && (p.bm != 16u || (p.flags & 4u) == 0u)) ||
                p.max_tiles == 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.is_paired) {
                if (p.w_rows != p.N || p.gate_off != 0u || p.up_off != 0u) return DFM_M4_E_BOUNDS;
            } else {
                uint64_t g_end = 0u, u_end = 0u;
                if (!dfm_m4_add_u64(p.gate_off, p.N, &g_end) || g_end > p.w_rows ||
                    !dfm_m4_add_u64(p.up_off, p.N, &u_end) || u_end > p.w_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t expected_max_tiles = (pairs / (uint64_t)p.bm) + (uint64_t)p.E + 1u;
            if (expected_max_tiles > UINT32_MAX || p.max_tiles != expected_max_tiles) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t bn = ((p.flags & 8u) != 0u) ? 64u : 32u;
            uint64_t gy_need = dfm_m4_ceil_div_u64(p.N, bn);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.max_tiles, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != p.max_tiles || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, gw_req = 0u, gs_req = 0u, sp_req = 0u, td_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, p.K / 8u, 4u, &gw_req) ||
                !dfm_m4_mul4_u64(p.E, p.w_rows, p.K / 64u, eb, &gs_req) ||
                !dfm_m4_mul_u64(pairs, 4u, &sp_req) ||
                !dfm_m4_mul_u64(p.max_tiles, 16u, &td_req) ||
                !dfm_m4_mul3_u64(pairs, p.N, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], gw_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], gs_req, eb) ||
                !dfm_m4_need_buf(&rargs[7], sp_req, 4u) ||
                !dfm_m4_need_buf(&rargs[8], td_req, 16u) ||
                !dfm_m4_need_buf(&rargs[9], 4u, 4u) ||
                !dfm_m4_need_buf(&rargs[10], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 7) | (1u << 8) | (1u << 9));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = gw_req;
            out_read_bytes[2] = gs_req;
            out_read_bytes[7] = sp_req;
            out_read_bytes[8] = td_req;
            out_read_bytes[9] = 4u;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], gs_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = gs_req;
            }
            if (p.is_paired) {
                if (!dfm_m4_need_buf(&rargs[4], gw_req, 16u) ||
                    !dfm_m4_need_buf(&rargs[5], gs_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 4) | (1u << 5));
                out_read_bytes[4] = gw_req;
                out_read_bytes[5] = gs_req;
                if (p.has_bias) {
                    if (!dfm_m4_need_buf(&rargs[6], gs_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 6);
                    out_read_bytes[6] = gs_req;
                }
            }
            full_wmask |= (uint16_t)(1u << 10);
            out_write_bytes[10] = out_req;
            break;
        }
        default:
            return -1;
    }

    vc->rmask = rmask;
    vc->full_wmask = full_wmask;
    return DFM_M4_OK;
}
