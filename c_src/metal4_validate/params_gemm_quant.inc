/* Parameter validation for dense GEMM, quantized GEMV/NAX, dequant, and quantized gather kernels. */
#ifndef DFM_M4_VALIDATE_INCLUDED
#error "Include only from c_src/dfm_metal4_plan_validate.inc"
#endif

static int32_t dfm_m4_validate_params_gemm_quant(M4ParamValCtx *vc) {
    const M4KernelMeta *meta = vc->meta;
    const DfmM4Cmd *cmd = vc->cmd;
    uint64_t tg_total = vc->tg_total;
    const DfmM4ResolvedArg *rargs = vc->rargs;
    uint16_t rmask = vc->rmask;
    uint16_t full_wmask = vc->full_wmask;
    uint64_t req = 0u;
    uint64_t eb = meta->elem_bytes;
    uint16_t kid = cmd->kernel_id;
    uint64_t *out_read_bytes = vc->read_bytes;
    uint64_t *out_write_bytes = vc->write_bytes;

    switch (meta->family) {
        case M4_FAM_QMM_W4_GEMV:
        case M4_FAM_QMM_W8_GEMV:
        case M4_FAM_QMM_W3_GEMV:
        case M4_FAM_QMM_W6_GEMV:
        case M4_FAM_QMM_W4_NAX:
        case M4_FAM_QMM_W8_NAX:
        case M4_FAM_QMM_W3_NAX:
        case M4_FAM_QMM_W6_NAX:
        case M4_FAM_QMM_W4_STAGED64:
        case M4_FAM_QMM_W4_GEMV_G64:
        case M4_FAM_QMM_W4_GEMV_G64X2:
        case M4_FAM_QMM_W4_GEMV_G64_NARROW:
        case M4_FAM_QMM_W4_GEMV_SHORTK8:
        case M4_FAM_QMM_W4_GEMV_SHORTK16: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) return DFM_M4_E_BOUNDS;
            if (p.has_bias > 1u || p.epilogue > 2u || p.M == 0u || p.N == 0u ||
                p.pad0 != 0u || p.pad1 != 0u) return DFM_M4_E_BOUNDS;
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
            int is_w8 = (meta->family == M4_FAM_QMM_W8_GEMV || meta->family == M4_FAM_QMM_W8_NAX);
            int is_w3 = (meta->family == M4_FAM_QMM_W3_GEMV || meta->family == M4_FAM_QMM_W3_NAX);
            int is_w6 = (meta->family == M4_FAM_QMM_W6_GEMV || meta->family == M4_FAM_QMM_W6_NAX);
            uint32_t bits = is_w3 ? 3u : (is_w6 ? 6u : (is_w8 ? 8u : 4u));
            uint32_t k_align = is_w8 ? 16u : 32u;
            uint64_t w_align = (is_w3 || is_w6) ? 4u : 16u;
            if (p.K > 0u && ((p.K % p.group_size) != 0u || (p.K % k_align) != 0u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_QMM_W4_GEMV_G64_NARROW) {
                uint64_t gx_tot = 0u;
                if (tg_total != 256u || p.M != 1u || p.N == 0u || p.N > 32u ||
                    p.K < 256u || p.group_size != 64u || (p.K % 256u) != 0u ||
                    p.epilogue != 0u || !dfm_m4_mul_u64(p.N, 256u, &gx_tot) ||
                    gx_tot > UINT32_MAX || cmd->grid[0] != p.N ||
                    cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if ((rargs[0].abs_offset & 7u) != 0u) return DFM_M4_E_BOUNDS;
            } else if (meta->family == M4_FAM_QMM_W4_GEMV_G64 ||
                       meta->family == M4_FAM_QMM_W4_GEMV_G64X2 ||
                       meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8 ||
                       meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16) {
                uint64_t tg_need = (meta->family == M4_FAM_QMM_W4_GEMV_G64) ? 64u : 128u;
                uint64_t rpt = 2u;
                if (meta->family == M4_FAM_QMM_W4_GEMV_SHORTK8) rpt = 16u;
                else if (meta->family == M4_FAM_QMM_W4_GEMV_SHORTK16) rpt = 8u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rpt);
                if (tg_total != tg_need || p.M != 1u || p.K == 0u || p.group_size != 64u ||
                    (p.K % 64u) != 0u || cmd->grid[0] != gx_need ||
                    cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if ((rargs[0].abs_offset & 7u) != 0u) return DFM_M4_E_BOUNDS;
            } else if (meta->family == M4_FAM_QMM_W4_GEMV || meta->family == M4_FAM_QMM_W8_GEMV ||
                       meta->family == M4_FAM_QMM_W3_GEMV || meta->family == M4_FAM_QMM_W6_GEMV) {
                if (tg_total != 128u || p.M > 8u) return DFM_M4_E_BOUNDS;
                uint64_t rows_per_tg = (p.M == 1u && is_w8) ? 8u : 4u;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
                if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (meta->family == M4_FAM_QMM_W4_STAGED64) {
                if (tg_total != 128u || cmd->tg[0] != 32u || cmd->tg[1] != 4u || cmd->tg[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if (p.K == 0u || p.group_size != 64u || !p.has_bias ||
                    (p.K % 64u) != 0u ||
                    p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 64u);
                uint64_t gy_need = dfm_m4_ceil_div_u64(p.M, 64u);
                uint64_t prod_tiles = 0u;
                if (!dfm_m4_mul_u64(gy_need, gx_need, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || gy_need > UINT32_MAX / 8u ||
                    cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
                if ((rargs[0].abs_offset & 7u) != 0u || (rargs[5].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!meta->is_inplace && p.epilogue == 1u && (rargs[4].abs_offset & 7u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (tg_total != 128u) return DFM_M4_E_BOUNDS;
                if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux1);
                int is_w4_32x64_half = (meta->family == M4_FAM_QMM_W4_NAX &&
                                        meta->elem_bytes == 2u && meta->aux0 == 32u);
                int reg_bn_ok = (is_w4_32x64_half && p.K > 0u && p.group_size == 64u &&
                                 (p.K % 64u) == 0u && (rargs[0].abs_offset & 7u) == 0u);
                if (reg_bn_ok && p.M <= 16u && cmd->grid[0] == dfm_m4_ceil_div_u64(p.N, 16u)) {
                    tiles_n = cmd->grid[0];
                } else if (reg_bn_ok && p.M <= 32u && cmd->grid[0] == dfm_m4_ceil_div_u64(p.N, 32u)) {
                    tiles_n = cmd->grid[0];
                }
                uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
                uint64_t prod_tiles = 0;
                if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                    cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.K > 0u) {
                uint64_t x_req = 0, w_req = 0, s_req = 0;
                uint64_t k_words = ((uint64_t)p.K * (uint64_t)bits) / 32u;
                if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul3_u64(p.N, k_words, 4u, &w_req) || !dfm_m4_need_buf(&rargs[1], w_req, w_align)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul3_u64(p.N, p.K / p.group_size, eb, &s_req) || !dfm_m4_need_buf(&rargs[2], s_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
                out_read_bytes[0] = x_req;
                out_read_bytes[1] = w_req;
                out_read_bytes[2] = s_req;
                if (p.has_bias) {
                    if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                    rmask |= (uint16_t)(1u << 3);
                    out_read_bytes[3] = s_req;
                }
            }
            if (!dfm_m4_mul3_u64(p.M, p.N, eb, &req) || !dfm_m4_need_buf(&rargs[5], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 5);
                out_read_bytes[5] = req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[4], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            }
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = req;
            break;
        }
        case M4_FAM_QMM_W4_GEMV_G64_FUSED: {
            M4QmmFusedParams p;
            memcpy(&p, cmd->params, sizeof(p));
            int has_rms = (meta->aux0 == 0u || meta->aux0 == 2u);
            int has_swiglu = (meta->aux0 == 1u || meta->aux0 == 2u);
            uint64_t rpt = (meta->aux0 == 0u) ? 2u : 1u;
            if (tg_total != 128u || p.N == 0u || p.K == 0u || (p.K % 64u) != 0u ||
                p.w_rows == 0u || p.has_bias > 1u || (p.flags & ~0xFu) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_rms) {
                if (p.K > 4096u || p.has_bias != 1u || (p.flags & 0xEu) != 2u ||
                    p.gamma_shift_bits != 0u ||
                    !dfm_m4_f32_is_pos_finite(p.denom_bits) ||
                    !dfm_m4_f32_is_nonneg_finite(p.eps_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if ((p.flags & 0xEu) != 0u || p.eps_bits != 0u ||
                    p.denom_bits != 0u || p.gamma_shift_bits != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (has_swiglu) {
                uint64_t g_end = 0u, u_end = 0u;
                if (!dfm_m4_add_u64(p.gate_off, p.N, &g_end) || g_end > p.w_rows ||
                    !dfm_m4_add_u64(p.up_off, p.N, &u_end) || u_end > p.w_rows) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if ((p.flags & 1u) != 0u || p.gate_off != 0u || p.up_off != 0u || p.w_rows != p.N) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rpt);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, out_req = 0u;
            if (!dfm_m4_mul_u64(p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, 8u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_rms && (p.flags & 2u) != 0u) {
                if (!dfm_m4_need_buf(&rargs[1], x_req, 8u)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = x_req;
            }
            if (!dfm_m4_mul3_u64(p.w_rows, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_need_buf(&rargs[2], w_req, 16u)) {
                return DFM_M4_E_BOUNDS;
            }
            if (!dfm_m4_mul3_u64(p.w_rows, p.K / 64u, eb, &s_req) ||
                !dfm_m4_need_buf(&rargs[3], s_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[4], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = s_req;
            }
            if (!dfm_m4_mul_u64(p.N, eb, &out_req) || !dfm_m4_need_buf(&rargs[5], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = x_req;
            out_read_bytes[2] = w_req;
            out_read_bytes[3] = s_req;
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = out_req;
            break;
        }
        case M4_FAM_QMM_W4_GEMV_G64_SWIGLU_AUX: {
            M4QmmSwigluAuxParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.N_main == 0u || p.N_aux == 0u || p.N_aux > 16u ||
                p.K < 64u || (p.K % 64u) != 0u || p.w_rows == 0u ||
                (p.flags & ~7u) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t g_end = 0u, u_end = 0u, gx_need = 0u, gx_tot = 0u;
            if (!dfm_m4_add_u64(p.gate_off, p.N_main, &g_end) || g_end > p.w_rows ||
                !dfm_m4_add_u64(p.up_off, p.N_main, &u_end) || u_end > p.w_rows ||
                !dfm_m4_add_u64(p.N_main, p.N_aux, &gx_need) || gx_need > UINT32_MAX ||
                !dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            int main_bias = (p.flags & 2u) != 0u;
            int aux_bias = (p.flags & 4u) != 0u;
            uint64_t x_req = 0u, wm_req = 0u, sm_req = 0u, wa_req = 0u, sa_req = 0u;
            uint64_t om_req = 0u, oa_req = 0u;
            if (!dfm_m4_mul_u64(p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_mul3_u64(p.w_rows, p.K / 8u, 4u, &wm_req) || !dfm_m4_need_buf(&rargs[1], wm_req, 16u) ||
                !dfm_m4_mul3_u64(p.w_rows, p.K / 64u, eb, &sm_req) || !dfm_m4_need_buf(&rargs[2], sm_req, eb) ||
                !dfm_m4_mul3_u64(p.N_aux, p.K / 8u, 4u, &wa_req) || !dfm_m4_need_buf(&rargs[4], wa_req, 16u) ||
                !dfm_m4_mul3_u64(p.N_aux, p.K / 64u, eb, &sa_req) || !dfm_m4_need_buf(&rargs[5], sa_req, eb) ||
                !dfm_m4_mul_u64(p.N_main, eb, &om_req) || !dfm_m4_need_buf(&rargs[7], om_req, eb) ||
                !dfm_m4_mul_u64(p.N_aux, eb, &oa_req) || !dfm_m4_need_buf(&rargs[8], oa_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = wm_req;
            out_read_bytes[2] = sm_req;
            out_read_bytes[4] = wa_req;
            out_read_bytes[5] = sa_req;
            if (main_bias) {
                if (!dfm_m4_need_buf(&rargs[3], sm_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = sm_req;
            }
            if (aux_bias) {
                if (!dfm_m4_need_buf(&rargs[6], sa_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 6);
                out_read_bytes[6] = sa_req;
            }
            full_wmask |= (uint16_t)((1u << 7) | (1u << 8));
            out_write_bytes[7] = om_req;
            out_write_bytes[8] = oa_req;
            break;
        }
        case M4_FAM_GEMM: {
            M4GemmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.epilogue > 2u || p.M == 0u || p.N == 0u || p.batch_count == 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) return DFM_M4_E_BOUNDS;
            if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux1);
            uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
            uint64_t prod_tiles = 0;
            if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != p.batch_count) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t mk = 0, kn = 0, mn = 0;
            if (!dfm_m4_mul_u64(p.M, p.K, &mk) ||
                !dfm_m4_mul_u64(p.K, p.N, &kn) ||
                !dfm_m4_mul_u64(p.M, p.N, &mn)) {
                return DFM_M4_E_BOUNDS;
            }
            /* Prevent concurrent cross-batch output write races (out_batch_stride == 0 or overlapping). */
            if (p.batch_count > 1u && (uint64_t)p.out_batch_stride < mn) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t a_elems = mk, b_elems = kn, o_elems = mn;
            if (p.batch_count > 1u) {
                uint64_t bm1 = (uint64_t)(p.batch_count - 1u);
                uint64_t sa = 0, sb = 0, so = 0;
                if (!dfm_m4_mul_u64(bm1, p.a_batch_stride, &sa) || !dfm_m4_add_u64(sa, mk, &a_elems) ||
                    !dfm_m4_mul_u64(bm1, p.b_batch_stride, &sb) || !dfm_m4_add_u64(sb, kn, &b_elems) ||
                    !dfm_m4_mul_u64(bm1, p.out_batch_stride, &so) || !dfm_m4_add_u64(so, mn, &o_elems)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            if (p.K > 0u) {
                uint64_t a_req = 0, b_req = 0;
                if (!dfm_m4_mul_u64(a_elems, eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul_u64(b_elems, eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = a_req;
                out_read_bytes[1] = b_req;
            }
            if (!dfm_m4_mul_u64(o_elems, eb, &req) || !dfm_m4_need_buf(&rargs[3], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[2], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = req;
            }
            uint64_t contig_out = 0;
            if (dfm_m4_mul3_u64(p.batch_count, mn, eb, &contig_out) &&
                (p.batch_count == 1u || (uint64_t)p.out_batch_stride == mn)) {
                full_wmask |= (uint16_t)(1u << 3);
                out_write_bytes[3] = contig_out;
            }
            break;
        }
        case M4_FAM_GEMM_V2_FP8:
        case M4_FAM_GEMM_V2_INT8:
        case M4_FAM_QMM_INT8_SUBBYTE:
        case M4_FAM_GEMM_V2_FP8_PERSIST: {
            M4GemmV2Params p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.M == 0u || p.N == 0u || p.K < 32u || (p.K % 32u) != 0u ||
                p.batch_count == 0u || p.epilogue > 2u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX ||
                p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) {
                return DFM_M4_E_BOUNDS;
            }

            uint64_t o_eb = 0u;
            uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux0);
            uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, 64u);
            uint64_t prod_tiles = 0u;
            if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u) {
                return DFM_M4_E_BOUNDS;
            }

            if (meta->family == M4_FAM_GEMM_V2_FP8) {
                if (p.out_dtype > 2u || p.persist_tgs != 0u) return DFM_M4_E_BOUNDS;
                if (meta->aux1 == 0u && (p.N % 32u) != 0u) return DFM_M4_E_BOUNDS;
                o_eb = (p.out_dtype == 2u) ? 4u : 2u;
                if (cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m ||
                    cmd->grid[2] != p.batch_count) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (meta->family == M4_FAM_GEMM_V2_FP8_PERSIST) {
                if (p.out_dtype > 2u || p.epilogue != 0u) return DFM_M4_E_BOUNDS;
                if (vc->ctx == NULL || vc->ctx->persistent_tg_128 == 0u ||
                    p.persist_tgs == 0u || p.persist_tgs > vc->ctx->persistent_tg_128) {
                    return DFM_M4_E_BOUNDS;
                }
                o_eb = (p.out_dtype == 2u) ? 4u : 2u;
                if (cmd->grid[0] != p.persist_tgs || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (meta->family == M4_FAM_GEMM_V2_INT8) {
                if (p.out_dtype != 3u || p.persist_tgs != 0u) return DFM_M4_E_BOUNDS;
                if (meta->aux1 == 0u && (p.N % 32u) != 0u) return DFM_M4_E_BOUNDS;
                o_eb = 4u;
                if (cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m ||
                    cmd->grid[2] != p.batch_count) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                /* M4_FAM_QMM_INT8_SUBBYTE (W4 / W2 packed NT -> s32) */
                if (p.out_dtype != 3u || p.epilogue > 1u || p.persist_tgs != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
                o_eb = 4u;
                if (cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m ||
                    cmd->grid[2] != p.batch_count) {
                    return DFM_M4_E_BOUNDS;
                }
            }

            uint64_t mk = 0u, b_slice_bytes = 0u, mn = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K, &mk) || !dfm_m4_mul_u64(p.M, p.N, &mn)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_QMM_INT8_SUBBYTE) {
                uint32_t k_div = (meta->aux1 == 4u) ? 2u : 4u;
                if (!dfm_m4_mul_u64(p.N, p.K / k_div, &b_slice_bytes)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (!dfm_m4_mul_u64(p.K, p.N, &b_slice_bytes)) {
                    return DFM_M4_E_BOUNDS;
                }
            }

            if (p.batch_count > 1u) {
                if ((uint64_t)p.out_batch_stride < mn) return DFM_M4_E_BOUNDS;
                if ((p.a_batch_stride % 16u) != 0u || (p.b_batch_stride % 16u) != 0u) {
                    return DFM_M4_E_BOUNDS;
                }
            }

            uint64_t a_bytes = mk, b_bytes = b_slice_bytes, o_elems = mn;
            if (p.batch_count > 1u) {
                uint64_t bm1 = (uint64_t)(p.batch_count - 1u);
                uint64_t sa = 0u, sb = 0u, so = 0u;
                if (!dfm_m4_mul_u64(bm1, p.a_batch_stride, &sa) || !dfm_m4_add_u64(sa, mk, &a_bytes) ||
                    !dfm_m4_mul_u64(bm1, p.b_batch_stride, &sb) || !dfm_m4_add_u64(sb, b_slice_bytes, &b_bytes) ||
                    !dfm_m4_mul_u64(bm1, p.out_batch_stride, &so) || !dfm_m4_add_u64(so, mn, &o_elems)) {
                    return DFM_M4_E_BOUNDS;
                }
            }

            if (!dfm_m4_need_buf(&rargs[0], a_bytes, 16u) ||
                !dfm_m4_need_buf(&rargs[1], b_bytes, 16u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = a_bytes;
            out_read_bytes[1] = b_bytes;

            uint64_t o_req = 0u;
            if (!dfm_m4_mul_u64(o_elems, o_eb, &o_req) || !dfm_m4_need_buf(&rargs[3], o_req, o_eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = o_req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[2], o_req, o_eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = o_req;
            }
            uint64_t contig_out = 0u;
            if (dfm_m4_mul3_u64(p.batch_count, mn, o_eb, &contig_out) &&
                (p.batch_count == 1u || (uint64_t)p.out_batch_stride == mn)) {
                full_wmask |= (uint16_t)(1u << 3);
                out_write_bytes[3] = contig_out;
            }
            break;
        }
        case M4_FAM_QUANT_DEQUANT: {
            M4QuantDequantParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.k_in == 0u ||
                (p.bits != 3u && p.bits != 4u && p.bits != 6u && p.bits != 8u) ||
                (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) ||
                p.has_bias > 1u || (p.k_in % 16u) != 0u || (p.k_in % p.group_size) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.bits == 3u || p.bits == 6u) && (p.k_in % 32u) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t chunks = 0, gx_tot = 0;
            if (!dfm_m4_mul_u64(p.rows, p.k_in >> 4, &chunks) || chunks == 0u || chunks > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(chunks, cmd->tg[0]);
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.k_in * (uint64_t)p.bits) / 32u;
            uint64_t w_bytes = 0, sg_bytes = 0, dst_bytes = 0;
            if (!dfm_m4_mul3_u64(p.rows, k_words, 4u, &w_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k_in / p.group_size, eb, &sg_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k_in, eb, &dst_bytes) ||
                !dfm_m4_need_buf(&rargs[0], w_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[1], sg_bytes, eb) ||
                (p.has_bias && !dfm_m4_need_buf(&rargs[2], sg_bytes, eb)) ||
                !dfm_m4_need_buf(&rargs[3], dst_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = w_bytes;
            out_read_bytes[1] = sg_bytes;
            if (p.has_bias) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = sg_bytes;
            }
            full_wmask |= (uint16_t)(1u << 3);
            out_write_bytes[3] = dst_bytes;
            break;
        }
        case M4_FAM_QMM_MXFP4_GEMV:
        case M4_FAM_QMM_MXFP4_NAX:
        case M4_FAM_QMM_MXFP4_HW_F16: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.group_size != 32u || p.has_bias != 0u || p.epilogue > 2u ||
                p.M == 0u || p.N == 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->family == M4_FAM_QMM_MXFP4_HW_F16 && p.K < 32u) return DFM_M4_E_BOUNDS;
            if (p.K > 0u && (p.K % 32u) != 0u) return DFM_M4_E_BOUNDS;

            if (meta->family == M4_FAM_QMM_MXFP4_GEMV) {
                if (tg_total != 128u || p.M > 8u) return DFM_M4_E_BOUNDS;
                uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 4u);
                if (cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (tg_total != 128u) return DFM_M4_E_BOUNDS;
                if (p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX ||
                    p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux1);
                uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
                uint64_t prod_tiles = 0u;
                if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                    cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != 1u) {
                    return DFM_M4_E_BOUNDS;
                }
            }

            if (p.K > 0u) {
                uint64_t x_req = 0u, w_req = 0u, s_req = 0u;
                if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) || !dfm_m4_need_buf(&rargs[0], x_req, eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul3_u64(p.N, p.K / 8u, 4u, &w_req) || !dfm_m4_need_buf(&rargs[1], w_req, 16u)) {
                    return DFM_M4_E_BOUNDS;
                }
                if (!dfm_m4_mul_u64(p.N, p.K / 32u, &s_req) || !dfm_m4_need_buf(&rargs[2], s_req, 1u)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
                out_read_bytes[0] = x_req;
                out_read_bytes[1] = w_req;
                out_read_bytes[2] = s_req;
            }
            if (!dfm_m4_mul3_u64(p.M, p.N, eb, &req) || !dfm_m4_need_buf(&rargs[4], req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 4);
                out_read_bytes[4] = req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[3], req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = req;
            }
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = req;
            break;
        }
        case M4_FAM_QUANT_DEQUANT_MXFP4: {
            M4QuantDequantParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.rows == 0u || p.k_in == 0u || p.bits != 4u || p.group_size != 32u ||
                p.has_bias != 0u || (p.k_in % 32u) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (cmd->tg[1] != 1u || cmd->tg[2] != 1u || cmd->tg[0] == 0u || cmd->tg[0] > 256u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t chunks = 0u, gx_tot = 0u;
            if (!dfm_m4_mul_u64(p.rows, p.k_in / 16u, &chunks) || chunks > UINT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(chunks, cmd->tg[0]);
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t w_bytes = 0u, s_bytes = 0u, dst_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.rows, p.k_in / 8u, 4u, &w_bytes) ||
                !dfm_m4_mul_u64(p.rows, p.k_in / 32u, &s_bytes) ||
                !dfm_m4_mul3_u64(p.rows, p.k_in, eb, &dst_bytes) ||
                !dfm_m4_need_buf(&rargs[0], w_bytes, 4u) ||
                !dfm_m4_need_buf(&rargs[1], s_bytes, 1u) ||
                !dfm_m4_need_buf(&rargs[2], dst_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = w_bytes;
            out_read_bytes[1] = s_bytes;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = dst_bytes;
            break;
        }
        case M4_FAM_HADAMARD32: {
            M4Hadamard32Params p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.num_blocks == 0u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.num_blocks, 4u);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t req_bytes = 0u;
            if (!dfm_m4_mul3_u64(p.num_blocks, 32u, eb, &req_bytes) ||
                !dfm_m4_need_buf(&rargs[1], req_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = req_bytes;
            } else {
                if (!dfm_m4_need_buf(&rargs[0], req_bytes, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = req_bytes;
            }
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = req_bytes;
            break;
        }
        case M4_FAM_QUANT_GATHER_W4: {
            M4QuantGatherW4Params p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.n_tok == 0u || p.dim == 0u ||
                (p.group_size != 32u && p.group_size != 64u && p.group_size != 128u) ||
                (p.dim % p.group_size) != 0u || (p.dim % 32u) != 0u ||
                p.idx_dtype > 2u || (p.flags & ~7u) != 0u || p.pad0 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int arena_mode = (p.flags & 1u) != 0u;
            int has_bias = (p.flags & 2u) != 0u;
            if (!arena_mode) {
                if (p.n_tables != 1u || p.n_arenas != 0u) return DFM_M4_E_BOUNDS;
            } else {
                if (p.n_tables == 0u || p.n_tables > 16u ||
                    p.n_arenas == 0u || p.n_arenas > 8u ||
                    p.n_arenas != dfm_m4_ceil_div_u64(p.n_tables, 2u)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            for (uint32_t ti = p.n_tables; ti < 16u; ti++) {
                if (p.table_rows[ti] != 0u) return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = p.dim / 8u;
            uint64_t tg_need = (k_words <= 32u) ? 32u : 256u;
            if (tg_total != tg_need ||
                cmd->grid[0] != p.n_tables || cmd->grid[1] != p.n_tok || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t out_bytes = 0u;
            if (!dfm_m4_mul4_u64(p.n_tok, p.n_tables, p.dim, eb, &out_bytes) ||
                !dfm_m4_need_buf(&rargs[1], out_bytes, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            int any_nonzero = 0;
            for (uint32_t ti = 0u; ti < p.n_tables; ti++) {
                if (p.table_rows[ti] > 0u) any_nonzero = 1;
            }
            if (any_nonzero) {
                uint64_t idx_eb = (p.idx_dtype == 2u) ? 8u : 4u;
                uint64_t ids_bytes = 0u;
                if (!dfm_m4_mul3_u64(p.n_tok, p.n_tables, idx_eb, &ids_bytes) ||
                    !dfm_m4_need_buf(&rargs[0], ids_bytes, idx_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)(1u << 0);
                out_read_bytes[0] = ids_bytes;
            }
            uint64_t w_row_bytes = k_words * 4u;
            uint64_t sb_row_bytes = (uint64_t)(p.dim / p.group_size) * eb;
            if (!arena_mode) {
                uint64_t rows0 = p.table_rows[0];
                if (rows0 > 0u) {
                    uint64_t w_req = 0u, sb_req = 0u;
                    if (!dfm_m4_mul_u64(rows0, w_row_bytes, &w_req) ||
                        !dfm_m4_mul_u64(rows0, sb_row_bytes, &sb_req) ||
                        !dfm_m4_need_buf(&rargs[2], w_req, 4u) ||
                        !dfm_m4_need_buf(&rargs[3], sb_req, eb)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    rmask |= (uint16_t)((1u << 2) | (1u << 3));
                    out_read_bytes[2] = w_req;
                    out_read_bytes[3] = sb_req;
                    if (has_bias) {
                        if (!dfm_m4_need_buf(&rargs[4], sb_req, eb)) return DFM_M4_E_BOUNDS;
                        rmask |= (uint16_t)(1u << 4);
                        out_read_bytes[4] = sb_req;
                    }
                }
            } else {
                for (uint32_t a = 0u; a < p.n_arenas; a++) {
                    uint64_t r0 = p.table_rows[a * 2u];
                    uint64_t has_t1 = ((a * 2u + 1u) < p.n_tables) ? 1u : 0u;
                    uint64_t r1 = has_t1 ? (uint64_t)p.table_rows[a * 2u + 1u] : 0u;
                    uint64_t w0_b = 0u, sb0_b = 0u, s0_off = 0u, b0_off = 0u, end0 = 0u;
                    uint64_t req_a = 0u;
                    if (!dfm_m4_mul_u64(r0, w_row_bytes, &w0_b) ||
                        !dfm_m4_mul_u64(r0, sb_row_bytes, &sb0_b) ||
                        !dfm_m4_align16_u64(w0_b, &s0_off)) {
                        return DFM_M4_E_BOUNDS;
                    }
                    if (has_bias) {
                        uint64_t tmp = 0u;
                        if (!dfm_m4_add_u64(s0_off, sb0_b, &tmp) ||
                            !dfm_m4_align16_u64(tmp, &b0_off) ||
                            !dfm_m4_add_u64(b0_off, sb0_b, &end0)) {
                            return DFM_M4_E_BOUNDS;
                        }
                    } else {
                        if (!dfm_m4_add_u64(s0_off, sb0_b, &end0)) return DFM_M4_E_BOUNDS;
                    }
                    if (!has_t1) {
                        req_a = end0;
                    } else {
                        uint64_t w1_off = 0u, w1_b = 0u, sb1_b = 0u, tmp1 = 0u, s1_off = 0u, b1_off = 0u;
                        if (!dfm_m4_align16_u64(end0, &w1_off) ||
                            !dfm_m4_mul_u64(r1, w_row_bytes, &w1_b) ||
                            !dfm_m4_mul_u64(r1, sb_row_bytes, &sb1_b) ||
                            !dfm_m4_add_u64(w1_off, w1_b, &tmp1) ||
                            !dfm_m4_align16_u64(tmp1, &s1_off)) {
                            return DFM_M4_E_BOUNDS;
                        }
                        if (has_bias) {
                            uint64_t tmp2 = 0u;
                            if (!dfm_m4_add_u64(s1_off, sb1_b, &tmp2) ||
                                !dfm_m4_align16_u64(tmp2, &b1_off) ||
                                !dfm_m4_add_u64(b1_off, sb1_b, &req_a)) {
                                return DFM_M4_E_BOUNDS;
                            }
                        } else {
                            if (!dfm_m4_add_u64(s1_off, sb1_b, &req_a)) return DFM_M4_E_BOUNDS;
                        }
                    }
                    if (req_a > 0u) {
                        if (!dfm_m4_need_buf(&rargs[2u + a], req_a, 16u)) return DFM_M4_E_BOUNDS;
                        rmask |= (uint16_t)(1u << (2u + a));
                        out_read_bytes[2u + a] = req_a;
                    }
                }
            }
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = out_bytes;
            break;
        }
        case M4_FAM_BF16_GEMV_F32:
        case M4_FAM_BF16_GEMM_F32: {
            M4GemmMixedParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.M == 0u || p.N == 0u || p.batch_count == 0u || (p.flags & ~0x1Fu) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int x_is_f32 = (p.flags & 1u) != 0u;
            int trans_b = (p.flags & 2u) != 0u;
            int has_res = (p.flags & 4u) != 0u;
            int out_is_half = (p.flags & 8u) != 0u;
            if (meta->family == M4_FAM_BF16_GEMV_F32) {
                if (p.M > 8u || !trans_b ||
                    p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                int coop_ok = (tg_total == 128u && p.M == 1u &&
                               cmd->grid[0] == p.N && cmd->grid[1] == 1u &&
                               cmd->grid[2] == p.batch_count);
                int pair_ok = (tg_total == 64u &&
                               cmd->grid[0] == dfm_m4_ceil_div_u64(p.N, 2u) &&
                               cmd->grid[1] == 1u && cmd->grid[2] == p.batch_count);
                if (!coop_ok && !pair_ok) {
                    return DFM_M4_E_BOUNDS;
                }
            } else {
                if (tg_total != 128u ||
                    p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                    return DFM_M4_E_BOUNDS;
                }
                uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, 32u);
                uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, 32u);
                uint64_t prod_tiles = 0u;
                if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                    prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                    cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != p.batch_count) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t mk = 0u, kn = 0u, mn = 0u;
            if (!dfm_m4_mul_u64(p.M, p.K, &mk) ||
                !dfm_m4_mul_u64(p.K, p.N, &kn) ||
                !dfm_m4_mul_u64(p.M, p.N, &mn)) {
                return DFM_M4_E_BOUNDS;
            }
            if (p.batch_count > 1u && (uint64_t)p.out_batch_stride < mn) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t a_elems = mk, b_elems = kn, o_elems = mn;
            if (p.batch_count > 1u) {
                uint64_t bm1 = (uint64_t)(p.batch_count - 1u);
                uint64_t sa = 0u, sb = 0u, so = 0u;
                if (!dfm_m4_mul_u64(bm1, p.a_batch_stride, &sa) || !dfm_m4_add_u64(sa, mk, &a_elems) ||
                    !dfm_m4_mul_u64(bm1, p.b_batch_stride, &sb) || !dfm_m4_add_u64(sb, kn, &b_elems) ||
                    !dfm_m4_mul_u64(bm1, p.out_batch_stride, &so) || !dfm_m4_add_u64(so, mn, &o_elems)) {
                    return DFM_M4_E_BOUNDS;
                }
            }
            uint64_t a_eb = x_is_f32 ? 4u : 2u;
            uint64_t b_eb = 2u;
            uint64_t o_eb = out_is_half ? 2u : 4u;
            if (p.K > 0u) {
                uint64_t a_req = 0u, b_req = 0u;
                if (!dfm_m4_mul_u64(a_elems, a_eb, &a_req) || !dfm_m4_need_buf(&rargs[0], a_req, a_eb) ||
                    !dfm_m4_mul_u64(b_elems, b_eb, &b_req) || !dfm_m4_need_buf(&rargs[1], b_req, b_eb)) {
                    return DFM_M4_E_BOUNDS;
                }
                rmask |= (uint16_t)((1u << 0) | (1u << 1));
                out_read_bytes[0] = a_req;
                out_read_bytes[1] = b_req;
            }
            uint64_t o_req = 0u;
            if (!dfm_m4_mul_u64(o_elems, o_eb, &o_req) || !dfm_m4_need_buf(&rargs[3], o_req, o_eb)) {
                return DFM_M4_E_BOUNDS;
            }
            if (has_res) {
                if (!dfm_m4_need_buf(&rargs[2], o_req, o_eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = o_req;
            }
            uint64_t contig_out = 0u;
            if (dfm_m4_mul3_u64(p.batch_count, mn, o_eb, &contig_out) &&
                (p.batch_count == 1u || (uint64_t)p.out_batch_stride == mn)) {
                full_wmask |= (uint16_t)(1u << 3);
                out_write_bytes[3] = contig_out;
            }
            break;
        }
        case M4_FAM_QMM_W4_GEMV_SHORTK8_GMIX: {
            M4QmmShortkGmixParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.N_out == 0u || p.K < 64u || p.K > 256u ||
                (p.K % 64u) != 0u || p.G == 0u || p.G > 8u ||
                p.has_bias > 1u || (p.flags & ~7u) != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            int is_f16 = (kid == DFM_M4_K_QMM_W4_GEMV_SHORTK8_GMIX_F16);
            if ((p.flags & 1u) != 0u) {
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.pro_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.pro_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.pro_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if ((p.flags & 2u) != 0u) {
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.out_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.out_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.out_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t ch_per_tg = (p.G == 4u) ? 4u : 16u;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N_out, ch_per_tg);
            uint64_t gx_tot = 0u, x_end = 0u, w_rows = 0u;
            if (!dfm_m4_mul_u64(gx_need, 128u, &gx_tot) || gx_tot > UINT32_MAX ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u ||
                !dfm_m4_add_u64(p.x_off, p.K, &x_end) ||
                !dfm_m4_mul_u64(p.G, p.N_out, &w_rows)) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, aux_req = 0u, out_req = 0u;
            if (!dfm_m4_mul_u64(x_end, eb, &x_req) ||
                !dfm_m4_mul3_u64(w_rows, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul3_u64(w_rows, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul_u64(w_rows, eb, &aux_req) ||
                !dfm_m4_mul_u64(p.N_out, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], aux_req, eb) ||
                !dfm_m4_need_buf(&rargs[5], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = aux_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = out_req;
            break;
        }
        case M4_FAM_QMM_NAX_GMIX: {
            M4QmmNaxGmixParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (tg_total != 128u || p.M == 0u || p.D == 0u || p.K < 64u ||
                (p.K % 64u) != 0u || p.G == 0u || p.G > 8u ||
                p.has_bias > 1u || (p.flags & ~3u) != 0u || p.pad0 != 0u ||
                p.M > (uint32_t)INT32_MAX || p.D > (uint32_t)INT32_MAX ||
                p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            int is_f16 = (kid == DFM_M4_K_QMM_W4G64_NAX_GMIX_F16 ||
                          kid == DFM_M4_K_QMM_W8G64_NAX_GMIX_F16);
            if ((p.flags & 2u) != 0u) {
                if (is_f16 ? !dfm_m4_f32_is_pos_normal_f16(p.out_div_bits)
                           : !dfm_m4_f32_is_pos_finite(p.out_div_bits)) {
                    return DFM_M4_E_BOUNDS;
                }
            } else if (p.out_div_bits != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t tiles_d = dfm_m4_ceil_div_u64(p.D, 64u);
            uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, 32u);
            uint64_t prod_tiles = 0u, w_rows = 0u;
            if (!dfm_m4_mul_u64(tiles_m, tiles_d, &prod_tiles) ||
                prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                cmd->grid[0] != tiles_d || cmd->grid[1] != tiles_m || cmd->grid[2] != 1u ||
                !dfm_m4_mul_u64(p.G, p.D, &w_rows) || w_rows > (uint64_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t k_words = ((uint64_t)p.K * (uint64_t)meta->aux0) / 32u;
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, aux_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul3_u64(w_rows, k_words, 4u, &w_req) ||
                !dfm_m4_mul3_u64(w_rows, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul3_u64(p.M, w_rows, eb, &aux_req) ||
                !dfm_m4_mul3_u64(p.M, p.D, eb, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], aux_req, eb) ||
                !dfm_m4_need_buf(&rargs[5], out_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 4));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[4] = aux_req;
            if (p.has_bias) {
                if (!dfm_m4_need_buf(&rargs[3], s_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 3);
                out_read_bytes[3] = s_req;
            }
            full_wmask |= (uint16_t)(1u << 5);
            out_write_bytes[5] = out_req;
            break;
        }
        case M4_FAM_QMM_W4_STAGED64_PART: {
            M4QmmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t split_k = p.pad0;
            if (tg_total != 128u || cmd->tg[0] != 32u || cmd->tg[1] != 4u || cmd->tg[2] != 1u ||
                p.M == 0u || p.N == 0u || p.K == 0u || p.group_size != 64u ||
                p.has_bias != 1u || p.epilogue != 0u || (p.K % 64u) != 0u ||
                split_k < 2u || split_k > 32u || p.pad1 != 0u ||
                p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, 64u);
            uint64_t gy_need = dfm_m4_ceil_div_u64(p.M, 64u);
            if (cmd->grid[0] != gx_need || cmd->grid[1] != gy_need || cmd->grid[2] != split_k) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t x_req = 0u, w_req = 0u, s_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &x_req) ||
                !dfm_m4_mul3_u64(p.N, p.K / 8u, 4u, &w_req) ||
                !dfm_m4_mul3_u64(p.N, p.K / 64u, eb, &s_req) ||
                !dfm_m4_mul4_u64(split_k, p.M, p.N, 4u, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[3], s_req, eb) ||
                !dfm_m4_need_buf(&rargs[4], out_req, 16u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = s_req;
            out_read_bytes[3] = s_req;
            full_wmask |= (uint16_t)(1u << 4);
            out_write_bytes[4] = out_req;
            break;
        }
        case M4_FAM_GEMM_SPLITK_PART: {
            M4GemmParams p;
            memcpy(&p, cmd->params, sizeof(p));
            uint32_t split_k = p.epilogue;
            if (tg_total != 128u || p.M == 0u || p.N == 0u || p.K == 0u ||
                split_k < 2u || split_k > 32u || p.batch_count != 1u ||
                p.a_batch_stride != 0u || p.b_batch_stride != 0u || p.out_batch_stride != 0u ||
                p.M > (uint32_t)INT32_MAX || p.N > (uint32_t)INT32_MAX || p.K > (uint32_t)INT32_MAX) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t tiles_n = dfm_m4_ceil_div_u64(p.N, meta->aux1);
            uint64_t tiles_m = dfm_m4_ceil_div_u64(p.M, meta->aux0);
            uint64_t prod_tiles = 0u;
            if (!dfm_m4_mul_u64(tiles_m, tiles_n, &prod_tiles) ||
                prod_tiles > UINT32_MAX || tiles_m > UINT32_MAX / 8u ||
                cmd->grid[0] != tiles_n || cmd->grid[1] != tiles_m || cmd->grid[2] != split_k) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t a_req = 0u, b_req = 0u, out_req = 0u;
            if (!dfm_m4_mul3_u64(p.M, p.K, eb, &a_req) ||
                !dfm_m4_mul3_u64(p.K, p.N, 2u, &b_req) ||
                !dfm_m4_mul4_u64(split_k, p.M, p.N, 4u, &out_req) ||
                !dfm_m4_need_buf(&rargs[0], a_req, eb) ||
                !dfm_m4_need_buf(&rargs[1], b_req, 2u) ||
                !dfm_m4_need_buf(&rargs[2], out_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1));
            out_read_bytes[0] = a_req;
            out_read_bytes[1] = b_req;
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = out_req;
            break;
        }
        case M4_FAM_SPLITK_REDUCE: {
            M4SplitkReduceParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                p.total_elems == 0u || p.split_k < 2u || p.split_k > 32u || p.epilogue > 2u ||
                p.pad0 != 0u || p.pad1 != 0u || p.pad2 != 0u || p.pad3 != 0u || p.pad4 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (meta->is_inplace && p.epilogue == 0u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 2u) return DFM_M4_E_BOUNDS;
            if (!meta->is_inplace && p.epilogue == 0u && cmd->kernel_inplace != 0xFFFFu) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t t_vec = dfm_m4_ceil_div_u64(p.total_elems, 4u);
            uint64_t gx_need = dfm_m4_ceil_div_u64(t_vec, cmd->tg[0]);
            uint64_t gx_tot = 0u;
            if (!dfm_m4_mul_u64(gx_need, cmd->tg[0], &gx_tot) || gx_tot > (UINT32_MAX / 4u) ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t p_req = 0u, o_req = 0u;
            if (!dfm_m4_mul3_u64(p.split_k, p.total_elems, 4u, &p_req) ||
                !dfm_m4_mul_u64(p.total_elems, eb, &o_req) ||
                !dfm_m4_need_buf(&rargs[0], p_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], o_req, eb)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = p_req;
            if (meta->is_inplace) {
                rmask |= (uint16_t)(1u << 2);
                out_read_bytes[2] = o_req;
            } else if (p.epilogue == 1u) {
                if (!dfm_m4_need_buf(&rargs[1], o_req, eb)) return DFM_M4_E_BOUNDS;
                rmask |= (uint16_t)(1u << 1);
                out_read_bytes[1] = o_req;
            }
            full_wmask |= (uint16_t)(1u << 2);
            out_write_bytes[2] = o_req;
            break;
        }
        case M4_FAM_PREFAULT_PAGES: {
            M4PrefaultPagesParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.num_pages == 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (cmd->tg[1] != 1u || cmd->tg[2] != 1u ||
                cmd->tg[0] < 32u || cmd->tg[0] > 256u || (cmd->tg[0] % 32u) != 0u ||
                cmd->grid[0] == 0u || cmd->grid[0] > 1024u ||
                cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t last_off = 0u, buf_req = 0u;
            if (!dfm_m4_mul_u64(p.num_pages - 1u, 16384u, &last_off) ||
                !dfm_m4_add_u64(last_off, 1u, &buf_req) ||
                !dfm_m4_need_buf(&rargs[0], buf_req, 1u) ||
                !dfm_m4_need_buf(&rargs[1], 4u, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)(1u << 0);
            out_read_bytes[0] = buf_req;
            full_wmask |= (uint16_t)(1u << 1);
            out_write_bytes[1] = 4u;
            break;
        }
        case M4_FAM_QMM_TO_Q2_G64_MSE: {
            M4Q2ShortlistParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.N == 0u || p.K < 64u || (p.K % 64u) != 0u ||
                p.rows_per_sg != 0u || p.top_k != 0u || p.num_cands != 0u ||
                p.flags != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (tg_total != 64u ||
                cmd->grid[0] != dfm_m4_ceil_div_u64(p.N, 2u) ||
                cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t num_groups = (uint64_t)p.K / 64u;
            uint64_t k_words = (meta->aux0 == 6u) ? (((uint64_t)p.K * 6u) / 32u) : ((uint64_t)p.K / 8u);
            uint64_t w_req = 0u, sb_src_req = 0u, w2_req = 0u, sb2_req = 0u;
            if (!dfm_m4_mul3_u64(p.N, k_words, 4u, &w_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 2u, &sb_src_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 16u, &w2_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 4u, &sb2_req) ||
                !dfm_m4_need_buf(&rargs[0], w_req, 4u) ||
                !dfm_m4_need_buf(&rargs[1], sb_src_req, 2u) ||
                !dfm_m4_need_buf(&rargs[2], sb_src_req, 2u) ||
                !dfm_m4_need_buf(&rargs[3], w2_req, 16u) ||
                !dfm_m4_need_buf(&rargs[4], sb2_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = w_req;
            out_read_bytes[1] = sb_src_req;
            out_read_bytes[2] = sb_src_req;
            full_wmask |= (uint16_t)((1u << 3) | (1u << 4));
            out_write_bytes[3] = w2_req;
            out_write_bytes[4] = sb2_req;
            break;
        }
        case M4_FAM_Q2_G64_PASS1_TOP2: {
            M4Q2ShortlistParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.N == 0u || p.K < 64u || (p.K % 64u) != 0u ||
                p.rows_per_sg == 0u || p.rows_per_sg > 128u ||
                p.top_k != 0u || p.flags != 0u || p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t rows_per_tg = (uint64_t)p.rows_per_sg * 4u;
            uint64_t gx_need = dfm_m4_ceil_div_u64(p.N, rows_per_tg);
            uint64_t cands_need = 0u;
            if (tg_total != 128u ||
                !dfm_m4_mul_u64(gx_need, 8u, &cands_need) || cands_need > UINT32_MAX ||
                p.num_cands != cands_need ||
                cmd->grid[0] != gx_need || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t num_groups = (uint64_t)p.K / 64u;
            uint64_t x_req = 0u, w2_req = 0u, sb2_req = 0u, cand_req = 0u;
            if (!dfm_m4_mul_u64(p.K, 2u, &x_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 16u, &w2_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 4u, &sb2_req) ||
                !dfm_m4_mul_u64(p.num_cands, 4u, &cand_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_need_buf(&rargs[1], w2_req, 16u) ||
                !dfm_m4_need_buf(&rargs[2], sb2_req, 4u) ||
                !dfm_m4_need_buf(&rargs[3], cand_req, 4u) ||
                !dfm_m4_need_buf(&rargs[4], cand_req, 4u)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w2_req;
            out_read_bytes[2] = sb2_req;
            full_wmask |= (uint16_t)((1u << 3) | (1u << 4));
            out_write_bytes[3] = cand_req;
            out_write_bytes[4] = cand_req;
            break;
        }
        case M4_FAM_Q2_PASS2_RERANK: {
            M4Q2ShortlistParams p;
            memcpy(&p, cmd->params, sizeof(p));
            if (p.N == 0u || p.K < 64u || (p.K % 64u) != 0u ||
                p.rows_per_sg != 0u || p.top_k == 0u || p.top_k > 128u ||
                p.num_cands == 0u || (p.flags & ~3u) != 0u ||
                p.pad0 != 0u || p.pad1 != 0u) {
                return DFM_M4_E_BOUNDS;
            }
            if (tg_total != 256u ||
                cmd->grid[0] != 1u || cmd->grid[1] != 1u || cmd->grid[2] != 1u) {
                return DFM_M4_E_BOUNDS;
            }
            uint64_t num_groups = (uint64_t)p.K / 64u;
            uint64_t k_words = (meta->aux0 == 6u) ? (((uint64_t)p.K * 6u) / 32u) : ((uint64_t)p.K / 8u);
            uint64_t x_req = 0u, w_req = 0u, sb_req = 0u, cand_req = 0u;
            uint64_t tok_req = ((p.flags & 1u) != 0u) ? 8u : 4u;
            if (!dfm_m4_mul_u64(p.K, 2u, &x_req) ||
                !dfm_m4_mul3_u64(p.N, k_words, 4u, &w_req) ||
                !dfm_m4_mul3_u64(p.N, num_groups, 2u, &sb_req) ||
                !dfm_m4_mul_u64(p.num_cands, 4u, &cand_req) ||
                !dfm_m4_need_buf(&rargs[0], x_req, 8u) ||
                !dfm_m4_need_buf(&rargs[1], w_req, 4u) ||
                !dfm_m4_need_buf(&rargs[2], sb_req, 2u) ||
                !dfm_m4_need_buf(&rargs[3], sb_req, 2u) ||
                !dfm_m4_need_buf(&rargs[4], cand_req, 4u) ||
                !dfm_m4_need_buf(&rargs[5], cand_req, 4u) ||
                !dfm_m4_need_buf(&rargs[6], tok_req, tok_req)) {
                return DFM_M4_E_BOUNDS;
            }
            rmask |= (uint16_t)((1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5));
            out_read_bytes[0] = x_req;
            out_read_bytes[1] = w_req;
            out_read_bytes[2] = sb_req;
            out_read_bytes[3] = sb_req;
            out_read_bytes[4] = cand_req;
            out_read_bytes[5] = cand_req;
            full_wmask |= (uint16_t)(1u << 6);
            out_write_bytes[6] = tok_req;
            break;
        }
        default:
            return -1;
    }

    vc->rmask = rmask;
    vc->full_wmask = full_wmask;
    return DFM_M4_OK;
}
